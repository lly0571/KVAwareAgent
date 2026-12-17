"""In-process session orchestration, locking, authorization and commits."""

from __future__ import annotations

import asyncio
import copy
import logging
import re
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_core.agent import (
    AgentEvent,
    AgentLoopResult,
    AgentTool,
    EventCallback,
    RunEnd,
    RunStopReason,
    StreamFn,
    TurnCommit,
    agent_loop,
)
from agent_core.agent.context import (
    ContextCheckpoint,
    ContextManager,
    validate_checkpoint,
)
from agent_core.ai import Message, UserMessage
from agent_core.ai.errors import AIError
from kvagent.runtime.errors import (
    ConversationCorrupt,
    RunNotFound,
    SessionAuthorizationError,
    SessionBusy,
    SessionClosed,
    SessionConflict,
    SessionNotFound,
    SessionRuntimeError,
)
from kvagent.runtime.model import (
    check_new_session_access,
    check_session_authorization,
)
from kvagent.runtime.tools import bind_tools
from kvagent.store.errors import (
    ActiveRunError,
    CorruptHistoryError,
    SessionClosedError,
    SessionNotFoundError,
    SessionStoreError,
)
from kvagent.store.snapshot import ModelSnapshot, SessionSnapshot
from kvagent.store.store import (
    RunRecord,
    SessionRecord,
    SessionStore,
    utc_now,
)

__all__ = [
    "SessionDetail",
    "SessionHistory",
    "SessionManager",
    "SessionRunResult",
    "SessionSummary",
    "error_category",
]

_SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")


def _resolve_workspace(workspace: str | Path) -> tuple[bool, str]:
    """Return whether a workspace directory exists and its canonical path."""
    root = Path(workspace).expanduser()
    return root.is_dir(), str(root.resolve(strict=False))


@dataclass(frozen=True)
class SessionSummary:
    """Compact session view for listing."""

    session_id: str
    workspace: str
    source: str
    parent_session_id: str | None
    preset: str
    provider_id: str
    model_id: str
    created_at: str
    updated_at: str
    closed_at: str | None
    allow_cloud: bool
    message_count: int
    run_count: int
    last_run_result: str | None

    @property
    def closed(self) -> bool:
        """Whether the session is explicitly closed."""
        return self.closed_at is not None


@dataclass(frozen=True)
class SessionDetail:
    """Session record with snapshot, run history and counters."""

    session: SessionRecord
    snapshot: SessionSnapshot
    runs: tuple[RunRecord, ...]
    message_count: int
    max_checkpoint_version: int


@dataclass(frozen=True)
class SessionHistory:
    """Committed messages and a validated checkpoint."""

    session_id: str
    messages: tuple[Message, ...]
    checkpoint: ContextCheckpoint | None
    max_checkpoint_version: int
    closed: bool


@dataclass(frozen=True)
class SessionRunResult:
    """Outcome of one session run."""

    session_id: str
    run_id: str
    result: AgentLoopResult

    @property
    def stop_reason(self) -> RunStopReason:
        """Agent loop stop reason."""
        return self.result.stop_reason

    @property
    def turns(self) -> int:
        """Number of logical model calls made."""
        return self.result.turns

    @property
    def new_messages(self) -> tuple[Message, ...]:
        """Messages appended by this run."""
        return self.result.new_messages

    @property
    def final_message(self) -> Any:
        """Final assistant message, including uncommitted partial output."""
        return self.result.final_message

    @property
    def error(self) -> Exception | None:
        """Agent loop failure, if any."""
        return self.result.error


@dataclass
class _ActiveRun:
    run_id: str
    task: asyncio.Task[Any]
    finished: asyncio.Future[None]


def error_category(error: BaseException | None) -> str:
    """Return a safe error classification without raw messages."""
    if error is None:
        return "error"
    if isinstance(error, asyncio.CancelledError):
        return "cancelled"
    if isinstance(error, SessionAuthorizationError):
        return type(error).__name__
    if isinstance(error, SessionStoreError):
        return "store_error"
    if isinstance(error, AIError):
        return type(error).__name__
    return type(error).__name__ or "error"


class SessionManager:
    """Create, resume, run, cancel and close persistent sessions.

    Use one manager per database on a single event loop. Use open() for
    startup recovery or pass an already managed store to the constructor.

    Args:
        store: SQLite store shared by all sessions of one database.
        clock: Optional clock used for timestamps; defaults to UTC now.
    """

    def __init__(
        self,
        store: SessionStore,
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.store = store
        self._clock = clock
        self._closing: set[str] = set()
        self._active: dict[str, _ActiveRun] = {}

    @classmethod
    async def open(cls, path: str | Path) -> SessionManager:
        """Open a database owned by this manager and finish orphaned runs."""
        manager = cls(SessionStore(path))
        await manager.recover_interrupted_runs()
        return manager

    # -- helpers -----------------------------------------------------------

    def _now(self) -> str:
        clock = self._clock
        if clock is None:
            return utc_now()
        value = clock()
        if isinstance(value, str):
            return value
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.astimezone(UTC).isoformat(timespec="milliseconds")

    @staticmethod
    def _validate_id(session_id: str) -> None:
        if (
            not isinstance(session_id, str)
            or _SESSION_ID_RE.fullmatch(session_id) is None
        ):
            raise SessionNotFound(f"Session {session_id!r} does not exist")

    async def _store_call(
        self, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> Any:
        """Run one store operation in a thread and finish it before cancelling."""
        await self.store.initialize()
        task = asyncio.ensure_future(asyncio.to_thread(fn, *args, **kwargs))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError as cancelled:
            # Keep the session reserved until the worker commits or rolls back.
            while True:
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    if task.cancelled():
                        break
                    continue
                except Exception as failure:
                    raise cancelled from SessionStoreError(
                        f"Store operation failed during cancellation ({type(failure).__name__})"
                    )
                break
            raise

    @staticmethod
    def _translate(error: SessionStoreError) -> SessionRuntimeError | None:
        if isinstance(error, SessionNotFoundError):
            return SessionNotFound(str(error))
        if isinstance(error, SessionClosedError):
            return SessionClosed(str(error))
        if isinstance(error, ActiveRunError):
            return SessionBusy(str(error))
        if isinstance(error, CorruptHistoryError):
            return ConversationCorrupt(str(error))
        return None

    async def _store(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            return await self._store_call(fn, *args, **kwargs)
        except SessionStoreError as exc:
            translated = self._translate(exc)
            if translated is not None:
                raise translated from exc
            raise

    async def _load_session(self, session_id: str) -> SessionRecord:
        self._validate_id(session_id)
        record = await self._store(self.store._get_session_sync, session_id)
        if record is None:
            raise SessionNotFound(f"Session {session_id!r} does not exist")
        return record

    async def _cancel_active(self, active: _ActiveRun) -> None:
        if active.task is asyncio.current_task():
            raise SessionConflict("A run cannot cancel or close itself")
        if not active.task.done():
            active.task.cancel()
        await asyncio.shield(active.finished)

    async def _finish_run(
        self,
        *,
        run_id: str,
        session_id: str,
        result: str,
        stop_reason: str | None,
        turns: int,
        error: str | None = None,
    ) -> bool:
        return await self._store_call(
            self.store._finish_run_sync,
            run_id=run_id,
            session_id=session_id,
            result=result,
            stop_reason=stop_reason,
            turns=turns,
            error=error,
            now=self._now(),
        )

    # -- public session API ------------------------------------------------

    async def create_session(
        self,
        *,
        snapshot: SessionSnapshot,
        workspace: str | Path,
        source: str = "cli",
        parent_session_id: str | None = None,
        allow_cloud: bool = False,
        session_id: str | None = None,
    ) -> str:
        """Persist a new session with its immutable configuration snapshot.

        Raises:
            SessionAuthorizationError: If the model policy forbids requests or
                requires an explicit cloud grant.
            ValueError: If a supplied session id or workspace is invalid.
        """
        check_new_session_access(snapshot.model, allow_cloud=allow_cloud)
        if session_id is None:
            session_id = uuid.uuid4().hex
        if _SESSION_ID_RE.fullmatch(session_id) is None:
            raise ValueError(f"Invalid session id {session_id!r}")
        try:
            exists, workspace_text = await asyncio.to_thread(
                _resolve_workspace, workspace
            )
        except OSError as exc:
            raise ValueError(f"Invalid workspace path {workspace!r}: {exc}") from exc
        if not exists:
            raise ValueError(f"Workspace {workspace!r} is not an existing directory")
        try:
            await self._store(
                self.store._create_session_sync,
                session_id=session_id,
                snapshot=snapshot,
                workspace=workspace_text,
                source=source,
                parent_session_id=parent_session_id,
                allow_cloud=allow_cloud,
                now=self._now(),
            )
        except SessionStoreError as exc:
            translated = self._translate(exc)
            if translated is not None:
                raise translated from exc
            raise
        return session_id

    async def list_sessions(self, limit: int = 100) -> list[SessionSummary]:
        """List session summaries ordered by recent update."""
        records = await self._store(self.store._list_sessions_sync, limit)
        summaries: list[SessionSummary] = []
        for record in records:
            snapshot = await self._store(
                self.store._get_snapshot_sync, record.snapshot_digest
            )
            runs = await self._store(self.store._list_runs_sync, record.session_id)
            count = await self._store(self.store._message_count_sync, record.session_id)
            last_result = None
            for run in reversed(runs):
                if run.result is not None:
                    last_result = run.result
                    break
            summaries.append(
                SessionSummary(
                    session_id=record.session_id,
                    workspace=record.workspace,
                    source=record.source,
                    parent_session_id=record.parent_session_id,
                    preset=snapshot.config.preset,
                    provider_id=snapshot.model.provider_id,
                    model_id=snapshot.model.model_id,
                    created_at=record.created_at,
                    updated_at=record.updated_at,
                    closed_at=record.closed_at,
                    allow_cloud=record.allow_cloud,
                    message_count=count,
                    run_count=len(runs),
                    last_run_result=last_result,
                )
            )
        return summaries

    async def get_session(self, session_id: str) -> SessionDetail:
        """Return session state, its snapshot and all runs."""
        record = await self._load_session(session_id)
        snapshot = await self._store(
            self.store._get_snapshot_sync, record.snapshot_digest
        )
        runs = await self._store(self.store._list_runs_sync, session_id)
        count = await self._store(self.store._message_count_sync, session_id)
        checkpoint_state = await self._store(
            self.store._load_checkpoint_sync, session_id
        )
        return SessionDetail(
            session=record,
            snapshot=snapshot,
            runs=tuple(runs),
            message_count=count,
            max_checkpoint_version=checkpoint_state.max_version,
        )

    async def get_snapshot(self, session_id: str) -> SessionSnapshot:
        """Return the immutable snapshot of one session."""
        record = await self._load_session(session_id)
        return await self._store(self.store._get_snapshot_sync, record.snapshot_digest)

    async def load_history(self, session_id: str) -> SessionHistory:
        """Load complete committed messages and the valid checkpoint, if any."""
        record = await self._load_session(session_id)
        snapshot = await self._store(
            self.store._get_snapshot_sync, record.snapshot_digest
        )
        messages = await self._store(self.store._load_history_sync, session_id)
        state = await self._store(self.store._load_checkpoint_sync, session_id)
        valid: ContextCheckpoint | None = None
        if state.checkpoint is not None and validate_checkpoint(
            state.checkpoint,
            messages,
            prefix_hash=snapshot.prefix_hash,
        ):
            valid = state.checkpoint
        return SessionHistory(
            session_id=session_id,
            messages=tuple(messages),
            checkpoint=valid,
            max_checkpoint_version=state.max_version,
            closed=record.closed,
        )

    async def recover_interrupted_runs(self) -> list[str]:
        """Mark orphaned runs interrupted on startup, skipping live runs."""
        unfinished = await self._store(self.store._list_unfinished_runs_sync)
        recovered: list[str] = []
        now = self._now()
        for run in unfinished:
            active = self._active.get(run.session_id)
            if active is not None and active.run_id == run.run_id:
                continue
            changed, _ = await self._store(
                self.store._mark_run_interrupted_sync, run.run_id, now
            )
            if changed:
                recovered.append(run.run_id)
        return recovered

    async def cancel(self, session_id: str, run_id: str) -> bool:
        """Cancel and await the run held by this process.

        Returns:
            ``True`` when the specified active run was cancelled and cleaned
            up, or ``False`` when the run is unknown locally and already
            terminal in the database.

        Raises:
            RunNotFound: If the run id does not exist.
            SessionConflict: If another run currently owns this session.
            SessionBusy: If a run is unfinished but no longer active.
        """
        self._validate_id(session_id)
        active = self._active.get(session_id)
        if active is None:
            run = await self._store(self.store._get_run_sync, run_id)
            if run is None or run.session_id != session_id:
                raise RunNotFound(f"Run {run_id!r} does not exist")
            if run.finished:
                return False
            raise SessionBusy(f"Run {run_id!r} requires interruption recovery")
        if active.run_id != run_id:
            raise SessionConflict(
                f"Session {session_id!r} is running {active.run_id!r}, not {run_id!r}"
            )
        await self._cancel_active(active)
        return True

    async def close(self, session_id: str) -> SessionRecord:
        """Idempotently close a session, cancelling a local active run first.

        Raises:
            SessionNotFound: If the session does not exist.
            SessionBusy: If a close is already in progress.
            SessionConflict: If a run tries to close itself.
        """
        self._validate_id(session_id)
        if session_id in self._closing:
            raise SessionBusy(f"Session {session_id!r} is closing")
        self._closing.add(session_id)
        try:
            active = self._active.get(session_id)
            if active is not None:
                await self._cancel_active(active)
            return await self._store(
                self.store._mark_session_closed_sync, session_id, self._now()
            )
        finally:
            self._closing.remove(session_id)

    async def run(
        self,
        session_id: str,
        message: str | UserMessage,
        *,
        model: ModelSnapshot,
        stream_fn: StreamFn,
        tools: Sequence[AgentTool] = (),
        context_manager: ContextManager | None = None,
        on_event: EventCallback | None = None,
        on_run_accepted: Callable[[str], None] | None = None,
        tool_sources: Mapping[str, str] | None = None,
    ) -> SessionRunResult:
        """Accept new user input and run the agent loop exclusively for this session.

        Args:
            session_id: Session to continue.
            message: Plain text or a complete :class:`UserMessage`.
            model: Current model identity snapshot for authorization.
            stream_fn: Bound chat stream used for main and summary requests.
            tools: Currently authorized executable tools before binding.
            context_manager: Configured context strategy, or ``None`` to send
                the complete committed history.
            on_event: Observer for agent events.
            on_run_accepted: Optional hook called once the user input and new
                run id are committed, before the first model request.
            tool_sources: Optional mapping overriding inferred tool sources.

        Returns:
            The run outcome including session and run ids.

        Raises:
            SessionNotFound: If the session does not exist.
            SessionClosed: If the session is closed.
            SessionBusy: If the session is running or closing.
            SessionAuthorizationError: If the current model is not allowed.
            ConversationCorrupt: If committed history cannot be loaded.
            asyncio.CancelledError: If the run is cancelled; the terminal
                cancelled result is written and resources are released first.
        """
        self._validate_id(session_id)
        if isinstance(message, UserMessage):
            user_message = copy.deepcopy(message)
        elif isinstance(message, str):
            user_message = UserMessage(message)
        else:
            raise TypeError("message must be a string or UserMessage")
        run_id = uuid.uuid4().hex
        task = asyncio.current_task()
        if task is None:  # pragma: no cover - running coroutines always have one
            raise SessionRuntimeError("Session runs require an asyncio task")
        loop = asyncio.get_running_loop()
        active = _ActiveRun(run_id=run_id, task=task, finished=loop.create_future())
        # Reserve synchronously on this event loop before the first await.
        if session_id in self._active or session_id in self._closing:
            raise SessionBusy(f"Session {session_id!r} is busy")
        self._active[session_id] = active
        turns = 0

        def observe(event: AgentEvent) -> Awaitable[None] | None:
            nonlocal turns
            if isinstance(event, RunEnd):
                turns = event.turns
            return on_event(event) if on_event is not None else None

        try:
            try:
                record = await self._store(self.store._get_session_sync, session_id)
                if record is None:
                    raise SessionNotFound(f"Session {session_id!r} does not exist")
                if record.closed:
                    raise SessionClosed(f"Session {session_id!r} is closed")
                snapshot = await self._store(
                    self.store._get_snapshot_sync, record.snapshot_digest
                )
                try:
                    check_session_authorization(
                        snapshot.model, model, allow_cloud=record.allow_cloud
                    )
                except SessionAuthorizationError as exc:
                    await self._store(
                        self.store._create_rejected_run_sync,
                        run_id=run_id,
                        session_id=session_id,
                        reason="authorization",
                        error=error_category(exc),
                        now=self._now(),
                    )
                    raise
                history = await self._store(self.store._load_history_sync, session_id)
                active_tools = bind_tools(snapshot, tools, sources=tool_sources)
                declared = tuple(tool.definition for tool in snapshot.tools)
                if context_manager is not None:
                    state = await self._store(
                        self.store._load_checkpoint_sync, session_id
                    )
                    context_manager.restore_checkpoint(
                        state.checkpoint,
                        history,
                        max_version=state.max_version,
                        prefix_hash=snapshot.prefix_hash,
                        namespace=snapshot.namespace,
                    )

                    async def commit_checkpoint(
                        checkpoint: ContextCheckpoint,
                    ) -> None:
                        await self._store(
                            self.store._save_checkpoint_entry_sync,
                            session_id,
                            checkpoint,
                            now=self._now(),
                            # Compact hashed the same committed history in memory.
                            verify_history=False,
                        )

                    context_manager.set_checkpoint_commit(commit_checkpoint)

                async def commit_turn(commit: TurnCommit) -> None:
                    run_result: str | None = None
                    error: str | None = None
                    if commit.stop_reason is RunStopReason.COMPLETED:
                        run_result = "completed"
                    elif commit.stop_reason is RunStopReason.MAX_TURNS:
                        run_result = "failed"
                        error = "max_turns"
                    await self._store(
                        self.store._commit_turn_sync,
                        run_id=run_id,
                        session_id=session_id,
                        commit=commit,
                        run_result=run_result,
                        error=error,
                        now=self._now(),
                    )

                await self._store(
                    self.store._accept_user_input_sync,
                    run_id=run_id,
                    session_id=session_id,
                    message=user_message,
                    now=self._now(),
                )
                if on_run_accepted is not None:
                    try:
                        on_run_accepted(run_id)
                    except Exception:
                        pass
                result = await agent_loop(
                    [*history, user_message],
                    stream_fn=stream_fn,
                    tools=active_tools,
                    tool_definitions=declared,
                    system=snapshot.prompt.system_text,
                    max_turns=snapshot.config.max_turns,
                    max_tool_concurrency=snapshot.config.max_tool_concurrency,
                    tool_timeout_s=snapshot.config.tool_timeout_s,
                    on_event=observe,
                    transform_context=(
                        context_manager.prepare if context_manager is not None else None
                    ),
                    commit_turn=commit_turn,
                )
            except asyncio.CancelledError as cancelled:
                try:
                    await self._finish_run(
                        run_id=run_id,
                        session_id=session_id,
                        result="cancelled",
                        stop_reason="cancelled",
                        turns=turns,
                        error="store_error"
                        if isinstance(cancelled.__cause__, SessionStoreError)
                        else "CancelledError",
                    )
                except Exception:
                    logging.getLogger(__name__).error(
                        "Failed to persist cancellation for run %s", run_id
                    )
                raise
            except Exception as exc:
                await self._finish_run(
                    run_id=run_id,
                    session_id=session_id,
                    result="failed",
                    stop_reason="error",
                    turns=0,
                    error=error_category(exc),
                )
                raise
            # Completed and exhausted runs were finalized in the turn transaction.
            if result.stop_reason is RunStopReason.ERROR:
                await self._finish_run(
                    run_id=run_id,
                    session_id=session_id,
                    result="failed",
                    stop_reason="error",
                    turns=result.turns,
                    error=error_category(result.error),
                )
            return SessionRunResult(
                session_id=session_id,
                run_id=run_id,
                result=result,
            )
        finally:
            del self._active[session_id]
            active.finished.set_result(None)

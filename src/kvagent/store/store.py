"""SQLite persistence for sessions, runs, messages and checkpoints.

Every public coroutine executes one complete database operation inside a
worker thread through :func:`asyncio.to_thread`. Connections, transactions
and closing all happen within that single call; no transaction is ever held
while a model or tool is running.

The store is intentionally synchronous underneath so tests and callers can
reason about short transactions. Runtime orchestration and locking belong to
:mod:`kvagent.runtime`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import stat
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

from agent_core.agent import TurnCommit
from agent_core.agent.context import ContextCheckpoint, history_digest
from agent_core.ai.errors import ConfigError
from agent_core.ai.types import ImageContent, Message
from agent_core.ai.utils.serialize import validate_history
from kvagent.store.codec import (
    decode_checkpoint,
    decode_message,
    decode_snapshot,
    encode_message,
    encode_snapshot_json,
    encode_usage,
    snapshot_digest,
)
from kvagent.store.errors import (
    ActiveRunError,
    CorruptHistoryError,
    RunTerminalError,
    SchemaVersionError,
    SessionClosedError,
    SessionNotFoundError,
    SessionStoreError,
    SnapshotNotFoundError,
)
from kvagent.store.snapshot import SessionSnapshot

__all__ = [
    "SessionRecord",
    "SessionStore",
    "RunRecord",
    "CheckpointState",
    "SCHEMA_VERSION",
    "utc_now",
]

SCHEMA_VERSION = 2
"""Current SQLite schema version stored in ``PRAGMA user_version``."""

BUSY_TIMEOUT_MS = 5000
"""Limited wait for other short SQLite writers."""


def utc_now() -> str:
    """Return the current UTC timestamp in a fixed sortable form."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class SessionRecord:
    """One row of the sessions table."""

    session_id: str
    snapshot_digest: str
    workspace: str
    source: str
    parent_session_id: str | None
    allow_cloud: bool
    created_at: str
    updated_at: str
    closed_at: str | None

    @property
    def closed(self) -> bool:
        """Whether the session has been explicitly closed."""
        return self.closed_at is not None


@dataclass(frozen=True)
class RunRecord:
    """One row of the runs table."""

    run_id: str
    session_id: str
    started_at: str
    ended_at: str | None
    result: str | None
    stop_reason: str | None
    turns: int
    error: str | None

    @property
    def finished(self) -> bool:
        """Whether a terminal result has been written."""
        return self.ended_at is not None


@dataclass(frozen=True)
class CheckpointState:
    """Latest decodable checkpoint and the maximum stored version."""

    checkpoint: ContextCheckpoint | None
    max_version: int


_T = TypeVar("_T")

SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS session_snapshots (
        digest TEXT PRIMARY KEY,
        payload TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE TRIGGER IF NOT EXISTS session_snapshots_immutable_update
        BEFORE UPDATE ON session_snapshots
    BEGIN
        SELECT RAISE(ABORT, 'session snapshots are immutable');
    END
    """,
    """
    CREATE TRIGGER IF NOT EXISTS session_snapshots_immutable_delete
        BEFORE DELETE ON session_snapshots
    BEGIN
        SELECT RAISE(ABORT, 'session snapshots are immutable');
    END
    """,
    """
    CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        snapshot_digest TEXT NOT NULL
            REFERENCES session_snapshots(digest),
        workspace TEXT NOT NULL,
        source TEXT NOT NULL,
        parent_session_id TEXT REFERENCES sessions(session_id),
        allow_cloud INTEGER NOT NULL CHECK (allow_cloud IN (0, 1)),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        closed_at TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS runs (
        run_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(session_id)
            ON DELETE CASCADE,
        started_at TEXT NOT NULL,
        ended_at TEXT,
        result TEXT CHECK (
            result IS NULL OR result IN (
                'completed', 'failed', 'cancelled', 'rejected', 'interrupted'
            )
        ),
        stop_reason TEXT,
        turns INTEGER NOT NULL DEFAULT 0,
        error TEXT
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS runs_one_active_per_session
        ON runs(session_id) WHERE ended_at IS NULL
    """,
    """
    CREATE INDEX IF NOT EXISTS runs_session_started
        ON runs(session_id, started_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        session_id TEXT NOT NULL REFERENCES sessions(session_id)
            ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
        turn INTEGER,
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
        payload TEXT NOT NULL,
        PRIMARY KEY (session_id, seq)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS turns (
        run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
        turn INTEGER NOT NULL,
        context_version INTEGER NOT NULL,
        first_seq INTEGER NOT NULL,
        last_seq INTEGER NOT NULL,
        stop_reason TEXT,
        usage_json TEXT,
        PRIMARY KEY (run_id, turn)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS checkpoints (
        session_id TEXT NOT NULL REFERENCES sessions(session_id)
            ON DELETE CASCADE,
        version INTEGER NOT NULL,
        summary TEXT NOT NULL,
        covered_until INTEGER NOT NULL,
        prefix_hash TEXT NOT NULL,
        covered_digest TEXT NOT NULL,
        tokens_before INTEGER NOT NULL,
        tokens_after INTEGER NOT NULL,
        usage_json TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (session_id, version)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS blobs (
        sha256 TEXT PRIMARY KEY,
        data BLOB NOT NULL,
        mime_type TEXT NOT NULL,
        width INTEGER NOT NULL,
        height INTEGER NOT NULL,
        byte_size INTEGER NOT NULL
    )
    """,
)


def _row_to_session(row: sqlite3.Row) -> SessionRecord:
    return SessionRecord(
        session_id=row["session_id"],
        snapshot_digest=row["snapshot_digest"],
        workspace=row["workspace"],
        source=row["source"],
        parent_session_id=row["parent_session_id"],
        allow_cloud=bool(row["allow_cloud"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        closed_at=row["closed_at"],
    )


def _row_to_run(row: sqlite3.Row) -> RunRecord:
    return RunRecord(
        run_id=row["run_id"],
        session_id=row["session_id"],
        started_at=row["started_at"],
        ended_at=row["ended_at"],
        result=row["result"],
        stop_reason=row["stop_reason"],
        turns=int(row["turns"]),
        error=row["error"],
    )


def _collect_blob_refs(value: Any, found: set[str]) -> None:
    if isinstance(value, dict):
        if value.get("type") == "image" and isinstance(value.get("sha256"), str):
            found.add(value["sha256"])
        for child in value.values():
            _collect_blob_refs(child, found)
    elif isinstance(value, list):
        for child in value:
            _collect_blob_refs(child, found)


class SessionStore:
    """Persistent SQLite storage for one session database.

    Args:
        path: Database file path. The parent directory and file are created
            on first initialization and restricted to the current user.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self._initialized = False
        self._init_lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.path,
            timeout=BUSY_TIMEOUT_MS / 1000,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        finally:
            conn.close()

    def _initialize_sync(self) -> None:
        with self._init_lock:
            if self._initialized:
                return
            self._ensure_parent()
            with self._connection() as conn:
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                if (
                    version == 0
                    and not conn.execute(
                        "SELECT 1 FROM sqlite_schema LIMIT 1"
                    ).fetchone()
                ):
                    mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]
                    if mode != "wal":
                        raise SessionStoreError("Unable to enable SQLite WAL mode")
                    conn.execute("BEGIN IMMEDIATE")
                    for statement in SCHEMA_STATEMENTS:
                        conn.execute(statement)
                    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                    conn.execute("COMMIT")
                elif version != SCHEMA_VERSION:
                    raise SchemaVersionError(
                        f"Incompatible session database {self.path} (version "
                        f"{version}, expected {SCHEMA_VERSION}). "
                        "Use --session-db with a new database path."
                    )
            self._restrict_permissions()
            self._initialized = True

    def _ensure_parent(self) -> None:
        parent = self.path.parent
        created = not parent.exists()
        parent.mkdir(parents=True, exist_ok=True)
        if created:
            try:
                parent.chmod(0o700)
            except OSError:
                pass

    def _restrict_permissions(self) -> None:
        for candidate in (
            self.path,
            Path(str(self.path) + "-wal"),
            Path(str(self.path) + "-shm"),
        ):
            try:
                if candidate.exists():
                    candidate.chmod(stat.S_IRUSR | stat.S_IWUSR)
            except OSError:
                pass
        if self.path.parent.name == ".kvagent":
            try:
                self.path.parent.chmod(0o700)
            except OSError:
                pass

    async def initialize(self) -> None:
        """Create the database schema once, serializing concurrent callers."""
        if not self._initialized:
            await asyncio.to_thread(self._initialize_sync)

    async def _call(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        if not self._initialized:
            await self.initialize()
        return await asyncio.to_thread(fn, *args, **kwargs)

    # -- snapshots ---------------------------------------------------------

    def _ensure_snapshot_sync(
        self, conn: sqlite3.Connection, snapshot: SessionSnapshot, now: str
    ) -> str:
        digest = snapshot_digest(snapshot)
        payload = encode_snapshot_json(snapshot)
        existing = conn.execute(
            "SELECT payload FROM session_snapshots WHERE digest = ?", (digest,)
        ).fetchone()
        if existing is not None:
            if existing["payload"] != payload:
                raise SessionStoreError(
                    f"Snapshot digest collision or corrupted payload {digest[:12]}"
                )
            return digest
        conn.execute(
            "INSERT INTO session_snapshots (digest, payload, created_at) "
            "VALUES (?, ?, ?)",
            (digest, payload, now),
        )
        return digest

    def _create_session_sync(
        self,
        *,
        session_id: str,
        snapshot: SessionSnapshot,
        workspace: str,
        source: str,
        parent_session_id: str | None,
        allow_cloud: bool,
        now: str,
    ) -> str:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                digest = self._ensure_snapshot_sync(conn, snapshot, now)
                conn.execute(
                    "INSERT INTO sessions (session_id, snapshot_digest, "
                    "workspace, source, parent_session_id, allow_cloud, "
                    "created_at, updated_at, closed_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                    (
                        session_id,
                        digest,
                        workspace,
                        source,
                        parent_session_id,
                        int(allow_cloud),
                        now,
                        now,
                    ),
                )
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        return digest

    async def create_session(
        self,
        *,
        session_id: str,
        snapshot: SessionSnapshot,
        workspace: str,
        source: str,
        parent_session_id: str | None = None,
        allow_cloud: bool = False,
        now: str | None = None,
    ) -> str:
        """Insert one session and its content-addressed snapshot atomically."""
        return await self._call(
            self._create_session_sync,
            session_id=session_id,
            snapshot=snapshot,
            workspace=workspace,
            source=source,
            parent_session_id=parent_session_id,
            allow_cloud=allow_cloud,
            now=now or utc_now(),
        )

    def _get_snapshot_sync(self, digest: str) -> SessionSnapshot:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT payload FROM session_snapshots WHERE digest = ?", (digest,)
            ).fetchone()
        if row is None:
            raise SnapshotNotFoundError(f"Session snapshot {digest[:12]} is missing")
        snapshot = decode_snapshot(row["payload"])
        if snapshot_digest(snapshot) != digest:
            raise SessionStoreError(
                f"Stored snapshot {digest[:12]} failed its content digest check"
            )
        return snapshot

    async def get_snapshot(self, digest: str) -> SessionSnapshot:
        """Load and verify one immutable snapshot by content digest."""
        return await self._call(self._get_snapshot_sync, digest)

    # -- sessions ----------------------------------------------------------

    def _get_session_sync(self, session_id: str) -> SessionRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return _row_to_session(row) if row is not None else None

    async def get_session(self, session_id: str) -> SessionRecord | None:
        """Return one session row, or ``None`` when absent."""
        return await self._call(self._get_session_sync, session_id)

    def _list_sessions_sync(self, limit: int) -> list[SessionRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC, "
                "created_at DESC, session_id ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return [_row_to_session(row) for row in rows]

    async def list_sessions(self, limit: int = 100) -> list[SessionRecord]:
        """List sessions ordered by most recent update."""
        if limit < 1:
            raise ValueError("limit must be positive")
        return await self._call(self._list_sessions_sync, limit)

    def _mark_session_closed_sync(self, session_id: str, now: str) -> SessionRecord:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
                if row is None:
                    raise SessionNotFoundError(f"Session {session_id!r} does not exist")
                record = _row_to_session(row)
                conn.execute(
                    "UPDATE runs SET ended_at = ?, result = 'interrupted', "
                    "stop_reason = 'interrupted', error = 'interrupted' "
                    "WHERE session_id = ? AND ended_at IS NULL",
                    (now, session_id),
                )
                if record.closed_at is None:
                    conn.execute(
                        "UPDATE sessions SET closed_at = ?, updated_at = ? "
                        "WHERE session_id = ? AND closed_at IS NULL",
                        (now, now, session_id),
                    )
                    row = conn.execute(
                        "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
                    ).fetchone()
                    record = _row_to_session(row)
                conn.execute("COMMIT")
                return record
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    async def mark_session_closed(
        self, session_id: str, now: str | None = None
    ) -> SessionRecord:
        """Mark a session closed once, preserving its history."""
        return await self._call(
            self._mark_session_closed_sync, session_id, now or utc_now()
        )

    # -- messages and runs -------------------------------------------------

    def _load_blobs_sync(
        self, conn: sqlite3.Connection, payloads: Iterable[dict[str, Any]]
    ) -> dict[str, ImageContent]:
        digests: set[str] = set()
        for payload in payloads:
            _collect_blob_refs(payload, digests)
        if not digests:
            return {}
        blobs: dict[str, ImageContent] = {}
        ordered = sorted(digests)
        for offset in range(0, len(ordered), 500):
            chunk = ordered[offset : offset + 500]
            placeholders = ",".join("?" for _ in chunk)
            rows = conn.execute(
                "SELECT sha256, data, mime_type, width, height, byte_size "
                f"FROM blobs WHERE sha256 IN ({placeholders})",
                chunk,
            ).fetchall()
            for row in rows:
                data = bytes(row["data"])
                digest = row["sha256"]
                if hashlib.sha256(data).hexdigest() != digest:
                    raise CorruptHistoryError(
                        f"Image blob {digest[:12]} failed its digest check"
                    )
                if row["byte_size"] != len(data):
                    raise CorruptHistoryError(
                        f"Image blob {digest[:12]} byte size does not match"
                    )
                try:
                    image = ImageContent(
                        data=data,
                        mime_type=row["mime_type"],
                        width=int(row["width"]),
                        height=int(row["height"]),
                    )
                except Exception as exc:
                    raise CorruptHistoryError(
                        f"Image blob {digest[:12]} is invalid: {exc}"
                    ) from exc
                blobs[digest] = image
        return blobs

    def _load_messages_sync(
        self,
        conn: sqlite3.Connection,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[Message]:
        if limit is None:
            rows = conn.execute(
                "SELECT seq, payload FROM messages WHERE session_id = ? ORDER BY seq",
                (session_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT seq, payload FROM messages WHERE session_id = ? "
                "ORDER BY seq LIMIT ?",
                (session_id, limit),
            ).fetchall()
        payloads: list[dict[str, Any]] = []
        for expected, row in enumerate(rows):
            if row["seq"] != expected:
                raise CorruptHistoryError(
                    f"Session {session_id!r} message sequence has a gap at "
                    f"{expected} (found {row['seq']})"
                )
            try:
                payload = json.loads(row["payload"])
            except json.JSONDecodeError as exc:
                raise CorruptHistoryError(
                    f"Session {session_id!r} message {expected} is not valid JSON"
                ) from exc
            if not isinstance(payload, dict):
                raise CorruptHistoryError(
                    f"Session {session_id!r} message {expected} must be an object"
                )
            payloads.append(payload)
        blobs = self._load_blobs_sync(conn, payloads)
        return [decode_message(payload, blobs) for payload in payloads]

    def _load_history_sync(self, session_id: str) -> list[Message]:
        with self._connection() as conn:
            conn.execute("BEGIN")
            try:
                row = conn.execute(
                    "SELECT session_id FROM sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                if row is None:
                    raise SessionNotFoundError(f"Session {session_id!r} does not exist")
                messages = self._load_messages_sync(conn, session_id)
                try:
                    validate_history(messages)
                except ConfigError as exc:
                    raise CorruptHistoryError(
                        f"Session {session_id!r} history is invalid: {exc}"
                    ) from exc
                conn.execute("COMMIT")
                return messages
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    async def load_history(self, session_id: str) -> list[Message]:
        """Load and decode the complete committed history.

        Raises:
            SessionNotFoundError: If the session does not exist.
            CorruptHistoryError: If messages are missing, undecodable or
                violate tool call pairing.
        """
        return await self._call(self._load_history_sync, session_id)

    def _accept_user_input_sync(
        self,
        *,
        run_id: str,
        session_id: str,
        message: Message,
        now: str,
    ) -> int:
        payload, blobs = encode_message(message)
        payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                session = conn.execute(
                    "SELECT closed_at FROM sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                if session is None:
                    raise SessionNotFoundError(f"Session {session_id!r} does not exist")
                if session["closed_at"] is not None:
                    raise SessionClosedError(f"Session {session_id!r} is closed")
                active = conn.execute(
                    "SELECT run_id FROM runs WHERE session_id = ? AND ended_at IS NULL",
                    (session_id,),
                ).fetchone()
                if active is not None:
                    raise ActiveRunError(
                        f"Session {session_id!r} already has active run "
                        f"{active['run_id']!r}"
                    )
                row = conn.execute(
                    "SELECT COALESCE(MAX(seq), -1) + 1 AS next FROM messages "
                    "WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                seq = int(row["next"])
                conn.execute(
                    "INSERT INTO runs (run_id, session_id, started_at, "
                    "ended_at, result, stop_reason, turns, error) "
                    "VALUES (?, ?, ?, NULL, NULL, NULL, 0, NULL)",
                    (run_id, session_id, now),
                )
                conn.execute(
                    "INSERT INTO messages (session_id, seq, run_id, turn, "
                    "role, payload) VALUES (?, ?, ?, NULL, ?, ?)",
                    (session_id, seq, run_id, payload["role"], payload_json),
                )
                self._insert_blobs_sync(conn, blobs)
                conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                    (now, session_id),
                )
                conn.execute("COMMIT")
                return seq
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    @staticmethod
    def _insert_blobs_sync(conn: sqlite3.Connection, blobs: Iterable[Any]) -> None:
        for blob in blobs:
            image = blob.image
            digest = blob.sha256
            existing = conn.execute(
                "SELECT mime_type, width, height, byte_size FROM blobs "
                "WHERE sha256 = ?",
                (digest,),
            ).fetchone()
            if existing is not None:
                if (
                    existing["mime_type"] != image.mime_type
                    or existing["width"] != image.width
                    or existing["height"] != image.height
                    or existing["byte_size"] != len(image.data)
                ):
                    raise SessionStoreError(
                        f"Image blob {digest[:12]} metadata conflicts with "
                        "existing stored content"
                    )
                continue
            conn.execute(
                "INSERT INTO blobs (sha256, data, mime_type, width, height, "
                "byte_size) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    digest,
                    sqlite3.Binary(image.data),
                    image.mime_type,
                    image.width,
                    image.height,
                    len(image.data),
                ),
            )

    async def accept_user_input(
        self,
        *,
        run_id: str,
        session_id: str,
        message: Message,
        now: str | None = None,
    ) -> int:
        """Append a user message and create its active run atomically."""
        return await self._call(
            self._accept_user_input_sync,
            run_id=run_id,
            session_id=session_id,
            message=message,
            now=now or utc_now(),
        )

    def _commit_turn_sync(
        self,
        *,
        run_id: str,
        session_id: str,
        commit: TurnCommit,
        run_result: str | None,
        error: str | None,
        now: str,
    ) -> None:
        messages = [commit.assistant, *commit.results]
        try:
            validate_history(messages)
        except ConfigError as exc:
            raise SessionStoreError(f"Invalid turn {commit.turn}: {exc}") from exc

        encoded_messages: list[tuple[str, str]] = []
        blobs: list[Any] = []
        for message in messages:
            payload, images = encode_message(message)
            encoded_messages.append(
                (
                    payload["role"],
                    json.dumps(payload, ensure_ascii=False, sort_keys=True),
                )
            )
            blobs.extend(images)
        usage_json = (
            json.dumps(
                encode_usage(commit.assistant.usage),
                ensure_ascii=False,
                sort_keys=True,
            )
            if commit.assistant.usage is not None
            else None
        )
        turn_stop = commit.stop_reason.value if commit.stop_reason is not None else None
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                run = conn.execute(
                    "SELECT session_id, ended_at FROM runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                if run is None or run["session_id"] != session_id:
                    raise SessionStoreError(
                        f"Run {run_id!r} does not belong to session {session_id!r}"
                    )
                if run["ended_at"] is not None:
                    raise RunTerminalError(
                        f"Run {run_id!r} is already terminal; refusing late commit"
                    )
                previous = conn.execute(
                    "SELECT turn FROM turns WHERE run_id = ? AND turn = ?",
                    (run_id, commit.turn),
                ).fetchone()
                if previous is not None:
                    raise SessionStoreError(
                        f"Run {run_id!r} already committed turn {commit.turn}"
                    )
                row = conn.execute(
                    "SELECT COALESCE(MAX(seq), -1) + 1 AS next FROM messages "
                    "WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                first_seq = int(row["next"])
                seq = first_seq
                for role, payload_json in encoded_messages:
                    conn.execute(
                        "INSERT INTO messages (session_id, seq, run_id, turn, "
                        "role, payload) VALUES (?, ?, ?, ?, ?, ?)",
                        (session_id, seq, run_id, commit.turn, role, payload_json),
                    )
                    seq += 1
                last_seq = seq - 1
                self._insert_blobs_sync(conn, blobs)
                conn.execute(
                    "INSERT INTO turns (run_id, turn, context_version, "
                    "first_seq, last_seq, stop_reason, usage_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        run_id,
                        commit.turn,
                        commit.context_version,
                        first_seq,
                        last_seq,
                        turn_stop,
                        usage_json,
                    ),
                )
                conn.execute(
                    "UPDATE runs SET turns = MAX(turns, ?) WHERE run_id = ?",
                    (commit.turn, run_id),
                )
                if run_result is not None:
                    cursor = conn.execute(
                        "UPDATE runs SET ended_at = ?, result = ?, "
                        "stop_reason = ?, turns = MAX(turns, ?), "
                        "error = COALESCE(?, error) "
                        "WHERE run_id = ? AND ended_at IS NULL",
                        (
                            now,
                            run_result,
                            turn_stop,
                            commit.turn,
                            error,
                            run_id,
                        ),
                    )
                    if cursor.rowcount != 1:
                        raise RunTerminalError(
                            f"Run {run_id!r} became terminal concurrently"
                        )
                conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                    (now, session_id),
                )
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    async def commit_turn(
        self,
        *,
        run_id: str,
        session_id: str,
        commit: TurnCommit,
        run_result: str | None = None,
        error: str | None = None,
        now: str | None = None,
    ) -> None:
        """Commit one complete turn and, optionally, the run terminal state.

        Raises:
            SessionStoreError: If tool results do not match the calls in order
                or the turn cannot be committed.
        """
        if run_result is not None and run_result not in (
            "completed",
            "failed",
            "cancelled",
            "rejected",
            "interrupted",
        ):
            raise ValueError(f"unknown run result {run_result!r}")
        await self._call(
            self._commit_turn_sync,
            run_id=run_id,
            session_id=session_id,
            commit=commit,
            run_result=run_result,
            error=error,
            now=now or utc_now(),
        )

    def _finish_run_sync(
        self,
        *,
        run_id: str,
        session_id: str,
        result: str,
        stop_reason: str | None,
        turns: int,
        error: str | None,
        now: str,
    ) -> bool:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = conn.execute(
                    "UPDATE runs SET ended_at = ?, result = ?, "
                    "stop_reason = ?, turns = MAX(turns, ?), error = ? "
                    "WHERE run_id = ? AND session_id = ? AND ended_at IS NULL",
                    (now, result, stop_reason, turns, error, run_id, session_id),
                )
                changed = cursor.rowcount == 1
                if changed:
                    conn.execute(
                        "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                        (now, session_id),
                    )
                conn.execute("COMMIT")
                return changed
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    async def finish_run(
        self,
        *,
        run_id: str,
        session_id: str,
        result: str,
        stop_reason: str | None,
        turns: int,
        error: str | None = None,
        now: str | None = None,
    ) -> bool:
        """Write a terminal result only if the run is still unfinished."""
        if result not in (
            "completed",
            "failed",
            "cancelled",
            "rejected",
            "interrupted",
        ):
            raise ValueError(f"unknown run result {result!r}")
        return await self._call(
            self._finish_run_sync,
            run_id=run_id,
            session_id=session_id,
            result=result,
            stop_reason=stop_reason,
            turns=turns,
            error=error,
            now=now or utc_now(),
        )

    def _create_rejected_run_sync(
        self, *, run_id: str, session_id: str, reason: str, error: str, now: str
    ) -> None:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                session = conn.execute(
                    "SELECT closed_at FROM sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                if session is None:
                    raise SessionNotFoundError(f"Session {session_id!r} does not exist")
                if session["closed_at"] is not None:
                    raise SessionClosedError(f"Session {session_id!r} is closed")
                conn.execute(
                    "INSERT INTO runs (run_id, session_id, started_at, "
                    "ended_at, result, stop_reason, turns, error) "
                    "VALUES (?, ?, ?, ?, 'rejected', ?, 0, ?)",
                    (run_id, session_id, now, now, reason, error),
                )
                conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                    (now, session_id),
                )
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    async def create_rejected_run(
        self,
        *,
        run_id: str,
        session_id: str,
        reason: str,
        error: str,
        now: str | None = None,
    ) -> None:
        """Record a run rejected before any user message was accepted."""
        await self._call(
            self._create_rejected_run_sync,
            run_id=run_id,
            session_id=session_id,
            reason=reason,
            error=error,
            now=now or utc_now(),
        )

    def _get_run_sync(self, run_id: str) -> RunRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return _row_to_run(row) if row is not None else None

    async def get_run(self, run_id: str) -> RunRecord | None:
        """Return one run row, or ``None`` when absent."""
        return await self._call(self._get_run_sync, run_id)

    def _list_runs_sync(self, session_id: str) -> list[RunRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM runs WHERE session_id = ? ORDER BY started_at, run_id",
                (session_id,),
            ).fetchall()
        return [_row_to_run(row) for row in rows]

    async def list_runs(self, session_id: str) -> list[RunRecord]:
        """List runs of one session in start order."""
        return await self._call(self._list_runs_sync, session_id)

    def _list_unfinished_runs_sync(self) -> list[RunRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM runs WHERE ended_at IS NULL ORDER BY started_at, run_id"
            ).fetchall()
        return [_row_to_run(row) for row in rows]

    async def list_unfinished_runs(self) -> list[RunRecord]:
        """List all runs without a terminal result."""
        return await self._call(self._list_unfinished_runs_sync)

    def _mark_run_interrupted_sync(
        self, run_id: str, now: str
    ) -> tuple[bool, str | None]:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT session_id FROM runs WHERE run_id = ? AND ended_at IS NULL",
                    (run_id,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT")
                    return False, None
                session_id = row["session_id"]
                conn.execute(
                    "UPDATE runs SET ended_at = ?, result = 'interrupted', "
                    "stop_reason = 'interrupted', "
                    "error = COALESCE(error, 'interrupted') "
                    "WHERE run_id = ? AND ended_at IS NULL",
                    (now, run_id),
                )
                conn.execute(
                    "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                    (now, session_id),
                )
                conn.execute("COMMIT")
                return True, session_id
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    async def mark_run_interrupted(self, run_id: str, now: str | None = None) -> bool:
        """Mark an unfinished run interrupted, never overwriting a result."""
        changed, _ = await self._call(
            self._mark_run_interrupted_sync, run_id, now or utc_now()
        )
        return changed

    def _session_for_run_sync(self, run_id: str) -> str | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT session_id FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        return row["session_id"] if row is not None else None

    async def session_for_run(self, run_id: str) -> str | None:
        """Return the session owning ``run_id``, if any."""
        return await self._call(self._session_for_run_sync, run_id)

    def _message_count_sync(self, session_id: str) -> int:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return int(row["n"])

    async def message_count(self, session_id: str) -> int:
        """Return the number of committed messages of one session."""
        return await self._call(self._message_count_sync, session_id)

    # -- checkpoints -------------------------------------------------------

    def _load_checkpoint_sync(self, session_id: str) -> CheckpointState:
        with self._connection() as conn:
            conn.execute("BEGIN")
            try:
                session = conn.execute(
                    "SELECT session_id FROM sessions WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                if session is None:
                    raise SessionNotFoundError(f"Session {session_id!r} does not exist")
                row = conn.execute(
                    "SELECT * FROM checkpoints WHERE session_id = ? "
                    "ORDER BY version DESC LIMIT 1",
                    (session_id,),
                ).fetchone()
                max_version = row["version"] if row else 0
                checkpoint = None
                if row is not None:
                    try:
                        checkpoint = decode_checkpoint(
                            {**row, "usage": json.loads(row["usage_json"])}
                        )
                    except (ValueError, SessionStoreError):
                        pass  # Preserve the version even when the payload is invalid.
                conn.execute("COMMIT")
                return CheckpointState(checkpoint=checkpoint, max_version=max_version)
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    async def load_checkpoint(self, session_id: str) -> CheckpointState:
        """Return the latest decodable checkpoint and maximum version.

        A corrupted checkpoint is reported as ``None`` while the maximum
        version is preserved so the next version still advances.
        """
        return await self._call(self._load_checkpoint_sync, session_id)

    def _save_checkpoint_entry_sync(
        self,
        session_id: str,
        checkpoint: ContextCheckpoint,
        now: str,
        *,
        verify_history: bool = True,
    ) -> None:
        usage_json = json.dumps(encode_usage(checkpoint.usage), sort_keys=True)
        with self._connection() as conn:
            digest = None
            if verify_history:
                # External callers supply their own digest. Committed messages
                # are append-only, so checking the prefix needs no write lock.
                messages = self._load_messages_sync(
                    conn, session_id, limit=checkpoint.covered_until
                )
                digest = history_digest(messages)
            conn.execute("BEGIN IMMEDIATE")
            try:
                state = conn.execute(
                    "SELECT (SELECT COALESCE(MAX(version), 0) FROM checkpoints "
                    "WHERE session_id = s.session_id) AS version, "
                    "(SELECT COALESCE(MAX(seq), -1) FROM messages "
                    "WHERE session_id = s.session_id) AS last_seq "
                    "FROM sessions s WHERE s.session_id = ?",
                    (session_id,),
                ).fetchone()
                if state is None:
                    raise SessionNotFoundError(f"Session {session_id!r} does not exist")
                if checkpoint.version != state["version"] + 1:
                    raise SessionStoreError(
                        "Checkpoint versions must increase by exactly one"
                    )
                if not 0 < checkpoint.covered_until <= state["last_seq"] + 1:
                    raise SessionStoreError(
                        "Checkpoint covers messages that are not committed"
                    )
                if digest is not None and digest != checkpoint.covered_digest:
                    raise SessionStoreError(
                        "Checkpoint covered-history digest does not match committed messages"
                    )
                conn.execute(
                    "INSERT INTO checkpoints (session_id, version, summary, "
                    "covered_until, prefix_hash, covered_digest, "
                    "tokens_before, tokens_after, usage_json, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        session_id,
                        checkpoint.version,
                        checkpoint.summary,
                        checkpoint.covered_until,
                        checkpoint.prefix_hash,
                        checkpoint.covered_digest,
                        checkpoint.tokens_before,
                        checkpoint.tokens_after,
                        usage_json,
                        now,
                    ),
                )
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise

    async def save_checkpoint(
        self,
        session_id: str,
        checkpoint: ContextCheckpoint,
        now: str | None = None,
    ) -> None:
        """Append a checkpoint only when it references committed history."""
        await self._call(
            self._save_checkpoint_entry_sync,
            session_id,
            checkpoint,
            now or utc_now(),
        )

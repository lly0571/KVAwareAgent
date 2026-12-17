"""Per-session context manager: preflight, checkpoints and usage anchors.

One manager belongs to one append-only conversation history. It projects the
committed messages for each logical turn, compacts when the estimated input
plus reserved output exceeds the window (or when the loop forces one recovery
attempt), and keeps an optional usage anchor from the last matching request.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import cast

from agent_core.agent.context.compaction import (
    compact,
    current_request_index,
    history_digest,
    project_messages,
    user_text_only,
)
from agent_core.agent.context.estimation import HeuristicTokenEstimator, TokenEstimator
from agent_core.agent.context.types import (
    CheckpointCommitFn,
    CompactionRecord,
    ContextBudget,
    ContextBudgetError,
    ContextCheckpoint,
    PreparedContext,
)
from agent_core.agent.types import ContinueReason, StreamFn
from agent_core.ai.compat import CompatProfile, resolve_profile
from agent_core.ai.errors import ConfigError
from agent_core.ai.types import (
    AssistantMessage,
    Context,
    Message,
    ToolDefinition,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agent_core.ai.utils.multimodal import (
    images_over_request_limit,
    iter_message_images,
)
from agent_core.ai.utils.serialize import (
    canonical_json,
    context_digest,
    serialize_message,
    validate_history,
)

__all__ = ["ContextManager", "validate_checkpoint"]


def _serialize_messages(messages: Sequence[Message]) -> tuple[str, ...]:
    return tuple(canonical_json(serialize_message(message)) for message in messages)


def validate_checkpoint(
    checkpoint: ContextCheckpoint,
    messages: Sequence[Message],
    *,
    prefix_hash: str | None = None,
) -> bool:
    """Report whether a stored checkpoint still matches committed history.

    Args:
        checkpoint: Checkpoint to validate.
        messages: Complete committed original history.
        prefix_hash: Expected static prefix hash, when known.

    Returns:
        ``True`` only when the version, summary, coverage boundary,
        covered-history digest and optional static prefix are valid.
    """
    if (
        not isinstance(checkpoint.version, int)
        or isinstance(checkpoint.version, bool)
        or checkpoint.version < 1
    ):
        return False
    if not checkpoint.summary.strip():
        return False
    end = checkpoint.covered_until
    if (
        not isinstance(end, int)
        or isinstance(end, bool)
        or end <= 0
        or end > len(messages)
    ):
        return False
    if prefix_hash is not None and checkpoint.prefix_hash != prefix_hash:
        return False
    if end < len(messages) and isinstance(messages[end], ToolResultMessage):
        return False
    if not checkpoint.covered_digest:
        return False
    return checkpoint.covered_digest == history_digest(messages[:end])


@dataclass(frozen=True)
class _Anchor:
    """Usage anchor from the response to one exact prepared projection."""

    prefix_hash: str
    checkpoint_key: tuple[int, int, str] | None
    projection: tuple[str, ...]
    input_tokens: int


@dataclass(frozen=True)
class _Feedback:
    """Response receiver bound to one prepared projection."""

    manager: ContextManager
    prefix_hash: str
    checkpoint_key: tuple[int, int, str] | None
    projection: tuple[str, ...]

    def record_response(self, message: AssistantMessage | None) -> None:
        self.manager._record_response(self, message)


def _bound_config(stream_fn: object) -> object | None:
    """Look up the model configuration of a bound stream, if available."""
    ref = getattr(stream_fn, "ref", None)
    client = getattr(stream_fn, "client", None)
    resolve = getattr(client, "resolve", None)
    if ref is None or not callable(resolve):
        return None
    try:
        return getattr(resolve(ref), "config", None)
    except Exception:
        return None


class ContextManager:
    """Manage prompt projection, compaction and estimates for one session.

    Args:
        budget: Resolved context window budget.
        stream_fn: Injected chat stream used for summary requests. The same
            bound model path as the main request should be passed so model
            configuration defaults apply.
        summarize_template: First-summary template text.
        update_summary_template: Template that merges a previous summary.
        estimator: Replaceable token estimator; defaults to the byte-based
            heuristic estimator.
        protocol: Chat API used for image accounting.
        profile: Main request profile. Inferred from a bound model if omitted.
        replay_thinking: Optional override of the profile's replay switch.
        namespace: Prompt namespace mixed into static prefix digests.
        prefix_hash: Explicit static prefix hash, for example from
            ``PromptSnapshot.prefix_hash``. When omitted it is computed from
            the system text, tool definitions and ``namespace``.
        commit_checkpoint: Optional callback awaited before a new compaction
            checkpoint replaces the active one.
    """

    def __init__(
        self,
        *,
        budget: ContextBudget,
        stream_fn: StreamFn,
        summarize_template: str,
        update_summary_template: str,
        estimator: TokenEstimator | None = None,
        protocol: str | None = None,
        profile: CompatProfile | None = None,
        replay_thinking: bool | None = None,
        namespace: str | None = None,
        prefix_hash: str | None = None,
        commit_checkpoint: CheckpointCommitFn | None = None,
    ) -> None:
        if not summarize_template.strip() or not update_summary_template.strip():
            raise ValueError("summary templates must be non-empty")
        self.budget = budget
        self._stream_fn = stream_fn
        self._summarize_template = summarize_template
        self._update_summary_template = update_summary_template
        config = (
            _bound_config(stream_fn) if protocol is None or profile is None else None
        )
        self.protocol = protocol or getattr(config, "api", None)
        self.estimator: TokenEstimator = estimator or HeuristicTokenEstimator(
            api=self.protocol or "openai-completions"
        )
        self._profile = profile or resolve_profile(
            config,
            provider_id=getattr(getattr(stream_fn, "ref", None), "provider_id", None),
        )
        if replay_thinking is not None:
            self._profile = replace(self._profile, replay_thinking=replay_thinking)
        self.replay_thinking = self._profile.replay_thinking
        self.namespace = namespace
        self._explicit_prefix_hash = prefix_hash
        self._commit_checkpoint = commit_checkpoint
        self._checkpoint: ContextCheckpoint | None = None
        self._version_floor = 0
        self._anchor: _Anchor | None = None
        self._last_history: tuple[str, ...] | None = None
        self._last_static_digest: str | None = None
        self._last_prefix_hash: str | None = None
        self._prepared_key: (
            tuple[str, tuple[int, int, str] | None, tuple[str, ...]] | None
        ) = None

    @property
    def checkpoint(self) -> ContextCheckpoint | None:
        """Currently committed checkpoint, if any."""
        return self._checkpoint

    def set_checkpoint_commit(self, commit: CheckpointCommitFn | None) -> None:
        """Replace the checkpoint commit callback used by later compactions."""
        self._commit_checkpoint = commit

    def restore_checkpoint(
        self,
        checkpoint: ContextCheckpoint | None,
        history: Sequence[Message],
        *,
        max_version: int = 0,
        prefix_hash: str | None = None,
        namespace: str | None = None,
    ) -> ContextCheckpoint | None:
        """Install a previously committed checkpoint when it is still valid.

        Validity requires a matching static prefix, an in-range coverage
        boundary on a complete message unit, and a matching digest of the
        covered original messages. Invalid checkpoints are ignored and the
        full history is used; the next compaction version still continues
        after ``max_version``.

        Args:
            checkpoint: Stored checkpoint, or ``None``.
            history: Complete committed original message history.
            max_version: Highest checkpoint version ever stored for this
                session, including invalid rows.
            prefix_hash: Session prefix to use for restoration and subsequent
                compactions. Defaults to the configured prefix.
            namespace: Session namespace to bind for subsequent preparations.

        Returns:
            The active checkpoint after restoration, or ``None``.

        Raises:
            ConfigError: If the history itself violates message pairing.
            ValueError: If ``max_version`` is not a non-negative integer.
        """
        if (
            not isinstance(max_version, int)
            or isinstance(max_version, bool)
            or max_version < 0
        ):
            raise ValueError("max_version must be a non-negative integer")
        messages = list(history)
        validate_history(messages)
        if checkpoint is not None and not isinstance(checkpoint, ContextCheckpoint):
            raise ConfigError("checkpoint must be a ContextCheckpoint or None")
        # A restored session starts a new history and static-prefix baseline,
        # including when it has not created a checkpoint yet.
        if prefix_hash is not None:
            self._explicit_prefix_hash = prefix_hash
        if namespace is not None:
            self.namespace = namespace
        self._last_history = None
        self._last_static_digest = None
        self._last_prefix_hash = None
        self._prepared_key = None
        self._version_floor = max(
            max_version,
            checkpoint.version if checkpoint is not None else 0,
        )
        self._anchor = None
        self._checkpoint = None
        if checkpoint is not None and validate_checkpoint(
            checkpoint, messages, prefix_hash=self._explicit_prefix_hash
        ):
            self._checkpoint = checkpoint
        return self._checkpoint

    @property
    def anchor(self) -> Usage | None:
        """Diagnostic view of the active usage anchor, if any."""
        if self._anchor is None:
            return None
        return Usage(input_tokens=self._anchor.input_tokens)

    def _checkpoint_key(
        self, checkpoint: ContextCheckpoint | None
    ) -> tuple[int, int, str] | None:
        if checkpoint is None:
            return None
        return (checkpoint.version, checkpoint.covered_until, checkpoint.prefix_hash)

    def _prefix_hash_for(self, context: Context) -> tuple[str, str]:
        """Return ``(static_digest, public_prefix_hash)`` for this context."""
        static = Context(messages=[], system=context.system, tools=list(context.tools))
        static_digest = context_digest(static, namespace=self.namespace)
        if self._explicit_prefix_hash is not None:
            return static_digest, self._explicit_prefix_hash
        return static_digest, static_digest

    def _reset_checkpoint(self) -> None:
        self._checkpoint = None
        self._anchor = None
        self._version_floor = 0

    def _static_tokens(
        self, system: str | None, tools: Sequence[ToolDefinition]
    ) -> int:
        return self.estimator.estimate_context(
            Context(messages=[], system=system, tools=list(tools)),
            replay_thinking=self.replay_thinking,
        )

    def _invalidate_for_position(self, context: Context) -> tuple[str, tuple[str, ...]]:
        """Drop a checkpoint or anchor when history or prefix was rewritten."""
        history = list(context.messages)
        serialized = _serialize_messages(history)
        static_digest, prefix_hash = self._prefix_hash_for(context)
        if (
            self._explicit_prefix_hash is not None
            and self._last_static_digest is not None
            and self._last_static_digest != static_digest
        ):
            # A caller supplied the initial snapshot hash explicitly. If the
            # static prompt is later replaced, fall back to the digest of the
            # new system text and tools instead of reusing the stale hash.
            prefix_hash = static_digest
        rewritten = False
        if self._last_history is not None:
            previous = self._last_history
            if (
                len(serialized) < len(previous)
                or serialized[: len(previous)] != previous
            ):
                rewritten = True
        if (
            self._last_static_digest is not None
            and static_digest != self._last_static_digest
        ):
            rewritten = True
        if self._last_prefix_hash is not None and prefix_hash != self._last_prefix_hash:
            rewritten = True
        if rewritten:
            self._reset_checkpoint()
        if self._checkpoint is not None and (
            self._checkpoint.covered_until > len(history)
            or self._checkpoint.prefix_hash != prefix_hash
        ):
            self._reset_checkpoint()
        self._last_history = serialized
        self._last_static_digest = static_digest
        self._last_prefix_hash = prefix_hash
        return prefix_hash, serialized

    def _current_projection(
        self, history: Sequence[Message]
    ) -> tuple[list[Message], tuple[str, ...]]:
        projected = project_messages(history, self._checkpoint)
        return projected, _serialize_messages(projected)

    def _estimate_projection(
        self,
        *,
        context: Context,
        projected: Sequence[Message],
        serialized: tuple[str, ...],
        prefix_hash: str,
    ) -> int:
        anchor = self._anchor
        checkpoint_key = self._checkpoint_key(self._checkpoint)
        if (
            anchor is not None
            and anchor.prefix_hash == prefix_hash
            and anchor.checkpoint_key == checkpoint_key
            and len(serialized) >= len(anchor.projection)
            and serialized[: len(anchor.projection)] == anchor.projection
        ):
            tail = projected[len(anchor.projection) :]
            batch_estimate = getattr(self.estimator, "estimate_messages", None)
            if callable(batch_estimate):
                return anchor.input_tokens + cast(Callable[..., int], batch_estimate)(
                    tail, replay_thinking=self.replay_thinking
                )
            # A custom estimator without sequence support cannot account for
            # batch attachment overhead. Re-estimate when images are present
            # rather than double-counting the anchored prefix's images.
            if any(iter_message_images(tail)):
                return self.estimator.estimate_context(
                    Context(
                        messages=list(projected),
                        system=context.system,
                        tools=list(context.tools),
                    ),
                    replay_thinking=self.replay_thinking,
                )
            return anchor.input_tokens + sum(
                self.estimator.estimate_message(
                    message, replay_thinking=self.replay_thinking
                )
                for message in tail
            )
        return self.estimator.estimate_context(
            Context(
                messages=list(projected),
                system=context.system,
                tools=list(context.tools),
            ),
            replay_thinking=self.replay_thinking,
        )

    def _make_prepared(
        self,
        *,
        context: Context,
        projected: Sequence[Message],
        serialized: tuple[str, ...],
        estimated_input_tokens: int,
        prefix_hash: str,
        compaction: CompactionRecord | None,
    ) -> PreparedContext:
        key = self._checkpoint_key(self._checkpoint)
        feedback = _Feedback(
            manager=self,
            prefix_hash=prefix_hash,
            checkpoint_key=key,
            projection=serialized,
        )
        self._prepared_key = (prefix_hash, key, serialized)
        return PreparedContext(
            messages=projected,
            estimated_input_tokens=estimated_input_tokens,
            reserved_output_tokens=self.budget.reserved_output_tokens,
            context_version=(
                self._checkpoint.version if self._checkpoint is not None else 0
            ),
            prefix_hash=prefix_hash,
            checkpoint=self._checkpoint,
            compaction=compaction,
            feedback=feedback,
        )

    def _record_response(
        self, feedback: _Feedback, message: AssistantMessage | None
    ) -> None:
        if self._prepared_key != (
            feedback.prefix_hash,
            feedback.checkpoint_key,
            feedback.projection,
        ):
            return
        if message is None or message.usage is None:
            self._anchor = None
            return
        input_tokens = message.usage.input_tokens
        if input_tokens is None or input_tokens < 0:
            self._anchor = None
            return
        self._anchor = _Anchor(
            prefix_hash=feedback.prefix_hash,
            checkpoint_key=feedback.checkpoint_key,
            projection=feedback.projection,
            input_tokens=input_tokens,
        )

    def _base_request_fits(
        self, *, context: Context, history: Sequence[Message]
    ) -> None:
        """Reject requests whose static prefix plus current user text cannot fit."""
        user_index = current_request_index(history)
        messages: list[Message] = []
        if user_index is not None:
            user = user_text_only(cast(UserMessage, history[user_index]))
            if user is not None:
                messages.append(user)
        estimate = self.estimator.estimate_context(
            Context(
                messages=messages,
                system=context.system,
                tools=list(context.tools),
            ),
            replay_thinking=self.replay_thinking,
        )
        if estimate + self.budget.reserved_output_tokens > self.budget.context_window:
            raise ContextBudgetError(
                "Context budget is insufficient for the static prompt and the "
                f"current user request (need about {estimate} input tokens plus "
                f"{self.budget.reserved_output_tokens} reserved output tokens, "
                f"window is {self.budget.context_window})"
            )

    async def prepare(
        self,
        context: Context,
        *,
        turn: int,
        continue_reason: ContinueReason,
    ) -> PreparedContext:
        """Prepare the model-visible projection for one logical turn.

        Args:
            context: Isolated snapshot with committed history, system text
                and fixed tool definitions for this turn.
            turn: One-based logical turn being prepared.
            continue_reason: Why this preparation is happening. Passing
                ``CONTEXT_RECOVERY`` forces one compaction attempt even when
                the current estimate fits.

        Returns:
            The projected messages, estimate metadata and optional compaction
            record. The original history is never modified.

        Raises:
            ContextBudgetError: If the static prefix and current request
                cannot fit the window.
            CompactionError: If forced or needed compaction cannot produce a
                valid context within budget that reduces tokens or resolves
                an image-limit violation.
            ConfigError: If the history violates tool pairing rules.
        """
        del turn  # The manager's state is per history; turn labels belong to events.
        # Checkpoint identity uses original history. Estimates and usage
        # anchors follow the reasoning actually replayed to the target model.
        history = self._profile.project_thinking(list(context.messages))
        if not isinstance(continue_reason, ContinueReason):
            raise ConfigError(f"unknown continue reason {continue_reason!r}")
        prefix_hash, _history_serialized = self._invalidate_for_position(context)
        projected, serialized = self._current_projection(history)
        estimate = self._estimate_projection(
            context=context,
            projected=projected,
            serialized=serialized,
            prefix_hash=prefix_hash,
        )
        force = continue_reason is ContinueReason.CONTEXT_RECOVERY
        over_budget = (
            estimate + self.budget.reserved_output_tokens > self.budget.context_window
        )
        over_image_limit = images_over_request_limit(projected)
        if not force and not over_budget and not over_image_limit:
            return self._make_prepared(
                context=context,
                projected=projected,
                serialized=serialized,
                estimated_input_tokens=estimate,
                prefix_hash=prefix_hash,
                compaction=None,
            )

        self._base_request_fits(context=context, history=history)
        if force:
            trigger = "context_recovery"
        else:
            trigger = "image_pressure" if over_image_limit else "window_pressure"
        new_checkpoint, record = await compact(
            history=history,
            checkpoint=self._checkpoint,
            budget=self.budget,
            estimator=self.estimator,
            system=context.system,
            tools=list(context.tools),
            replay_thinking=self.replay_thinking,
            prefix_hash=prefix_hash,
            stream_fn=self._stream_fn,
            summarize_template=self._summarize_template,
            update_summary_template=self._update_summary_template,
            trigger_reason=trigger,
            version=max(
                self._version_floor,
                self._checkpoint.version if self._checkpoint is not None else 0,
            )
            + 1,
            covered_source=list(context.messages),
        )
        # Persist before replacing the active checkpoint or emitting events.
        if self._commit_checkpoint is not None:
            await self._commit_checkpoint(new_checkpoint)
        self._checkpoint = new_checkpoint
        self._version_floor = max(self._version_floor, new_checkpoint.version)
        self._anchor = None
        projected, serialized = self._current_projection(history)
        tokens_after = self.estimator.estimate_context(
            Context(
                messages=list(projected),
                system=context.system,
                tools=list(context.tools),
            ),
            replay_thinking=self.replay_thinking,
        )
        return self._make_prepared(
            context=context,
            projected=projected,
            serialized=serialized,
            estimated_input_tokens=tokens_after,
            prefix_hash=prefix_hash,
            compaction=record,
        )

"""Context budget, checkpoint and prepared-projection types.

The Agent Core loop only consumes :class:`PreparedContext`; applications
build a :class:`~agent_core.agent.context.manager.ContextManager` from these
types and inject it through ``transform_context``. The types never carry
provider-specific objects.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from agent_core.ai.errors import AIError
from agent_core.ai.types import AssistantMessage, Message, Usage

__all__ = [
    "CheckpointCommitFn",
    "CompactionRecord",
    "ContextBudget",
    "ContextBudgetError",
    "ContextCheckpoint",
    "ContextError",
    "ContextFeedback",
    "CompactionError",
    "PreparedContext",
    "ContextTransformFn",
]


class ContextError(AIError):
    """A context strategy could not prepare a usable request."""


class ContextBudgetError(ContextError):
    """Static prompt and the current request cannot fit the window."""


class CompactionError(ContextError):
    """Compaction could not produce a valid context that relieves pressure."""


@dataclass(frozen=True)
class ContextBudget:
    """Resolved token budget for one context manager.

    Attributes:
        context_window: Total input plus output token window.
        reserved_output_tokens: Tokens kept free for the main response.
        keep_recent_tokens: Preferred token size of the retained recent tail.
        summary_max_tokens: Output limit for one summary request.
    """

    context_window: int
    reserved_output_tokens: int
    keep_recent_tokens: int
    summary_max_tokens: int

    @property
    def available_input_tokens(self) -> int:
        """Tokens available for model input after reserving output."""
        return max(0, self.context_window - self.reserved_output_tokens)

    @classmethod
    def create(
        cls,
        *,
        context_window: int,
        max_output_tokens: int | None = None,
        model_output_limit: int | None = None,
    ) -> ContextBudget:
        """Derive the first-version budget defaults from a model window.

        Args:
            context_window: Total model input and output window.
            max_output_tokens: Effective main-request output limit. When
                omitted, the reserve is the smaller of 16,384 and a quarter
                of the window.
            model_output_limit: Model configuration output limit that caps
                the summary output size.

        Returns:
            A validated budget.

        Raises:
            ValueError: If the window is not positive or the reserve leaves
                no room for input.
        """
        if (
            not isinstance(context_window, int)
            or isinstance(context_window, bool)
            or context_window <= 0
        ):
            raise ValueError("context_window must be a positive integer")
        if max_output_tokens is not None and (
            not isinstance(max_output_tokens, int)
            or isinstance(max_output_tokens, bool)
            or max_output_tokens <= 0
        ):
            raise ValueError("max_output_tokens must be a positive integer")
        reserved = (
            max_output_tokens
            if max_output_tokens is not None
            else min(16384, context_window // 4)
        )
        if reserved >= context_window:
            raise ValueError(
                f"reserved_output_tokens ({reserved}) must be smaller than "
                f"context_window ({context_window})"
            )
        available = context_window - reserved
        keep_recent = min(20000, available // 2)
        summary = min(8192, context_window // 4)
        if model_output_limit is not None:
            summary = min(summary, model_output_limit)
        summary = max(1, summary)
        return cls(
            context_window=context_window,
            reserved_output_tokens=reserved,
            keep_recent_tokens=keep_recent,
            summary_max_tokens=summary,
        )


@dataclass(frozen=True)
class ContextCheckpoint:
    """Committed summary of a prefix of the append-only history.

    Attributes:
        version: Monotonic checkpoint version for this context manager.
        summary: Structured summary text.
        covered_until: Exclusive end index into the original message list
            whose content is represented by ``summary``.
        prefix_hash: Static prefix digest the checkpoint belongs to.
        tokens_before: Estimated full input tokens before compaction.
        tokens_after: Estimated full input tokens after compaction.
        usage: Aggregate usage across all successful summary stages that
            produced this checkpoint. Incomplete metrics remain unknown.
        covered_digest: Digest of the original messages in the covered
            range, used to validate a restored checkpoint against committed
            history. Empty for checkpoints created before this field existed.
    """

    version: int
    summary: str
    covered_until: int
    prefix_hash: str
    tokens_before: int
    tokens_after: int
    usage: Usage
    covered_digest: str = ""


class CheckpointCommitFn(Protocol):
    """Persist one newly validated checkpoint before it becomes active."""

    async def __call__(self, checkpoint: ContextCheckpoint) -> None:
        """Commit one checkpoint.

        Args:
            checkpoint: Validated checkpoint that replaces the previous one
                only after this callback returns.

        Raises:
            Exception: If the checkpoint could not be committed.
        """


@dataclass(frozen=True)
class CompactionRecord:
    """Observable outcome of one successful compaction.

    Attributes:
        version: New checkpoint version.
        summary: Summary text; listeners should not log it by default.
        covered_until: Exclusive end index into the original history.
        tokens_before: Estimated full input tokens before compaction.
        tokens_after: Estimated full input tokens after compaction.
        retained_prefix_tokens: Estimated tokens of the unchanged static
            prefix. Older history reuse is invalid after compaction.
        usage: Combined usage of the successful summary stages.
        duration_ms: Elapsed time across all stages, including rejected requests.
        trigger_reason: Why preparation compacted.
    """

    version: int
    summary: str
    covered_until: int
    tokens_before: int
    tokens_after: int
    retained_prefix_tokens: int
    usage: Usage
    duration_ms: float
    trigger_reason: str


class ContextFeedback(Protocol):
    """Receives the terminal response for the projection just prepared."""

    def record_response(self, message: AssistantMessage | None) -> None:
        """Record usage from the response produced for this projection.

        Args:
            message: Complete or partial assistant message, or ``None`` when
                the stream produced none.
        """


@dataclass(frozen=True)
class PreparedContext:
    """The model-visible projection prepared for one logical turn.

    Attributes:
        messages: Projection to send as ``Context.messages``. The original
            committed history stays untouched.
        estimated_input_tokens: Estimated or usage-anchored input tokens.
            ``None`` when no context strategy was applied.
        reserved_output_tokens: Output tokens reserved for this request.
        context_version: Version of the active context state (``0`` before
            any compaction).
        prefix_hash: Static prefix digest the estimate belongs to.
        checkpoint: Active checkpoint after preparation, if any.
        compaction: Details of compaction performed by this preparation.
        feedback: Optional receiver for the response's usage. The loop calls
            it once with the terminal message (or its partial message).
    """

    messages: Sequence[Message]
    estimated_input_tokens: int | None = None
    reserved_output_tokens: int | None = None
    context_version: int = 0
    prefix_hash: str | None = None
    checkpoint: ContextCheckpoint | None = None
    compaction: CompactionRecord | None = None
    feedback: ContextFeedback | None = field(default=None, repr=False, compare=False)


type ContextTransformFn = Callable[..., Awaitable[PreparedContext]]
"""Async callable ``(context, *, turn, continue_reason) -> PreparedContext``."""

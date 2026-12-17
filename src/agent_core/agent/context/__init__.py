"""Context budget, estimation, compaction and per-session management."""

from agent_core.agent.context.compaction import (
    SUMMARY_END,
    SUMMARY_START,
    compact,
    history_digest,
    project_messages,
    summary_user_message,
)
from agent_core.agent.context.estimation import (
    HeuristicTokenEstimator,
    TokenEstimator,
    estimate_image_tokens,
    estimate_text_tokens,
)
from agent_core.agent.context.manager import ContextManager, validate_checkpoint
from agent_core.agent.context.types import (
    CheckpointCommitFn,
    CompactionError,
    CompactionRecord,
    ContextBudget,
    ContextBudgetError,
    ContextCheckpoint,
    ContextError,
    ContextFeedback,
    ContextTransformFn,
    PreparedContext,
)

__all__ = [
    "SUMMARY_END",
    "SUMMARY_START",
    "CompactionError",
    "CompactionRecord",
    "CheckpointCommitFn",
    "ContextBudget",
    "ContextBudgetError",
    "ContextCheckpoint",
    "ContextError",
    "ContextFeedback",
    "ContextManager",
    "ContextTransformFn",
    "HeuristicTokenEstimator",
    "PreparedContext",
    "TokenEstimator",
    "compact",
    "estimate_image_tokens",
    "estimate_text_tokens",
    "history_digest",
    "project_messages",
    "summary_user_message",
    "validate_checkpoint",
]

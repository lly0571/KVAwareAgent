"""Context budget, estimation, compaction and per-session management."""

from agent_core.agent.context.compaction import (
    SUMMARY_END,
    SUMMARY_START,
    compact,
    project_messages,
    summary_user_message,
)
from agent_core.agent.context.estimation import (
    HeuristicTokenEstimator,
    TokenEstimator,
    estimate_image_tokens,
    estimate_text_tokens,
)
from agent_core.agent.context.manager import ContextManager
from agent_core.agent.context.types import (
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
    "project_messages",
    "summary_user_message",
]

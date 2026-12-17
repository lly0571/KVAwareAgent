"""Minimal Agent Core: bounded loop over the Chat stream interface."""

from agent_core.agent.events import (
    AgentEvent,
    ContextCompacted,
    ContextPrepared,
    EventCallback,
    PhaseChanged,
    RunEnd,
    TextDelta,
    ThinkingDelta,
    ThinkingEnd,
    ThinkingStart,
    ToolEnd,
    ToolStart,
)
from agent_core.agent.loop import agent_loop
from agent_core.agent.types import (
    AgentLoopResult,
    AgentPhase,
    AgentTool,
    ContinueReason,
    RunStopReason,
    StreamFn,
    TurnCommit,
    TurnCommitFn,
)

__all__ = [
    "AgentEvent",
    "AgentLoopResult",
    "ContextCompacted",
    "ContextPrepared",
    "AgentPhase",
    "AgentTool",
    "ContinueReason",
    "EventCallback",
    "PhaseChanged",
    "RunEnd",
    "RunStopReason",
    "StreamFn",
    "TextDelta",
    "ThinkingDelta",
    "ThinkingEnd",
    "ThinkingStart",
    "ToolEnd",
    "ToolStart",
    "TurnCommit",
    "TurnCommitFn",
    "agent_loop",
]

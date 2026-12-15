"""Minimal Agent Core: bounded loop over the Chat stream interface."""

from agent_core.agent.events import (
    AgentEvent,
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
)

__all__ = [
    "AgentEvent",
    "AgentLoopResult",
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
    "agent_loop",
]

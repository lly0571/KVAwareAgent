"""Observation-only notifications emitted by the Agent Core loop.

The loop awaits each observer in its own coroutine as the event occurs, so
events arrive in execution order without a queue. Each tool notification
gets its own snapshot of the call and any result. Ordinary callback errors
are ignored, while task cancellation propagates.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import ClassVar

from agent_core.agent.types import AgentPhase, ContinueReason, RunStopReason
from agent_core.ai.types import ToolCall, ToolResultMessage

__all__ = [
    "AgentEvent",
    "EventCallback",
    "PhaseChanged",
    "RunEnd",
    "TextDelta",
    "ThinkingDelta",
    "ThinkingEnd",
    "ThinkingStart",
    "ToolEnd",
    "ToolStart",
]


@dataclass(frozen=True)
class PhaseChanged:
    """The run entered a new :class:`AgentPhase`.

    Attributes:
        phase: Phase now active.
        continue_reason: Why context is being prepared, when entering
            :attr:`AgentPhase.PREPARING_CONTEXT`.
    """

    phase: AgentPhase
    continue_reason: ContinueReason | None = None
    type: ClassVar[str] = "phase_changed"


@dataclass(frozen=True)
class TextDelta:
    """A fragment of visible answer text forwarded from the model stream.

    Attributes:
        turn: One-based turn that produced the fragment.
        text: Visible answer text fragment.
    """

    turn: int
    text: str
    type: ClassVar[str] = "text_delta"


@dataclass(frozen=True)
class ThinkingStart:
    """A block of hidden reasoning began in the model stream.

    Attributes:
        turn: One-based turn that produced the block.
    """

    turn: int
    type: ClassVar[str] = "thinking_start"


@dataclass(frozen=True)
class ThinkingDelta:
    """A fragment of hidden reasoning forwarded from the model stream.

    Attributes:
        turn: One-based turn that produced the fragment.
        text: Hidden reasoning text fragment.
    """

    turn: int
    text: str
    type: ClassVar[str] = "thinking_delta"


@dataclass(frozen=True)
class ThinkingEnd:
    """A block of hidden reasoning ended in the model stream.

    Attributes:
        turn: One-based turn that produced the block.
    """

    turn: int
    type: ClassVar[str] = "thinking_end"


@dataclass(frozen=True)
class ToolStart:
    """A requested tool call entered the batch-processing phase.

    The call may still be rejected by validation instead of executed.

    Attributes:
        turn: One-based turn that requested the call.
        call: Independent snapshot of the requested tool call.
    """

    turn: int
    call: ToolCall
    type: ClassVar[str] = "tool_start"


@dataclass(frozen=True)
class ToolEnd:
    """A requested tool call has its final result message.

    Attributes:
        turn: One-based turn that requested the call.
        call: Independent snapshot of the requested tool call.
        result: Snapshot of the result paired with ``call.id``, successful or not.
    """

    turn: int
    call: ToolCall
    result: ToolResultMessage
    type: ClassVar[str] = "tool_end"


@dataclass(frozen=True)
class RunEnd:
    """The run finished; emitted once after the final phase notification.

    Attributes:
        stop_reason: Why the run ended.
        turns: Number of logical model calls made.
    """

    stop_reason: RunStopReason
    turns: int
    type: ClassVar[str] = "run_end"


type AgentEvent = (
    PhaseChanged
    | TextDelta
    | ThinkingStart
    | ThinkingDelta
    | ThinkingEnd
    | ToolStart
    | ToolEnd
    | RunEnd
)
"""Any notification passed to an ``on_event`` callback."""

type EventCallback = Callable[[AgentEvent], Awaitable[None] | None]
"""Observer callback; synchronous and asynchronous callables are accepted."""

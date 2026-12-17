"""Data types shared by the minimal Agent Core loop.

The AI Layer remains the source of messages, tool definitions and stream
events. This module only adds Agent-level state: phases, continuation and
stop reasons, the executable tool declaration and the run result.
"""

from __future__ import annotations

import math
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

from agent_core.ai.events import StreamEvent
from agent_core.ai.types import (
    AssistantMessage,
    Context,
    InputContent,
    Message,
    RequestOptions,
    ToolDefinition,
    ToolResultMessage,
)

__all__ = [
    "AgentLoopResult",
    "AgentPhase",
    "AgentTool",
    "ContinueReason",
    "RunStopReason",
    "StreamFn",
    "TurnCommit",
    "TurnCommitFn",
    "DEFAULT_TOOL_TIMEOUT_S",
    "validate_tool_timeout",
]


DEFAULT_TOOL_TIMEOUT_S = 300.0


def validate_tool_timeout(seconds: float) -> None:
    """Reject invalid per-tool execution limits before accepting a run."""
    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError("tool_timeout_s must be a positive finite number")


class AgentPhase(StrEnum):
    """Observable stage of one agent run."""

    IDLE = "idle"
    """Waiting for input or finished cleaning up."""

    PREPARING_CONTEXT = "preparing_context"
    """Building the request context from committed history."""

    GENERATING = "generating"
    """Consuming one logical model call."""

    EXECUTING_TOOLS = "executing_tools"
    """Validating a tool batch and collecting its results."""


class ContinueReason(StrEnum):
    """Why the next model turn is being prepared."""

    INITIAL = "initial"
    """First turn of the run."""

    TOOL_RESULTS = "tool_results"
    """The previous turn produced a complete tool batch."""

    CONTEXT_RECOVERY = "context_recovery"
    """Reserved for retrying a turn with a shorter context."""


class RunStopReason(StrEnum):
    """How one agent run ended.

    This is separate from the AI Layer quit reason. A model response that
    stopped with ``tool_calls`` normally continues the agent run instead of
    ending it.
    """

    COMPLETED = "completed"
    """The model produced a final answer."""

    MAX_TURNS = "max_turns"
    """More turns were needed after the turn budget ran out."""

    CANCELLED = "cancelled"
    """The run was cancelled."""

    ERROR = "error"
    """The model, protocol or stream failed."""


type StreamFn = Callable[[Context, RequestOptions], AsyncIterator[StreamEvent]]
"""Synchronous factory returning the Chat stream for one model attempt."""


@dataclass(frozen=True)
class AgentTool:
    """An executable tool paired with its model-facing definition.

    Attributes:
        definition: Name, description and JSON Schema shown to the model.
        execute: Async callable called with validated arguments. It returns
            model-facing text or ordered content blocks (:type:`InputContent`);
            raising an exception reports a tool error. Arbitrary objects are
            never stringified into a result.
        concurrency_safe: Whether calls of this tool may run concurrently
            with other concurrency-safe calls in the same batch. Defaults
            to ``False``, meaning the call runs exclusively: it waits for
            preceding safe groups to finish and blocks later groups from
            starting. Tool implementations must still protect resources
            shared across sessions.
        timeout_parameter: Optional validated argument through which the tool
            enforces its own explicit deadline instead of the loop default.
    """

    definition: ToolDefinition
    execute: Callable[[dict[str, Any]], Awaitable[InputContent]]
    concurrency_safe: bool = False
    timeout_parameter: str | None = None


@dataclass(frozen=True)
class AgentLoopResult:
    """Outcome of one :func:`agent_core.agent.agent_loop` run.

    Attributes:
        new_messages: Complete messages appended to the input history, in
            commit order. Failed or partial assistant output is excluded.
        turns: Number of logical model calls made in this run.
        stop_reason: Why the run ended.
        final_message: Last assistant message, including partial output that
            was not committed to history. ``None`` when no message arrived.
        error: Failure that ended the run, if any. For a broken stream this
            is the original :class:`~agent_core.ai.errors.AIError` carrying
            ``partial_message``.
    """

    new_messages: tuple[Message, ...]
    turns: int
    stop_reason: RunStopReason
    final_message: AssistantMessage | None = None
    error: Exception | None = None


@dataclass(frozen=True)
class TurnCommit:
    """Describe one complete turn waiting for durable commit.

    The loop passes an isolated copy of every message. The commit callback
    waits for the application transaction to finish and propagates failure;
    the loop only updates its in-memory history after success.

    Attributes:
        turn: One-based logical turn number.
        assistant: Complete assistant message for the turn.
        results: Tool results paired with the assistant request, in call
            order. Empty for a final answer.
        context_version: Active context checkpoint version used for the turn.
        stop_reason: ``None`` for a continuing turn, ``COMPLETED`` for a final
            answer, or ``MAX_TURNS`` for a tool batch that exhausts the turn
            budget.
    """

    turn: int
    assistant: AssistantMessage
    results: tuple[ToolResultMessage, ...]
    context_version: int
    stop_reason: RunStopReason | None


class TurnCommitFn(Protocol):
    """Await one turn transaction, propagating write failures to the loop."""

    async def __call__(self, commit: TurnCommit) -> None:
        """Persist one complete turn.

        Args:
            commit: Isolated turn payload.

        Raises:
            Exception: If the transaction cannot be committed.
        """

"""Stream events emitted by the Chat capability.

One ``stream()`` call yields exactly one terminal event, either
:class:`StreamDone` or :class:`StreamError`, after at most one
:class:`StreamStart`. Every event carries the ``attempt_id`` of the attempt
that produced it, so consumers can discard events from a superseded attempt.

Event shape::

    StreamStart
      -> (TextStart -> TextDelta* -> TextEnd
          | ThinkingStart -> ThinkingDelta* -> ThinkingEnd
          | ToolCallStart -> ToolCallDelta* -> ToolCallEnd)*
      -> StreamDone | StreamError

The start and end events for a block are emitted only when the block has at
least one delta. Empty role-only chunks emit nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent_core.ai.errors import AIError
from agent_core.ai.types import AssistantMessage, ToolCall

__all__ = [
    "StreamDone",
    "StreamError",
    "StreamEvent",
    "StreamStart",
    "TextDelta",
    "TextEnd",
    "TextStart",
    "ThinkingDelta",
    "ThinkingEnd",
    "ThinkingStart",
    "ToolCallDelta",
    "ToolCallEnd",
    "ToolCallStart",
]


@dataclass(frozen=True)
class StreamStart:
    """The backend accepted the request and the stream is open.

    Attributes:
        attempt_id: Identifier of the attempt producing this stream.
        request_id: Backend request id, if known at this point.
        model: Backend model name that was requested.
    """

    attempt_id: str
    request_id: str | None = None
    model: str | None = None


@dataclass(frozen=True)
class TextStart:
    """Visible answer text begins."""

    attempt_id: str


@dataclass(frozen=True)
class TextDelta:
    """A fragment of visible answer text.

    Attributes:
        attempt_id: Identifier of the producing attempt.
        text: Text fragment, possibly containing whitespace.
    """

    attempt_id: str
    text: str


@dataclass(frozen=True)
class TextEnd:
    """Visible answer text ends; no more text arrives in this attempt."""

    attempt_id: str


@dataclass(frozen=True)
class ThinkingStart:
    """Hidden reasoning begins."""

    attempt_id: str


@dataclass(frozen=True)
class ThinkingDelta:
    """A fragment of hidden reasoning text.

    Attributes:
        attempt_id: Identifier of the producing attempt.
        text: Reasoning fragment.
    """

    attempt_id: str
    text: str


@dataclass(frozen=True)
class ThinkingEnd:
    """Hidden reasoning ends."""

    attempt_id: str


@dataclass(frozen=True)
class ToolCallStart:
    """A tool call begins once its id and name are known.

    Attributes:
        attempt_id: Identifier of the producing attempt.
        index: Position of this call among the response's tool calls.
        id: Provider-assigned call id used to pair the result.
        name: Tool name.
    """

    attempt_id: str
    index: int
    id: str
    name: str


@dataclass(frozen=True)
class ToolCallDelta:
    """A fragment of a tool call's raw arguments.

    Attributes:
        attempt_id: Identifier of the producing attempt.
        index: Position of this call among the response's tool calls.
        arguments_delta: Raw argument text, usually partial JSON.
    """

    attempt_id: str
    index: int
    arguments_delta: str


@dataclass(frozen=True)
class ToolCallEnd:
    """A tool call is complete and its arguments were parsed.

    Attributes:
        attempt_id: Identifier of the producing attempt.
        index: Position of this call among the response's tool calls.
        tool_call: The complete call. Check ``parse_error`` before executing.
    """

    attempt_id: str
    index: int
    tool_call: ToolCall


@dataclass(frozen=True)
class StreamDone:
    """The stream finished normally.

    Attributes:
        attempt_id: Identifier of the attempt that completed.
        message: The complete assistant message with stop reason and usage.
        attempts: Number of attempts made, including retried ones.
    """

    attempt_id: str
    message: AssistantMessage
    attempts: int = 1


@dataclass(frozen=True)
class StreamError:
    """The stream failed and no further events follow.

    The error carries ``partial_message`` with everything received before the
    failure. A partial tool call must never be executed.

    Attributes:
        attempt_id: Identifier of the attempt that failed.
        error: The classified error.
        attempts: Number of attempts made, including retried ones.
    """

    attempt_id: str
    error: AIError
    attempts: int = 1


type StreamEvent = (
    StreamStart
    | TextStart
    | TextDelta
    | TextEnd
    | ThinkingStart
    | ThinkingDelta
    | ThinkingEnd
    | ToolCallStart
    | ToolCallDelta
    | ToolCallEnd
    | StreamDone
    | StreamError
)
"""Any event yielded by ``AIClient.stream``."""

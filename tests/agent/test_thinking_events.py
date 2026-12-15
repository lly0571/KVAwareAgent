"""Acceptance tests for reasoning events forwarded by the Agent Core loop."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from agent_core.agent import (
    AgentPhase,
    AgentTool,
    PhaseChanged,
    RunEnd,
    RunStopReason,
    TextDelta,
    ThinkingDelta,
    ThinkingEnd,
    ThinkingStart,
    ToolStart,
    agent_loop,
)
from agent_core.ai import (
    AIClient,
    AssistantMessage,
    Context,
    ModelCatalog,
    ModelRef,
    StreamDone,
    StreamStart,
    TextEnd,
    TextStart,
    ToolDefinition,
    Usage,
    UserMessage,
)
from agent_core.ai import TextDelta as AITextDelta
from agent_core.ai.errors import StreamInterruptedError
from agent_core.ai.events import (
    StreamError,
    StreamEvent,
)
from agent_core.ai.events import ThinkingDelta as AIThinkingDelta
from agent_core.ai.events import (
    ThinkingEnd as AIThinkingEnd,
)
from agent_core.ai.events import (
    ThinkingStart as AIThinkingStart,
)
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider

CATALOG = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {"chat": {"model": "faux-chat-1", "api": "faux-chat"}},
        }
    }
}
CHAT = ModelRef("faux", "chat")
LOOKUP_SCHEMA = {
    "type": "object",
    "properties": {"key": {"type": "string"}},
    "required": ["key"],
    "additionalProperties": False,
}


async def _no_sleep(_seconds: float) -> None:
    pass


def make_client(scripts: dict[str, Any]):
    provider = FauxProvider(scripts=scripts, sleep=_no_sleep)
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    return client, provider


def lookup_tool(executions: list[dict[str, Any]]) -> AgentTool:
    async def execute(arguments: dict[str, Any]) -> str:
        executions.append(dict(arguments))
        return "B-17"

    return AgentTool(
        definition=ToolDefinition(
            name="lookup",
            description="Look up a key.",
            parameters=LOOKUP_SCHEMA,
        ),
        execute=execute,
    )


def thinking_events(events: list[Any]) -> list[Any]:
    return [
        event
        for event in events
        if isinstance(event, (ThinkingStart, ThinkingDelta, ThinkingEnd))
    ]


async def test_thinking_deltas_are_forwarded_in_order_before_stream_done():
    observed: list[Any] = []
    seen_before_more_stream: list[list[Any]] = []

    def stream_fn(context: Context, options: Any) -> AsyncIterator[StreamEvent]:
        async def gen() -> AsyncIterator[StreamEvent]:
            yield StreamStart("attempt")
            yield AIThinkingStart("attempt")
            yield AIThinkingDelta("attempt", "step one ")
            # The observer has already received this fragment: the next
            # stream event has not been produced yet.
            seen_before_more_stream.append(thinking_events(observed))
            yield AIThinkingDelta("attempt", "step two")
            yield AIThinkingEnd("attempt")
            yield TextStart("attempt")
            yield AITextDelta("attempt", "answer")
            yield TextEnd("attempt")
            yield StreamDone(
                "attempt",
                AssistantMessage(
                    content="answer",
                    thinking="step one step two",
                    stop_reason="stop",
                    usage=Usage(input_tokens=1, output_tokens=1),
                ),
            )

        return gen()

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=stream_fn,
        on_event=observed.append,
    )

    assert seen_before_more_stream == [
        [ThinkingStart(1), ThinkingDelta(1, "step one ")]
    ]
    assert thinking_events(observed) == [
        ThinkingStart(1),
        ThinkingDelta(1, "step one "),
        ThinkingDelta(1, "step two"),
        ThinkingEnd(1),
    ]
    first_text = next(
        index for index, event in enumerate(observed) if isinstance(event, TextDelta)
    )
    last_thinking = max(
        index
        for index, event in enumerate(observed)
        if isinstance(event, (ThinkingStart, ThinkingDelta, ThinkingEnd))
    )
    assert last_thinking < first_text
    done_index = next(
        index for index, event in enumerate(observed) if isinstance(event, RunEnd)
    )
    assert last_thinking < done_index
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.final_message is not None
    assert result.final_message.thinking == "step one step two"


async def test_terminal_message_does_not_replay_reasoning():
    observed: list[Any] = []

    def stream_fn(context: Context, options: Any) -> AsyncIterator[StreamEvent]:
        async def gen() -> AsyncIterator[StreamEvent]:
            yield StreamStart("attempt")
            yield StreamDone(
                "attempt",
                AssistantMessage(
                    content="answer",
                    thinking="never streamed",
                    stop_reason="stop",
                    usage=Usage(input_tokens=1, output_tokens=1),
                ),
            )

        return gen()

    result = await agent_loop(
        [UserMessage("q")], stream_fn=stream_fn, on_event=observed.append
    )

    assert thinking_events(observed) == []
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.final_message is not None
    assert result.final_message.thinking == "never streamed"


async def test_provider_without_reasoning_emits_no_thinking_events():
    client, _ = make_client({"chat": FauxChatScript(text="hello")})
    observed: list[Any] = []

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        on_event=observed.append,
    )

    assert thinking_events(observed) == []
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.final_message is not None
    assert result.final_message.thinking is None


async def test_reasoning_turn_then_tool_and_next_turn_reasoning():
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    thinking="I should look this up.",
                    chunk_size=100,
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "lookup",
                            "arguments": {"key": "room"},
                        }
                    ],
                ),
                FauxChatScript(
                    thinking="The tool answered.",
                    text="The room is B-17.",
                    chunk_size=100,
                ),
            ]
        }
    )
    observed: list[Any] = []
    executions: list[dict[str, Any]] = []

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
        on_event=observed.append,
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 2
    assert executions == [{"key": "room"}]
    assert provider.requests_by_kind["chat"] == 2
    assert thinking_events(observed) == [
        ThinkingStart(1),
        ThinkingDelta(1, "I should look this up."),
        ThinkingEnd(1),
        ThinkingStart(2),
        ThinkingDelta(2, "The tool answered."),
        ThinkingEnd(2),
    ]
    first_tool = next(
        index for index, event in enumerate(observed) if isinstance(event, ToolStart)
    )
    first_text = next(
        index for index, event in enumerate(observed) if isinstance(event, TextDelta)
    )
    assert observed.index(ThinkingEnd(1)) < first_tool < observed.index(ThinkingEnd(2))
    assert observed.index(ThinkingEnd(2)) < first_text
    assert [event for event in observed if isinstance(event, RunEnd)] == [
        RunEnd(RunStopReason.COMPLETED, 2)
    ]


async def test_broken_thinking_stream_keeps_partial_message_without_fake_end():
    failure = StreamInterruptedError("connection dropped")
    failure.partial_message = AssistantMessage(thinking="half a thought")
    observed: list[Any] = []

    def stream_fn(context: Context, options: Any) -> AsyncIterator[StreamEvent]:
        async def gen() -> AsyncIterator[StreamEvent]:
            yield StreamStart("attempt")
            yield AIThinkingStart("attempt")
            yield AIThinkingDelta("attempt", "half a thought")
            # The stream failed before the provider reported a block end.
            yield StreamError("attempt", failure)

        return gen()

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=stream_fn,
        on_event=observed.append,
    )

    assert result.stop_reason is RunStopReason.ERROR
    assert result.error is failure
    assert result.new_messages == ()
    assert thinking_events(observed) == [
        ThinkingStart(1),
        ThinkingDelta(1, "half a thought"),
    ]
    assert isinstance(result.error, StreamInterruptedError)
    partial = result.error.partial_message
    assert partial is not None
    assert partial.thinking == "half a thought"
    assert [event for event in observed if isinstance(event, RunEnd)] == [
        RunEnd(RunStopReason.ERROR, 1)
    ]


async def test_cancellation_during_thinking_closes_stream_and_ends_once():
    stream_closed = False
    entered = asyncio.Event()
    observed: list[Any] = []

    def stream_fn(context: Context, options: Any) -> AsyncIterator[StreamEvent]:
        async def gen() -> AsyncIterator[StreamEvent]:
            nonlocal stream_closed
            try:
                yield StreamStart("attempt")
                yield AIThinkingStart("attempt")
                yield AIThinkingDelta("attempt", "still thinking")
                entered.set()
                await asyncio.Event().wait()
            finally:
                stream_closed = True

        return gen()

    task = asyncio.create_task(
        agent_loop([UserMessage("q")], stream_fn=stream_fn, on_event=observed.append)
    )
    await asyncio.wait_for(entered.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert stream_closed is True
    assert thinking_events(observed) == [
        ThinkingStart(1),
        ThinkingDelta(1, "still thinking"),
    ]
    phases = [event for event in observed if isinstance(event, PhaseChanged)]
    assert phases[-1] == PhaseChanged(AgentPhase.IDLE)
    assert [event for event in observed if isinstance(event, RunEnd)] == [
        RunEnd(RunStopReason.CANCELLED, 1)
    ]

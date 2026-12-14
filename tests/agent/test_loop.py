"""Acceptance tests for the bounded Agent Core loop."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest

from agent_core.agent import (
    AgentLoopResult,
    AgentPhase,
    AgentTool,
    ContinueReason,
    PhaseChanged,
    RunEnd,
    RunStopReason,
    TextDelta,
    ToolEnd,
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
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agent_core.ai import TextDelta as AITextDelta
from agent_core.ai.errors import (
    ConfigError,
    ProtocolError,
    RateLimitError,
    StreamInterruptedError,
)
from agent_core.ai.events import StreamError, StreamEvent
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
        key = arguments["key"]
        if key == "boom":
            raise RuntimeError("lookup backend failed")
        return "B-17" if key == "room" else f"value:{key}"

    return AgentTool(
        definition=ToolDefinition(
            name="lookup",
            description="Look up a key.",
            parameters=LOOKUP_SCHEMA,
        ),
        execute=execute,
    )


def tool_call(call_id: str, key: str = "room") -> dict[str, Any]:
    return {"id": call_id, "name": "lookup", "arguments": {"key": key}}


def never_stream(context: Context, options: Any) -> AsyncIterator[StreamEvent]:
    raise AssertionError("stream should not be requested")


async def test_single_answer_streams_before_terminal_and_commits_once():
    usage = Usage(input_tokens=7, output_tokens=3, cache_read_tokens=2)
    script = FauxChatScript(text="hello world", usage=usage)
    client, provider = make_client({"chat": script})
    bound = client.bind(CHAT)
    timeline: list[Any] = []

    async def on_event(event: Any) -> None:
        timeline.append(event)

    def stream_fn(context: Context, options: Any):
        async def gen():
            async for event in bound(context, options):
                timeline.append(("ai", type(event).__name__))
                yield event

        return gen()

    messages = [UserMessage("hi")]
    result = await agent_loop(
        messages,
        stream_fn=stream_fn,
        system="Be brief.",
        on_event=on_event,
    )

    assert messages == [UserMessage("hi")]
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 1
    assert result.error is None
    assert len(result.new_messages) == 1
    answer = result.new_messages[0]
    assert isinstance(answer, AssistantMessage)
    assert answer.content == "hello world"
    assert answer.usage == usage
    assert result.final_message is answer
    assert [*messages, *result.new_messages] == [UserMessage("hi"), answer]

    deltas = [event for event in timeline if isinstance(event, TextDelta)]
    assert "".join(event.text for event in deltas) == "hello world"
    first_delta = next(
        index for index, event in enumerate(timeline) if isinstance(event, TextDelta)
    )
    done = next(
        index for index, event in enumerate(timeline) if event == ("ai", "StreamDone")
    )
    assert first_delta < done

    phases = [event for event in timeline if isinstance(event, PhaseChanged)]
    assert [(event.phase, event.continue_reason) for event in phases] == [
        (AgentPhase.PREPARING_CONTEXT, ContinueReason.INITIAL),
        (AgentPhase.GENERATING, None),
        (AgentPhase.IDLE, None),
    ]
    run_ends = [event for event in timeline if isinstance(event, RunEnd)]
    assert run_ends == [RunEnd(RunStopReason.COMPLETED, 1)]
    assert isinstance(timeline[-1], RunEnd)
    assert provider.requests_by_kind["chat"] == 1
    request = provider.calls[0]["context"]
    assert request == Context(
        messages=[UserMessage("hi")],
        system="Be brief.",
    )


async def test_final_message_and_usage_come_from_stream_done():
    final = AssistantMessage(
        content="final",
        stop_reason="stop",
        usage=Usage(input_tokens=42),
    )

    def stream_fn(context: Context, options: Any):
        async def gen():
            yield StreamStart("attempt")
            yield AITextDelta("attempt", "draft")
            yield StreamDone("attempt", final)

        return gen()

    events: list[Any] = []
    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=stream_fn,
        on_event=events.append,
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.new_messages == (final,)
    final_message = result.final_message
    assert isinstance(final_message, AssistantMessage)
    assert final_message is final
    assert final_message.content == "final"
    assert final_message.usage == Usage(input_tokens=42)
    assert [e for e in events if isinstance(e, TextDelta)] == [TextDelta(1, "draft")]


async def test_tool_result_is_backfilled_with_original_id():
    usage = Usage(input_tokens=20, output_tokens=4)
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(tool_calls=[tool_call("call-1")]),
                FauxChatScript(text="Room B-17.", usage=usage),
            ]
        }
    )
    executions: list[dict[str, Any]] = []
    tool = lookup_tool(executions)
    messages = [UserMessage("Which room?")]
    events: list[Any] = []

    result = await agent_loop(
        messages,
        stream_fn=client.bind(CHAT),
        tools=[tool],
        system="Use tools.",
        on_event=events.append,
    )

    assert messages == [UserMessage("Which room?")]
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 2
    assert result.error is None
    assert executions == [{"key": "room"}]
    kinds = [type(message).__name__ for message in result.new_messages]
    assert kinds == ["AssistantMessage", "ToolResultMessage", "AssistantMessage"]
    request, tool_result, answer = result.new_messages
    assert isinstance(request, AssistantMessage)
    assert isinstance(tool_result, ToolResultMessage)
    assert isinstance(answer, AssistantMessage)
    assert request.stop_reason == "tool_calls"
    assert [call.id for call in request.tool_calls] == ["call-1"]
    assert tool_result == ToolResultMessage(
        tool_call_id="call-1",
        tool_name="lookup",
        content="B-17",
        is_error=False,
    )
    assert answer.content == "Room B-17."
    assert answer.usage == usage

    assert len(provider.calls) == 2
    first_request = provider.calls[0]["context"]
    second_request = provider.calls[1]["context"]
    assert first_request.messages == [UserMessage("Which room?")]
    assert first_request.system == "Use tools."
    assert first_request.tools == [tool.definition]
    assert second_request.messages == [
        UserMessage("Which room?"),
        request,
        tool_result,
    ]
    assert second_request.system == first_request.system
    assert second_request.tools == first_request.tools
    assert second_request.messages[2].tool_call_id == "call-1"
    assert "B-17" in second_request.messages[2].content

    assert [e.call.id for e in events if isinstance(e, ToolStart)] == ["call-1"]
    assert [e.result.content for e in events if isinstance(e, ToolEnd)] == ["B-17"]
    phases = [
        (event.phase, event.continue_reason)
        for event in events
        if isinstance(event, PhaseChanged)
    ]
    assert phases == [
        (AgentPhase.PREPARING_CONTEXT, ContinueReason.INITIAL),
        (AgentPhase.GENERATING, None),
        (AgentPhase.EXECUTING_TOOLS, None),
        (AgentPhase.PREPARING_CONTEXT, ContinueReason.TOOL_RESULTS),
        (AgentPhase.GENERATING, None),
        (AgentPhase.IDLE, None),
    ]
    assert len([e for e in events if isinstance(e, RunEnd)]) == 1


async def test_consecutive_turns_and_multiple_calls_in_order():
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        tool_call("call-a", "room"),
                        tool_call("call-b", "floor"),
                    ]
                ),
                FauxChatScript(tool_calls=[tool_call("call-c", "wing")]),
                FauxChatScript(text="done"),
            ]
        }
    )
    executions: list[dict[str, Any]] = []

    result = await agent_loop(
        [UserMessage("go")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 3
    assert executions == [
        {"key": "room"},
        {"key": "floor"},
        {"key": "wing"},
    ]
    tool_results = [
        message
        for message in result.new_messages
        if isinstance(message, ToolResultMessage)
    ]
    assert [message.tool_call_id for message in tool_results] == [
        "call-a",
        "call-b",
        "call-c",
    ]
    second_request = provider.calls[1]["context"].messages
    assert [
        message.tool_call_id
        for message in second_request
        if isinstance(message, ToolResultMessage)
    ] == ["call-a", "call-b"]
    third_request = provider.calls[2]["context"].messages
    assert [
        message.tool_call_id
        for message in third_request
        if isinstance(message, ToolResultMessage)
    ] == ["call-a", "call-b", "call-c"]


async def test_unknown_invalid_and_broken_arguments_are_backfilled():
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {"id": "unknown-1", "name": "missing", "arguments": {}},
                        {"id": "bad-1", "name": "lookup", "arguments": {"key": 1}},
                        {
                            "id": "parse-1",
                            "name": "lookup",
                            "arguments": '{"key":',
                        },
                    ]
                ),
                FauxChatScript(tool_calls=[tool_call("good-1")]),
                FauxChatScript(text="B-17"),
            ]
        }
    )
    executions: list[dict[str, Any]] = []

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 3
    assert executions == [{"key": "room"}]
    results = [
        message
        for message in result.new_messages
        if isinstance(message, ToolResultMessage)
    ]
    assert [message.tool_call_id for message in results] == [
        "unknown-1",
        "bad-1",
        "parse-1",
        "good-1",
    ]
    assert [message.is_error for message in results] == [True, True, True, False]
    assert results[0].tool_name == "missing"
    assert "Invalid arguments" in results[1].content
    assert "Invalid arguments" in results[2].content
    assert results[3].content == "B-17"
    second_request = provider.calls[1]["context"].messages
    assert [
        (message.tool_call_id, message.is_error)
        for message in second_request
        if isinstance(message, ToolResultMessage)
    ] == [("unknown-1", True), ("bad-1", True), ("parse-1", True)]


async def test_tool_execution_failure_is_backfilled_without_aborting_batch():
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        tool_call("fail-1", "boom"),
                        tool_call("ok-1", "room"),
                    ]
                ),
                FauxChatScript(text="recovered"),
            ]
        }
    )
    executions: list[dict[str, Any]] = []

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 2
    assert executions == [{"key": "boom"}, {"key": "room"}]
    results = [
        message
        for message in result.new_messages
        if isinstance(message, ToolResultMessage)
    ]
    assert [message.is_error for message in results] == [True, False]
    assert results[0].tool_call_id == "fail-1"
    assert "lookup backend failed" in results[0].content
    assert "Traceback" not in results[0].content
    assert results[1].content == "B-17"
    second_request = provider.calls[1]["context"].messages
    assert any(
        isinstance(message, ToolResultMessage)
        and message.tool_call_id == "fail-1"
        and message.is_error
        for message in second_request
    )


async def test_duplicate_tool_call_ids_reject_batch_before_execution():
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        tool_call("same", "room"),
                        tool_call("same", "floor"),
                    ]
                )
            ]
        }
    )
    executions: list[dict[str, Any]] = []

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
    )

    assert result.stop_reason is RunStopReason.ERROR
    assert isinstance(result.error, ProtocolError)
    assert executions == []
    assert result.new_messages == ()
    assert len(provider.calls) == 1


async def test_empty_tool_call_id_rejects_batch_before_execution():
    call = ToolCall(
        id="",
        name="lookup",
        raw_arguments='{"key": "room"}',
        arguments={"key": "room"},
    )
    message = AssistantMessage(tool_calls=[call], stop_reason="tool_calls")

    def stream_fn(context: Context, options: Any):
        async def gen():
            yield StreamStart("attempt")
            yield StreamDone("attempt", message)

        return gen()

    executions: list[dict[str, Any]] = []
    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=stream_fn,
        tools=[lookup_tool(executions)],
    )

    assert result.stop_reason is RunStopReason.ERROR
    assert isinstance(result.error, ProtocolError)
    assert executions == []
    assert result.new_messages == ()
    assert result.turns == 1


async def test_truncated_tool_batch_is_not_executed_and_model_can_correct():
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[tool_call("cut-1")],
                    stop_reason="length",
                ),
                FauxChatScript(tool_calls=[tool_call("retry-1")]),
                FauxChatScript(text="B-17"),
            ]
        }
    )
    executions: list[dict[str, Any]] = []

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 3
    assert executions == [{"key": "room"}]
    kinds = [type(message).__name__ for message in result.new_messages]
    assert kinds == [
        "AssistantMessage",
        "ToolResultMessage",
        "AssistantMessage",
        "ToolResultMessage",
        "AssistantMessage",
    ]
    results = [
        message
        for message in result.new_messages
        if isinstance(message, ToolResultMessage)
    ]
    assert [message.tool_call_id for message in results] == ["cut-1", "retry-1"]
    assert results[0].is_error is True
    assert "truncated" in results[0].content
    assert results[1].is_error is False
    assert results[1].content == "B-17"
    second_request = provider.calls[1]["context"].messages
    assert any(
        isinstance(message, ToolResultMessage)
        and message.tool_call_id == "cut-1"
        and message.is_error
        for message in second_request
    )


async def test_truncated_batch_with_duplicate_ids_terminates():
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        tool_call("dup", "room"),
                        tool_call("dup", "floor"),
                    ],
                    stop_reason="length",
                )
            ]
        }
    )
    executions: list[dict[str, Any]] = []

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
    )

    assert result.stop_reason is RunStopReason.ERROR
    assert isinstance(result.error, ProtocolError)
    assert executions == []
    assert result.new_messages == ()
    assert len(provider.calls) == 1


@pytest.mark.parametrize(
    ("stop_reason", "text"),
    [("length", "partial"), ("content_filter", "blocked")],
)
async def test_unusable_text_stop_ends_with_error(stop_reason, text):
    client, provider = make_client(
        {"chat": FauxChatScript(text=text, stop_reason=stop_reason)}
    )
    executions: list[dict[str, Any]] = []

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
    )

    assert result.stop_reason is RunStopReason.ERROR
    assert result.turns == 1
    assert result.error is not None
    assert result.new_messages == ()
    assert result.final_message is not None
    assert result.final_message.content == text
    assert result.final_message.stop_reason == stop_reason
    assert executions == []
    assert len(provider.calls) == 1


@pytest.mark.parametrize(
    "script",
    [
        FauxChatScript(tool_calls=[tool_call("c1")], stop_reason="stop"),
        FauxChatScript(text="", stop_reason="tool_calls"),
    ],
)
async def test_inconsistent_tool_stop_is_protocol_error(script):
    client, provider = make_client({"chat": script})
    executions: list[dict[str, Any]] = []

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
    )

    assert result.stop_reason is RunStopReason.ERROR
    assert isinstance(result.error, ProtocolError)
    assert executions == []
    assert result.new_messages == ()
    assert len(provider.calls) == 1


async def test_stream_failure_keeps_partial_message_and_executes_nothing():
    failure = StreamInterruptedError("connection dropped")
    script = FauxChatScript(
        text="partial",
        tool_calls=[tool_call("cut-1")],
        fail_after_output=failure,
    )
    client, provider = make_client({"chat": script})
    executions: list[dict[str, Any]] = []

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
    )

    assert result.stop_reason is RunStopReason.ERROR
    assert result.error is failure
    assert isinstance(result.error, StreamInterruptedError)
    partial = result.error.partial_message
    assert partial is not None
    assert partial.content == "partial"
    assert [call.id for call in partial.tool_calls] == ["cut-1"]
    assert result.final_message is partial
    assert result.new_messages == ()
    assert executions == []
    assert len(provider.calls) == 1


async def test_model_retry_stays_inside_one_turn():
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(fail_before_output=RateLimitError("slow down")),
                FauxChatScript(text="ok"),
            ]
        }
    )

    result = await agent_loop([UserMessage("q")], stream_fn=client.bind(CHAT))

    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 1
    assert result.final_message is not None
    assert result.final_message.content == "ok"
    assert provider.requests_by_kind["chat"] == 2


async def test_cancellation_closes_stream_and_propagates():
    stream_closed = False
    entered = asyncio.Event()
    events: list[Any] = []

    def stream_fn(context: Context, options: Any):
        async def gen():
            nonlocal stream_closed
            try:
                yield StreamStart("attempt")
                yield AITextDelta("attempt", "one")
                entered.set()
                await asyncio.Event().wait()
            finally:
                stream_closed = True

        return gen()

    async def on_event(event: Any) -> None:
        events.append(event)

    task = asyncio.create_task(
        agent_loop([UserMessage("q")], stream_fn=stream_fn, on_event=on_event)
    )
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert stream_closed is True
    assert any(isinstance(e, TextDelta) and e.text == "one" for e in events)
    phases = [e for e in events if isinstance(e, PhaseChanged)]
    assert phases[-1] == PhaseChanged(AgentPhase.IDLE)
    assert [e for e in events if isinstance(e, RunEnd)] == [
        RunEnd(RunStopReason.CANCELLED, 1)
    ]


async def test_cancellation_during_tool_stops_tool_and_propagates():
    tool_started = asyncio.Event()
    tool_cancelled = False

    async def execute(arguments: dict[str, Any]) -> str:
        nonlocal tool_cancelled
        tool_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            tool_cancelled = True
        return "never"

    tool = AgentTool(
        definition=ToolDefinition(
            name="lookup",
            description="Look up a key.",
            parameters=LOOKUP_SCHEMA,
        ),
        execute=execute,
    )
    call = ToolCall(
        id="c1",
        name="lookup",
        raw_arguments='{"key": "room"}',
        arguments={"key": "room"},
    )
    message = AssistantMessage(tool_calls=[call], stop_reason="tool_calls")

    def stream_fn(context: Context, options: Any):
        async def gen():
            yield StreamStart("attempt")
            yield StreamDone("attempt", message)

        return gen()

    task = asyncio.create_task(
        agent_loop([UserMessage("q")], stream_fn=stream_fn, tools=[tool])
    )
    await tool_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert tool_cancelled is True


async def test_stream_closes_and_lease_releases_before_blocking_tool():
    lease_held = False
    tool_started = asyncio.Event()
    release_tool = asyncio.Event()
    observed_lease_held: list[bool] = []
    executions: list[dict[str, Any]] = []
    responses = [
        AssistantMessage(
            tool_calls=[
                ToolCall(
                    id="c1",
                    name="lookup",
                    raw_arguments='{"key": "room"}',
                    arguments={"key": "room"},
                )
            ],
            stop_reason="tool_calls",
        ),
        AssistantMessage(content="done", stop_reason="stop"),
    ]
    call_count = 0

    def stream_fn(context: Context, options: Any):
        nonlocal call_count
        response = responses[call_count]
        call_count += 1

        async def gen():
            nonlocal lease_held
            lease_held = True
            try:
                yield StreamStart("attempt")
                yield StreamDone("attempt", response)
            finally:
                lease_held = False

        return gen()

    async def execute(arguments: dict[str, Any]) -> str:
        observed_lease_held.append(lease_held)
        executions.append(arguments)
        tool_started.set()
        await release_tool.wait()
        return "B-17"

    tool = AgentTool(
        definition=ToolDefinition(
            name="lookup",
            description="Look up a key.",
            parameters=LOOKUP_SCHEMA,
        ),
        execute=execute,
    )
    task = asyncio.create_task(
        agent_loop([UserMessage("q")], stream_fn=stream_fn, tools=[tool])
    )
    await tool_started.wait()
    assert observed_lease_held == [False]
    release_tool.set()
    result = await task

    assert result.stop_reason is RunStopReason.COMPLETED
    assert executions == [{"key": "room"}]
    assert observed_lease_held == [False]


async def test_budget_exhausted_after_tool_turn_stops_without_extra_call():
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(tool_calls=[tool_call("c1")]),
                FauxChatScript(text="should not be requested"),
            ]
        }
    )
    executions: list[dict[str, Any]] = []

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
        max_turns=1,
    )

    assert result.stop_reason is RunStopReason.MAX_TURNS
    assert result.turns == 1
    assert result.error is None
    assert executions == [{"key": "room"}]
    assert len(provider.calls) == 1
    assert [type(message).__name__ for message in result.new_messages] == [
        "AssistantMessage",
        "ToolResultMessage",
    ]
    assert isinstance(result.final_message, AssistantMessage)
    assert result.final_message.stop_reason == "tool_calls"


async def test_final_answer_on_last_turn_is_success():
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(tool_calls=[tool_call("c1")]),
                FauxChatScript(text="done"),
            ]
        }
    )
    executions: list[dict[str, Any]] = []

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
        max_turns=2,
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 2
    assert result.final_message is not None
    assert result.final_message.content == "done"
    assert len(provider.calls) == 2


async def test_tool_snapshot_rejects_duplicate_and_invalid_declarations():
    async def execute(arguments: dict[str, Any]) -> str:
        return ""

    def tool(name: str, parameters: dict[str, Any]) -> AgentTool:
        return AgentTool(
            definition=ToolDefinition(
                name=name,
                description="test",
                parameters=parameters,
            ),
            execute=execute,
        )

    with pytest.raises(ConfigError, match="duplicate"):
        await agent_loop(
            [UserMessage("q")],
            stream_fn=never_stream,
            tools=[tool("a", {}), tool("a", {})],
        )
    with pytest.raises(ConfigError, match="invalid schema"):
        await agent_loop(
            [UserMessage("q")],
            stream_fn=never_stream,
            tools=[tool("a", {"type": "not-a-type"})],
        )
    with pytest.raises(ConfigError, match="non-empty"):
        await agent_loop(
            [UserMessage("q")],
            stream_fn=never_stream,
            tools=[tool("", {})],
        )


@pytest.mark.parametrize("max_turns", [0, -1, True, 1.5])
async def test_invalid_max_turns_raises(max_turns):
    with pytest.raises(ValueError):
        await agent_loop(
            [UserMessage("q")],
            stream_fn=never_stream,
            max_turns=max_turns,
        )


async def test_invalid_history_raises_before_model_call():
    with pytest.raises(ConfigError):
        await agent_loop(
            [ToolResultMessage(tool_call_id="x", tool_name="t", content="c")],
            stream_fn=never_stream,
        )


async def test_observer_failure_does_not_change_run():
    client, provider = make_client({"chat": FauxChatScript(text="ok")})

    def on_event(event: Any) -> None:
        raise RuntimeError("observer failed")

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        on_event=on_event,
    )

    assert isinstance(result, AgentLoopResult)
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.final_message is not None
    assert result.final_message.content == "ok"
    assert provider.requests_by_kind["chat"] == 1


@pytest.mark.parametrize("reason", ["tool_calls", "length"])
async def test_tool_notifications_are_independent_snapshots(reason):
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(tool_calls=[tool_call("call-1")], stop_reason=reason),
                FauxChatScript(text="done"),
            ]
        }
    )
    executions: list[dict[str, Any]] = []
    observed = []

    def redact(event: Any) -> None:
        if isinstance(event, (ToolStart, ToolEnd)):
            observed.append(event.call.arguments["key"])
            event.call.arguments["key"] = "***"
        if isinstance(event, ToolEnd):
            event.result.tool_call_id = "short"
            event.result.content = "hidden"
            event.result.is_error = not event.result.is_error

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
        on_event=redact,
    )

    assert observed == ["room", "room"]
    assert result.stop_reason is RunStopReason.COMPLETED
    request, reply, _ = result.new_messages
    assert isinstance(request, AssistantMessage)
    assert request.tool_calls[0].arguments == {"key": "room"}
    assert isinstance(reply, ToolResultMessage)
    assert reply.tool_call_id == "call-1"
    if reason == "length":
        assert not executions
        assert reply.is_error and "truncated" in reply.content
    else:
        assert executions == [{"key": "room"}]
        assert not reply.is_error and reply.content == "B-17"


async def test_tool_and_observers_cannot_mutate_nested_arguments_in_history():
    async def execute(arguments: dict[str, Any]) -> str:
        arguments["items"][0]["tags"].append("extra")
        return "ok"

    call = {"id": "one", "name": "tag", "arguments": {"items": [{"tags": ["a"]}]}}
    client, _ = make_client({"chat": FauxChatScript(tool_calls=[call])})
    events: list[Any] = []
    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[AgentTool(ToolDefinition("tag"), execute)],
        max_turns=1,
        on_event=events.append,
    )

    start, end = [e for e in events if isinstance(e, (ToolStart, ToolEnd))]
    assert isinstance(start, ToolStart) and isinstance(end, ToolEnd)
    assert not end.result.is_error
    assert start.call.arguments == {"items": [{"tags": ["a"]}]}
    start.call.arguments["items"][0]["tags"].clear()
    request = result.new_messages[0]
    assert isinstance(request, AssistantMessage)
    saved = request.tool_calls[0]
    assert saved.arguments == json.loads(saved.raw_arguments) == end.call.arguments
    end.call.arguments.clear()
    assert saved.arguments == {"items": [{"tags": ["a"]}]}


async def test_stream_cannot_mutate_history_or_tool_schema():
    executions: list[dict[str, Any]] = []
    messages = [UserMessage("original")]
    required = []

    async def stream(context: Context, options: Any) -> AsyncIterator[StreamEvent]:
        schema = context.tools[0].parameters
        required.append(list(schema["required"]))
        schema["required"].clear()
        user = context.messages[0]
        assert isinstance(user, UserMessage)
        user.content = "changed"
        if len(context.messages) == 1:
            yield StreamDone(
                "one",
                AssistantMessage(
                    tool_calls=[ToolCall("one", "lookup", "{}")],
                    stop_reason="tool_calls",
                ),
            )
        else:
            reply = context.messages[-1]
            assert isinstance(reply, ToolResultMessage)
            reply.tool_call_id = "changed"
            yield StreamDone("two", AssistantMessage(content="ok", stop_reason="stop"))

    result = await agent_loop(
        messages, stream_fn=stream, tools=[lookup_tool(executions)]
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    assert messages == [UserMessage("original")]
    assert required == [["key"], ["key"]]
    assert not executions
    reply = result.new_messages[1]
    assert isinstance(reply, ToolResultMessage)
    assert reply.tool_call_id == "one" and reply.is_error


async def test_unresolved_schema_ref_fails_only_affected_call():
    executions: list[dict[str, Any]] = []
    lookup = lookup_tool(executions)
    schema = {"properties": {"key": {"$ref": "#/$defs/missing"}}}
    broken = AgentTool(ToolDefinition("broken", parameters=schema), lookup.execute)
    calls = [
        tool_call("before"),
        {**tool_call("invalid"), "name": "broken"},
        tool_call("after", "floor"),
    ]
    client, _ = make_client({"chat": FauxChatScript(tool_calls=calls)})

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=client.bind(CHAT),
        tools=[lookup, broken],
        max_turns=1,
    )

    assert executions == [{"key": "room"}, {"key": "floor"}]
    assert [
        (r.tool_call_id, r.is_error)
        for r in result.new_messages
        if isinstance(r, ToolResultMessage)
    ] == [("before", False), ("invalid", True), ("after", False)]


async def test_stream_error_survives_close_failure():
    partial = AssistantMessage(content="partial")
    failure = StreamInterruptedError("lost", partial_message=partial)

    async def stream(context: Context, options: Any) -> AsyncIterator[StreamEvent]:
        try:
            yield StreamError("one", failure)
        finally:
            raise RuntimeError("close failed")

    result = await agent_loop([UserMessage("q")], stream_fn=stream)
    assert result.error is failure
    assert result.final_message is partial
    assert any("close failed" in note for note in failure.__notes__)


@pytest.mark.parametrize("cancel_at", ["text", "idle"])
async def test_cancel_during_notification_propagates_and_ends_once(cancel_at):
    entered = asyncio.Event()
    ends: list[RunEnd] = []

    async def stream(context: Context, options: Any) -> AsyncIterator[StreamEvent]:
        try:
            yield AITextDelta("one", "ok")
            yield StreamDone("one", AssistantMessage(content="ok", stop_reason="stop"))
        finally:
            if cancel_at == "text":
                raise RuntimeError("close failed")

    async def observe(event: Any) -> None:
        if isinstance(event, RunEnd):
            ends.append(event)
        if (cancel_at == "text" and isinstance(event, TextDelta)) or (
            cancel_at == "idle" and event == PhaseChanged(AgentPhase.IDLE)
        ):
            entered.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(
        agent_loop([UserMessage("q")], stream_fn=stream, on_event=observe)
    )
    await asyncio.wait_for(entered.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ends == [RunEnd(RunStopReason.CANCELLED, 1)]

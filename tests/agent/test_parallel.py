"""Acceptance tests for parallel tool execution in the Agent Core loop."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import pytest

from agent_core.agent import (
    AgentTool,
    RunEnd,
    RunStopReason,
    ToolEnd,
    ToolStart,
    agent_loop,
)
from agent_core.ai import (
    AssistantMessage,
    Context,
    StreamDone,
    StreamStart,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
)

READ_SCHEMA = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
    "additionalProperties": False,
}
EDIT_SCHEMA = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
    "additionalProperties": False,
}


def make_tool(
    name: str,
    execute: Any,
    *,
    concurrency_safe: bool = False,
    parameters: dict[str, Any] | None = None,
) -> AgentTool:
    """Build a test tool with an explicit concurrency declaration."""
    return AgentTool(
        definition=ToolDefinition(
            name=name,
            description=f"{name} test tool.",
            parameters=parameters if parameters is not None else READ_SCHEMA,
        ),
        execute=execute,
        concurrency_safe=concurrency_safe,
    )


def read_call(call_id: str, path: str) -> ToolCall:
    """Build a read tool call with the given id and path."""
    return ToolCall(
        id=call_id,
        name="read",
        raw_arguments=f'{{"path": {path!r}}}',
        arguments={"path": path},
    )


def edit_call(call_id: str, path: str) -> ToolCall:
    """Build an edit tool call with the given id and path."""
    return ToolCall(
        id=call_id,
        name="edit",
        raw_arguments=f'{{"path": {path!r}}}',
        arguments={"path": path},
    )


def scripted_stream(responses: list[AssistantMessage]):
    """Return a stream_fn yielding the scripted responses one per call."""
    state = {"index": 0}

    def stream_fn(context: Context, options: Any) -> AsyncIterator[Any]:
        if state["index"] >= len(responses):
            raise AssertionError("stream requested more responses than scripted")
        response = responses[state["index"]]
        state["index"] += 1

        async def gen() -> AsyncIterator[Any]:
            yield StreamStart("attempt")
            yield StreamDone("attempt", response)

        return gen()

    return stream_fn


def tool_batch(*calls: ToolCall) -> AssistantMessage:
    """Build an assistant message requesting one tool batch."""
    return AssistantMessage(tool_calls=list(calls), stop_reason="tool_calls")


def final_answer(text: str = "done") -> AssistantMessage:
    """Build the terminal assistant message."""
    return AssistantMessage(content=text, stop_reason="stop")


def never_stream(context: Context, options: Any) -> AsyncIterator[Any]:
    raise AssertionError("stream should not be requested")


async def test_safe_calls_overlap_and_respect_concurrency_limit():
    active = 0
    max_active = 0

    async def execute(arguments: dict[str, Any]) -> str:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.05)
        active -= 1
        return f"content:{arguments['path']}"

    tool = make_tool("read", execute, concurrency_safe=True)
    calls = [read_call(f"c{i}", f"p{i}") for i in range(3)]
    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=scripted_stream([tool_batch(*calls), final_answer()]),
        tools=[tool],
        max_tool_concurrency=2,
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    # Three safe calls with limit 2 must overlap but never exceed the limit.
    assert max_active == 2
    results = [
        message
        for message in result.new_messages
        if isinstance(message, ToolResultMessage)
    ]
    assert [message.tool_call_id for message in results] == ["c0", "c1", "c2"]
    assert [message.content for message in results] == [
        "content:p0",
        "content:p1",
        "content:p2",
    ]


async def test_mixed_batch_groups_and_backfills_in_request_order():
    a_started = asyncio.Event()
    b_done = asyncio.Event()
    running: set[str] = set()
    completion_order: list[str] = []
    observations: dict[str, Any] = {}

    async def read_execute(arguments: dict[str, Any]) -> str:
        path = arguments["path"]
        running.add(path)
        try:
            if path == "A":
                a_started.set()
                # Force B to finish before A.
                await b_done.wait()
            elif path == "B":
                await asyncio.sleep(0.01)
                b_done.set()
            elif path == "C":
                observations["c_start_running"] = set(running)
        finally:
            running.discard(path)
            completion_order.append(path)
        return f"content:{path}"

    async def edit_execute(arguments: dict[str, Any]) -> str:
        observations["edit_start_running"] = set(running)
        await asyncio.sleep(0.01)
        completion_order.append("edit")
        return "edited"

    read_tool = make_tool("read", read_execute, concurrency_safe=True)
    edit_tool = make_tool("edit", edit_execute, parameters=EDIT_SCHEMA)
    calls = [
        read_call("A", "A"),
        read_call("B", "B"),
        edit_call("edit-1", "A"),
        read_call("C", "C"),
    ]
    events: list[Any] = []

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=scripted_stream([tool_batch(*calls), final_answer()]),
        tools=[read_tool, edit_tool],
        on_event=events.append,
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    # Results are backfilled in the original request order.
    results = [
        message
        for message in result.new_messages
        if isinstance(message, ToolResultMessage)
    ]
    assert [message.tool_call_id for message in results] == ["A", "B", "edit-1", "C"]
    assert [message.content for message in results] == [
        "content:A",
        "content:B",
        "edited",
        "content:C",
    ]
    # B finished before A, edit waited for both, C waited for edit.
    assert completion_order == ["B", "A", "edit", "C"]
    assert observations["edit_start_running"] == set()
    # C starts only after edit finished; only C itself is running at its start.
    assert observations["c_start_running"] == {"C"}

    starts = [event for event in events if isinstance(event, ToolStart)]
    ends = [event for event in events if isinstance(event, ToolEnd)]
    assert len(starts) == 4
    assert {event.call.id for event in starts} == {"A", "B", "edit-1", "C"}
    assert [event.call.id for event in ends] == ["B", "A", "edit-1", "C"]
    assert len([event for event in events if isinstance(event, RunEnd)]) == 1

    # History keeps the assistant request followed by the whole batch.
    kinds = [type(message).__name__ for message in result.new_messages]
    assert kinds == [
        "AssistantMessage",
        "ToolResultMessage",
        "ToolResultMessage",
        "ToolResultMessage",
        "ToolResultMessage",
        "AssistantMessage",
    ]
    request = result.new_messages[0]
    assert isinstance(request, AssistantMessage)
    assert [call.id for call in request.tool_calls] == ["A", "B", "edit-1", "C"]


async def test_single_failure_in_safe_group_keeps_other_results():
    async def execute(arguments: dict[str, Any]) -> str:
        path = arguments["path"]
        if path == "boom":
            raise RuntimeError("read backend failed")
        return f"content:{path}"

    tool = make_tool("read", execute, concurrency_safe=True)
    calls = [
        read_call("ok-1", "good"),
        ToolCall(
            id="bad-1",
            name="read",
            raw_arguments='{"path": 1}',
            arguments={"path": 1},
        ),
        read_call("fail-1", "boom"),
        read_call("ok-2", "tail"),
    ]

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=scripted_stream([tool_batch(*calls), final_answer()]),
        tools=[tool],
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    results = [
        message
        for message in result.new_messages
        if isinstance(message, ToolResultMessage)
    ]
    assert [message.tool_call_id for message in results] == [
        "ok-1",
        "bad-1",
        "fail-1",
        "ok-2",
    ]
    assert [message.is_error for message in results] == [False, True, True, False]
    assert results[0].content == "content:good"
    assert "Invalid arguments" in results[1].content
    assert "read backend failed" in results[2].content
    assert results[3].content == "content:tail"


async def test_cancellation_during_safe_group_stops_later_groups():
    a_started = asyncio.Event()
    b_started = asyncio.Event()
    started: list[str] = []
    cleaned: list[str] = []
    events: list[Any] = []

    async def read_execute(arguments: dict[str, Any]) -> str:
        path = arguments["path"]
        started.append(path)
        try:
            if path == "A":
                a_started.set()
            elif path == "B":
                b_started.set()
            await asyncio.Event().wait()
        finally:
            cleaned.append(path)
        return "never"

    async def edit_execute(arguments: dict[str, Any]) -> str:
        started.append("edit")
        return "never"

    read_tool = make_tool("read", read_execute, concurrency_safe=True)
    edit_tool = make_tool("edit", edit_execute, parameters=EDIT_SCHEMA)
    calls = [
        read_call("A", "A"),
        read_call("B", "B"),
        edit_call("edit-1", "A"),
        read_call("C", "C"),
    ]

    task = asyncio.create_task(
        agent_loop(
            [UserMessage("q")],
            stream_fn=scripted_stream([tool_batch(*calls), final_answer()]),
            tools=[read_tool, edit_tool],
            max_tool_concurrency=2,
            on_event=events.append,
        )
    )
    await asyncio.wait_for(a_started.wait(), timeout=2)
    await asyncio.wait_for(b_started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Both started reads were cancelled and cleaned; later groups never ran.
    assert sorted(cleaned) == ["A", "B"]
    assert sorted(started) == ["A", "B"]
    assert len([event for event in events if isinstance(event, RunEnd)]) == 1
    assert events[-1] == RunEnd(RunStopReason.CANCELLED, 1)
    starts = [event for event in events if isinstance(event, ToolStart)]
    assert {event.call.id for event in starts} == {"A", "B"}
    # No leftover tasks from the cancelled group.
    await asyncio.sleep(0)
    leftover = [
        task_item
        for task_item in asyncio.all_tasks()
        if task_item is not asyncio.current_task()
    ]
    assert not leftover


async def test_cancellation_during_exclusive_call_cleans_up():
    edit_started = asyncio.Event()
    cleaned = False
    events: list[Any] = []

    async def read_execute(arguments: dict[str, Any]) -> str:
        return f"content:{arguments['path']}"

    async def edit_execute(arguments: dict[str, Any]) -> str:
        nonlocal cleaned
        edit_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned = True
        return "never"

    read_tool = make_tool("read", read_execute, concurrency_safe=True)
    edit_tool = make_tool("edit", edit_execute, parameters=EDIT_SCHEMA)
    calls = [read_call("A", "A"), edit_call("edit-1", "A")]

    task = asyncio.create_task(
        agent_loop(
            [UserMessage("q")],
            stream_fn=scripted_stream([tool_batch(*calls), final_answer()]),
            tools=[read_tool, edit_tool],
            on_event=events.append,
        )
    )
    await asyncio.wait_for(edit_started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert cleaned is True
    assert [event for event in events if isinstance(event, RunEnd)] == [
        RunEnd(RunStopReason.CANCELLED, 1)
    ]
    await asyncio.sleep(0)
    leftover = [
        task_item
        for task_item in asyncio.all_tasks()
        if task_item is not asyncio.current_task()
    ]
    assert not leftover


async def test_concurrency_safe_defaults_to_exclusive():
    async def execute(arguments: dict[str, Any]) -> str:
        return "ok"

    default_tool = AgentTool(
        definition=ToolDefinition(
            name="read",
            description="read test tool.",
            parameters=READ_SCHEMA,
        ),
        execute=execute,
    )
    assert default_tool.concurrency_safe is False

    active = 0
    max_active = 0

    async def tracking_execute(arguments: dict[str, Any]) -> str:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.05)
        active -= 1
        return "ok"

    tracking_tool = AgentTool(
        definition=ToolDefinition(
            name="read",
            description="read test tool.",
            parameters=READ_SCHEMA,
        ),
        execute=tracking_execute,
    )
    assert tracking_tool.concurrency_safe is False
    calls = [read_call("c0", "p0"), read_call("c1", "p1")]

    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=scripted_stream([tool_batch(*calls), final_answer()]),
        tools=[tracking_tool],
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    # Without the declaration the calls stay serial.
    assert max_active == 1


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
async def test_invalid_max_tool_concurrency_raises(value):
    with pytest.raises(ValueError):
        await agent_loop(
            [UserMessage("q")],
            stream_fn=never_stream,
            max_tool_concurrency=value,
        )


async def test_cancelled_child_stops_batch_before_pending_and_exclusive_calls():
    started: list[str] = []
    events: list[Any] = []
    peer_started = asyncio.Event()
    peer_finished = asyncio.Event()

    async def execute(arguments: dict[str, Any]) -> str:
        path = arguments["path"]
        started.append(path)
        if path == "cancelled":
            await peer_started.wait()
            operation = asyncio.get_running_loop().create_future()
            operation.cancel()
            await operation
        if path == "peer":
            peer_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                peer_finished.set()
        return "unexpected"

    batch = tool_batch(
        read_call("a", "cancelled"),
        read_call("b", "peer"),
        read_call("c", "pending"),
        edit_call("d", "exclusive"),
    )
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(
            agent_loop(
                [UserMessage("q")],
                stream_fn=scripted_stream([batch]),
                tools=[
                    make_tool("read", execute, concurrency_safe=True),
                    make_tool("edit", execute),
                ],
                max_tool_concurrency=2,
                on_event=events.append,
            ),
            timeout=2,
        )
    assert started == ["cancelled", "peer"]
    assert peer_finished.is_set()
    assert [e for e in events if isinstance(e, RunEnd)] == [
        RunEnd(RunStopReason.CANCELLED, 1)
    ]


@pytest.mark.parametrize("value", [0, -1, True, float("inf"), float("nan")])
async def test_invalid_tool_timeout(value):
    with pytest.raises(ValueError, match="tool_timeout_s"):
        await agent_loop(
            [UserMessage("ask")], stream_fn=never_stream, tool_timeout_s=value
        )


async def test_timeout_returns_one_error_and_keeps_successful_sibling():
    cleaned = asyncio.Event()

    async def execute(args):
        if args["path"] == "slow":
            try:
                await asyncio.Event().wait()
            finally:
                cleaned.set()
        return "ok"

    batch = tool_batch(read_call("first", "slow"), read_call("second", "fast"))
    result = await agent_loop(
        [UserMessage("ask")],
        stream_fn=scripted_stream([batch, final_answer()]),
        tools=[make_tool("read", execute, concurrency_safe=True)],
        tool_timeout_s=0.02,
    )
    assert cleaned.is_set()
    assert result.stop_reason is RunStopReason.COMPLETED
    results = [m for m in result.new_messages if isinstance(m, ToolResultMessage)]
    assert [(m.tool_call_id, m.is_error) for m in results] == [
        ("first", True),
        ("second", False),
    ]
    assert "timed out" in results[0].content
    assert results[1].content == "ok"


async def test_bash_override_can_extend_the_loop_timeout(tmp_path):
    from kvagent.tools.coding.bash import create_bash_tool

    tool = create_bash_tool(tmp_path)
    batch = tool_batch(
        ToolCall(
            id="short", name="bash", arguments={"command": "sleep 3"}, raw_arguments=""
        ),
        ToolCall(
            id="long",
            name="bash",
            arguments={"command": "sleep 0.12 && echo done", "timeout": 2},
            raw_arguments="",
        ),
    )
    result = await agent_loop(
        [UserMessage("ask")],
        stream_fn=scripted_stream([batch, final_answer()]),
        tools=[tool],
        tool_definitions=[tool.definition],
        tool_timeout_s=0.06,
    )
    results = [m for m in result.new_messages if isinstance(m, ToolResultMessage)]
    assert results[0].is_error and "timed out" in results[0].content
    assert not results[1].is_error and "done" in results[1].content

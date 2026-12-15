"""Real local-model acceptance for workspace read and grep tools.

These tests require the local Chat service from ``examples/models.yaml``. They
fail rather than skip when the model answers without calling a tool, because a
guessed answer does not prove the tool loop works.
"""

from __future__ import annotations

import copy
import secrets
import shutil

import pytest

from agent_core.agent import (
    RunEnd,
    RunStopReason,
    TextDelta,
    ToolEnd,
    ToolStart,
    agent_loop,
)
from agent_core.ai import (
    AssistantMessage,
    Context,
    ModelRef,
    ToolResultMessage,
    UserMessage,
)
from agent_core.ai.utils.serialize import validate_history
from examples.minimal_agent import build_system_prompt
from kvagent.tools.coding.grep import create_grep_tool
from kvagent.tools.coding.read import create_read_tool

pytestmark = pytest.mark.integration

FAST = ModelRef("local-chat", "fast")


def recording_stream(client, ref: ModelRef):
    """Wrap a bound model so every request context is copied and recorded."""
    bound = client.bind(ref)
    requests: list[Context] = []

    def stream_fn(context: Context, options):
        requests.append(copy.deepcopy(context))
        return bound(context, options)

    return stream_fn, requests


async def test_local_model_reads_workspace_file(client, require, tmp_path):
    require("chat")
    room = "ROOM-" + secrets.token_hex(4).upper()
    (tmp_path / "meeting.txt").write_text(
        f"Meeting notes\nRoom assigned: {room}\nContact: Lin\n", encoding="utf-8"
    )
    tools = [create_read_tool(tmp_path)]
    system = build_system_prompt(tools, preset="readonly", workspace=tmp_path)
    stream_fn, requests = recording_stream(client, FAST)
    events = []

    result = await agent_loop(
        [
            UserMessage(
                "Read the file meeting.txt in the workspace and tell me the room "
                "number assigned in it. Answer with the room number only."
            )
        ],
        stream_fn=stream_fn,
        tools=tools,
        system=system,
        max_turns=6,
        on_event=events.append,
    )

    starts = [event for event in events if isinstance(event, ToolStart)]
    ends = [event for event in events if isinstance(event, ToolEnd)]
    assert any(event.call.name == "read" for event in starts), (
        "the local model did not call read; this is not an acceptance pass"
    )
    assert any(
        event.call.name == "read"
        and event.result.tool_call_id == event.call.id
        and not event.result.is_error
        and room in event.result.content
        for event in ends
    )
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.error is None
    assert result.final_message is not None
    assert room in result.final_message.content

    assert len(requests) == result.turns
    assert len(requests) >= 2
    first, second = requests[0], requests[1]
    assert [tool.name for tool in first.tools] == ["read"]
    assert second.system == first.system
    assert second.tools == first.tools
    validate_history(second.messages)
    request_message = next(
        message
        for message in second.messages
        if isinstance(message, AssistantMessage) and message.tool_calls
    )
    tool_results = [
        message for message in second.messages if isinstance(message, ToolResultMessage)
    ]
    call_ids = [call.id for call in request_message.tool_calls]
    assert call_ids == [result_message.tool_call_id for result_message in tool_results]
    assert any(
        room in result_message.content and not result_message.is_error
        for result_message in tool_results
    )
    final_request = requests[-1]
    validate_history(final_request.messages)

    run_ends = [event for event in events if isinstance(event, RunEnd)]
    assert run_ends == [RunEnd(RunStopReason.COMPLETED, result.turns)]
    visible = "".join(event.text for event in events if isinstance(event, TextDelta))
    assert room in visible


async def test_local_model_greps_then_reads_by_line(client, require, tmp_path):
    require("chat")
    rg = shutil.which("rg")
    if rg is None:
        pytest.skip("ripgrep is not installed; real grep acceptance was not executed")

    beacon = "BEACON-" + secrets.token_hex(4).upper()
    target = tmp_path / "src" / "modules" / "beacon.py"
    target.parent.mkdir(parents=True)
    padding = [f"# filler line {index}" for index in range(1, 2101)]
    lines = [
        *padding,
        "",
        "def locate_beacon():",
        '    """Return the beacon code for this run."""',
        '    corridor = "east"',
        f'    beacon_code = "{beacon}"',
        "    return beacon_code",
        "",
        "def unrelated_helper():",
        '    return "nothing"',
    ]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    definition_line = len(padding) + 2

    tools = [create_grep_tool(tmp_path, rg_path=rg), create_read_tool(tmp_path)]
    system = build_system_prompt(tools, preset="readonly", workspace=tmp_path)
    stream_fn, requests = recording_stream(client, FAST)
    events = []

    result = await agent_loop(
        [
            UserMessage(
                "Use the tools to locate the definition of the symbol "
                "locate_beacon in the workspace, then read around the reported "
                "line to find the random beacon code defined there. Answer with "
                "the beacon code only."
            )
        ],
        stream_fn=stream_fn,
        tools=tools,
        system=system,
        max_turns=8,
        on_event=events.append,
    )

    starts = [event for event in events if isinstance(event, ToolStart)]
    ends = [event for event in events if isinstance(event, ToolEnd)]
    names = [event.call.name for event in starts]
    assert "grep" in names, f"the local model did not call grep; calls={names}"
    assert "read" in names, f"the local model did not call read; calls={names}"
    grep_index = names.index("grep")
    read_indices = [i for i, name in enumerate(names) if name == "read"]
    assert any(index > grep_index for index in read_indices)
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.final_message is not None
    assert beacon in result.final_message.content

    grep_end = next(
        event
        for event in ends
        if event.call.name == "grep" and not event.result.is_error
    )
    assert "src/modules/beacon.py" in grep_end.result.content
    assert str(definition_line) in grep_end.result.content
    assert beacon not in grep_end.result.content

    secret_reads = [
        event
        for event in ends
        if event.call.name == "read"
        and not event.result.is_error
        and beacon in event.result.content
    ]
    assert secret_reads, "no read result contained the beacon code"
    assert any(
        str(event.call.arguments.get("path", "")).endswith("beacon.py")
        for event in secret_reads
    )
    assert any(
        isinstance(event.call.arguments.get("offset"), int)
        and event.call.arguments["offset"] > 1
        for event in secret_reads
    ), "the model did not read at the line reported by grep"

    assert len(requests) == result.turns
    final_request = requests[-1]
    validate_history(final_request.messages)
    for request in requests:
        assert [tool.name for tool in request.tools] == ["grep", "read"]
    tool_results = [
        message
        for message in final_request.messages
        if isinstance(message, ToolResultMessage)
    ]
    assert any(
        message.tool_name == "read" and beacon in message.content
        for message in tool_results
    )
    assert any(message.tool_name == "grep" for message in tool_results)
    assert len([event for event in events if isinstance(event, RunEnd)]) == 1

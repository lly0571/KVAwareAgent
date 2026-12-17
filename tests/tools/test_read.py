"""Acceptance tests for the workspace-bound read tool."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import pytest

from agent_core.agent import AgentTool, RunStopReason, agent_loop
from agent_core.ai import (
    AIClient,
    AssistantMessage,
    ModelCatalog,
    ModelRef,
    ToolResultMessage,
    UserMessage,
)
from agent_core.ai.images import image_processing_available
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider
from kvagent.tools import _file_pages
from kvagent.tools.coding._workspace import WorkspacePathError
from kvagent.tools.coding.read import (
    PROMPT_GUIDELINES,
    PROMPT_SNIPPET,
    create_read_tool,
)

CATALOG = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {"chat": {"model": "faux-chat-1", "api": "faux-chat"}},
        }
    }
}
CHAT = ModelRef("faux", "chat")


async def _no_sleep(_seconds: float) -> None:
    pass


async def _call(tool: AgentTool, arguments: dict[str, Any]) -> str:
    result = await tool.execute(arguments)
    assert isinstance(result, str)
    return result


def make_client(scripts: dict[str, Any]):
    provider = FauxProvider(scripts=scripts, sleep=_no_sleep)
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    return client, provider


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    root = tmp_path / "ws"
    root.mkdir()
    return root


async def test_reads_whole_file_without_notice(workspace: Path):
    (workspace / "f.txt").write_text("alpha\nbeta\ngamma", encoding="utf-8")
    tool = create_read_tool(workspace)
    result = await tool.execute({"path": "f.txt"})
    assert result == "alpha\nbeta\ngamma"


async def test_empty_file_returns_explicit_text(workspace: Path):
    (workspace / "empty.txt").write_text("", encoding="utf-8")
    tool = create_read_tool(workspace)
    assert await tool.execute({"path": "empty.txt"}) == "[File is empty.]"


async def test_trailing_newline_yields_final_empty_line(workspace: Path):
    (workspace / "f.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    tool = create_read_tool(workspace)
    # split("\n") semantics: "alpha\nbeta\n" has three lines, the last empty.
    assert await tool.execute({"path": "f.txt"}) == "alpha\nbeta\n"


async def test_offset_and_limit_with_more_lines_notice(workspace: Path):
    (workspace / "f.txt").write_text("a\nb\nc\nd", encoding="utf-8")
    tool = create_read_tool(workspace)
    result = await tool.execute({"path": "f.txt", "offset": 2, "limit": 2})
    assert result == "b\nc\n\n[1 more lines in file. Use offset=4 to continue.]"
    tail = await tool.execute({"path": "f.txt", "offset": 4})
    assert tail == "d"


async def test_offset_beyond_end_of_file_reports_true_total(workspace: Path):
    (workspace / "f.txt").write_text("a\nb\nc\n", encoding="utf-8")
    tool = create_read_tool(workspace)
    with pytest.raises(
        ValueError, match=r"Offset 5 is beyond end of file \(4 lines total\)"
    ):
        await tool.execute({"path": "f.txt", "offset": 5})


async def test_line_limit_truncates_at_two_thousand_lines(workspace: Path):
    lines = [f"line {index:05d}" for index in range(2500)]
    (workspace / "big.txt").write_text("\n".join(lines), encoding="utf-8")
    tool = create_read_tool(workspace)
    result = await _call(tool, {"path": "big.txt"})
    content, _, notice = result.partition("\n\n")
    assert len(content.split("\n")) == 2000
    assert notice == ("[Showing lines 1-2000 of 2500. Use offset=2001 to continue.]")


async def test_byte_limit_truncates_at_fifty_kib_on_line_boundary(workspace: Path):
    # Each line is 100 ASCII bytes; 100 + 101*(n-1) <= 51200 fits 506 lines.
    lines = ["x" * 100 for _ in range(600)]
    (workspace / "wide.txt").write_text("\n".join(lines), encoding="utf-8")
    tool = create_read_tool(workspace)
    result = await _call(tool, {"path": "wide.txt"})
    content, _, notice = result.partition("\n\n")
    shown = content.split("\n")
    assert len(shown) == 506
    assert all(line == "x" * 100 for line in shown)
    assert len(content.encode("utf-8")) <= 50 * 1024
    assert notice == (
        "[Showing lines 1-506 of 600 (51200-byte limit). Use offset=507 to continue.]"
    )


async def test_multibyte_lines_never_split_mid_character(workspace: Path):
    lines = ["中" * 50 for _ in range(400)]  # 150 UTF-8 bytes per line
    (workspace / "cjk.txt").write_text("\n".join(lines), encoding="utf-8")
    tool = create_read_tool(workspace)
    result = await _call(tool, {"path": "cjk.txt"})
    content, _, notice = result.partition("\n\n")
    shown = content.split("\n")
    assert all(line == "中" * 50 for line in shown)
    assert len(shown) == 339
    assert len(content.encode("utf-8")) <= 50 * 1024
    assert "(51200-byte limit)" in notice
    assert "Use offset=340 to continue." in notice


async def test_first_line_over_byte_limit_avoids_repeat_hint(workspace: Path):
    (workspace / "long.txt").write_text("y" * 60000, encoding="utf-8")
    tool = create_read_tool(workspace)
    result = await _call(tool, {"path": "long.txt"})
    assert result.startswith("[Line 1 is 58.6KB, exceeds the 50.0KB limit.")
    assert "offset=" not in result


async def test_invalid_utf8_reports_clear_error(workspace: Path):
    (workspace / "bad.txt").write_bytes(b"hello \xff\xfe world\n")
    tool = create_read_tool(workspace)
    with pytest.raises(ValueError, match="not valid UTF-8"):
        await tool.execute({"path": "bad.txt"})


async def test_path_traversal_is_rejected(workspace: Path, tmp_path: Path):
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret", encoding="utf-8")
    tool = create_read_tool(workspace)
    with pytest.raises(WorkspacePathError, match="outside the workspace"):
        await tool.execute({"path": "../secret.txt"})


async def test_absolute_path_outside_workspace_is_rejected(tmp_path: Path):
    outside = tmp_path / "outside.txt"
    outside.write_text("nope", encoding="utf-8")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    tool = create_read_tool(workspace)
    with pytest.raises(WorkspacePathError, match="outside the workspace"):
        await tool.execute({"path": str(outside)})


async def test_symlink_escaping_workspace_is_rejected(workspace: Path, tmp_path: Path):
    outside = tmp_path / "outside.txt"
    outside.write_text("nope", encoding="utf-8")
    (workspace / "link.txt").symlink_to(outside)
    tool = create_read_tool(workspace)
    with pytest.raises(WorkspacePathError, match="outside the workspace"):
        await tool.execute({"path": "link.txt"})


async def test_symlink_inside_workspace_is_allowed(workspace: Path):
    (workspace / "real.txt").write_text("inside", encoding="utf-8")
    (workspace / "link.txt").symlink_to(workspace / "real.txt")
    tool = create_read_tool(workspace)
    assert await tool.execute({"path": "link.txt"}) == "inside"


async def test_directory_and_missing_file_report_clear_errors(workspace: Path):
    (workspace / "sub").mkdir()
    tool = create_read_tool(workspace)
    with pytest.raises(WorkspacePathError, match="Not a regular file"):
        await tool.execute({"path": "sub"})
    with pytest.raises(WorkspacePathError, match="File not found"):
        await tool.execute({"path": "missing.txt"})


async def test_empty_or_blank_path_is_rejected(workspace: Path):
    (workspace / "f.txt").write_text("x", encoding="utf-8")
    tool = create_read_tool(workspace)
    for bad in ("", "   ", None, 5):
        with pytest.raises(WorkspacePathError, match="non-empty string"):
            await tool.execute({"path": bad})


async def test_invalid_offset_and_limit_are_rejected(workspace: Path):
    (workspace / "f.txt").write_text("x\n", encoding="utf-8")
    tool = create_read_tool(workspace)
    with pytest.raises(ValueError, match="offset must be a positive integer"):
        await tool.execute({"path": "f.txt", "offset": 0})
    with pytest.raises(ValueError, match="offset must be a positive integer"):
        await tool.execute({"path": "f.txt", "offset": -3})
    with pytest.raises(ValueError, match="limit must be a positive integer"):
        await tool.execute({"path": "f.txt", "limit": 0})


async def test_cancelled_read_closes_file_handle(workspace: Path, monkeypatch):
    monkeypatch.setattr(_file_pages, "CHUNK_SIZE", 64)
    big = workspace / "huge.txt"
    big.write_bytes(b"a\n" * (5 * 1024 * 1024))  # 10 MB, 5M lines

    class CancellingEvent(threading.Event):
        """Cancel deterministically after a few chunk checks.

        A wall-clock timer can be starved by a busy CPU, making this
        cancellation assertion flaky without changing read behavior.
        """

        def __init__(self, checks: int) -> None:
            super().__init__()
            self.checks = 0
            self._cancel_after = checks

        def is_set(self) -> bool:
            self.checks += 1
            return self.checks >= self._cancel_after

    cancel = CancellingEvent(3)
    done = threading.Event()
    page = _file_pages.read_file_page_sync(big, 1, None, cancel, done)
    assert page is None
    assert cancel.checks == 3
    # The worker exited its ``with`` block, so the handle is closed.
    assert done.is_set()


async def test_cancelled_execute_propagates_cancellation(workspace: Path, monkeypatch):
    monkeypatch.setattr(_file_pages, "CHUNK_SIZE", 64)
    big = workspace / "huge.txt"
    big.write_bytes(b"a\n" * (5 * 1024 * 1024))
    tool = create_read_tool(workspace)
    task = asyncio.create_task(_call(tool, {"path": "huge.txt"}))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_faux_loop_corrects_missing_path_and_backfills_by_id(workspace: Path):
    (workspace / "meeting.txt").write_text("Room: B-42\n", encoding="utf-8")
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "read",
                            "arguments": {"path": "missing.txt"},
                        }
                    ]
                ),
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-2",
                            "name": "read",
                            "arguments": {"path": "meeting.txt"},
                        }
                    ]
                ),
                FauxChatScript(text="The room is B-42."),
            ]
        }
    )
    tool = create_read_tool(workspace)
    result = await agent_loop(
        [UserMessage("Which room?")],
        stream_fn=client.bind(CHAT),
        tools=[tool],
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 3
    kinds = [type(message).__name__ for message in result.new_messages]
    assert kinds == [
        "AssistantMessage",
        "ToolResultMessage",
        "AssistantMessage",
        "ToolResultMessage",
        "AssistantMessage",
    ]
    first_error = result.new_messages[1]
    second_result = result.new_messages[3]
    assert isinstance(first_error, ToolResultMessage)
    assert isinstance(second_result, ToolResultMessage)
    assert first_error.tool_call_id == "call-1"
    assert first_error.is_error is True
    assert "File not found" in first_error.content
    assert second_result.tool_call_id == "call-2"
    assert second_result.is_error is False
    assert "Room: B-42" in second_result.content

    second_request = provider.calls[1]["context"]
    assert [
        (message.tool_call_id, message.is_error)
        for message in second_request.messages
        if isinstance(message, ToolResultMessage)
    ] == [("call-1", True)]
    third_request = provider.calls[2]["context"]
    assert [
        (message.tool_call_id, message.is_error)
        for message in third_request.messages
        if isinstance(message, ToolResultMessage)
    ] == [("call-1", True), ("call-2", False)]
    assert isinstance(result.final_message, AssistantMessage)
    assert result.final_message.content == "The room is B-42."


async def test_tool_definition_snapshot_matches_pi_spelling(workspace: Path):
    tool = create_read_tool(workspace)
    definition = tool.definition
    assert definition.name == "read"
    assert "2000 lines" in definition.description
    assert "50KB" in definition.description
    if image_processing_available():
        assert "image" in definition.description.lower()
        assert "offset and limit apply only to text" in definition.description.lower()
    else:
        assert "image" not in definition.description.lower()
    text_only = create_read_tool(workspace, supports_images=False)
    assert "image" not in text_only.definition.description.lower()
    parameters = definition.parameters
    assert parameters["required"] == ["path"]
    assert parameters["additionalProperties"] is False
    properties = parameters["properties"]
    assert set(properties) == {"path", "offset", "limit"}
    assert properties["path"]["type"] == "string"
    assert properties["path"]["description"] == (
        "Path to the file to read (relative or absolute)"
    )
    assert properties["offset"]["type"] == "integer"
    assert properties["offset"]["minimum"] == 1
    assert properties["limit"]["type"] == "integer"
    assert properties["limit"]["minimum"] == 1

    # The snapshot the model actually receives must equal the declaration.
    client, provider = make_client({"chat": FauxChatScript(text="ok")})
    await agent_loop(
        [UserMessage("hi")],
        stream_fn=client.bind(CHAT),
        tools=[tool],
    )
    sent = provider.calls[0]["context"].tools[0]
    assert sent.name == definition.name
    assert sent.description == definition.description
    assert sent.parameters == parameters
    assert PROMPT_SNIPPET == "Read file contents"
    assert any("instead of cat or sed" in line for line in PROMPT_GUIDELINES)

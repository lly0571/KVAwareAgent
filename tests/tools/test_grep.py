"""Acceptance tests for the workspace-bound ripgrep grep tool."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from agent_core.agent import AgentTool, RunStopReason, agent_loop
from agent_core.ai import (
    AIClient,
    InputContent,
    ModelCatalog,
    ModelRef,
    ToolResultMessage,
    UserMessage,
)
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider
from kvagent.tools.coding._workspace import WorkspacePathError
from kvagent.tools.coding.grep import (
    GREP_MAX_LINE_LENGTH,
    PROMPT_GUIDELINES,
    PROMPT_SNIPPET,
    RIPGREP_MISSING_MESSAGE,
    _GrepCollector,
    create_grep_tool,
    find_ripgrep,
)
from kvagent.tools.coding.read import create_read_tool

CATALOG = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {"chat": {"model": "faux-chat-1", "api": "faux-chat"}},
        }
    }
}
CHAT = ModelRef("faux", "chat")

RG_PATH = find_ripgrep()
requires_rg = pytest.mark.skipif(
    RG_PATH is None, reason="ripgrep (rg) is not installed"
)
requires_git = pytest.mark.skipif(
    shutil.which("git") is None, reason="git is not installed"
)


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


def make_collector(**overrides: Any) -> _GrepCollector:
    kwargs: dict[str, Any] = {
        "match_limit": 100,
        "context": 0,
        "max_bytes": 50 * 1024,
        "format_path": lambda path: path.removeprefix("./"),
    }
    kwargs.update(overrides)
    return _GrepCollector(**kwargs)


def match_event(path: str, line_number: int, text: str) -> bytes:
    return json.dumps(
        {
            "type": "match",
            "data": {
                "path": {"text": path},
                "lines": {"text": text},
                "line_number": line_number,
            },
        }
    ).encode()


def context_event(path: str, line_number: int, text: str) -> bytes:
    return json.dumps(
        {
            "type": "context",
            "data": {
                "path": {"text": path},
                "lines": {"text": text},
                "line_number": line_number,
            },
        }
    ).encode()


# ---------------------------------------------------------------------------
# Fixed --json output parsing (no ripgrep binary needed)
# ---------------------------------------------------------------------------


def test_collector_parses_match_and_context_events():
    collector = make_collector()
    collector.feed(b'{"type":"begin","data":{"path":{"text":"./a.txt"}}}')
    collector.feed(match_event("./a.txt", 1, "hello world\n"))
    collector.feed(context_event("./a.txt", 2, "after\n"))
    collector.feed(b'{"type":"end","data":{"path":{"text":"./a.txt"}}}')
    collector.feed(b'{"type":"summary","data":{}}')
    collector.feed(b"not json at all")
    collector.feed(b"")
    collector.feed(b'{"type":"match","data":{"path":{"text":"./a.txt"}}}')
    assert collector.lines == ["a.txt:1: hello world", "a.txt-2- after"]
    assert collector.match_count == 1
    assert not collector.stop


def test_collector_match_limit_keeps_trailing_context_and_stops():
    collector = make_collector(match_limit=2, context=1)
    collector.feed(match_event("./a.txt", 1, "m1\n"))
    collector.feed(context_event("./a.txt", 2, "c2\n"))
    collector.feed(match_event("./a.txt", 3, "m3\n"))  # reaches the limit
    collector.feed(context_event("./a.txt", 4, "c4\n"))  # trailing context kept
    collector.feed(match_event("./a.txt", 5, "m5\n"))  # proves truncation
    assert collector.match_count == 2
    assert collector.match_limit_reached
    assert collector.stop
    assert collector.lines == [
        "a.txt:1: m1",
        "a.txt-2- c2",
        "a.txt:3: m3",
        "a.txt-4- c4",
    ]


def test_collector_byte_limit_stops_collection():
    collector = make_collector(max_bytes=100)
    for index in range(10):
        collector.feed(match_event("./a.txt", index + 1, "x" * 60 + "\n"))
    assert collector.byte_limit_reached
    assert collector.stop
    # "a.txt:1: " plus 60 chars plus the newline budget fits once only.
    assert len(collector.lines) == 1


def test_collector_truncates_long_lines():
    collector = make_collector()
    collector.feed(match_event("./a.txt", 1, "z" * 600 + "\n"))
    assert collector.lines_truncated
    assert collector.lines == [f"a.txt:1: {'z' * GREP_MAX_LINE_LENGTH}... [truncated]"]


def test_collector_decodes_base64_bytes_field():
    collector = make_collector()
    event = {
        "type": "match",
        "data": {
            "path": {"bytes": base64.b64encode("./中.txt".encode()).decode()},
            "lines": {"bytes": base64.b64encode("你好\n".encode()).decode()},
            "line_number": 3,
        },
    }
    collector.feed(json.dumps(event).encode())
    assert collector.lines == ["中.txt:3: 你好"]


# ---------------------------------------------------------------------------
# Assembly and declaration
# ---------------------------------------------------------------------------


def test_find_ripgrep_uses_injected_lookup():
    calls: list[str] = []

    def fake_which(name: str) -> str | None:
        calls.append(name)
        return "/usr/bin/rg" if name == "rg" else None

    assert find_ripgrep(fake_which) == "/usr/bin/rg"
    assert calls == ["rg"]
    assert find_ripgrep(lambda name: None) is None


def test_create_grep_tool_without_ripgrep_is_omitted(workspace: Path):
    assert create_grep_tool(workspace, rg_path=None) is None
    assert "ripgrep" in RIPGREP_MISSING_MESSAGE
    # read still works without ripgrep.
    assert create_read_tool(workspace) is not None


def test_grep_definition_snapshot(workspace: Path):
    tool = create_grep_tool(workspace, rg_path=RG_PATH or "/usr/bin/rg")
    assert tool is not None
    definition = tool.definition
    assert definition.name == "grep"
    assert definition.description.startswith("Search file contents")
    parameters = definition.parameters
    assert parameters["required"] == ["pattern"]
    assert parameters["additionalProperties"] is False
    properties = parameters["properties"]
    assert set(properties) == {
        "pattern",
        "path",
        "glob",
        "ignoreCase",
        "literal",
        "context",
        "limit",
    }
    assert properties["pattern"]["type"] == "string"
    assert properties["context"]["type"] == "integer"
    assert properties["context"]["minimum"] == 0
    assert properties["limit"]["type"] == "integer"
    assert properties["limit"]["minimum"] == 1
    assert properties["ignoreCase"]["type"] == "boolean"
    assert properties["literal"]["type"] == "boolean"
    assert PROMPT_SNIPPET == "Search file contents for patterns (respects .gitignore)"
    assert PROMPT_GUIDELINES


# ---------------------------------------------------------------------------
# Real ripgrep against temporary directories
# ---------------------------------------------------------------------------


@requires_rg
async def test_rg_literal_and_regex_search(workspace: Path):
    (workspace / "a.txt").write_text("hello world\nfoo bar\n", encoding="utf-8")
    tool = create_grep_tool(workspace, rg_path=RG_PATH)
    assert tool is not None
    assert await tool.execute({"pattern": "hello world", "literal": True}) == (
        "a.txt:1: hello world"
    )
    assert await tool.execute({"pattern": "h.llo"}) == "a.txt:1: hello world"
    assert await tool.execute({"pattern": "foo|baz"}) == "a.txt:2: foo bar"
    assert await tool.execute({"pattern": "HELLO"}) == "No matches found."


@requires_rg
async def test_rg_ignore_case(workspace: Path):
    (workspace / "a.txt").write_text("Hello World\n", encoding="utf-8")
    tool = create_grep_tool(workspace, rg_path=RG_PATH)
    assert tool is not None
    assert await tool.execute({"pattern": "hello"}) == "No matches found."
    assert await tool.execute({"pattern": "hello", "ignoreCase": True}) == (
        "a.txt:1: Hello World"
    )


@requires_rg
async def test_rg_glob_filter(workspace: Path):
    (workspace / "a.py").write_text("needle py\n", encoding="utf-8")
    (workspace / "a.txt").write_text("needle txt\n", encoding="utf-8")
    tool = create_grep_tool(workspace, rg_path=RG_PATH)
    assert tool is not None
    assert await tool.execute({"pattern": "needle", "glob": "*.py"}) == (
        "a.py:1: needle py"
    )
    result = await tool.execute({"pattern": "needle"})
    assert isinstance(result, str)
    assert sorted(result.split("\n")) == [
        "a.py:1: needle py",
        "a.txt:1: needle txt",
    ]


@requires_rg
async def test_rg_pattern_starting_with_dash(workspace: Path):
    (workspace / "a.txt").write_text("run --flag now\n", encoding="utf-8")
    tool = create_grep_tool(workspace, rg_path=RG_PATH)
    assert tool is not None
    assert await tool.execute({"pattern": "--flag", "literal": True}) == (
        "a.txt:1: run --flag now"
    )


@requires_rg
async def test_rg_context_lines(workspace: Path):
    (workspace / "c.txt").write_text("1\n2\n3\n4\n5\n", encoding="utf-8")
    tool = create_grep_tool(workspace, rg_path=RG_PATH)
    assert tool is not None
    assert await tool.execute({"pattern": "3", "context": 1}) == (
        "c.txt-2- 2\nc.txt:3: 3\nc.txt-4- 4"
    )


@requires_rg
async def test_rg_match_limit_across_files(workspace: Path):
    for index in range(5):
        (workspace / f"f{index}.txt").write_text(f"hit {index}\n", encoding="utf-8")
    tool = create_grep_tool(workspace, rg_path=RG_PATH)
    assert tool is not None
    result = await tool.execute({"pattern": "hit", "limit": 2})
    assert isinstance(result, str)
    lines, _, notice = result.partition("\n\n[")
    assert len(lines.split("\n")) == 2
    assert "2 matches limit reached" in notice


@requires_rg
async def test_rg_single_file_search(workspace: Path):
    (workspace / "a.txt").write_text("needle here\n", encoding="utf-8")
    tool = create_grep_tool(workspace, rg_path=RG_PATH)
    assert tool is not None
    assert await tool.execute({"pattern": "needle", "path": "a.txt"}) == (
        "a.txt:1: needle here"
    )


@requires_rg
async def test_rg_path_outside_workspace_rejected(workspace: Path, tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.txt").write_text("needle\n", encoding="utf-8")
    tool = create_grep_tool(workspace, rg_path=RG_PATH)
    assert tool is not None
    with pytest.raises(WorkspacePathError, match="outside the workspace"):
        await tool.execute({"pattern": "needle", "path": str(outside)})
    with pytest.raises(WorkspacePathError, match="outside the workspace"):
        await tool.execute({"pattern": "needle", "path": "../outside"})


@requires_rg
async def test_rg_symlink_directory_escape_rejected(workspace: Path, tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.txt").write_text("needle\n", encoding="utf-8")
    (workspace / "link").symlink_to(outside, target_is_directory=True)
    tool = create_grep_tool(workspace, rg_path=RG_PATH)
    assert tool is not None
    with pytest.raises(WorkspacePathError, match="outside the workspace"):
        await tool.execute({"pattern": "needle", "path": "link"})


@requires_rg
@requires_git
async def test_rg_respects_gitignore(workspace: Path):
    (workspace / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    (workspace / "ignored.txt").write_text("needle\n", encoding="utf-8")
    (workspace / "kept.txt").write_text("needle\n", encoding="utf-8")
    await asyncio.to_thread(
        subprocess.run, ["git", "init", "-q"], cwd=workspace, check=True
    )
    tool = create_grep_tool(workspace, rg_path=RG_PATH)
    assert tool is not None
    assert await tool.execute({"pattern": "needle"}) == "kept.txt:1: needle"


@requires_rg
async def test_rg_missing_path_reports_clear_error(workspace: Path):
    tool = create_grep_tool(workspace, rg_path=RG_PATH)
    assert tool is not None
    with pytest.raises(WorkspacePathError, match="Path not found"):
        await tool.execute({"pattern": "x", "path": "nope"})


@requires_rg
async def test_rg_invalid_regex_reports_stderr(workspace: Path):
    (workspace / "a.txt").write_text("hello\n", encoding="utf-8")
    tool = create_grep_tool(workspace, rg_path=RG_PATH)
    assert tool is not None
    with pytest.raises(ValueError, match="regex parse error"):
        await tool.execute({"pattern": "["})


@requires_rg
async def test_rg_cancellation_kills_and_reaps_subprocess(
    workspace: Path, tmp_path: Path
):
    pid_file = tmp_path / "stub.pid"
    stub = tmp_path / "fake_rg"
    stub.write_text(
        "#!/usr/bin/env python3\n"
        "import os, time\n"
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid()))\n"
        "while True:\n"
        "    time.sleep(0.05)\n"
    )
    stub.chmod(0o755)
    tool = create_grep_tool(workspace, rg_path=str(stub))
    assert tool is not None
    task = asyncio.create_task(_call(tool, {"pattern": "x"}))
    for _ in range(200):
        if pid_file.exists():
            break
        await asyncio.sleep(0.02)
    assert pid_file.exists(), "stub subprocess never started"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    pid = int(pid_file.read_text())
    for _ in range(200):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.02)
    else:
        pytest.fail("stub subprocess was not reaped after cancellation")


# ---------------------------------------------------------------------------
# Faux-driven loop: grep then read, backfilled by call id
# ---------------------------------------------------------------------------


@requires_rg
async def test_faux_loop_grep_then_read_backfill_by_id(workspace: Path):
    (workspace / "config.py").write_text(
        "API_KEY = 'default'\nSECRET_TOKEN = 'xyz-789'\n", encoding="utf-8"
    )
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-g",
                            "name": "grep",
                            "arguments": {"pattern": "SECRET_TOKEN"},
                        }
                    ]
                ),
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-r",
                            "name": "read",
                            "arguments": {"path": "config.py"},
                        }
                    ]
                ),
                FauxChatScript(text="The token is xyz-789."),
            ]
        }
    )
    grep_tool = create_grep_tool(workspace, rg_path=RG_PATH)
    read_tool = create_read_tool(workspace)
    assert grep_tool is not None
    result = await agent_loop(
        [UserMessage("Find the secret token.")],
        stream_fn=client.bind(CHAT),
        tools=[grep_tool, read_tool],
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 3
    grep_result = result.new_messages[1]
    read_result = result.new_messages[3]
    assert isinstance(grep_result, ToolResultMessage)
    assert isinstance(read_result, ToolResultMessage)
    assert grep_result.tool_call_id == "call-g"
    assert not grep_result.is_error
    assert "config.py:2: SECRET_TOKEN = 'xyz-789'" in grep_result.content
    assert read_result.tool_call_id == "call-r"
    assert not read_result.is_error
    assert "SECRET_TOKEN = 'xyz-789'" in read_result.content

    second_request = provider.calls[1]["context"]
    assert [
        (message.tool_call_id, message.is_error)
        for message in second_request.messages
        if isinstance(message, ToolResultMessage)
    ] == [("call-g", False)]
    third_request = provider.calls[2]["context"]
    assert [
        (message.tool_call_id, message.is_error)
        for message in third_request.messages
        if isinstance(message, ToolResultMessage)
    ] == [("call-g", False), ("call-r", False)]


@requires_rg
async def test_tools_execute_only_after_previous_stream_closed(workspace: Path):
    (workspace / "config.py").write_text("SECRET_TOKEN = 'xyz-789'\n", encoding="utf-8")
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-g",
                            "name": "grep",
                            "arguments": {"pattern": "SECRET"},
                        }
                    ]
                ),
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-r",
                            "name": "read",
                            "arguments": {"path": "config.py"},
                        }
                    ]
                ),
                FauxChatScript(text="done"),
            ]
        }
    )
    bound = client.bind(CHAT)
    closed_streams = 0

    def stream_fn(context: Any, options: Any):
        async def gen():
            nonlocal closed_streams
            try:
                async for event in bound(context, options):
                    yield event
            finally:
                closed_streams += 1

        return gen()

    observed: list[int] = []

    def wrap(tool: AgentTool) -> AgentTool:
        original = tool.execute

        async def spy(arguments: dict[str, Any]) -> InputContent:
            observed.append(closed_streams)
            return await original(arguments)

        return AgentTool(
            definition=tool.definition,
            execute=spy,
            concurrency_safe=tool.concurrency_safe,
        )

    grep = create_grep_tool(workspace, rg_path=RG_PATH)
    assert grep is not None
    grep_tool = wrap(grep)
    read_tool = wrap(create_read_tool(workspace))
    result = await agent_loop(
        [UserMessage("q")],
        stream_fn=stream_fn,
        tools=[grep_tool, read_tool],
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    # Each tool started only after its preceding model stream was closed.
    assert observed == [1, 2]


@requires_rg
async def test_match_survives_oversized_leading_context(workspace: Path):
    text = ("x" * 490 + "\n") * 120 + "needle\n"
    (workspace / "large.txt").write_text(text, encoding="utf-8")
    tool = create_grep_tool(workspace, rg_path=RG_PATH)
    assert tool is not None
    result = await tool.execute({"pattern": "needle", "context": 120})
    assert isinstance(result, str)
    assert "large.txt:121: needle" in result
    assert "byte limit" in result
    assert "No matches" not in result

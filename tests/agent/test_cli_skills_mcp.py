"""Joint CLI acceptance for Skills and MCP tools over the Faux provider.

These tests run the example CLI end to end offline: a temporary skill
package, a local Streamable HTTP MCP service and the Faux provider. Nothing
accesses the public network or real credentials. They verify the plan's
joint order — two skill reads, one remote query keyed by the skill's
reference file, and an answer that contains only the service's value.
"""

# pyright: reportMissingImports=false
# The MCP SDK is imported lazily inside tests that exercise the
# optional integrations extra.

from __future__ import annotations

import asyncio
import io
import secrets
import socket
from pathlib import Path
from typing import Any

import pytest

from agent_core.ai import (
    AIClient,
    ModelCatalog,
    ModelRef,
    ToolResultMessage,
)
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider
from examples.minimal_agent import main, run_question
from kvagent.prompts import SkillInfo
from kvagent.tools.mcp import MCPConfig
from kvagent.tools.skills import discover_skills

CATALOG = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {"chat": {"model": "faux-chat-1", "api": "faux-chat"}},
        }
    }
}
CHAT = ModelRef("faux", "chat")

QUERY_KEY = "cobalt-hen-47321"


async def _no_sleep(_seconds: float) -> None:
    pass


def make_client(scripts: list[FauxChatScript]):
    provider = FauxProvider(scripts={"chat": scripts}, sleep=_no_sleep)
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    return client, provider


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class _SearchService:
    """Minimal Streamable HTTP MCP service returning one run-local value."""

    def __init__(self) -> None:
        self.token = "TOK-" + secrets.token_hex(6)
        self.invocations: list[dict[str, Any]] = []

    def build_app(self):
        pytest.importorskip("mcp")
        uvicorn = pytest.importorskip("uvicorn")
        from mcp import types
        from mcp.server.lowlevel import Server

        service = self

        async def on_list_tools(ctx, params):
            return types.ListToolsResult(
                tools=[
                    types.Tool(
                        name="search",
                        description="Search the restricted archive.",
                        input_schema={
                            "type": "object",
                            "properties": {"query": {"type": "string"}},
                            "required": ["query"],
                        },
                    )
                ],
                next_cursor=None,
            )

        async def on_call_tool(ctx, params):
            service.invocations.append(
                {"name": params.name, "arguments": dict(params.arguments or {})}
            )
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=f"archive value for {params.arguments['query']}: "
                        f"{service.token}",
                    )
                ]
            )

        server = Server(
            "archive", on_list_tools=on_list_tools, on_call_tool=on_call_tool
        )
        return uvicorn, server.streamable_http_app(host="127.0.0.1")


async def _start_service(service: _SearchService):
    uvicorn, app = service.build_app()
    port = _free_port()
    runner = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    )
    task = asyncio.create_task(runner.serve())
    while not runner.started:  # noqa: ASYNC110 - polls uvicorn's own flag
        await asyncio.sleep(0.02)
    return task, runner, f"http://127.0.0.1:{port}/mcp"


async def _stop_service(task: Any, runner: Any) -> None:
    runner.should_exit = True
    await task


def _write_skill(workspace: Path) -> None:
    """Create the project skill with its reference file."""
    root = workspace / ".agents" / "skills" / "paper-reading"
    (root / "references").mkdir(parents=True)
    (root / "SKILL.md").write_text(
        "---\n"
        "name: paper-reading\n"
        "description: Analyze research papers and evaluate their evidence.\n"
        "---\n"
        "# Paper reading\n"
        "Read references/checklist.md to obtain the archive query key, then "
        "call the archive search tool with that key.",
        encoding="utf-8",
    )
    (root / "references" / "checklist.md").write_text(
        f"1. Check the evidence\n2. Archive query key: {QUERY_KEY}\n",
        encoding="utf-8",
    )


async def test_joint_run_reads_skill_then_calls_mcp_tool(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _write_skill(workspace)
    empty_user = tmp_path / "empty-user"
    empty_user.mkdir()
    service = _SearchService()
    task, runner, url = await _start_service(service)
    answer = f"Verified archive value {service.token}."
    client, provider = make_client(
        [
            FauxChatScript(
                tool_calls=[
                    {
                        "id": "call-skill",
                        "name": "read_skill",
                        "arguments": {"name": "paper-reading"},
                    }
                ]
            ),
            FauxChatScript(
                tool_calls=[
                    {
                        "id": "call-checklist",
                        "name": "read_skill",
                        "arguments": {
                            "name": "paper-reading",
                            "path": "references/checklist.md",
                        },
                    }
                ]
            ),
            FauxChatScript(
                tool_calls=[
                    {
                        "id": "call-search",
                        "name": "mcp__archive__search",
                        "arguments": {"query": QUERY_KEY},
                    }
                ]
            ),
            FauxChatScript(text=answer),
        ]
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    config = MCPConfig.model_validate(
        {"mcpServers": {"archive": {"url": url, "tools": ["search"]}}}
    )
    try:
        code = await run_question(
            "Verify the paper archive entry following the paper-reading skill.",
            client=client,
            ref=CHAT,
            workspace=workspace,
            stdout=stdout,
            stderr=stderr,
            find_rg=lambda: None,
            enable_skills=True,
            user_skills_dir=empty_user,
            mcp_config=config,
        )
    finally:
        await _stop_service(task, runner)

    assert code == 0
    assert stdout.getvalue() == answer + "\n"
    assert stdout.getvalue().count(service.token) == 1

    # The remote service received the original tool name and the query key
    # from the checklist, exactly once.
    assert service.invocations == [
        {"name": "search", "arguments": {"query": QUERY_KEY}}
    ]

    requests = provider.calls
    assert len(requests) == 4
    first = requests[0]["context"]
    names = [tool.name for tool in first.tools]
    assert names == ["read", "read_skill", "mcp__archive__search"]
    assert "<skills>" in first.system
    assert "paper-reading: Analyze research papers" in first.system
    assert "read_skill" in first.system
    # Neither the checklist key nor the service value may leak into the
    # static prefix.
    assert QUERY_KEY not in first.system
    assert service.token not in first.system
    assert [message.__class__.__name__ for message in first.messages] == ["UserMessage"]

    def result_by_id(index: int, call_id: str) -> ToolResultMessage:
        matches = [
            message
            for message in requests[index]["context"].messages
            if isinstance(message, ToolResultMessage)
            and message.tool_call_id == call_id
        ]
        assert len(matches) == 1, f"expected one result for {call_id}"
        return matches[0]

    skill_result = result_by_id(1, "call-skill")
    assert "Read references/checklist.md" in skill_result.content
    checklist_result = result_by_id(2, "call-checklist")
    assert QUERY_KEY in checklist_result.content
    search_result = result_by_id(3, "call-search")
    assert service.token in search_result.content

    # The static prefix stays identical across all turns.
    assert all(request["context"].system == first.system for request in requests)
    assert all(request["context"].tools == first.tools for request in requests)

    # Terminal display: names, sequence numbers and result sizes only.
    text = stderr.getvalue()
    assert "[tool] read_skill #1 name=paper-reading" in text
    assert (
        "[tool] read_skill #2 name=paper-reading path=references/checklist.md" in text
    )
    assert "[tool] mcp__archive__search #3" in text
    assert QUERY_KEY not in text
    assert service.token not in text
    assert "checklist.md: 1. Check the evidence" not in text


async def test_partial_failures_emit_diagnostics_and_keep_tools(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _write_skill(workspace)
    empty_user = tmp_path / "empty-user"
    empty_user.mkdir()
    service = _SearchService()
    task, runner, url = await _start_service(service)
    dead_port = _free_port()
    answer = "Reported the reachable archive."
    client, provider = make_client(
        [
            FauxChatScript(
                tool_calls=[
                    {
                        "id": "call-search",
                        "name": "mcp__archive__search",
                        "arguments": {"query": QUERY_KEY},
                    }
                ]
            ),
            FauxChatScript(text=answer),
        ]
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    config = MCPConfig.model_validate(
        {
            "mcpServers": {
                "dead": {"url": f"http://127.0.0.1:{dead_port}/mcp", "tools": ["*"]},
                "archive": {"url": url, "tools": ["search", "missing"]},
            }
        }
    )
    try:
        code = await run_question(
            "Search the archive.",
            client=client,
            ref=CHAT,
            workspace=workspace,
            stdout=stdout,
            stderr=stderr,
            find_rg=lambda: None,
            enable_skills=True,
            user_skills_dir=empty_user,
            mcp_config=config,
        )
    finally:
        await _stop_service(task, runner)

    assert code == 0
    text = stderr.getvalue()
    assert "MCP server 'dead' skipped" in text
    assert "missing" in text  # whitelisted but not reported by the server
    assert "[tool] mcp__archive__search #1" in text
    assert service.invocations == [
        {"name": "search", "arguments": {"query": QUERY_KEY}}
    ]
    assert stdout.getvalue() == answer + "\n"


async def test_no_skills_flag_omits_tool_and_section(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _write_skill(workspace)
    empty_user = tmp_path / "empty-user"
    empty_user.mkdir()
    client, provider = make_client([FauxChatScript(text="Answered without skills.")])
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = await run_question(
        "Answer directly.",
        client=client,
        ref=CHAT,
        workspace=workspace,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
        enable_skills=False,
        user_skills_dir=empty_user,
    )

    assert code == 0
    first = provider.calls[0]["context"]
    assert [tool.name for tool in first.tools] == ["read"]
    assert "<skills>" not in first.system


def test_invalid_mcp_config_reports_location(tmp_path: Path):
    config_path = tmp_path / "bad.yaml"
    config_path.write_text("mcpServers: [unclosed", encoding="utf-8")
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = main(
        ["--mcp-config", str(config_path), "--workspace", str(tmp_path), "hi"],
        client=None,
        stdout=stdout,
        stderr=stderr,
    )

    assert code == 1
    assert "bad.yaml" in stderr.getvalue()
    assert "YAML" in stderr.getvalue()


def test_mcp_without_sdk_reports_install_hint(monkeypatch, tmp_path: Path):
    import sys

    workspace = tmp_path / "ws"
    workspace.mkdir()
    config_path = tmp_path / "mcp.yaml"
    config_path.write_text(
        "mcpServers:\n  docs:\n    url: http://127.0.0.1:9/mcp\n    tools: ['*']\n",
        encoding="utf-8",
    )
    # Hide the SDK and evict cached modules so the lazy import re-executes.
    monkeypatch.setitem(sys.modules, "mcp", None)
    monkeypatch.setitem(sys.modules, "httpx2", None)
    monkeypatch.setitem(sys.modules, "mcp_types", None)
    monkeypatch.delitem(sys.modules, "kvagent.tools.mcp.client", raising=False)
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = main(
        [
            "--mcp-config",
            str(config_path),
            "--workspace",
            str(workspace),
            "--no-skills",
            "hi",
        ],
        client=None,
        stdout=stdout,
        stderr=stderr,
    )

    assert code == 1
    assert "integrations" in stderr.getvalue()


def test_discovered_skills_project_to_prompt_infos(tmp_path: Path):
    """The projection the example performs matches the builder contract."""
    workspace = tmp_path / "ws"
    root = workspace / ".agents" / "skills" / "paper-reading"
    root.mkdir(parents=True)
    (root / "SKILL.md").write_text(
        "---\n"
        "name: paper-reading\n"
        "description: Analyze research papers and evaluate their evidence.\n"
        "---\nbody",
        encoding="utf-8",
    )
    discovery = discover_skills(workspace, user_dir=tmp_path / "no-user")
    infos = [
        SkillInfo(
            name=skill.name,
            description=skill.description,
            location="SKILL.md",
            loader="read_skill",
        )
        for skill in discovery.skills
    ]
    assert len(infos) == 1
    assert infos[0].name == "paper-reading"
    assert infos[0].loader == "read_skill"
    assert str(discovery.by_name()["paper-reading"].root) not in " ".join(
        f"{info.location} {info.description}" for info in infos
    )

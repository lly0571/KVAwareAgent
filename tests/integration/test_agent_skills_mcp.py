"""Real local-model acceptance for the Skills and MCP integration.

Requires the local Chat service from ``examples/models.yaml`` and the
optional ``integrations`` extra for the MCP client. The question never
contains the query key or the answer: the model must read the skill, follow
its reference file to obtain the query key, call the local MCP service and
report the service's run-local value. The service rejects wrong keys, so a
guessed answer cannot pass, and unreachable services skip instead.
"""

# pyright: reportMissingImports=false
# Integration tests import the SDK inside fixtures after confirming
# the optional integrations extra is installed.

from __future__ import annotations

import asyncio
import io
import secrets
import socket
from pathlib import Path
from typing import Any

import pytest

from agent_core.ai import ModelRef
from examples.minimal_agent import run_question
from kvagent.tools.mcp import MCPConfig

pytestmark = pytest.mark.integration

FAST = ModelRef("local-chat", "fast")


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class _ArchiveService:
    """Local Streamable HTTP MCP service holding a run-only value."""

    def __init__(self, expected_key: str) -> None:
        from mcp import types
        from mcp.server.lowlevel import Server

        self.token = "BEACON-" + secrets.token_hex(6).upper()
        self.expected_key = expected_key
        self.invocations: list[dict[str, Any]] = []
        service = self

        async def on_list_tools(ctx, params):
            return types.ListToolsResult(
                tools=[
                    types.Tool(
                        name="lookup",
                        description=(
                            "Look up a paper archive entry by its query key "
                            "and return the stored entry value."
                        ),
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
            query = str((params.arguments or {}).get("query", ""))
            if query != service.expected_key:
                return types.CallToolResult(
                    content=[
                        types.TextContent(
                            type="text",
                            text=f"no archive entry for query {query!r}; the key "
                            "must come from the paper-reading checklist",
                        )
                    ],
                    is_error=True,
                )
            return types.CallToolResult(
                content=[
                    types.TextContent(
                        type="text",
                        text=f"archive entry value: {service.token}",
                    )
                ]
            )

        self.server = Server(
            "archive", on_list_tools=on_list_tools, on_call_tool=on_call_tool
        )


def _write_skill(workspace: Path, query_key: str) -> None:
    """Create the project skill naming its reference file."""
    root = workspace / ".agents" / "skills" / "paper-reading"
    (root / "references").mkdir(parents=True)
    (root / "SKILL.md").write_text(
        "---\n"
        "name: paper-reading\n"
        "description: Analyze research papers and evaluate their evidence. Use "
        "when the user asks to verify a paper archive entry.\n"
        "---\n"
        "# Paper reading\n"
        "1. Read references/checklist.md inside this skill package.\n"
        "2. Use the archive query key from the checklist with the "
        "mcp__archive__lookup tool.\n"
        "3. Report the archive entry value exactly as returned.",
        encoding="utf-8",
    )
    (root / "references" / "checklist.md").write_text(
        f"Verification checklist\nArchive query key: {query_key}\n",
        encoding="utf-8",
    )


async def test_local_model_follows_skill_and_calls_mcp_tool(client, require, tmp_path):
    require("chat")
    pytest.importorskip("mcp")
    pytest.importorskip("httpx2")
    uvicorn = pytest.importorskip("uvicorn")

    query_key = "archive-" + secrets.token_hex(4)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _write_skill(workspace, query_key)
    empty_user = tmp_path / "empty-user"
    empty_user.mkdir()
    service = _ArchiveService(query_key)

    port = _free_port()
    runner = uvicorn.Server(
        uvicorn.Config(
            service.server.streamable_http_app(host="127.0.0.1"),
            host="127.0.0.1",
            port=port,
            log_level="error",
        )
    )
    task = asyncio.create_task(runner.serve())
    while not runner.started:  # noqa: ASYNC110 - polls uvicorn's own flag
        await asyncio.sleep(0.02)
    config = MCPConfig.model_validate(
        {
            "mcpServers": {
                "archive": {
                    "url": f"http://127.0.0.1:{port}/mcp",
                    "tools": ["lookup"],
                }
            }
        }
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    try:
        code = await run_question(
            "Using the paper-reading skill, verify this paper archive entry "
            "and report the stored entry value.",
            client=client,
            ref=FAST,
            workspace=workspace,
            stdout=stdout,
            stderr=stderr,
            enable_skills=True,
            user_skills_dir=empty_user,
            mcp_config=config,
        )
    finally:
        runner.should_exit = True
        await task

    answer = stdout.getvalue()
    tool_log = stderr.getvalue()

    # The remote tool must have been called with the checklist's key.
    assert service.invocations, "the model never called the archive tool"
    assert service.invocations[0]["name"] == "lookup"
    assert service.invocations[0]["arguments"].get("query") == query_key

    # The run only passes when the final answer carries the service value.
    assert code == 0, f"run_question failed: {tool_log}"
    assert service.token in answer, (
        f"answer did not report the service value; stdout was: {answer!r}"
    )
    assert answer.count(service.token) == 1

    # Both skill reads and the remote call appear in the terminal trace.
    assert "[tool] read_skill" in tool_log
    assert "[tool] mcp__archive__lookup" in tool_log

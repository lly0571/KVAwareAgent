"""Acceptance tests for MCP configuration, discovery and tool adaptation.

Configuration tests run in every environment because the config module does
not import the MCP SDK. Client tests use a local Streamable HTTP service
built from the SDK's own server classes and are skipped (never silently
passed) when the optional ``integrations`` extra is not installed.
"""

# pyright: reportMissingImports=false
# SDK imports are guarded by importorskip; the default environment
# skips these tests instead of failing collection.

from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path
from typing import Any

import pytest

from agent_core.agent import RunEnd, RunStopReason, ToolEnd, agent_loop
from agent_core.ai import AssistantMessage, ToolCall, UserMessage
from agent_core.ai.events import StreamDone
from kvagent.tools.mcp import MCPConfig, MCPConfigError, load_mcp_config
from kvagent.tools.mcp.config import expand_header_value, registered_tool_name

# ---------------------------------------------------------------------------
# Configuration parsing (SDK-free, runs everywhere)
# ---------------------------------------------------------------------------


def _write_config(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "mcp.yaml"
    path.write_text(text, encoding="utf-8")
    return path


VALID_YAML = """
mcpServers:
  search:
    url: https://search.example.com/mcp
    headers:
      Authorization: "Bearer ${SEARCH_API_KEY}"
    tools: [search, fetch]
  docs:
    url: http://localhost:8001/mcp
    tools: ["*"]
"""


def test_loads_valid_config_with_wildcard_and_headers(tmp_path: Path):
    config = load_mcp_config(_write_config(tmp_path, VALID_YAML))
    assert set(config.servers) == {"search", "docs"}
    search = config.servers["search"]
    assert search.url == "https://search.example.com/mcp"
    assert not search.allows_all_tools
    assert tuple(search.tools) == ("search", "fetch")
    assert search.header_names == ("Authorization",)
    docs = config.servers["docs"]
    assert docs.allows_all_tools
    assert docs.header_names == ()


def test_config_repr_and_errors_never_show_header_values(tmp_path: Path):
    config = load_mcp_config(_write_config(tmp_path, VALID_YAML))
    rendered = repr(config) + str(config) + str(config.model_dump())
    # Header values render as masked secrets in every representation.
    assert "Bearer ${SEARCH_API_KEY}" not in rendered
    assert "SecretStr('**********')" in rendered
    secret = config.servers["search"].headers["Authorization"].get_secret_value()
    assert secret == "Bearer ${SEARCH_API_KEY}"


@pytest.mark.parametrize(
    "text",
    [
        "not_a_mapping: true",
        "",
        "mcpServers: []",
        "mcpServers:\n  search:\n    url: ftp://x/mcp\n    tools: ['*']",
        "mcpServers:\n  search:\n    url: https://x/mcp",
        "mcpServers:\n  search:\n    url: https://x/mcp\n    tools: []",
        'mcpServers:\n  search:\n    url: https://x/mcp\n    tools: ["*", search]',
        'mcpServers:\n  search:\n    url: https://x/mcp\n    tools: [" "]',
        "mcpServers:\n  search:\n    url: https://x/mcp\n    tools: [t]\n    command: vim",
        (
            "mcpServers:\n  search:\n    url: https://x/mcp\n    tools: [t]\n"
            "    headers:\n      Authorization: 'Bearer ${{BAD'"
        ),
        "mcpServers:\n  '':\n    url: https://x/mcp\n    tools: [t]",
    ],
)
def test_invalid_configs_raise_with_config_path(tmp_path: Path, text: str):
    path = _write_config(tmp_path, text)
    with pytest.raises(MCPConfigError, match="mcp.yaml"):
        load_mcp_config(path)


def test_yaml_syntax_error_names_the_file(tmp_path: Path):
    path = _write_config(tmp_path, "mcpServers: [unclosed")
    with pytest.raises(MCPConfigError, match="not valid YAML"):
        load_mcp_config(path)


def test_unreadable_config_names_the_file(tmp_path: Path):
    missing = tmp_path / "missing.yaml"
    with pytest.raises(MCPConfigError, match="missing.yaml"):
        load_mcp_config(missing)


def test_env_expansion_resolves_placeholders(monkeypatch: pytest.MonkeyPatch):
    from pydantic import SecretStr

    monkeypatch.setenv("SEARCH_API_KEY", "key-123")
    expanded = expand_header_value(
        "Authorization", SecretStr("Bearer ${SEARCH_API_KEY}")
    )
    assert expanded == "Bearer key-123"


def test_env_expansion_missing_variable_names_only_the_variable(
    monkeypatch: pytest.MonkeyPatch,
):
    from pydantic import SecretStr

    monkeypatch.delenv("MISSING_KEY", raising=False)
    with pytest.raises(MCPConfigError) as excinfo:
        expand_header_value("Authorization", SecretStr("Bearer ${MISSING_KEY}"))
    assert "MISSING_KEY" in str(excinfo.value)
    assert "Bearer" not in str(excinfo.value)


def test_registered_tool_names_are_sanitized_unique_and_stable():
    used: set[str] = set()
    assert registered_tool_name("search", "fetch", used) == "mcp__search__fetch"
    # Illegal characters are replaced and the name gains a stable digest.
    first = registered_tool_name("search", "weird name!", set())
    second = registered_tool_name("search", "weird name!", set())
    assert first == second
    assert first.startswith("mcp__search__weird_name_")
    assert len(first) <= 64
    # Long names are truncated to 64 characters with a digest suffix.
    long_name = "t" * 100
    truncated = registered_tool_name("s", long_name, set())
    assert len(truncated) == 64
    assert truncated[-9] == "-"
    # Two different tools never receive the same registered name.
    used_names: set[str] = set()
    a = registered_tool_name("s", "dup!", used_names)
    b = registered_tool_name("s", "dup?", used_names)
    assert a != b
    # The digest is derived from server and original name, not from order.
    assert registered_tool_name("s", "dup!", set()) == a


def test_registered_tool_name_checks_digest_suffix_for_collisions():
    base = registered_tool_name("my.server", "search", set())
    suffixed = registered_tool_name("my_server", "search", {base})
    used = {base, suffixed}
    unique = registered_tool_name("my_server", "search", used)
    assert unique not in {base, suffixed}
    assert unique in used and len(unique) <= 64
    assert unique == registered_tool_name("my_server", "search", {base, suffixed})


def test_missing_sdk_raises_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
):
    """Importing the client without the SDK fails with the install hint."""
    import importlib
    import sys

    monkeypatch.setitem(sys.modules, "mcp", None)
    monkeypatch.setitem(sys.modules, "httpx2", None)
    monkeypatch.setitem(sys.modules, "mcp_types", None)
    monkeypatch.delitem(sys.modules, "kvagent.tools.mcp.client", raising=False)
    with pytest.raises(ImportError, match="integrations"):
        importlib.import_module("kvagent.tools.mcp.client")


# ---------------------------------------------------------------------------
# Client behaviour against a local Streamable HTTP service (needs the SDK)
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class _LocalMCP:
    """One uvicorn-hosted MCP app with its URL and recorded request headers."""

    def __init__(
        self,
        url: str,
        runner: Any,
        task: Any,
        records: list[dict[str, str]],
    ) -> None:
        self.url = url
        self._runner = runner
        self._task = task
        self.records = records

    async def stop(self) -> None:
        """Ask uvicorn to exit and wait for the serve task to finish."""
        self._runner.should_exit = True
        await self._task


@pytest.fixture
def mcp_deps():
    """Import the SDK-dependent pieces or skip the requesting tests."""
    pytest.importorskip("mcp")
    pytest.importorskip("httpx2")
    uvicorn = pytest.importorskip("uvicorn")
    from mcp import types
    from mcp.server.lowlevel import Server

    from kvagent.tools.mcp.client import open_mcp_tools

    return Server, types, uvicorn, open_mcp_tools


async def _start_mcp(server_app: Any, uvicorn: Any) -> _LocalMCP:
    """Serve one MCP ASGI app on a free local port behind a recorder."""
    records: list[dict[str, str]] = []

    class Recorder:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            if scope["type"] == "http":
                records.append(
                    {
                        key.decode("latin-1").lower(): value.decode("latin-1")
                        for key, value in scope.get("headers", [])
                    }
                )
            await self._inner(scope, receive, send)

    port = _free_port()
    runner = uvicorn.Server(
        uvicorn.Config(
            Recorder(server_app), host="127.0.0.1", port=port, log_level="error"
        )
    )
    task = asyncio.create_task(runner.serve())
    while not runner.started:  # noqa: ASYNC110 - polls uvicorn's own flag
        await asyncio.sleep(0.02)
    return _LocalMCP(f"http://127.0.0.1:{port}/mcp", runner, task, records)


def _tool(name: str, description: str, schema: dict[str, Any]) -> Any:
    from mcp import types

    return types.Tool(name=name, description=description, input_schema=schema)


async def test_discovers_paginated_tools_and_calls_with_original_name(mcp_deps):
    Server, types, uvicorn, open_mcp_tools = mcp_deps
    calls: list[tuple[str, dict[str, Any]]] = []

    async def on_list_tools(ctx, params):
        cursor = params.cursor if params is not None else None
        if cursor is None:
            return types.ListToolsResult(
                tools=[
                    _tool(
                        "alpha",
                        "First page tool.",
                        {"type": "object", "properties": {}, "required": []},
                    )
                ],
                next_cursor="page-2",
            )
        return types.ListToolsResult(
            tools=[
                _tool(
                    "beta",
                    "Second page tool.",
                    {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                )
            ],
            next_cursor=None,
        )

    async def on_call_tool(ctx, params):
        calls.append((params.name, dict(params.arguments or {})))
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"ran {params.name}")]
        )

    server = Server("paged", on_list_tools=on_list_tools, on_call_tool=on_call_tool)
    local = await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)
    try:
        config = MCPConfig.model_validate(
            {
                "mcpServers": {
                    "s": {"url": local.url, "tools": ["beta"]},
                }
            }
        )
        async with open_mcp_tools(config) as (tools, diagnostics):
            assert diagnostics == []
            assert [tool.definition.name for tool in tools] == ["mcp__s__beta"]
            assert tools[0].definition.description == "Second page tool."
            assert tools[0].concurrency_safe is False
            result = await tools[0].execute({"query": "dune"})
            assert result == "ran beta"
        # The remote call used the original name and arguments, exactly once.
        assert calls == [("beta", {"query": "dune"})]
    finally:
        await local.stop()


async def test_wildcard_and_missing_whitelist_entries(mcp_deps):
    Server, types, uvicorn, open_mcp_tools = mcp_deps

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[
                _tool("alpha", "A", {"type": "object", "properties": {}}),
                _tool("beta", "B", {"type": "object", "properties": {}}),
            ],
            next_cursor=None,
        )

    server = Server("wild", on_list_tools=on_list_tools)
    local = await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)
    try:
        wildcard = MCPConfig.model_validate(
            {"mcpServers": {"s": {"url": local.url, "tools": ["*"]}}}
        )
        async with open_mcp_tools(wildcard) as (tools, diagnostics):
            assert diagnostics == []
            assert [tool.definition.name for tool in tools] == [
                "mcp__s__alpha",
                "mcp__s__beta",
            ]

        partial = MCPConfig.model_validate(
            {"mcpServers": {"s": {"url": local.url, "tools": ["alpha", "ghost"]}}}
        )
        async with open_mcp_tools(partial) as (tools, diagnostics):
            assert [tool.definition.name for tool in tools] == ["mcp__s__alpha"]
            assert len(diagnostics) == 1
            assert "ghost" in diagnostics[0]
    finally:
        await local.stop()


async def test_two_runs_share_a_server_with_independent_whitelists(mcp_deps):
    Server, types, uvicorn, open_mcp_tools = mcp_deps

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[
                _tool("alpha", "A", {"type": "object", "properties": {}}),
                _tool("beta", "B", {"type": "object", "properties": {}}),
            ],
            next_cursor=None,
        )

    server = Server("shared", on_list_tools=on_list_tools)
    local = await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)
    first = MCPConfig.model_validate(
        {"mcpServers": {"one": {"url": local.url, "tools": ["alpha"]}}}
    )
    second = MCPConfig.model_validate(
        {"mcpServers": {"two": {"url": local.url, "tools": ["beta"]}}}
    )
    try:
        async with open_mcp_tools(first) as (tools_one, _):
            async with open_mcp_tools(second) as (tools_two, _):
                assert [tool.definition.name for tool in tools_one] == [
                    "mcp__one__alpha"
                ]
                assert [tool.definition.name for tool in tools_two] == [
                    "mcp__two__beta"
                ]
    finally:
        await local.stop()


async def test_headers_expand_environment_and_reach_only_their_server(
    mcp_deps, monkeypatch
):
    Server, types, uvicorn, open_mcp_tools = mcp_deps
    monkeypatch.setenv("SEARCH_API_KEY", "test-key-123")

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=[], next_cursor=None)

    plain = Server("plain", on_list_tools=on_list_tools)
    authed = Server("authed", on_list_tools=on_list_tools)
    plain_local = await _start_mcp(plain.streamable_http_app(host="127.0.0.1"), uvicorn)
    authed_local = await _start_mcp(
        authed.streamable_http_app(host="127.0.0.1"), uvicorn
    )
    try:
        config = MCPConfig.model_validate(
            {
                "mcpServers": {
                    "plain": {"url": plain_local.url, "tools": ["*"]},
                    "authed": {
                        "url": authed_local.url,
                        "headers": {
                            "Authorization": "Bearer ${SEARCH_API_KEY}",
                            "X-Static": "fixed-value",
                        },
                        "tools": ["*"],
                    },
                }
            }
        )
        async with open_mcp_tools(config) as (tools, diagnostics):
            assert diagnostics == []
            assert tools == []
        authed_headers = [
            headers for headers in authed_local.records if "authorization" in headers
        ]
        assert authed_headers, "expected the authenticated server to see headers"
        assert all(
            headers["authorization"] == "Bearer test-key-123"
            for headers in authed_headers
        )
        assert all(
            headers.get("x-static") == "fixed-value" for headers in authed_headers
        )
        assert not any("authorization" in headers for headers in plain_local.records)
    finally:
        await plain_local.stop()
        await authed_local.stop()


async def test_missing_credential_skips_only_that_server(mcp_deps, monkeypatch):
    Server, types, uvicorn, open_mcp_tools = mcp_deps
    monkeypatch.delenv("MISSING_KEY", raising=False)

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[_tool("alpha", "A", {"type": "object", "properties": {}})],
            next_cursor=None,
        )

    server = Server("cred", on_list_tools=on_list_tools)
    local = await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)
    try:
        config = MCPConfig.model_validate(
            {
                "mcpServers": {
                    "broken": {
                        "url": local.url,
                        "headers": {"Authorization": "Bearer ${MISSING_KEY}"},
                        "tools": ["*"],
                    },
                    "healthy": {"url": local.url, "tools": ["alpha"]},
                }
            }
        )
        async with open_mcp_tools(config) as (tools, diagnostics):
            assert [tool.definition.name for tool in tools] == ["mcp__healthy__alpha"]
            assert len(diagnostics) == 1
            assert "MISSING_KEY" in diagnostics[0]
            assert "Bearer" not in diagnostics[0]
    finally:
        await local.stop()


async def test_unreachable_server_is_skipped_and_others_keep_working(mcp_deps):
    Server, types, uvicorn, open_mcp_tools = mcp_deps

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[_tool("alpha", "A", {"type": "object", "properties": {}})],
            next_cursor=None,
        )

    server = Server("down", on_list_tools=on_list_tools)
    local = await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)
    dead_port = _free_port()
    try:
        config = MCPConfig.model_validate(
            {
                "mcpServers": {
                    "dead": {
                        "url": f"http://127.0.0.1:{dead_port}/mcp",
                        "tools": ["*"],
                    },
                    "alive": {"url": local.url, "tools": ["alpha"]},
                }
            }
        )
        async with open_mcp_tools(config, timeout_seconds=5.0) as (tools, diagnostics):
            assert [tool.definition.name for tool in tools] == ["mcp__alive__alpha"]
            assert len(diagnostics) == 1
            assert "dead" in diagnostics[0]
    finally:
        await local.stop()


async def _start_search_server(mcp_deps, label: str, calls: list[tuple[str, str]]):
    Server, types, uvicorn, _ = mcp_deps

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=[_tool("search", label, {"type": "object"})])

    async def on_call_tool(ctx, params):
        calls.append((label, params.name))
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=label)]
        )

    server = Server(label, on_list_tools=on_list_tools, on_call_tool=on_call_tool)
    return await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)


async def test_sanitized_server_collisions_keep_distinct_remote_bindings(mcp_deps):
    _, _, _, open_mcp_tools = mcp_deps
    calls = []
    dotted = await _start_search_server(mcp_deps, "dotted", calls)
    underscored = await _start_search_server(mcp_deps, "underscored", calls)
    try:
        servers = {
            "my_server": {"url": underscored.url, "tools": ["search"]},
            "my.server": {"url": dotted.url, "tools": ["*"]},
        }
        runs = []
        for entries in (servers, dict(reversed(servers.items()))):
            config = MCPConfig.model_validate({"mcpServers": entries})
            async with open_mcp_tools(config) as (tools, diagnostics):
                assert not diagnostics
                names = [tool.definition.name for tool in tools]
                assert len(set(names)) == 2
                assert names[0] == "mcp__my_server__search"
                assert names[1].startswith(names[0] + "-")
                runs.append(names)
                assert [await tool.execute({}) for tool in tools] == [
                    "dotted",
                    "underscored",
                ]
        assert runs[0] == runs[1]
        assert calls == [("dotted", "search"), ("underscored", "search")] * 2
    finally:
        await underscored.stop()
        await dotted.stop()


async def test_disconnect_after_discovery_backfills_error_and_keeps_run_alive(mcp_deps):
    _, _, _, open_mcp_tools = mcp_deps
    calls = []
    offline = await _start_search_server(mcp_deps, "offline", calls)
    online = await _start_search_server(mcp_deps, "online", calls)
    config = MCPConfig.model_validate(
        {
            "mcpServers": {
                "a": {"url": offline.url, "tools": ["*"]},
                "b": {"url": online.url, "tools": ["*"]},
            }
        }
    )
    requests = []
    events = []

    async def stream(context, options):
        requests.append(context)
        if len(requests) == 1:
            message = AssistantMessage(
                tool_calls=[
                    ToolCall("first", "mcp__a__search", "{}"),
                    ToolCall("second", "mcp__b__search", "{}"),
                ],
                stop_reason="tool_calls",
            )
        else:
            message = AssistantMessage(content="done", stop_reason="stop")
        yield StreamDone("attempt", message)

    try:
        async with asyncio.timeout(5), open_mcp_tools(config) as (tools, diagnostics):
            assert not diagnostics and len(tools) == 2
            await offline.stop()
            result = await agent_loop(
                [UserMessage("Search both")],
                stream_fn=stream,
                tools=tools,
                on_event=events.append,
            )
            assert result.stop_reason == RunStopReason.COMPLETED
            # The same dead session must fail promptly, without reconnecting.
            with pytest.raises(RuntimeError, match="unknown"):
                await tools[0].execute({})
        assert len(requests) == 2
        failed, succeeded = requests[1].messages[-2:]
        assert failed.tool_call_id == "first" and failed.is_error
        assert "unknown" in failed.content and "not retried" in failed.content
        assert succeeded.tool_call_id == "second" and not succeeded.is_error
        assert succeeded.content == "online"
        assert calls == [("online", "search")]
        assert [e.result for e in events if isinstance(e, ToolEnd)] == [
            failed,
            succeeded,
        ]
        assert [e for e in events if isinstance(e, RunEnd)] == [
            RunEnd(RunStopReason.COMPLETED, 2)
        ]
    finally:
        await online.stop()
        await offline.stop()


async def test_invalid_and_external_schemas_are_skipped(mcp_deps):
    Server, types, uvicorn, open_mcp_tools = mcp_deps

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[
                # The server-side Tool model accepts this, but the schema is
                # not a valid JSON Schema (minLength must be an integer).
                _tool(
                    "invalid-keyword",
                    "B",
                    {"type": "object", "properties": {"x": {"minLength": "oops"}}},
                ),
                _tool(
                    "external-ref",
                    "E",
                    {"type": "object", "$ref": "https://example.com/schema.json"},
                ),
                _tool(
                    "internal-ref",
                    "I",
                    {
                        "type": "object",
                        "properties": {"item": {"$ref": "#/$defs/item"}},
                        "$defs": {"item": {"type": "string"}},
                        "required": ["item"],
                    },
                ),
            ],
            next_cursor=None,
        )

    server = Server("schema", on_list_tools=on_list_tools)
    local = await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)
    try:
        config = MCPConfig.model_validate(
            {"mcpServers": {"s": {"url": local.url, "tools": ["*"]}}}
        )
        async with open_mcp_tools(config) as (tools, diagnostics):
            assert [tool.definition.name for tool in tools] == ["mcp__s__internal-ref"]
            assert len(diagnostics) == 2
            assert any("invalid-keyword" in line for line in diagnostics)
            assert any("external-ref" in line for line in diagnostics)
    finally:
        await local.stop()


async def test_result_rendering_merges_text_and_deduplicates_structured(mcp_deps):
    Server, types, uvicorn, open_mcp_tools = mcp_deps

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[
                _tool(
                    "plain",
                    "Text only.",
                    {"type": "object", "properties": {}, "required": []},
                ),
                _tool(
                    "wrapped",
                    "Structured wraps the same text.",
                    {"type": "object", "properties": {}, "required": []},
                ),
                _tool(
                    "mixed",
                    "Structured adds data.",
                    {"type": "object", "properties": {}, "required": []},
                ),
                _tool(
                    "media",
                    "Non-text blocks become hints.",
                    {"type": "object", "properties": {}, "required": []},
                ),
            ],
            next_cursor=None,
        )

    async def on_call_tool(ctx, params):
        if params.name == "plain":
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="just text")]
            )
        if params.name == "wrapped":
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="the value")],
                structured_content={"result": "the value"},
            )
        if params.name == "mixed":
            return types.CallToolResult(
                content=[types.TextContent(type="text", text="visible text")],
                structured_content={"count": 2, "mode": "dual"},
            )
        return types.CallToolResult(
            content=[
                types.TextContent(type="text", text="with attachments"),
                types.ImageContent(type="image", data="AA==", mime_type="image/png"),
                types.AudioContent(type="audio", data="AA==", mime_type="audio/wav"),
            ]
        )

    server = Server("render", on_list_tools=on_list_tools, on_call_tool=on_call_tool)
    local = await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)
    try:
        config = MCPConfig.model_validate(
            {"mcpServers": {"s": {"url": local.url, "tools": ["*"]}}}
        )
        async with open_mcp_tools(config) as (tools, _):
            by_name = {tool.definition.name: tool for tool in tools}
            assert await by_name["mcp__s__plain"].execute({}) == "just text"
            wrapped = await by_name["mcp__s__wrapped"].execute({})
            assert wrapped == "the value"
            assert "Structured result" not in wrapped
            mixed = await by_name["mcp__s__mixed"].execute({})
            assert "visible text" in mixed
            assert 'Structured result (JSON): {"count": 2, "mode": "dual"}' in mixed
            media = await by_name["mcp__s__media"].execute({})
            assert "with attachments" in media
            assert "image/png" in media
            assert "audio/wav" in media
            assert "AA==" not in media
    finally:
        await local.stop()


async def test_large_results_are_truncated_with_notice(mcp_deps):
    Server, types, uvicorn, open_mcp_tools = mcp_deps

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[
                _tool(
                    "big",
                    "Returns a large payload.",
                    {"type": "object", "properties": {}, "required": []},
                )
            ],
            next_cursor=None,
        )

    async def on_call_tool(ctx, params):
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="x" * (80 * 1024))]
        )

    server = Server("big", on_list_tools=on_list_tools, on_call_tool=on_call_tool)
    local = await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)
    try:
        config = MCPConfig.model_validate(
            {"mcpServers": {"s": {"url": local.url, "tools": ["big"]}}}
        )
        async with open_mcp_tools(config) as (tools, _):
            result = await tools[0].execute({})
            encoded = result.encode("utf-8")
            assert len(encoded) < 60 * 1024
            assert "truncated at 50KB" in result
    finally:
        await local.stop()


async def test_business_and_protocol_errors_become_tool_errors(mcp_deps):
    Server, types, uvicorn, open_mcp_tools = mcp_deps

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[
                _tool(
                    "failing",
                    "Always fails.",
                    {"type": "object", "properties": {}, "required": []},
                )
            ],
            next_cursor=None,
        )

    async def on_call_tool(ctx, params):
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="No book titled 'Solaris'.")],
            is_error=True,
        )

    server = Server("err", on_list_tools=on_list_tools, on_call_tool=on_call_tool)
    local = await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)
    try:
        config = MCPConfig.model_validate(
            {"mcpServers": {"s": {"url": local.url, "tools": ["failing"]}}}
        )
        async with open_mcp_tools(config) as (tools, _):
            with pytest.raises(RuntimeError) as excinfo:
                await tools[0].execute({})
            message = str(excinfo.value)
            assert "remote tool reported an error" in message
            assert "No book titled 'Solaris'." in message
    finally:
        await local.stop()


async def test_call_timeout_reports_unknown_result_without_retry(mcp_deps):
    Server, types, uvicorn, open_mcp_tools = mcp_deps
    attempts: list[str] = []

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[
                _tool(
                    "slow",
                    "Sleeps longer than the client timeout.",
                    {"type": "object", "properties": {}, "required": []},
                )
            ],
            next_cursor=None,
        )

    async def on_call_tool(ctx, params):
        attempts.append(params.name)
        await asyncio.sleep(2.0)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="done")]
        )

    server = Server("slow", on_list_tools=on_list_tools, on_call_tool=on_call_tool)
    local = await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)
    try:
        config = MCPConfig.model_validate(
            {"mcpServers": {"s": {"url": local.url, "tools": ["slow"]}}}
        )
        async with open_mcp_tools(config, timeout_seconds=0.3) as (tools, _):
            with pytest.raises(RuntimeError) as excinfo:
                await tools[0].execute({})
            message = str(excinfo.value)
            assert "timed out after 0.3s" in message
            assert "unknown" in message
            assert "not retried" in message
        # Exactly one remote attempt: nothing was silently replayed.
        assert attempts == ["slow"]
    finally:
        await local.stop()


@pytest.mark.parametrize("cancel_scope", [False, True], ids=["call", "whole-run"])
async def test_cancelled_call_propagates_and_cleans_up(mcp_deps, cancel_scope):
    Server, types, uvicorn, open_mcp_tools = mcp_deps
    started = asyncio.Event()

    async def on_list_tools(ctx, params):
        return types.ListToolsResult(
            tools=[
                _tool(
                    "slow",
                    "Sleeps until cancelled.",
                    {"type": "object", "properties": {}, "required": []},
                )
            ],
            next_cursor=None,
        )

    async def on_call_tool(ctx, params):
        started.set()
        await asyncio.sleep(5.0)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="done")]
        )

    server = Server("cancel", on_list_tools=on_list_tools, on_call_tool=on_call_tool)
    local = await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)
    try:
        config = MCPConfig.model_validate(
            {"mcpServers": {"s": {"url": local.url, "tools": ["slow"]}}}
        )

        async def cancel_in_flight(task):
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        async def run():
            async with open_mcp_tools(config) as (tools, _):
                await tools[0].execute({})

        async with asyncio.timeout(5):
            if cancel_scope:
                await cancel_in_flight(asyncio.create_task(run()))
            else:
                async with open_mcp_tools(config) as (tools, _):
                    await cancel_in_flight(asyncio.create_task(tools[0].execute({})))
    finally:
        await local.stop()


async def test_repeated_pagination_cursor_is_detected(mcp_deps):
    Server, types, uvicorn, open_mcp_tools = mcp_deps
    page_requests: list[str | None] = []

    async def on_list_tools(ctx, params):
        cursor = params.cursor if params is not None else None
        page_requests.append(cursor)
        return types.ListToolsResult(
            tools=[_tool("alpha", "A", {"type": "object", "properties": {}})],
            next_cursor="same",
        )

    server = Server("loop", on_list_tools=on_list_tools)
    local = await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)
    try:
        config = MCPConfig.model_validate(
            {"mcpServers": {"s": {"url": local.url, "tools": ["*"]}}}
        )
        async with open_mcp_tools(config) as (tools, diagnostics):
            assert tools == []
            assert len(diagnostics) == 1
            assert "cursor" in diagnostics[0]
        # The loop stopped after the repeated cursor instead of running away.
        assert len(page_requests) <= 3
    finally:
        await local.stop()


async def test_diagnostics_and_config_never_leak_header_values(
    mcp_deps, monkeypatch, tmp_path
):
    """Sanity check that client-side diagnostics stay credential free."""
    Server, types, uvicorn, open_mcp_tools = mcp_deps
    monkeypatch.setenv("SEARCH_API_KEY", "test-key-123")

    async def on_list_tools(ctx, params):
        raise RuntimeError("boom")

    server = Server("diag", on_list_tools=on_list_tools)
    local = await _start_mcp(server.streamable_http_app(host="127.0.0.1"), uvicorn)
    path = tmp_path / "mcp.yaml"
    path.write_text(
        "mcpServers:\n"
        "  authed:\n"
        f"    url: {local.url}\n"
        "    headers:\n"
        '      Authorization: "Bearer ${SEARCH_API_KEY}"\n'
        "    tools: ['*']\n",
        encoding="utf-8",
    )
    try:
        config = load_mcp_config(path)
        async with open_mcp_tools(config) as (tools, diagnostics):
            assert tools == []
            joined = "\n".join(diagnostics)
            assert "test-key-123" not in joined
        rendered = json.dumps(config.model_dump(mode="json"))
        assert "test-key-123" not in rendered
    finally:
        await local.stop()


def test_source_binding_uses_raw_names_and_endpoint_even_on_name_collision(
    mcp_deps, tmp_path
):
    from dataclasses import replace

    from kvagent.runtime import bind_tools, build_tool_snapshots
    from kvagent.tools.mcp.client import _adapt_server_tools
    from tests.session.helpers import make_snapshot

    def adapt(
        server="foo.bar", name="a.b", endpoint="https://test.invalid/mcp", used=None
    ):
        config = MCPConfig.model_validate(
            {"mcpServers": {server: {"url": endpoint, "tools": ["*"]}}}
        )
        sources = {}
        tools, warnings = _adapt_server_tools(
            server,
            config.servers[server],
            [_tool(name, "example", {"type": "object"})],
            None,
            30,
            set() if used is None else used,
            sources,
        )
        assert not warnings
        return tools, sources

    tools, sources = adapt()
    visible = tools[0].definition.name
    assert visible == "mcp__foo_bar__a_b"
    snapshot = replace(
        make_snapshot(tmp_path), tools=build_tool_snapshots(tools, sources=sources)
    )
    assert bind_tools(snapshot, tools, sources=sources) == tuple(tools)
    assert not bind_tools(snapshot, tools)
    assert "https://" not in sources[visible]
    for changed, identities in [
        adapt(server="foo_bar"),
        adapt(name="a_b"),
        adapt(endpoint="https://other.invalid/mcp"),
        adapt(used={visible}),
    ]:
        assert not bind_tools(snapshot, changed, sources=identities)

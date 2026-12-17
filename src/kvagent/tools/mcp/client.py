"""MCP client lifecycle, tool discovery and AgentTool adaptation.

Connects to configured Streamable HTTP MCP servers with the official SDK,
discovers their tools with pagination, filters them through the configured
whitelist, and exposes each approved remote tool as one
:class:`~agent_core.agent.AgentTool` named ``mcp__<server>__<tool>``.

The SDK ships in the optional ``integrations`` extra, so importing this
module without it fails with :data:`SDK_MISSING_MESSAGE`; applications load
the module only when MCP is actually configured. Calls use the SDK
session's single ``call_tool`` request: no automatic retry or replay.
Timeouts, protocol errors and disconnects surface as model-facing messages
that state the remote result is unknown. SDK types stay inside this
module; applications only see ``AgentTool`` objects.
"""

# pyright: reportMissingImports=false
# The SDK ships in the optional ``integrations`` extra; imports are
# resolved when that extra is installed (see the plan's acceptance
# commands) and reported as missing only in the default environment.

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from jsonschema import Draft202012Validator, SchemaError

from agent_core.agent import AgentTool
from agent_core.ai import ToolDefinition
from agent_core.ai.utils.serialize import canonical_json
from kvagent.tools.mcp.config import (
    SDK_MISSING_MESSAGE,
    MCPConfig,
    MCPConfigError,
    MCPServerConfig,
    expand_header_value,
    registered_tool_name,
)

try:  # The SDK ships in the optional `integrations` extra.
    import httpx2
    from mcp import Client, MCPError
    from mcp import types as mcp_types
    from mcp.client.streamable_http import streamable_http_client
    from mcp_types import (
        AudioContent,
        EmbeddedResource,
        ImageContent,
        ResourceLink,
        TextContent,
    )
except ImportError as _sdk_missing:  # pragma: no cover - default environment
    raise ImportError(SDK_MISSING_MESSAGE) from _sdk_missing

__all__ = [
    "SDK_MISSING_MESSAGE",
    "open_mcp_tools",
]

_MAX_RESULT_BYTES = 50 * 1024
"""UTF-8 byte budget for one tool result, matching built-in tools."""

_MAX_ERROR_DETAIL = 300
"""Upper bound for characters quoted from safe server error messages."""

_MAX_PAGES = 1000
"""Defensive cap on ``tools/list`` pages for a single server."""


class _ServerUnavailable(Exception):
    """A server could not be connected or discovered; the run continues."""


def _quote_detail(text: str) -> str:
    """Collapse one server-provided detail to a bounded single line."""
    flattened = " ".join((text or "").split())
    if len(flattened) > _MAX_ERROR_DETAIL:
        flattened = flattened[: _MAX_ERROR_DETAIL - 3] + "..."
    return flattened or "(no detail)"


def _schema_rejection(schema: Any) -> str | None:
    """Explain why a remote input schema cannot be exposed, if it must be.

    Args:
        schema: The ``inputSchema`` value reported by the server.

    Returns:
        ``None`` when the schema is a valid JSON Schema object whose
        references all resolve inside the document. Otherwise a short
        reason used in diagnostics.
    """
    if not isinstance(schema, dict):
        return "input schema is not an object"
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        return f"invalid schema: {exc.message}"
    stack: list[Any] = [schema]
    while stack:
        current = stack.pop()
        if isinstance(current, dict):
            for key, value in current.items():
                if key == "$ref" and isinstance(value, str):
                    if not value.startswith("#"):
                        return f"schema references outside the document: {value!r}"
                else:
                    stack.append(value)
        elif isinstance(current, list):
            stack.extend(current)
    return None


def _render_content_block(block: Any, parts: list[str], hints: list[str]) -> None:
    """Fold one content block into text parts or type-only hints."""
    if isinstance(block, TextContent):
        parts.append(block.text)
    elif isinstance(block, (ImageContent, AudioContent)):
        hints.append(
            f"[server returned a {block.type} block ({block.mime_type}); "
            "content not included]"
        )
    elif isinstance(block, ResourceLink):
        hints.append(
            "[server returned a resource link: " + _quote_detail(block.uri) + "]"
        )
    elif isinstance(block, EmbeddedResource):
        hints.append("[server returned an embedded resource; content not included]")
    else:
        hints.append("[server returned an unsupported content block]")


def _json_equal(text: str, value: Any) -> bool:
    """Report whether ``text`` already renders the JSON ``value``."""
    try:
        return json.loads(text) == value
    except (TypeError, ValueError):
        return False


def _render_result(result: Any) -> str:
    """Render a successful tool result as bounded model-readable text.

    Text blocks are joined in order. A structured result is added as JSON
    unless the text already carries the same content, including the SDK's
    common ``{"result": ...}`` wrapper. Non-text blocks contribute type
    hints only. The final text is capped at 50 KiB with an explicit notice.
    """
    parts: list[str] = []
    hints: list[str] = []
    for block in result.content:
        _render_content_block(block, parts, hints)

    structured = result.structured_content
    if structured is not None:
        candidates: list[Any] = [structured]
        if isinstance(structured, dict) and set(structured) == {"result"}:
            candidates.append(structured["result"])
        duplicate = any(
            part == candidate or _json_equal(part, candidate)
            for part in parts
            for candidate in candidates
        )
        if not parts:
            parts = [json.dumps(structured, ensure_ascii=False)]
        elif not duplicate:
            rendered = json.dumps(structured, ensure_ascii=False)
            parts.append(f"Structured result (JSON): {rendered}")

    text = "\n".join(part for part in parts if part != "")
    if hints:
        text = (text + "\n" if text else "") + "\n".join(hints)
    encoded = text.encode("utf-8")
    if len(encoded) > _MAX_RESULT_BYTES:
        truncated = encoded[:_MAX_RESULT_BYTES]
        # Cut back to a character boundary so the model never sees torn runes.
        while truncated:
            try:
                text = truncated.decode("utf-8")
                break
            except UnicodeDecodeError:
                truncated = truncated[:-1]
        text += (
            f"\n\n[Result truncated at {_MAX_RESULT_BYTES // 1024}KB; call the "
            "tool with narrower arguments if you need earlier output.]"
        )
    return text or "(the tool returned no content)"


def _tool_error(detail: str) -> RuntimeError:
    """Build the model-facing exception for a failed remote tool.

    The Agent Core prefixes the registered tool name when it backfills the
    error, so the message itself stays name-free to avoid duplication.
    """
    return RuntimeError(detail)


def _timeout_message(timeout: float) -> str:
    """Explain a timed-out call without implying the result arrived."""
    return (
        f"the call timed out after {timeout:g}s; the remote result is "
        "unknown and the call was not retried. Rerun the task to reconnect."
    )


def _safe_call_failure(exc: Exception, timeout: float) -> RuntimeError:
    """Convert a transport or protocol failure into an actionable message.

    Raw network exceptions, authentication headers and proxy error pages
    are never forwarded; only the exception kind and, for protocol errors,
    a bounded server message are quoted.
    """
    if isinstance(exc, MCPError):
        # getattr keeps this readable when pyright resolves the SDK as
        # missing in the default environment.
        message: str = getattr(exc, "message", "") or ""
        if "timed out" in message.lower():
            return _tool_error(_timeout_message(timeout))
        if getattr(exc, "code", None) != mcp_types.CONNECTION_CLOSED:
            return _tool_error(f"server error: {_quote_detail(message)}")
    if isinstance(exc, TimeoutError):
        return _tool_error(_timeout_message(timeout))
    return _tool_error(
        "The MCP connection failed. The remote result is unknown and the "
        "call was not retried. Rerun the task to reconnect."
    )


def _build_agent_tool(
    visible_name: str,
    remote_name: str,
    description: str,
    schema: dict[str, Any],
    session: Any,
    timeout: float,
) -> AgentTool:
    """Adapt one approved remote tool to the AgentTool protocol.

    Args:
        visible_name: Registered ``mcp__`` name the model calls.
        remote_name: Original tool name sent in ``tools/call`` requests.
        description: Remote description preserved for the model.
        schema: Validated input schema passed through unchanged.
        session: SDK session used for the single ``call_tool`` request.
        timeout: Per-call timeout in seconds.

    Returns:
        An exclusive (non-concurrent) tool that sends validated arguments
        to the remote server and renders the bounded text result. Business
        errors, protocol errors and timeouts raise so the Agent Core
        backfills the error paired with the original call id.
    """

    async def execute(arguments: dict[str, Any]) -> str:
        try:
            result = await session.call_tool(
                remote_name, arguments, read_timeout_seconds=timeout
            )
        except (KeyboardInterrupt, SystemExit):  # pragma: no cover
            raise
        except Exception as exc:
            raise _safe_call_failure(exc, timeout) from None
        if result.is_error:
            texts = [
                block.text for block in result.content if isinstance(block, TextContent)
            ]
            raise _tool_error(
                f"remote tool reported an error: {_quote_detail('\n'.join(texts))}"
            )
        return _render_result(result)

    return AgentTool(
        definition=ToolDefinition(
            name=visible_name,
            description=description.strip()
            or f"Remote tool {remote_name!r} on this MCP server.",
            parameters=schema,
        ),
        execute=execute,
        concurrency_safe=False,
    )


async def _list_all_tools(session: Any) -> list[Any]:
    """Collect every reported tool, following pagination cursors.

    Args:
        session: Connected SDK session.

    Returns:
        Raw tool declarations across all pages, in server order.

    Raises:
        _ServerUnavailable: On a failed request or a repeated cursor, which
            would otherwise loop forever.
    """
    tools: list[Any] = []
    seen_cursors: set[str] = set()
    cursor: str | None = None
    for _ in range(_MAX_PAGES):
        try:
            result = await session.list_tools(
                params=mcp_types.PaginatedRequestParams(cursor=cursor)
            )
        except Exception as exc:
            raise _ServerUnavailable(
                f"tool discovery failed: {_quote_detail(str(exc))}"
            ) from None
        tools.extend(result.tools)
        next_cursor = result.next_cursor
        if not next_cursor:
            return tools
        if next_cursor in seen_cursors:
            raise _ServerUnavailable(
                "tool discovery repeated a pagination cursor; stopping"
            )
        seen_cursors.add(next_cursor)
        cursor = next_cursor
    raise _ServerUnavailable(f"tool discovery exceeded {_MAX_PAGES} pages")


def _adapt_server_tools(
    server: str,
    config: MCPServerConfig,
    raw_tools: list[Any],
    session: Any,
    timeout: float,
    used: set[str],
    sources: dict[str, str] | None = None,
) -> tuple[list[AgentTool], list[str]]:
    """Filter discovered tools through the whitelist and adapt them.

    Args:
        server: Configured server name.
        config: The server's whitelist.
        raw_tools: Tool declarations from :func:`_list_all_tools`.
        session: SDK session the adapted tools will call.
        timeout: Per-call timeout in seconds.
        used: Names already allocated across all servers in this run.
        sources: Optional output mapping for registered tool identities.

    Returns:
        Adapted tools sorted by their registered name, and per-tool
        diagnostics for whitelisted tools that could not be exposed.
    """
    tools: list[AgentTool] = []
    diagnostics: list[str] = []
    by_name = {tool.name: tool for tool in raw_tools}
    wanted: list[str] | None = None if config.allows_all_tools else list(config.tools)
    for name in wanted if wanted is not None else sorted(by_name):
        raw = by_name.get(name)
        if raw is None:
            diagnostics.append(
                f"MCP server {server!r}: whitelisted tool {name!r} was not "
                "reported by the server and was skipped"
            )
            continue
        rejection = _schema_rejection(raw.input_schema)
        if rejection is not None:
            diagnostics.append(
                f"MCP server {server!r}: tool {name!r} skipped ({rejection})"
            )
            continue
        visible = registered_tool_name(server, name, used)
        if sources is not None:
            identity = canonical_json([server, name, config.url])
            sources[visible] = "mcp:" + hashlib.sha256(identity.encode()).hexdigest()
        tools.append(
            _build_agent_tool(
                visible,
                name,
                raw.description or "",
                raw.input_schema,
                session,
                timeout,
            )
        )
    tools.sort(key=lambda tool: tool.definition.name)
    return tools, diagnostics


@asynccontextmanager
async def _open_server(
    config: MCPServerConfig,
    timeout_seconds: float,
) -> AsyncIterator[tuple[Any, list[Any]]]:
    """Own one SDK transport in a separate task and expose its session.

    The SDK's task group cancels its host task on transport failure. Keep
    both entry and exit in the owner so that a broken server only closes
    its own session. The dispatcher wakes pending calls with MCPError.
    """
    headers = {
        header: expand_header_value(header, value)
        for header, value in config.headers.items()
    }
    ready: asyncio.Future[tuple[Any, list[Any]]] = (
        asyncio.get_running_loop().create_future()
    )
    stop = asyncio.Event()

    async def serve() -> None:
        async with (
            httpx2.AsyncClient(
                timeout=httpx2.Timeout(timeout_seconds, read=300.0),
                headers=headers,
            ) as http_client,
            Client(
                streamable_http_client(config.url, http_client=http_client),
                read_timeout_seconds=timeout_seconds,
            ) as connected,
        ):
            session = connected.session
            ready.set_result((session, await _list_all_tools(session)))
            await stop.wait()

    owner = asyncio.create_task(serve())
    try:
        # Surface startup errors to discovery even if the session never opened.
        await asyncio.wait((ready, owner), return_when=asyncio.FIRST_COMPLETED)
        if owner.done():
            if not owner.cancelled():
                owner.result()
            raise _ServerUnavailable("connection closed during discovery")
        yield ready.result()
    finally:
        if not ready.done():
            owner.cancel()
        stop.set()
        # Collect any transport exception group locally. Cancellation of
        # the caller still propagates through this context manager.
        await asyncio.gather(owner, return_exceptions=True)


def _unwrap_leaves(group: BaseExceptionGroup[Any]) -> list[BaseException]:
    """Flatten an exception group into its leaf exceptions."""
    leaves: list[BaseException] = []
    for exception in group.exceptions:
        if isinstance(exception, BaseExceptionGroup):
            leaves.extend(_unwrap_leaves(exception))
        else:
            leaves.append(exception)
    return leaves


@asynccontextmanager
async def open_mcp_tools(
    config: MCPConfig,
    *,
    timeout_seconds: float = 30.0,
    sources: dict[str, str] | None = None,
) -> AsyncIterator[tuple[list[AgentTool], list[str]]]:
    """Open every configured MCP server and expose its approved tools.

    Args:
        config: Explicit server configuration; nothing is discovered
            implicitly. Header credentials are expanded here, once per
            created client, and never appear in diagnostics.
        timeout_seconds: Connection and per-call timeout in seconds.
        sources: If provided, record the source digest of each registered tool.

    Yields:
        ``(tools, diagnostics)``: the adapted tools of every reachable
        server, sorted by registered name, plus warnings for skipped
        servers and tools. Exiting the context — normally, via exception,
        or via cancellation — closes every created client. Two runs
        opening the same server keep independent connections and views.

    Unavailable servers are skipped during discovery. A later disconnect
    fails calls to that server without cancelling other tools or the run.
    """
    tools: list[AgentTool] = []
    diagnostics: list[str] = []
    used: set[str] = set()
    async with AsyncExitStack() as stack:
        for server_name in sorted(config.servers):
            server = config.servers[server_name]
            try:
                session, raw_tools = await stack.enter_async_context(
                    _open_server(server, timeout_seconds)
                )
                server_tools, warnings = _adapt_server_tools(
                    server_name,
                    server,
                    raw_tools,
                    session,
                    timeout_seconds,
                    used,
                    sources,
                )
            except MCPConfigError as exc:
                diagnostics.append(f"MCP server {server_name!r} skipped: {exc}")
                continue
            except _ServerUnavailable as exc:
                diagnostics.append(f"MCP server {server_name!r} skipped: {exc}")
                continue
            except BaseExceptionGroup as group:
                # The SDK transports run in task groups, so failures raised
                # while their context managers unwind arrive grouped.
                leaves = _unwrap_leaves(group)
                if any(isinstance(leaf, asyncio.CancelledError) for leaf in leaves):
                    raise
                primary = next(
                    (
                        leaf
                        for leaf in leaves
                        if isinstance(leaf, (MCPConfigError, _ServerUnavailable))
                    ),
                    None,
                )
                if primary is not None:
                    diagnostics.append(f"MCP server {server_name!r} skipped: {primary}")
                else:
                    diagnostics.append(
                        f"MCP server {server_name!r} skipped: connection failed "
                        f"({type(leaves[0]).__name__ if leaves else 'unknown'})"
                    )
                continue
            except Exception as exc:
                diagnostics.append(
                    f"MCP server {server_name!r} skipped: connection failed "
                    f"({type(exc).__name__})"
                )
                continue
            tools.extend(server_tools)
            diagnostics.extend(warnings)
        tools.sort(key=lambda tool: tool.definition.name)
        yield tools, diagnostics

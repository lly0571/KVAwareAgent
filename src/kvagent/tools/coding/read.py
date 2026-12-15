"""Workspace-bound text read tool with bounded, line-based pagination.

The tool mirrors Pi's ``read`` parameter names (``path``, ``offset``,
``limit``) but only serves UTF-8 text files inside the bound workspace.
Reading is streamed in a worker thread so the event loop stays responsive,
memory stays bounded and cancellation closes the file handle.

Source: parameter spellings and prompt snippets follow Pi commit
``a56b83d2`` (``packages/coding-agent/src/core/tools/read.ts``), adapted to
text-only reads inside a workspace. Pi is Copyright (c) 2025 badlogic /
Earendil Works contributors, MIT licensed.
"""

from __future__ import annotations

import asyncio
import codecs
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

from agent_core.agent import AgentTool
from agent_core.ai import ToolDefinition
from kvagent.tools._paging import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_LINES,
    Page,
    paginate,
)
from kvagent.tools.coding._workspace import (
    WorkspacePathError,
    canonical_workspace,
    resolve_read_path,
)

__all__ = [
    "PROMPT_GUIDELINES",
    "PROMPT_SNIPPET",
    "create_read_tool",
]

PROMPT_SNIPPET = "Read file contents"
"""One-line system prompt contribution for the read tool."""

PROMPT_GUIDELINES = [
    "Use read to examine files instead of cat or sed.",
    "Paths are resolved relative to the session workspace and must stay inside it.",
]
"""Guideline lines describing how the model should use the read tool."""

_DESCRIPTION = (
    "Read the contents of a text file in the workspace. Output is truncated "
    f"to {DEFAULT_MAX_LINES} lines or {DEFAULT_MAX_BYTES // 1024}KB "
    "(whichever is hit first). Use offset/limit for large files. When you "
    "need the full file, continue with offset until complete."
)

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {
            "type": "string",
            "description": "Path to the file to read (relative or absolute)",
        },
        "offset": {
            "type": "integer",
            "minimum": 1,
            "description": "Line number to start reading from (1-indexed)",
        },
        "limit": {
            "type": "integer",
            "minimum": 1,
            "description": "Maximum number of lines to read",
        },
    },
    "required": ["path"],
    "additionalProperties": False,
}

_CHUNK_SIZE = 64 * 1024
"""Bytes read per raw I/O call; also the cancellation check granularity."""


def _format_size(size: int) -> str:
    """Format a byte count the way Pi's tool notices do."""
    if size < 1024:
        return f"{size}B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f}KB"
    return f"{size / (1024 * 1024):.1f}MB"


def _read_page_sync(
    path: Path,
    offset: int,
    limit: int | None,
    cancel: threading.Event,
    done: threading.Event | None = None,
) -> Page | None:
    """Stream ``path`` in a worker thread and page the requested line range.

    Only the lines the page can show are kept in memory; the remainder of
    the file is scanned for its total line count without retaining content,
    and a strict UTF-8 decoder validates every byte. A line longer than the
    byte cap is never buffered in full.

    Args:
        path: Canonical regular file to read.
        offset: One-based first line to read.
        limit: Optional number of lines the caller asked for.
        cancel: Set by the caller to abort the read early.
        done: Optional event set when the worker finishes and the file
            handle is closed, for cancellation tests.

    Returns:
        The selected page with true total line count, or ``None`` when
        ``cancel`` was set before the page was produced.

    Raises:
        ValueError: If ``offset`` is beyond the last line or the file is not
            valid UTF-8 text.
    """
    window_start = offset - 1
    window_end = offset - 1 + (limit if limit is not None else DEFAULT_MAX_LINES + 1)
    retained: list[str] = []
    used_bytes = 0
    total_lines = 0
    byte_cut = False
    oversized_first: int | None = None
    validator = codecs.getincrementaldecoder("utf-8")("strict")
    buffer = bytearray()
    dropped = 0
    line_index = 0
    try:
        with path.open("rb") as handle:
            while True:
                if cancel.is_set():
                    return None
                chunk = handle.read(_CHUNK_SIZE)
                if not chunk:
                    break
                validator.decode(chunk)
                buffer += chunk
                while True:
                    newline = buffer.find(b"\n")
                    if newline < 0:
                        if len(buffer) > DEFAULT_MAX_BYTES:
                            # The current line already exceeds the byte cap:
                            # stop buffering it and keep only its length.
                            dropped += len(buffer)
                            buffer.clear()
                        break
                    raw = bytes(buffer[:newline])
                    del buffer[: newline + 1]
                    size = dropped + len(raw)
                    dropped = 0
                    if window_start <= line_index < window_end and not byte_cut:
                        if line_index == window_start and size > DEFAULT_MAX_BYTES:
                            oversized_first = size
                            byte_cut = True
                        else:
                            addition = size + (1 if retained else 0)
                            if used_bytes + addition > DEFAULT_MAX_BYTES:
                                byte_cut = True
                            else:
                                retained.append(raw.decode("utf-8-sig"))
                                used_bytes += addition
                    line_index += 1
            validator.decode(b"", True)
            # The last line has no trailing newline; an empty file still has
            # one empty line, matching ``text.split("\n")`` semantics.
            size = dropped + len(buffer)
            if window_start <= line_index < window_end and not byte_cut:
                if line_index == window_start and size > DEFAULT_MAX_BYTES:
                    oversized_first = size
                else:
                    addition = size + (1 if retained else 0)
                    if used_bytes + addition > DEFAULT_MAX_BYTES:
                        byte_cut = True
                    else:
                        retained.append(buffer.decode("utf-8-sig"))
                        used_bytes += addition
            line_index += 1
            total_lines = line_index
    except UnicodeDecodeError as exc:
        raise ValueError(f"File is not valid UTF-8 text: {exc}") from exc
    finally:
        if done is not None:
            done.set()

    if offset > total_lines:
        raise ValueError(
            f"Offset {offset} is beyond end of file ({total_lines} lines total)"
        )
    if oversized_first is not None:
        return Page(
            content="",
            start_line=offset,
            end_line=offset - 1,
            total_lines=total_lines,
            next_offset=None,
            bytes_limit_hit=True,
            first_line_bytes=oversized_first,
        )

    page = paginate("\n".join(retained), offset=1)
    shown = page.end_line
    end_index = window_start + shown
    more = end_index < total_lines
    next_offset = end_index + 1 if more else None
    return replace(
        page,
        start_line=offset,
        end_line=offset + shown - 1,
        total_lines=total_lines,
        next_offset=next_offset,
        bytes_limit_hit=page.bytes_limit_hit or byte_cut,
        line_limit_hit=page.line_limit_hit
        or (shown == DEFAULT_MAX_LINES and more and not page.bytes_limit_hit),
    )


def _format_page(page: Page, limit: int | None) -> str:
    """Render one page with Pi-style continuation notices."""
    if page.first_line_bytes is not None:
        return (
            f"[Line {page.start_line} is {_format_size(page.first_line_bytes)}, "
            f"exceeds the {_format_size(DEFAULT_MAX_BYTES)} limit. The line is "
            "too long to return; use grep to find nearby context or read a "
            "different line range.]"
        )
    text = page.content
    if page.bytes_limit_hit:
        if page.next_offset is not None:
            text += (
                f"\n\n[Showing lines {page.start_line}-{page.end_line} of "
                f"{page.total_lines} ({DEFAULT_MAX_BYTES}-byte limit). "
                f"Use offset={page.next_offset} to continue.]"
            )
        else:
            text += (
                f"\n\n[Showing lines {page.start_line}-{page.end_line} of "
                f"{page.total_lines} ({DEFAULT_MAX_BYTES}-byte limit).]"
            )
    elif page.line_limit_hit:
        text += (
            f"\n\n[Showing lines {page.start_line}-{page.end_line} of "
            f"{page.total_lines}. Use offset={page.next_offset} to continue.]"
        )
    elif limit is not None and page.next_offset is not None:
        remaining = page.total_lines - page.end_line
        text += (
            f"\n\n[{remaining} more lines in file. "
            f"Use offset={page.next_offset} to continue.]"
        )
    return text


def create_read_tool(workspace: Path) -> AgentTool:
    """Build a workspace-bound text read tool.

    Args:
        workspace: Directory the tool is bound to; relative paths are rooted
            here and resolved paths must stay inside it.

    Returns:
        An :class:`~agent_core.agent.AgentTool` named ``read`` that serves
        UTF-8 text files with line-based pagination.

    Raises:
        WorkspacePathError: If ``workspace`` is not an existing directory.
    """
    root = canonical_workspace(workspace)

    async def execute(arguments: dict[str, Any]) -> str:
        raw_path = arguments.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise WorkspacePathError("path must be a non-empty string")
        offset = arguments.get("offset", 1)
        limit = arguments.get("limit")
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 1:
            raise ValueError("offset must be a positive integer")
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
        ):
            raise ValueError("limit must be a positive integer")

        path = resolve_read_path(root, raw_path)
        if path.stat().st_size == 0:
            return "[File is empty.]"

        cancel = threading.Event()
        task = asyncio.create_task(
            asyncio.to_thread(_read_page_sync, path, offset, limit, cancel)
        )
        try:
            page = await task
        except asyncio.CancelledError:
            cancel.set()
            task.cancel()
            raise
        if page is None:
            raise WorkspacePathError("read was interrupted before completing")
        return _format_page(page, limit)

    return AgentTool(
        definition=ToolDefinition(
            name="read",
            description=_DESCRIPTION,
            parameters=_PARAMETERS,
        ),
        execute=execute,
        concurrency_safe=True,
    )

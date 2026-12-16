"""Workspace-bound text read tool with bounded, line-based pagination.

The tool mirrors Pi's ``read`` parameter names (``path``, ``offset``,
``limit``) but only serves UTF-8 text files inside the bound workspace.
Reading is streamed in a worker thread so the event loop stays responsive,
memory stays bounded and cancellation closes the file handle. The streaming
and formatting logic lives in :mod:`kvagent.tools._file_pages` and is shared
with the skill reader.

Source: parameter spellings and prompt snippets follow Pi commit
``a56b83d2`` (``packages/coding-agent/src/core/tools/read.ts``), adapted to
text-only reads inside a workspace. Pi is Copyright (c) 2025 badlogic /
Earendil Works contributors, MIT licensed.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

from agent_core.agent import AgentTool
from agent_core.ai import ToolDefinition
from kvagent.tools._file_pages import format_page, read_file_page_sync
from kvagent.tools._paging import DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES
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
            asyncio.to_thread(read_file_page_sync, path, offset, limit, cancel)
        )
        try:
            page = await task
        except asyncio.CancelledError:
            cancel.set()
            task.cancel()
            raise
        if page is None:
            raise WorkspacePathError("read was interrupted before completing")
        return format_page(page, limit)

    return AgentTool(
        definition=ToolDefinition(
            name="read",
            description=_DESCRIPTION,
            parameters=_PARAMETERS,
        ),
        execute=execute,
        concurrency_safe=True,
    )

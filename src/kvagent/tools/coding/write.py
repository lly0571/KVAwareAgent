"""Workspace-bound file write tool.

Creates or overwrites one file inside the bound workspace, creating parent
directories as needed. Writes are serialized per canonical path with
:func:`~kvagent.tools.coding._workspace.path_write_lock` and committed
atomically, so a failed write never leaves a partial file behind.

English descriptions and prompt constants are adapted from Pi
(earendil-works/pi, commit a56b83d2, MIT License), with the workspace
restriction added and Pi's mutation queue replaced by this project's shared
write lock.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from agent_core.agent.types import AgentTool
from agent_core.ai.types import ToolDefinition
from kvagent.tools.coding._workspace import (
    atomic_write,
    canonical_workspace,
    path_write_lock,
    resolve_write_path,
)

__all__ = [
    "PROMPT_GUIDELINES",
    "PROMPT_SNIPPET",
    "create_write_tool",
]

PROMPT_SNIPPET = "Create or overwrite files"
"""One-line prompt contribution for the write tool."""

PROMPT_GUIDELINES = [
    "Use write only for new files or complete rewrites.",
    "All paths are restricted to the bound workspace.",
]
"""Model-facing guidelines paired with :data:`PROMPT_SNIPPET`."""

_DESCRIPTION = (
    "Write content to a file. Creates the file if it doesn't exist, "
    "overwrites if it does. Automatically creates parent directories. "
    "Paths are restricted to the bound workspace."
)

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {
            "type": "string",
            "description": "Path to the file to write (relative or absolute)",
        },
        "content": {
            "type": "string",
            "description": "Content to write to the file",
        },
    },
    "required": ["path", "content"],
    "additionalProperties": False,
}


def create_write_tool(workspace: Path) -> AgentTool:
    """Build a ``write`` tool bound to one workspace directory.

    Args:
        workspace: Directory the tool is allowed to write into. Relative
            model paths are resolved against it and absolute paths must
            still resolve inside it.

    Returns:
        An :class:`~agent_core.agent.AgentTool` whose ``execute`` accepts
        ``{"path": str, "content": str}`` and returns model-readable text.

    Raises:
        WorkspacePathError: If ``workspace`` is not an existing directory.
    """
    root = canonical_workspace(workspace)

    async def execute(arguments: dict[str, Any]) -> str:
        raw_path = arguments.get("path")
        content = arguments.get("content")
        if not isinstance(raw_path, str):
            raise ValueError("path must be a string")
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        try:
            data = content.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(
                "content contains characters that cannot be encoded as UTF-8"
            ) from exc

        target = await asyncio.to_thread(resolve_write_path, root, raw_path)
        async with path_write_lock(target):
            # Every ancestor of ``target`` is inside ``root`` because
            # ``resolve_write_path`` verified the resolved path, so creating
            # missing parents cannot escape the workspace.
            await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)
            await atomic_write(target, data)
        return f"Successfully wrote {len(data)} bytes to {raw_path}."

    return AgentTool(
        definition=ToolDefinition(
            name="write",
            description=_DESCRIPTION,
            parameters=_PARAMETERS,
        ),
        execute=execute,
    )

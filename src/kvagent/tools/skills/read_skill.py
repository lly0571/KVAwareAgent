"""Skill reading with progressive disclosure for discovered skill packages.

``read_skill`` is the single loader for every discovered skill: the model
first reads ``SKILL.md`` by name, then reads supporting files inside the
same package with a relative path. Only files under the bound skill roots
are served; loading a skill never executes its scripts, and running them
still requires the separately enabled ``bash`` tool.
"""

from __future__ import annotations

import asyncio
import stat
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from agent_core.agent import AgentTool
from agent_core.ai import ToolDefinition
from kvagent.tools._file_pages import format_page, read_file_page_sync
from kvagent.tools._paging import DEFAULT_MAX_BYTES, DEFAULT_MAX_LINES
from kvagent.tools.skills.discovery import SKILL_METADATA_FILENAME, Skill

__all__ = [
    "PROMPT_SNIPPET",
    "create_read_skill_tool",
]

PROMPT_SNIPPET = "Read the instructions of a discovered skill"
"""One-line system prompt contribution for the read_skill tool."""

_DESCRIPTION = (
    "Read a discovered skill's SKILL.md instructions, or one of its "
    "supporting files. Output is truncated to "
    f"{DEFAULT_MAX_LINES} lines or {DEFAULT_MAX_BYTES // 1024}KB "
    "(whichever is hit first). Provide the skill name; path is optional and "
    "resolved inside the skill package."
)

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {
            "type": "string",
            "description": "Name of the skill to read, as listed in the system prompt",
        },
        "path": {
            "type": "string",
            "description": (
                "Optional file inside the skill package, relative to the "
                "skill root (defaults to SKILL.md)"
            ),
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
    "required": ["name"],
    "additionalProperties": False,
}

_UNKNOWN_SKILL = "Unknown skill {name!r}; use one of the names in the system prompt."


def _resolve_skill_file(root: Path, raw_path: str) -> Path:
    """Resolve ``raw_path`` inside one skill package.

    Args:
        root: Canonical skill root directory.
        raw_path: Model-supplied package-relative path.

    Returns:
        The resolved canonical regular file.

    Raises:
        ValueError: If the path is absolute, escapes the skill, does not
            exist or is not a regular file.
    """
    candidate = Path(raw_path)
    if candidate.is_absolute() or raw_path.startswith("/"):
        raise ValueError(f"path must be relative to the skill root: {raw_path!r}")
    if "\x00" in raw_path:
        raise ValueError("path must not contain NUL characters")
    try:
        resolved = (root / candidate).resolve()
    except OSError as exc:
        raise ValueError(f"Cannot resolve path {raw_path!r}: {exc}") from exc
    if not resolved.is_relative_to(root):
        raise ValueError(f"path {raw_path!r} resolves outside the skill package")
    try:
        info = resolved.stat()
    except FileNotFoundError as exc:
        raise ValueError(f"File not found in skill: {raw_path}") from exc
    except OSError as exc:
        raise ValueError(f"Cannot access {raw_path!r}: {exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Not a regular file: {raw_path}")
    return resolved


def create_read_skill_tool(skills: Iterable[Skill]) -> AgentTool:
    """Build the single loader for this run's discovered skills.

    Args:
        skills: The skills discovered for this run; names outside this
            binding are rejected.

    Returns:
        An :class:`~agent_core.agent.AgentTool` named ``read_skill`` that
        serves ``SKILL.md`` and package files with the same pagination as
        the workspace ``read`` tool. Marked concurrency-safe because reads
        never mutate state.
    """
    bound = {skill.name: skill.root for skill in skills}

    async def execute(arguments: dict[str, Any]) -> str:
        name = arguments.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        root = bound.get(name)
        if root is None:
            raise ValueError(_UNKNOWN_SKILL.format(name=name))
        raw_path = arguments.get("path", SKILL_METADATA_FILENAME)
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("path must be a non-empty string")
        offset = arguments.get("offset", 1)
        limit = arguments.get("limit")
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 1:
            raise ValueError("offset must be a positive integer")
        if limit is not None and (
            not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
        ):
            raise ValueError("limit must be a positive integer")

        path = _resolve_skill_file(root, raw_path)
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
            raise ValueError("read_skill was interrupted before completing")
        return format_page(page, limit)

    return AgentTool(
        definition=ToolDefinition(
            name="read_skill",
            description=_DESCRIPTION,
            parameters=_PARAMETERS,
        ),
        execute=execute,
        concurrency_safe=True,
    )

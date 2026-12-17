"""Workspace-bound text and image read tool with bounded pagination.

The tool mirrors Pi's ``read`` parameter names (``path``, ``offset``,
``limit``). Text files are streamed in a worker thread so the event loop
stays responsive, memory stays bounded and cancellation closes the file
handle. Images are detected from a bounded content header (not extension),
read whole within source limits and normalized in a worker thread. Valid
line parameters apply only to text files; images ignore them.

Text paging and formatting live in :mod:`kvagent.tools._file_pages` and are
shared with the skill reader. Image normalization lives in
:mod:`agent_core.ai.images` and is available only with the optional
``vision`` dependency.

Source: parameter spellings and prompt snippets follow Pi commit
``a56b83d2`` (``packages/coding-agent/src/core/tools/read.ts``), adapted to
workspace reads. Pi is Copyright (c) 2025 badlogic / Earendil Works
contributors, MIT licensed.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

from agent_core.agent import AgentTool
from agent_core.ai import ImageContent, InputContent, TextContent, ToolDefinition
from agent_core.ai.images import (
    MAX_IMAGE_BASE64_BYTES,
    MAX_IMAGE_DIMENSION,
    PreparedImage,
    image_processing_available,
)
from kvagent.tools._file_pages import format_page, read_file_page_sync
from kvagent.tools._images import detect_file_kind_sync, read_image_file_sync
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

_IMAGE_DESCRIPTION = (
    "Read the contents of a text file or an image in the workspace. Text "
    f"output is truncated to {DEFAULT_MAX_LINES} lines or "
    f"{DEFAULT_MAX_BYTES // 1024}KB (whichever is hit first); use "
    "offset/limit for large text files and continue with offset when needed. "
    "Images are detected from file content rather than extension and are "
    "returned whole as an image with a short description; offset and limit "
    "apply only to text files."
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


def _image_description(prepared: PreparedImage) -> str:
    """Return a safe English description of a normalized image result."""
    source = (
        f"{prepared.source_width}x{prepared.source_height}"
        if not prepared.orientation_corrected
        else f"{prepared.source_width}x{prepared.source_height} before EXIF orientation"
    )
    parts = [
        f"Read image file [{prepared.mime_type}] "
        f"(source {prepared.source_mime_type}, {source}).",
    ]
    if prepared.orientation_corrected:
        parts.append(
            f"Applied EXIF orientation ({prepared.oriented_width}x"
            f"{prepared.oriented_height})."
        )
    if prepared.mime_type != prepared.source_mime_type:
        parts.append(
            f"Converted from {prepared.source_mime_type} to {prepared.mime_type}."
        )
    if prepared.resized:
        if prepared.byte_limit_resized:
            reason = (
                "to fit the "
                f"{MAX_IMAGE_BASE64_BYTES // (1024 * 1024)} MiB base64 payload "
                "limit"
            )
        else:
            reason = f"to fit the {MAX_IMAGE_DIMENSION}-pixel longest-edge limit"
        parts.append(
            f"Resized from {prepared.oriented_width}x{prepared.oriented_height} "
            f"to {prepared.width}x{prepared.height} {reason}."
        )
    parts.append(
        f"Returned image: {prepared.mime_type}, {prepared.width}x"
        f"{prepared.height}. Metadata removed."
    )
    return " ".join(parts)


def create_read_tool(workspace: Path, *, supports_images: bool = True) -> AgentTool:
    """Build a workspace-bound text and optional image read tool.

    Args:
        workspace: Directory the tool is bound to; relative paths are rooted
            here and resolved paths must stay inside it.
        supports_images: Whether this run may return image blocks. When
            ``False`` image files produce an explicit error result instead of
            silently reading or dropping content. Image descriptions are only
            advertised when this is true and the optional Pillow dependency is
            importable.

    Returns:
        An :class:`~agent_core.agent.AgentTool` named ``read`` that serves
        UTF-8 text files with line-based pagination and normalized images.

    Raises:
        WorkspacePathError: If ``workspace`` is not an existing directory.
    """
    root = canonical_workspace(workspace)
    advertise_images = supports_images and image_processing_available()
    description = _IMAGE_DESCRIPTION if advertise_images else _DESCRIPTION

    async def execute(arguments: dict[str, Any]) -> InputContent:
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
        kind_task = asyncio.create_task(
            asyncio.to_thread(detect_file_kind_sync, path, cancel)
        )
        try:
            kind = await kind_task
        except asyncio.CancelledError:
            cancel.set()
            kind_task.cancel()
            raise
        if kind is None:
            raise WorkspacePathError("read was interrupted before completing")
        if kind == "unsupported_image":
            raise ValueError(
                "Unsupported image format. Supported formats are JPEG, PNG, "
                "static WebP, static GIF and BMP."
            )
        if kind == "image":
            if not supports_images:
                raise ValueError(
                    "Image input is disabled for this run. Use a text file or "
                    "a vision-capable model with the optional vision dependency."
                )
            image_task = asyncio.create_task(
                asyncio.to_thread(read_image_file_sync, path, cancel)
            )
            try:
                prepared = await image_task
            except asyncio.CancelledError:
                cancel.set()
                image_task.cancel()
                raise
            if prepared is None:
                raise WorkspacePathError("read was interrupted before completing")
            description = _image_description(prepared)
            image = ImageContent(
                data=prepared.data,
                mime_type=prepared.mime_type,
                width=prepared.width,
                height=prepared.height,
            )
            return (TextContent(description), image)

        page_task = asyncio.create_task(
            asyncio.to_thread(read_file_page_sync, path, offset, limit, cancel)
        )
        try:
            page = await page_task
        except asyncio.CancelledError:
            cancel.set()
            page_task.cancel()
            raise
        if page is None:
            raise WorkspacePathError("read was interrupted before completing")
        return format_page(page, limit)

    return AgentTool(
        definition=ToolDefinition(
            name="read",
            description=description,
            parameters=_PARAMETERS,
        ),
        execute=execute,
        concurrency_safe=True,
    )

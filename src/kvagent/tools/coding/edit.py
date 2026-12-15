"""Workspace-bound exact-text file edit tool.

Applies one or more ``oldText``/``newText`` replacements to a single file,
all matched against the same original content. The replacement is computed
in pure Python (no ``sed``), preserves the original line endings of every
unchanged region, and commits atomically only after every edit validated
and the file was confirmed unchanged on disk.

English descriptions and prompt constants are adapted from Pi
(earendil-works/pi, commit a56b83d2, MIT License). The first version has no
fuzzy matching; matching is exact after normalizing line endings to LF.
"""

from __future__ import annotations

import asyncio
import difflib
from pathlib import Path
from typing import Any

from agent_core.agent.types import AgentTool
from agent_core.ai.types import ToolDefinition
from kvagent.tools.coding._workspace import (
    atomic_write,
    canonical_workspace,
    path_write_lock,
    resolve_read_path,
)

__all__ = [
    "PROMPT_GUIDELINES",
    "PROMPT_SNIPPET",
    "create_edit_tool",
]

PROMPT_SNIPPET = (
    "Make precise file edits with exact text replacement, including "
    "multiple disjoint edits in one call"
)
"""One-line prompt contribution for the edit tool."""

PROMPT_GUIDELINES = [
    "Use edit for targeted changes. Batch changes to one file in a single call.",
    "Each edits[].oldText must exactly and uniquely match the original file. "
    "Keep matches short and non-overlapping; merge nearby changes without "
    "including large unchanged regions.",
]
"""Model-facing guidelines paired with :data:`PROMPT_SNIPPET`."""

_DESCRIPTION = (
    "Edit a single file using exact text replacement. Every edits[].oldText "
    "must match a unique, non-overlapping region of the original file. If "
    "two changes affect the same block or nearby lines, merge them into one "
    "edit instead of emitting overlapping edits. Do not include large "
    "unchanged regions just to connect distant changes. Paths are restricted "
    "to the bound workspace."
)

_EDIT_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "oldText": {
            "type": "string",
            "description": (
                "Exact text for one targeted replacement. It must be unique "
                "in the original file and must not overlap with any other "
                "edits[].oldText in the same call."
            ),
        },
        "newText": {
            "type": "string",
            "description": "Replacement text for this targeted edit.",
        },
    },
    "required": ["oldText", "newText"],
    "additionalProperties": False,
}

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {
            "type": "string",
            "description": "Path to the file to edit (relative or absolute)",
        },
        "edits": {
            "type": "array",
            "minItems": 1,
            "description": (
                "One or more targeted replacements. Each edit is matched "
                "against the original file, not incrementally. Do not "
                "include overlapping or nested edits. If two changes touch "
                "the same block or nearby lines, merge them into one edit "
                "instead."
            ),
            "items": _EDIT_ITEM_SCHEMA,
        },
    },
    "required": ["path", "edits"],
    "additionalProperties": False,
}

_MAX_DIFF_LINES = 200
"""Upper bound on diff lines returned to the model."""

_MAX_DIFF_BYTES = 8 * 1024
"""Upper bound on UTF-8 bytes of the returned diff."""


class EditError(ValueError):
    """A requested edit batch is invalid or cannot be applied."""


class EditConflictError(EditError):
    """The file changed on disk while the edit batch was being prepared."""


def _split_bom(text: str) -> tuple[str, str]:
    """Separate a leading UTF-8 BOM from the body of ``text``."""
    if text.startswith("\ufeff"):
        return "\ufeff", text[1:]
    return "", text


def _normalize_to_lf(text: str) -> str:
    """Rewrite CRLF and lone CR line endings as LF for matching."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _to_original_offset(body: str, offset: int) -> int:
    """Map an LF-normalized offset back into the original text.

    Only CRLF pairs change length during normalization: the LF of the n-th
    CRLF (at original offset ``p``) sits at ``p - n`` in the normalized
    text. Adding the number of CRLFs before a normalized offset yields the
    original offset, and a range covering that LF covers the whole CRLF.

    Args:
        body: Original file text without the BOM.
        offset: Offset into the LF-normalized version of ``body``.

    Returns:
        The equivalent offset into ``body``.
    """
    crlf_before = 0
    search_from = 0
    while True:
        crlf = body.find("\r\n", search_from)
        if crlf == -1 or crlf - crlf_before >= offset:
            break
        crlf_before += 1
        search_from = crlf + 2
    return offset + crlf_before


def _dominant_ending(body: str) -> str:
    """Return the line ending inserted text should use in this file.

    The dominant ending is the most frequent among CRLF, lone LF and lone
    CR. Files without any line ending default to LF.
    """
    crlf = body.count("\r\n")
    lone_lf = body.count("\n") - crlf
    lone_cr = body.count("\r") - crlf
    if crlf > 0 and crlf >= lone_lf and crlf >= lone_cr:
        return "\r\n"
    if lone_lf > 0:
        return "\n"
    if lone_cr > 0:
        return "\r"
    return "\n"


def _find_occurrences(content: str, needle: str) -> list[int]:
    """Return every start offset of ``needle``, including overlapping hits.

    The search advances one character after each hit so overlapping
    occurrences such as ``"aa"`` inside ``"aaa"`` are all counted.
    """
    positions: list[int] = []
    start = content.find(needle)
    while start != -1:
        positions.append(start)
        start = content.find(needle, start + 1)
    return positions


def _format_diff(old_text: str, new_text: str, path: str) -> str:
    """Build a unified diff truncated to the model-facing limits."""
    lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=path,
        tofile=path,
    )
    kept: list[str] = []
    size = 0
    truncated = False
    for line in lines:
        line_bytes = len(line.encode("utf-8"))
        if len(kept) >= _MAX_DIFF_LINES or size + line_bytes > _MAX_DIFF_BYTES:
            truncated = True
            break
        kept.append(line)
        size += line_bytes
    text = "".join(kept)
    if truncated:
        text += (
            f"... [diff truncated at {_MAX_DIFF_LINES} lines or "
            f"{_MAX_DIFF_BYTES} bytes]\n"
        )
    return text


async def _confirm_unchanged(path: Path, expected: bytes) -> None:
    """Raise when the file changed between the first read and the write.

    This hook is intentionally a module-level function so tests can
    monkeypatch it to inject a concurrent modification between the read and
    the comparison.

    Args:
        path: Canonical file path being edited.
        expected: Bytes observed at the start of the locked section.

    Raises:
        EditConflictError: If the file on disk no longer matches
            ``expected``.
    """
    current = await asyncio.to_thread(path.read_bytes)
    if current != expected:
        raise EditConflictError(
            "File changed on disk while the edit was prepared; nothing was written."
        )


def _validate_arguments(
    arguments: dict[str, Any],
) -> tuple[str, list[tuple[str, str]]]:
    """Defensively re-check argument types for direct ``execute`` calls.

    Args:
        arguments: Raw argument mapping, possibly bypassing schema checks.

    Returns:
        The model-supplied path text and the ``(oldText, newText)`` pairs.

    Raises:
        ValueError: If the structure or types are invalid.
    """
    raw_path = arguments.get("path")
    if not isinstance(raw_path, str):
        raise ValueError("path must be a string")
    edits = arguments.get("edits")
    if not isinstance(edits, list) or not edits:
        raise ValueError("edits must be a non-empty array")
    pairs: list[tuple[str, str]] = []
    for index, item in enumerate(edits):
        if not isinstance(item, dict):
            raise ValueError(f"edits[{index}] must be an object")
        old_text = item.get("oldText")
        new_text = item.get("newText")
        if not isinstance(old_text, str) or not isinstance(new_text, str):
            raise ValueError(
                f"edits[{index}].oldText and edits[{index}].newText must be strings"
            )
        pairs.append((old_text, new_text))
    return raw_path, pairs


def create_edit_tool(workspace: Path) -> AgentTool:
    """Build an ``edit`` tool bound to one workspace directory.

    Conflict semantics: the whole read-validate-compare-write sequence runs
    inside the shared per-path write lock. The file is read once, every edit
    is validated against that same original content, and the bytes are read
    again immediately before the atomic replacement. If the second read
    differs, an :class:`EditConflictError` is raised and nothing is written.
    A modification that happens before the lock is acquired is simply
    incorporated because the first read happens inside the lock.

    Args:
        workspace: Directory the tool is allowed to edit files in.

    Returns:
        An :class:`~agent_core.agent.AgentTool` whose ``execute`` accepts
        ``{"path": str, "edits": [{"oldText": str, "newText": str}, ...]}``.

    Raises:
        WorkspacePathError: If ``workspace`` is not an existing directory.
    """
    root = canonical_workspace(workspace)

    async def execute(arguments: dict[str, Any]) -> str:
        raw_path, pairs = _validate_arguments(arguments)
        target = await asyncio.to_thread(resolve_read_path, root, raw_path)
        async with path_write_lock(target):
            original = await asyncio.to_thread(target.read_bytes)
            try:
                text = original.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise EditError(
                    f"File is not valid UTF-8 and cannot be edited: {raw_path}"
                ) from exc

            bom, body = _split_bom(text)
            normalized = _normalize_to_lf(body)

            # Locate every edit against the same original content, then map
            # the matches back to original offsets.
            matches: list[tuple[int, int, str]] = []
            for index, (old_text, new_text) in enumerate(pairs):
                old_normalized = _normalize_to_lf(old_text)
                if not old_normalized:
                    raise EditError(
                        f"edits[{index}].oldText must not be empty in {raw_path}."
                    )
                positions = _find_occurrences(normalized, old_normalized)
                if not positions:
                    raise EditError(
                        f"Could not find edits[{index}].oldText in {raw_path}. "
                        "The oldText must match exactly including all "
                        "whitespace and newlines."
                    )
                if len(positions) > 1:
                    raise EditError(
                        f"Found {len(positions)} occurrences of "
                        f"edits[{index}].oldText in {raw_path}. Each oldText "
                        "must be unique. Please provide more context to make "
                        "it unique."
                    )
                matches.append(
                    (
                        _to_original_offset(body, positions[0]),
                        _to_original_offset(body, positions[0] + len(old_normalized)),
                        _normalize_to_lf(new_text),
                    )
                )

            matches.sort(key=lambda match: match[0])
            for previous, current in zip(matches, matches[1:], strict=False):
                if previous[1] > current[0]:
                    raise EditError(
                        "Two edits overlap in "
                        f"{raw_path}. Merge them into one edit or target "
                        "disjoint regions."
                    )

            # Unchanged regions keep their original bytes and line endings;
            # inserted text uses the file's dominant line ending.
            ending = _dominant_ending(body)
            parts: list[str] = []
            position = 0
            for start, end, new_text in matches:
                parts.append(body[position:start])
                parts.append(new_text.replace("\n", ending))
                position = end
            parts.append(body[position:])
            new_text_full = bom + "".join(parts)
            new_bytes = new_text_full.encode("utf-8")

            await _confirm_unchanged(target, original)
            # ``mode=None`` keeps the existing file's permission bits.
            await atomic_write(target, new_bytes)

        count = len(matches)
        result = f"Successfully replaced {count} block(s) in {raw_path}."
        diff = _format_diff(text, new_text_full, raw_path)
        if diff:
            result += "\n" + diff
        return result

    return AgentTool(
        definition=ToolDefinition(
            name="edit",
            description=_DESCRIPTION,
            parameters=_PARAMETERS,
        ),
        execute=execute,
    )

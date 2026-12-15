"""Workspace-bound code search tool backed by the local ripgrep binary.

The tool mirrors Pi's ``grep`` parameter names (``pattern``, ``path``,
``glob``, ``ignoreCase``, ``literal``, ``context``, ``limit``) and streams
``rg --json`` output through :func:`asyncio.create_subprocess_exec`. The
search root is the bound workspace; every requested path is validated to
stay inside it and ripgrep never follows symlinks out of the workspace.

Source: parameter spellings, notices and prompt snippets follow Pi commit
``a56b83d2`` (``packages/coding-agent/src/core/tools/grep.ts``), adapted to
workspace boundaries and a fixed local ``rg``. Pi is Copyright (c) 2025
badlogic / Earendil Works contributors, MIT licensed.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
import re
import shutil
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agent_core.agent import AgentTool
from agent_core.ai import ToolDefinition
from kvagent.tools.coding._workspace import (
    WorkspacePathError,
    canonical_workspace,
)

__all__ = [
    "PROMPT_GUIDELINES",
    "PROMPT_SNIPPET",
    "RIPGREP_MISSING_MESSAGE",
    "create_grep_tool",
    "find_ripgrep",
]

PROMPT_SNIPPET = "Search file contents for patterns (respects .gitignore)"
"""One-line system prompt contribution for the grep tool."""

PROMPT_GUIDELINES = [
    "Use grep to search file contents instead of shelling out to rg or grep.",
    "Searches run inside the session workspace with ripgrep and respect "
    ".gitignore; use read to inspect full lines around a match.",
]
"""Guideline lines describing how the model should use the grep tool."""

RIPGREP_MISSING_MESSAGE = (
    "grep tool omitted: ripgrep (rg) was not found on PATH. Install "
    "ripgrep to enable code search; the read tool still works."
)
"""Message shown when assembly skips the grep tool because rg is missing."""

DEFAULT_MATCH_LIMIT = 100
"""Default upper bound on matches for one grep call."""

MAX_MATCH_LIMIT = 500
"""Hard upper bound on the ``limit`` argument."""

DEFAULT_MAX_OUTPUT_BYTES = 50 * 1024
"""Upper bound on the UTF-8 bytes of the returned grep output."""

GREP_MAX_LINE_LENGTH = 500
"""Maximum characters kept per matched or context line."""

_DESCRIPTION = (
    "Search file contents for a pattern inside the workspace. Returns "
    "matching lines with relative file paths and line numbers. Respects "
    f".gitignore. Output is truncated to {DEFAULT_MATCH_LIMIT} matches or "
    f"{DEFAULT_MAX_OUTPUT_BYTES // 1024}KB (whichever is hit first). Long "
    f"lines are truncated to {GREP_MAX_LINE_LENGTH} chars."
)

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "pattern": {
            "type": "string",
            "description": "Search pattern (regex or literal string)",
        },
        "path": {
            "type": "string",
            "description": "Directory or file to search (default: workspace root)",
        },
        "glob": {
            "type": "string",
            "description": (
                "Filter files by glob pattern relative to path, e.g. "
                "'src/**/*.ts'. Without '/', e.g. '*.ts', it matches file "
                "names at any depth"
            ),
        },
        "ignoreCase": {
            "type": "boolean",
            "description": "Case-insensitive search (default: false)",
        },
        "literal": {
            "type": "boolean",
            "description": (
                "Treat pattern as literal string instead of regex (default: false)"
            ),
        },
        "context": {
            "type": "integer",
            "minimum": 0,
            "description": "Number of lines to show before and after each match (default: 0)",
        },
        "limit": {
            "type": "integer",
            "minimum": 1,
            "maximum": MAX_MATCH_LIMIT,
            "description": f"Maximum number of matches to return (default: {DEFAULT_MATCH_LIMIT})",
        },
    },
    "required": ["pattern"],
    "additionalProperties": False,
}

_GLOB_LEADING_DOT_RE = re.compile(r"^(!?)(?:\./)+")


def find_ripgrep(which: Callable[[str], str | None] = shutil.which) -> str | None:
    """Locate the ripgrep binary on PATH.

    Args:
        which: Lookup function, injectable for tests. Defaults to
            :func:`shutil.which`.

    Returns:
        The absolute path to ``rg``, or ``None`` when it is not installed.
    """
    return which("rg")


def _decode_rg_text(value: Any) -> str:
    """Decode one ripgrep JSON text field, including base64 ``bytes``."""
    if isinstance(value, dict):
        text = value.get("text")
        if isinstance(text, str):
            return text
        encoded = value.get("bytes")
        if isinstance(encoded, str):
            with contextlib.suppress(Exception):
                return base64.b64decode(encoded).decode("utf-8", "replace")
    return ""


class _GrepCollector:
    """Bounded collector for one ripgrep ``--json`` stream.

    Attributes:
        lines: Output lines collected so far, in stream order.
        match_count: Number of match events counted against the limit.
        match_limit_reached: Whether another match proved the limit cut
            results off.
        byte_limit_reached: Whether the output byte cap stopped collection.
        lines_truncated: Whether any line was shortened to the char cap.
        stop: Whether collection should stop reading the stream.
    """

    def __init__(
        self,
        *,
        match_limit: int,
        context: int,
        max_bytes: int,
        format_path: Callable[[str], str],
    ) -> None:
        self.match_limit = match_limit
        self.context = context
        self.max_bytes = max_bytes
        self.format_path = format_path
        self.lines: list[str] = []
        self.output_bytes = 0
        self.match_count = 0
        self.match_limit_reached = False
        self.byte_limit_reached = False
        self.lines_truncated = False
        self.stop = False
        self._limit_hit = False
        self._trailing_file: str | None = None
        self._trailing_end = 0

    def feed(self, raw_line: bytes) -> None:
        """Parse and collect one ``--json`` line, ignoring malformed events."""
        if self.stop or not raw_line.strip():
            return
        try:
            event = json.loads(raw_line)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return
        if not isinstance(event, dict):
            return
        event_type = event.get("type")
        if event_type not in ("match", "context"):
            return
        data = event.get("data")
        if not isinstance(data, dict):
            return
        path_text = _decode_rg_text(data.get("path"))
        line_number = data.get("line_number")
        if (
            not path_text
            or not isinstance(line_number, int)
            or isinstance(line_number, bool)
        ):
            return
        line_text = _decode_rg_text(data.get("lines"))
        is_match = event_type == "match"

        if self._limit_hit:
            in_window = (
                path_text == self._trailing_file and line_number <= self._trailing_end
            )
            if in_window:
                self._push(path_text, line_number, line_text, is_match=False)
            if is_match:
                self.match_limit_reached = True
                self.stop = True
            return

        self._push(path_text, line_number, line_text, is_match=is_match)
        if is_match:
            self.match_count += 1
            if self.match_count >= self.match_limit:
                self._limit_hit = True
                self._trailing_file = path_text
                self._trailing_end = line_number + self.context

    def _push(
        self, path_text: str, line_number: int, line_text: str, *, is_match: bool
    ) -> None:
        """Append one formatted line unless the byte cap stopped collection."""
        relative = self.format_path(path_text)
        if line_text.endswith("\n"):
            line_text = line_text[:-1]
        if line_text.endswith("\r"):
            line_text = line_text[:-1]
        if len(line_text) > GREP_MAX_LINE_LENGTH:
            line_text = line_text[:GREP_MAX_LINE_LENGTH] + "... [truncated]"
            self.lines_truncated = True
        prefix = (
            f"{relative}:{line_number}: " if is_match else f"{relative}-{line_number}- "
        )
        line = prefix + line_text
        line_bytes = len(line.encode("utf-8")) + 1
        if self.output_bytes + line_bytes > self.max_bytes:
            self.byte_limit_reached = True
            if self.match_count or line_bytes > self.max_bytes:
                self.stop = True
                return
            # Leading context alone filled the buffer. Drop it rather than
            # stop before the first match has arrived.
            self.lines.clear()
            self.output_bytes = 0
        self.lines.append(line)
        self.output_bytes += line_bytes


def _resolve_search_path(root: Path, raw: str | None) -> tuple[Path, bool]:
    """Resolve a grep search target inside ``root``.

    Args:
        root: Canonical workspace directory.
        raw: Model-supplied relative or absolute path, or ``None`` for the
            workspace root.

    Returns:
        The canonical target path and whether it is a directory.

    Raises:
        WorkspacePathError: If the path is empty, escapes the workspace or
            does not exist.
    """
    if raw is None:
        return root, True
    if not isinstance(raw, str) or not raw.strip():
        raise WorkspacePathError("path must be a non-empty string")
    if "\x00" in raw:
        raise WorkspacePathError("path must not contain NUL characters")
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise WorkspacePathError(f"Cannot resolve path {raw!r}: {exc}") from exc
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise WorkspacePathError(
            f"Path {raw!r} resolves outside the workspace"
        ) from exc
    try:
        info = resolved.stat()
    except FileNotFoundError as exc:
        raise WorkspacePathError(f"Path not found: {raw}") from exc
    except OSError as exc:
        raise WorkspacePathError(f"Cannot access {raw!r}: {exc}") from exc
    if stat.S_ISDIR(info.st_mode):
        return resolved, True
    if not stat.S_ISREG(info.st_mode):
        raise WorkspacePathError(f"Not a regular file or directory: {raw}")
    return resolved, False


def _build_args(
    pattern: str,
    glob: str | None,
    ignore_case: bool,
    literal: bool,
    context: int,
    search_path: Path,
    is_dir: bool,
) -> list[str]:
    """Assemble the ripgrep argument array for one search.

    The pattern is passed with ``-e`` so a leading dash is never read as an
    option, and ``--`` separates the remaining path arguments. ``--follow``
    is never enabled, so symlinked directories are not traversed.
    """
    args = ["--no-config", "--json", "--line-number", "--color=never", "--hidden"]
    if ignore_case:
        args.append("--ignore-case")
    if literal:
        args.append("--fixed-strings")
    if glob:
        args.extend(["--glob", _GLOB_LEADING_DOT_RE.sub(r"\1", glob)])
    if context > 0:
        args.extend(["--context", str(context)])
    args.extend(["-e", pattern, "--", "." if is_dir else str(search_path)])
    return args


def _kill_process(process: asyncio.subprocess.Process) -> None:
    """Send SIGKILL to a still-running subprocess."""
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.kill()


async def _run_ripgrep(
    rg_path: str,
    args: list[str],
    cwd: Path,
    collector: _GrepCollector,
) -> _GrepCollector:
    """Run ripgrep, stream its JSON output and bound the collected results.

    Args:
        rg_path: Absolute path to the ``rg`` binary.
        args: Argument array from :func:`_build_args`.
        cwd: Working directory for the search.
        collector: Collector limiting matches and output bytes.

    Returns:
        The collector after the process finished or was stopped.

    Raises:
        ValueError: If ripgrep exits with an error code such as an invalid
            regex, keeping its stderr message.
        asyncio.CancelledError: If the surrounding task is cancelled; the
            subprocess is killed and reaped before propagation.
    """
    process = await asyncio.create_subprocess_exec(
        rg_path,
        *args,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout = process.stdout
    stderr = process.stderr
    if stdout is None or stderr is None:
        raise ValueError("failed to capture ripgrep output pipes")
    stderr_task = asyncio.create_task(stderr.read())
    buffer = b""
    try:
        while not collector.stop:
            chunk = await stdout.read(65536)
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                raw, _, buffer = buffer.partition(b"\n")
                collector.feed(raw)
        if not collector.stop and buffer.strip():
            collector.feed(buffer)
    except asyncio.CancelledError:
        stderr_task.cancel()
        _kill_process(process)
        try:
            await process.wait()
        except BaseException:
            pass
        raise
    if not collector.stop:
        # stdout hit EOF; let ripgrep exit naturally before deciding.
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=5)
    _kill_process(process)
    await process.wait()
    stderr_bytes = await stderr_task
    if not collector.stop and process.returncode not in (0, 1):
        message = stderr_bytes.decode("utf-8", "replace").strip() or (
            f"ripgrep exited with code {process.returncode}"
        )
        raise ValueError(f"ripgrep failed: {message}")
    return collector


def create_grep_tool(
    workspace: Path,
    *,
    rg_path: str | None = None,
) -> AgentTool | None:
    """Build a workspace-bound ripgrep search tool, or ``None`` without rg.

    Assembly discovers ripgrep once: call :func:`find_ripgrep` and pass the
    result here. When ``rg_path`` is ``None`` the tool is omitted and the
    caller should surface :data:`RIPGREP_MISSING_MESSAGE`; ``read`` keeps
    working without it.

    Args:
        workspace: Directory the search is bound to.
        rg_path: Absolute path to ``rg``, or ``None`` when not found.

    Returns:
        An :class:`~agent_core.agent.AgentTool` named ``grep`, or ``None``
        when ripgrep is unavailable.

    Raises:
        WorkspacePathError: If ``workspace`` is not an existing directory.
    """
    if rg_path is None:
        return None
    root = canonical_workspace(workspace)

    async def execute(arguments: dict[str, Any]) -> str:
        pattern = arguments.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("pattern must be a non-empty string")
        raw_path = arguments.get("path")
        glob = arguments.get("glob")
        ignore_case = bool(arguments.get("ignoreCase", False))
        literal = bool(arguments.get("literal", False))
        context = arguments.get("context", 0)
        limit = arguments.get("limit", DEFAULT_MATCH_LIMIT)
        if not isinstance(context, int) or isinstance(context, bool) or context < 0:
            raise ValueError("context must be a non-negative integer")
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 1
            or limit > MAX_MATCH_LIMIT
        ):
            raise ValueError(f"limit must be an integer in 1..{MAX_MATCH_LIMIT}")

        search_path, is_dir = _resolve_search_path(root, raw_path)

        def format_path(raw: str) -> str:
            if is_dir:
                return raw.removeprefix("./")
            try:
                return str(Path(raw).resolve().relative_to(root))
            except ValueError:
                return os.path.basename(raw)

        collector = _GrepCollector(
            match_limit=limit,
            context=context,
            max_bytes=DEFAULT_MAX_OUTPUT_BYTES,
            format_path=format_path,
        )
        args = _build_args(
            pattern, glob, ignore_case, literal, context, search_path, is_dir
        )
        cwd = search_path if is_dir else root
        await _run_ripgrep(rg_path, args, cwd, collector)

        if collector.match_count == 0 and not collector.byte_limit_reached:
            return "No matches found."
        notices: list[str] = []
        if collector.match_limit_reached:
            suggested = min(limit * 2, MAX_MATCH_LIMIT)
            notices.append(
                f"{limit} matches limit reached. Use limit={suggested} for "
                "more, or refine the pattern"
            )
        if collector.byte_limit_reached:
            notices.append(
                f"{DEFAULT_MAX_OUTPUT_BYTES}-byte limit reached. Refine the "
                "pattern or narrow the search path"
            )
        if collector.lines_truncated:
            notices.append(
                f"Some lines truncated to {GREP_MAX_LINE_LENGTH} chars. Use "
                "the read tool to see full lines"
            )
        text = "\n".join(collector.lines)
        if notices:
            text += "\n\n[" + ". ".join(notices) + "]"
        return text

    return AgentTool(
        definition=ToolDefinition(
            name="grep",
            description=_DESCRIPTION,
            parameters=_PARAMETERS,
        ),
        execute=execute,
        concurrency_safe=True,
    )

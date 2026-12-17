"""Run one question through the Agent Core with local model tools.

The example assembles a fixed tool snapshot from a preset, discovers Skills
and opens configured MCP servers, renders an English system prompt from the
tools that are actually available, and calls
:func:`agent_core.agent.agent_loop` once with the bound Chat model inside
the MCP client lifetime. Visible answer deltas go to standard output. Tool
call numbers, safe parameter summaries, result sizes, errors and notices go
to standard error without echoing file contents, full arguments or
reasoning.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import sys
import time
import unicodedata
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, TextIO

from agent_core.agent import (
    AgentEvent,
    AgentTool,
    ContextCompacted,
    ContextPrepared,
    RunEnd,
    RunStopReason,
    TextDelta,
    ThinkingDelta,
    ThinkingEnd,
    ThinkingStart,
    ToolEnd,
    ToolStart,
    agent_loop,
)
from agent_core.agent.context import ContextBudget, ContextManager
from agent_core.agent.types import (
    DEFAULT_TOOL_TIMEOUT_S,
    StreamFn,
    validate_tool_timeout,
)
from agent_core.ai import (
    AIClient,
    Context,
    ImageContent,
    InputContent,
    ModelRef,
    RequestOptions,
    TextContent,
    ToolCall,
    UserMessage,
    extract_text,
    iter_content_blocks,
)
from agent_core.ai.compat import resolve_profile
from agent_core.ai.events import StreamEvent
from kvagent.prompts import (
    ProjectInstructionsError,
    PromptSnapshot,
    SkillInfo,
    build_prompt,
    load_template,
)
from kvagent.router import (
    NodePrefixIndex,
    TurnHashObserver,
    TurnObservation,
)
from kvagent.runtime import (
    SessionManager,
    SessionRuntimeError,
    authorized_skills,
    build_model_snapshot,
    build_tool_snapshots,
    check_new_session_access,
    check_session_authorization,
    skill_digest,
)
from kvagent.store import (
    RunConfig,
    SessionSnapshot,
    SkillSnapshot,
)
from kvagent.tools.coding.bash import create_bash_tool
from kvagent.tools.coding.edit import create_edit_tool
from kvagent.tools.coding.grep import create_grep_tool
from kvagent.tools.coding.read import create_read_tool
from kvagent.tools.coding.write import create_write_tool
from kvagent.tools.mcp import MCPConfig, load_mcp_config
from kvagent.tools.research import (
    FetchProvider,
    ResearchConfigError,
    SearchProvider,
    create_web_fetch_tool,
    create_web_search_tool,
)
from kvagent.tools.research.providers.tavily import TavilyProvider
from kvagent.tools.skills import (
    SKILL_METADATA_FILENAME,
    create_read_skill_tool,
    discover_skills,
)

DEFAULT_MODELS = Path(__file__).with_name("models.yaml")
PRESETS = ("readonly", "coding", "research")


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser for the minimal agent example."""
    parser = argparse.ArgumentParser(
        description=(
            "Ask one question through the Agent Core using a local Chat model "
            "and workspace tools."
        )
    )
    parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Question to ask the agent (required unless a session query mode is used)",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=None,
        help="Workspace directory bound to file tools (default: current directory)",
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=DEFAULT_MODELS,
        help="YAML model catalog (default: examples/models.yaml next to this file)",
    )
    parser.add_argument(
        "--provider",
        default=None,
        help="Provider id in the model catalog (default: local-chat)",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model id under the provider (default: fast)",
    )
    parser.add_argument(
        "--preset",
        choices=PRESETS,
        default=None,
        help=(
            "Tool preset: readonly (read and grep), coding (adds write, edit "
            "and bash), or research (web_search and web_fetch via Tavily); "
            "default: readonly"
        ),
    )
    parser.add_argument(
        "--tool-timeout",
        type=_positive_seconds,
        metavar="SECONDS",
        help=f"Per-tool timeout (default: {DEFAULT_TOOL_TIMEOUT_S:g} seconds). Bash can override it.",
    )
    parser.add_argument(
        "--max-turns",
        type=_positive_int,
        default=None,
        help="Maximum logical model calls (default: 15)",
    )
    parser.add_argument(
        "--show-thinking",
        action="store_true",
        help=(
            "Show model reasoning text on stderr when the provider returns it "
            "(default: off)"
        ),
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help=(
            "Show tool return text on stderr; detailed output may contain "
            "sensitive content from local files, command output or web pages "
            "(default: off)"
        ),
    )
    parser.add_argument(
        "--context-window",
        type=_positive_int,
        help=(
            "Set a missing context window or shrink the configured window for "
            "this run (requires --max-output-tokens if shrinking below the "
            "configured output limit)"
        ),
    )
    parser.add_argument(
        "--max-output-tokens",
        type=_positive_int,
        help=(
            "Override the main request output limit and its reserved output "
            "budget for this run"
        ),
    )
    parser.add_argument(
        "--no-compact",
        action="store_true",
        help="Disable automatic compaction and overflow recovery",
    )
    parser.add_argument(
        "--no-project-instructions",
        action="store_true",
        help="Do not load the workspace root AGENTS.md into the system prompt",
    )
    parser.add_argument(
        "--show-context",
        action="store_true",
        help=(
            "Show static prefix digest, token estimate and compaction details "
            "on stderr without printing prompt or summary text"
        ),
    )
    parser.add_argument(
        "--no-skills",
        action="store_true",
        help=(
            "Disable automatic discovery of project and user skills; the "
            "read_skill tool and skills prompt section are omitted"
        ),
    )
    parser.add_argument(
        "--mcp-config",
        type=Path,
        help=(
            "YAML file with explicit MCP server configuration under a "
            "top-level mcpServers key; remote tools may have write access, "
            "preset restrictions only constrain built-in tools"
        ),
    )
    parser.add_argument(
        "--kv-node",
        default="local",
        help=(
            "Inference node that serves this run and owns the turn level "
            "prefix records (default: local)"
        ),
    )
    parser.add_argument(
        "--turn-hash-log",
        type=Path,
        help="Append one JSON line per main request with the prefix prediction",
    )
    parser.add_argument(
        "--no-turn-hash",
        action="store_true",
        help="Disable turn level prefix observation; --turn-hash-log is ignored",
    )
    parser.add_argument(
        "--session-db",
        type=Path,
        default=None,
        help=(
            "Session database path (default: ~/.kvagent/sessions.sqlite3); "
            "use the same database for later list, show, resume and close"
        ),
    )
    parser.add_argument(
        "--ephemeral",
        action="store_true",
        help="Run only in memory without creating or accessing a session database",
    )
    parser.add_argument(
        "--allow-cloud",
        action="store_true",
        help=(
            "Authorize cloud use for a new or ephemeral session. The "
            "current model catalog must also allow cloud access"
        ),
    )
    session_group = parser.add_argument_group("session management")
    session_group.add_argument(
        "--list-sessions",
        action="store_true",
        help="List sessions ordered by most recent update",
    )
    session_group.add_argument(
        "--show-session",
        metavar="SESSION_ID",
        help="Show committed history and runs of one session",
    )
    session_group.add_argument(
        "--resume",
        dest="resume_session_id",
        metavar="SESSION_ID",
        help="Continue an existing session with a new question",
    )
    session_group.add_argument(
        "--close-session",
        metavar="SESSION_ID",
        help="Close a session; history stays readable and new runs are refused",
    )
    return parser


def _positive_seconds(text: str) -> float:
    """Parse a positive finite timeout in seconds."""
    value = float(text)
    validate_tool_timeout(value)
    return value


def _positive_int(text: str) -> int:
    """Parse a positive integer for argparse."""
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _find_ripgrep() -> str | None:
    """Locate ripgrep without downloading it."""
    return shutil.which("rg")


def build_preset_tools(
    preset: str,
    workspace: Path,
    *,
    find_rg: Callable[[], str | None] | None = None,
    search_provider: SearchProvider | None = None,
    fetch_provider: FetchProvider | None = None,
    supports_images: bool = False,
) -> tuple[list[AgentTool], list[str]]:
    """Assemble the fixed tool list for one preset.

    Args:
        preset: One of ``PRESETS``.
        workspace: Workspace directory for file and shell tools.
        find_rg: Optional lookup used to find ripgrep; defaults to
            :func:`shutil.which`.
        search_provider: Backend for ``web_search`` in the research preset.
        fetch_provider: Backend for ``web_fetch`` in the research preset.
        supports_images: Whether the read tool of readonly/coding presets may
            return image blocks. The CLI sets this from the resolved model's
            ``supports_images`` capability.

    Returns:
        The tools to pass to :func:`agent_loop` and human-readable notices
        about omitted capabilities.

    Raises:
        ValueError: If the preset is unknown or a research provider is missing.
        WorkspacePathError: If the workspace is not an existing directory.
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    notices: list[str] = []
    if preset == "research":
        if search_provider is None or fetch_provider is None:
            return [], [
                "research providers unavailable: web_search and web_fetch are "
                "disabled; any saved declaration stays visible but cannot run."
            ]
        return [
            create_web_search_tool(search_provider),
            create_web_fetch_tool(fetch_provider),
        ], notices

    root = workspace.expanduser().resolve()
    tools: list[AgentTool] = [create_read_tool(root, supports_images=supports_images)]
    rg_path = (find_rg or _find_ripgrep)()
    if rg_path is None:
        notices.append(
            "ripgrep (rg) not found: the grep tool is disabled; read is still available."
        )
    else:
        grep_tool = create_grep_tool(root, rg_path=rg_path)
        if grep_tool is not None:
            tools.append(grep_tool)
    if preset == "coding":
        tools.extend(
            [
                create_write_tool(root),
                create_edit_tool(root),
                create_bash_tool(root),
            ]
        )
    return tools, notices


def build_system_prompt(
    tools: Sequence[AgentTool],
    *,
    preset: str,
    workspace: Path,
    model_name: str | None = None,
    provider_id: str | None = None,
    model_id: str | None = None,
    append_system_prompt: str | None = None,
    custom_prompt: str | None = None,
    force_system_prompt: str | None = None,
    no_project_instructions: bool = False,
) -> str:
    """Render a deterministic English system prompt for the actual tools.

    Args:
        tools: Tools that will be sent to the model.
        preset: Preset that selected the tools.
        workspace: Workspace path shown to coding assistants.
        model_name: Backend model name for the model section.
        provider_id: Provider id for the model section.
        model_id: Model configuration id for the model section.
        append_system_prompt: Extra instructions kept after the default sections.
        custom_prompt: Replaces the default role, tools, rules and docs sections.
        force_system_prompt: Used verbatim as the complete system text.
        no_project_instructions: Skip loading the workspace AGENTS.md file.

    Returns:
        The static system prompt text for this tool snapshot.
    """
    snapshot = build_prompt(
        preset=preset,
        tools=tools,
        workspace=workspace,
        model_name=model_name,
        provider_id=provider_id,
        model_id=model_id,
        append_system_prompt=append_system_prompt,
        custom_prompt=custom_prompt,
        force_system_prompt=force_system_prompt,
        include_project_instructions=not no_project_instructions,
    )
    return snapshot.system_text


_SUMMARY_WIDTH = 160
"""Suggested upper bound on the characters of a tool parameter summary."""

_ERROR_WIDTH = 300
"""Upper bound on the characters of a one-line error detail."""

_URL_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>]+")
_BEARER_RE = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]+")
_SECRET_FIELD_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|token|"
    r"secret|password|passwd|authorization)\s*([=:])\s*[^\s&;,'\"]+"
)
_SECRET_FLAG_RE = re.compile(
    r"(?i)(--?(?:api[_-]?key|token|secret|password|passwd|access[_-]?token|"
    r"auth[_-]?token|authorization)(?:=|\s+))([^\s'\"]+)"
)
_SECRET_TOKEN_RES = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\btvly-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{8,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{8,}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{8,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{12,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}\b"),
)
_SIMPLE_COMMAND_RE = re.compile(r"[A-Za-z0-9_./@%+:,=-]+(?: [A-Za-z0-9_./@%+:,=-]+)*")
_ENV_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*")
_SENSITIVE_COMMAND_RE = re.compile(
    r"(?i)\b(password|passwd|secret|token|api[_-]?key|authorization|"
    r"credential|bearer)\b"
)


def _strip_url_details(match: re.Match[str]) -> str:
    """Remove userinfo, query strings and fragments from one URL match."""
    url = match.group(0)
    cut = len(url)
    for marker in ("?", "#"):
        index = url.find(marker)
        if index != -1:
            cut = min(cut, index)
    url = url[:cut]
    scheme, separator, rest = url.partition("://")
    authority, slash, path = rest.partition("/")
    if "@" in authority:
        authority = authority.rsplit("@", 1)[1]
    return f"{scheme}{separator}{authority}{slash}{path}"


def _sanitize_inline(text: str) -> str:
    """Make diagnostic text safe for one terminal line.

    Control and format characters are hidden behind spaces, URL userinfo,
    query strings and fragments are removed, and common credential forms are
    redacted.
    """
    visible = "".join(
        " "
        if unicodedata.category(char).startswith("C") or char in "\u2028\u2029"
        else char
        for char in text
    )
    visible = _URL_RE.sub(_strip_url_details, visible)
    visible = _BEARER_RE.sub(r"\1 [redacted]", visible)
    visible = _SECRET_FIELD_RE.sub(r"\1\2[redacted]", visible)
    visible = _SECRET_FLAG_RE.sub(r"\1[redacted]", visible)
    for pattern in _SECRET_TOKEN_RES:
        visible = pattern.sub("[redacted]", visible)
    return " ".join(visible.split())


def _clip(text: str, limit: int) -> str:
    """Bound text to at most ``limit`` characters."""
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _display_value(value: str) -> str:
    """Format one sanitized value as a single ``key=value`` token."""
    sanitized = _sanitize_inline(value)
    if not sanitized:
        return '""'
    if any(char.isspace() or char in '"=' for char in sanitized):
        return json.dumps(sanitized, ensure_ascii=False)
    return sanitized


def _format_parameters(parts: list[tuple[str, str]]) -> str:
    """Join sanitized parameter pairs into a bounded single-line summary."""
    return _clip(
        " ".join(f"{key}={_display_value(value)}" for key, value in parts),
        _SUMMARY_WIDTH,
    )


def _byte_count(text: str) -> int:
    """Count UTF-8 bytes of text, tolerating stray surrogate characters."""
    return len(text.encode("utf-8", errors="replace"))


def _string_argument(arguments: dict[str, Any], key: str) -> str | None:
    """Return a string argument only when its parsed value has that type."""
    value = arguments.get(key)
    return value if isinstance(value, str) else None


def _integer_argument(arguments: dict[str, Any], key: str) -> int | None:
    """Return an integer argument only when its parsed value has that type."""
    value = arguments.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _describe_command(command: str) -> tuple[str, str | None]:
    """Return a command name and, when safe, a bounded single-line preview."""
    stripped = command.strip()
    if not stripped:
        return "(empty)", None
    tokens = stripped.split()
    executable = next(
        (token for token in tokens if not _ENV_ASSIGNMENT_RE.fullmatch(token)),
        None,
    )
    if executable is None:
        return "(empty)", None
    name = _sanitize_inline(executable.rsplit("/", 1)[-1] or executable) or "(empty)"
    safe = (
        _SIMPLE_COMMAND_RE.fullmatch(stripped) is not None
        and not tokens[0].startswith("-")
        and "=" not in tokens[0]
        and _SENSITIVE_COMMAND_RE.search(stripped) is None
        and _sanitize_inline(stripped) == stripped
    )
    if not safe:
        return name, None
    return name, _clip(stripped, 80)


def _tool_parameters(name: str, arguments: dict[str, Any]) -> list[tuple[str, str]]:
    """Select documented summary fields from correctly typed arguments."""
    parts: list[tuple[str, str]] = []

    def add_string(key: str) -> None:
        value = _string_argument(arguments, key)
        if value is not None:
            parts.append((key, value))

    def add_integer(key: str) -> None:
        value = _integer_argument(arguments, key)
        if value is not None:
            parts.append((key, str(value)))

    if name == "read":
        add_string("path")
        add_integer("offset")
        add_integer("limit")
    elif name == "grep":
        add_string("pattern")
        add_string("path")
        add_string("glob")
    elif name == "write":
        add_string("path")
        content = _string_argument(arguments, "content")
        if content is not None:
            parts.append(("bytes", str(_byte_count(content))))
    elif name == "edit":
        add_string("path")
        edits = arguments.get("edits")
        if isinstance(edits, list):
            parts.append(("edits", str(len(edits))))
    elif name == "bash":
        command = _string_argument(arguments, "command")
        if command is not None:
            command_name, preview = _describe_command(command)
            parts.append(("command", command_name))
            if preview is not None:
                parts.append(("preview", preview))
    elif name == "web_search":
        add_string("query")
        add_integer("limit")
    elif name == "web_fetch":
        add_string("source")
        add_integer("offset")
        add_integer("limit")
    elif name == "read_skill":
        add_string("name")
        add_string("path")
        add_integer("offset")
        add_integer("limit")
    return parts


def _plain_text(content: InputContent) -> str:
    """Return text content without ever stringifying block objects or bytes."""
    return content if isinstance(content, str) else extract_text(content)


def _image_blocks(content: InputContent) -> list[ImageContent]:
    if isinstance(content, str):
        return []
    return [
        block
        for block in iter_content_blocks(content)
        if isinstance(block, ImageContent)
    ]


def _image_summary(content: InputContent) -> str | None:
    """Describe image blocks safely without bytes, base64 or data URLs."""
    images = _image_blocks(content)
    if not images:
        return None
    details = ", ".join(
        f"{image.mime_type} {image.width}x{image.height}" for image in images
    )
    noun = "image" if len(images) == 1 else "images"
    return f"returned {len(images)} {noun} ({details})"


def _result_detail(name: str, content: InputContent, arguments: dict[str, Any]) -> str:
    """Summarize a successful result without implying complete output size."""
    image_detail = _image_summary(content)
    if image_detail is not None:
        return image_detail
    text = _plain_text(content)
    if name == "write":
        return "wrote file"
    if name == "edit":
        edits = arguments.get("edits")
        if isinstance(edits, list):
            suffix = "" if len(edits) == 1 else "s"
            return f"replaced {len(edits)} block{suffix}"
        return "replaced"
    if name == "bash":
        if text == "(no output)":
            return "succeeded, no output"
        return f"succeeded, returned {_byte_count(text):,} bytes"
    if name == "grep":
        if text == "No matches found.":
            return "no matches"
        return f"returned {_byte_count(text):,} bytes"
    if name == "web_search":
        if text.startswith("No results found"):
            return "no results"
        return f"returned {_byte_count(text):,} bytes"
    return f"returned {_byte_count(text):,} bytes"


def _one_line(text: str, *, limit: int = _ERROR_WIDTH) -> str:
    """Sanitize and collapse an error detail to one bounded line."""
    stripped = text.strip()
    first = stripped.splitlines()[0] if stripped else ""
    cleaned = _sanitize_inline(first) or "(no detail)"
    return _clip(cleaned, limit)


def _terminal_safe(text: str) -> str:
    """Replace terminal control characters while keeping line breaks."""
    characters: list[str] = []
    for char in text:
        if char == "\n":
            characters.append(char)
        elif char == "\t":
            characters.append("    ")
        elif unicodedata.category(char).startswith("C") or char in "\u2028\u2029":
            characters.append("\ufffd")
        else:
            characters.append(char)
    return "".join(characters)


class _OutputRenderer:
    """Render one CLI run's events to standard output and error.

    A fresh renderer is created for every run, so call numbers and pending
    records never leak between runs. Starts and ends are correlated by
    ``(turn, call.id)``; the displayed number is the short increasing index
    assigned when the start notification arrives. Elapsed time is measured
    from the start notification, after any concurrency-queue wait.
    """

    def __init__(
        self,
        *,
        stdout: TextIO,
        stderr: TextIO,
        known_tools: Collection[str],
        show_thinking: bool = False,
        verbose: bool = False,
        show_context: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._out = stdout
        self._err = stderr
        self._known_tools = frozenset(known_tools)
        self._show_thinking = show_thinking
        self._verbose = verbose
        self._show_context = show_context
        self._clock = clock
        self._pending: dict[tuple[int, str], tuple[int, float]] = {}
        self._next_sequence = 0
        self._wrote_text = False
        self._text_ends_with_newline = True
        self._thinking_open = False
        self._thinking_header_shown = False
        self._stderr_at_line_start = True

    def handle(self, event: AgentEvent) -> None:
        """Render one ordered agent event."""
        if isinstance(event, ContextPrepared):
            self._close_thinking()
            if self._show_context:
                self._write_stderr(self._context_prepared_line(event))
        elif isinstance(event, ContextCompacted):
            self._close_thinking()
            self._write_stderr(self._context_compacted_line(event))
        elif isinstance(event, TextDelta):
            self._close_thinking()
            self._out.write(event.text)
            self._out.flush()
            self._wrote_text = True
            self._text_ends_with_newline = event.text.endswith("\n")
        elif isinstance(event, ThinkingStart):
            if self._show_thinking:
                self._close_thinking()
                self._thinking_open = True
        elif isinstance(event, ThinkingDelta):
            if self._show_thinking:
                self._write_thinking(event.text)
        elif isinstance(event, ThinkingEnd):
            if self._show_thinking:
                self._close_thinking()
        elif isinstance(event, ToolStart):
            self._close_thinking()
            self._next_sequence += 1
            sequence = self._next_sequence
            self._pending[(event.turn, event.call.id)] = (sequence, self._clock())
            self._write_stderr(self._start_line(event.call, sequence))
        elif isinstance(event, ToolEnd):
            self._close_thinking()
            self._render_tool_end(event, *self._take_record(event))
        elif isinstance(event, RunEnd):
            self._close_thinking()
            self._pending.clear()

    def finish(self, *, answer_finished: bool = True) -> None:
        """Close open output and drop unfinished call records.

        Args:
            answer_finished: Whether to add the trailing answer newline when
                visible text did not end with one. Cancellation keeps the
                already written answer bytes untouched.
        """
        self._close_thinking()
        self._pending.clear()
        if answer_finished and self._wrote_text and not self._text_ends_with_newline:
            self._out.write("\n")
            self._out.flush()

    def _context_prepared_line(self, event: ContextPrepared) -> str:
        """Format a safe one-line static prefix and estimate summary."""
        reason = _sanitize_inline(event.continue_reason.value) or "unknown"
        prefix = _sanitize_inline(event.prefix_hash)[:12] or "(none)"
        input_text = (
            str(event.estimated_input_tokens)
            if event.estimated_input_tokens is not None
            else "?"
        )
        reserved = (
            str(event.reserved_output_tokens)
            if event.reserved_output_tokens is not None
            else "?"
        )
        return (
            f"[context] turn={event.turn} reason={reason} "
            f"version={event.context_version} prefix={prefix} "
            f"input~{input_text} reserved={reserved}"
        )

    def _context_compacted_line(self, event: ContextCompacted) -> str:
        """Format compaction counts and timing without exposing summary text."""
        elapsed = (
            f"{event.summary_duration_ms:.0f} ms"
            if event.summary_duration_ms is not None
            else "? ms"
        )
        line = (
            f"[context] compacted v{event.context_version}: "
            f"{event.tokens_before} -> {event.tokens_after} tokens, "
            f"retained prefix ~{event.retained_prefix_tokens}, summary {elapsed}"
        )
        if self._show_context and event.summary_usage is not None:
            usage = event.summary_usage
            line += (
                f", usage in={usage.input_tokens} out={usage.output_tokens}"
                f" reasoning={usage.reasoning_tokens}"
            )
        return line

    def _write_stderr(self, line: str) -> None:
        """Write one complete diagnostic line and flush it."""
        print(line, file=self._err, flush=True)
        self._stderr_at_line_start = True

    def _write_thinking(self, text: str) -> None:
        """Stream one reasoning fragment to stderr without buffering a block."""
        if not self._thinking_open:
            # Tolerate a delta without a start, as an external event source
            # might deliver only raw fragments.
            self._thinking_open = True
        if not self._thinking_header_shown:
            self._err.write("[thinking] ")
            self._thinking_header_shown = True
        safe = _terminal_safe(text)
        self._err.write(safe)
        self._err.flush()
        self._stderr_at_line_start = safe.endswith("\n")

    def _close_thinking(self) -> None:
        """Finish an open reasoning block with a line break when needed."""
        if not self._thinking_open:
            return
        if self._thinking_header_shown and not self._stderr_at_line_start:
            self._err.write("\n")
            self._err.flush()
            self._stderr_at_line_start = True
        self._thinking_open = False
        self._thinking_header_shown = False

    def _take_record(self, event: ToolEnd) -> tuple[int, float]:
        """Pop the start record, or allocate one defensively when missing."""
        key = (event.turn, event.call.id)
        record = self._pending.pop(key, None)
        if record is None:
            # A call should always start before it ends; keep output ordered
            # and visible even when an external event source skips the start.
            self._next_sequence += 1
            return self._next_sequence, self._clock()
        return record

    def _start_line(self, call: ToolCall, sequence: int) -> str:
        """Build a call-start line showing only safe parsed parameters."""
        name = _sanitize_inline(call.name) or "(unknown)"
        parameters = ""
        if call.parse_error is None and call.name in self._known_tools:
            parts = _tool_parameters(call.name, call.arguments)
            if parts:
                parameters = " " + _format_parameters(parts)
        return f"[tool] {name} #{sequence}{parameters}"

    def _render_tool_end(
        self, event: ToolEnd, sequence: int, started_at: float
    ) -> None:
        """Print one timing line and, in verbose mode, the returned text."""
        elapsed_ms = round(max(0.0, (self._clock() - started_at) * 1000))
        name = _sanitize_inline(event.call.name) or "(unknown)"
        if event.result.is_error:
            detail = _one_line(_plain_text(event.result.content))
            self._write_stderr(
                f"[tool error] {name} #{sequence}: {detail} · {elapsed_ms} ms"
            )
            return
        detail = _result_detail(
            event.call.name, event.result.content, event.call.arguments
        )
        self._write_stderr(f"[tool ok] {name} #{sequence} {detail} · {elapsed_ms} ms")
        if self._verbose:
            content = event.result.content
            if isinstance(content, str):
                for line in _terminal_safe(content).splitlines():
                    self._write_stderr(f"  | {line}")
                return
            for block in iter_content_blocks(content):
                if isinstance(block, TextContent):
                    for line in _terminal_safe(block.text).splitlines():
                        self._write_stderr(f"  | {line}")
                elif isinstance(block, ImageContent):
                    self._write_stderr(
                        f"  | [image: {block.mime_type}, {block.width}x{block.height}]"
                    )


def _turn_hash_line(observation: TurnObservation, err: TextIO, enabled: bool) -> None:
    """Print one prefix prediction on stderr when context details are shown."""
    if not enabled:
        return
    if observation.skipped is not None:
        detail = f"skipped={observation.skipped}"
    else:
        cache = (
            "unreported"
            if observation.cache_read_tokens is None
            else str(observation.cache_read_tokens)
        )
        detail = (
            f"depth={len(observation.chain) - 1} "
            f"shared={observation.logical_shared_tokens}"
            f"/{observation.estimated_input_tokens} "
            f"cache_read={cache} recorded={int(observation.recorded)}"
        )
    print(f"[turn-hash] #{observation.sequence} {detail}", file=err)


@asynccontextmanager
async def _maybe_mcp_tools(
    config: MCPConfig | None,
    sources: dict[str, str],
) -> AsyncIterator[tuple[list[AgentTool], list[str]]]:
    """Yield configured MCP tools, or empty results without a config.

    Args:
        config: Parsed MCP configuration, or ``None`` to skip MCP entirely.
        sources: Output mapping of registered names to source digests.

    Yields:
        ``(tools, diagnostics)`` from :func:`open_mcp_tools` while every
        client connection stays open, or empty values when no configuration
        was supplied.
    """
    if config is None:
        yield [], []
        return
    # Loaded lazily so runs without --mcp-config never import the SDK.
    from kvagent.tools.mcp.client import open_mcp_tools

    async with open_mcp_tools(config, sources=sources) as (tools, diagnostics):
        yield tools, diagnostics


def default_session_db() -> Path:
    """Return the default per-user session database path."""
    return Path.home() / ".kvagent" / "sessions.sqlite3"


def _skill_snapshots(skills: Sequence[Any]) -> tuple[SkillSnapshot, ...]:
    """Freeze discovered skills with their file digests."""
    records: list[SkillSnapshot] = []
    for skill in skills:
        try:
            digest = skill_digest(skill)
        except OSError:
            continue
        records.append(
            SkillSnapshot(
                name=skill.name,
                description=skill.description,
                root=str(skill.root.resolve()),
                loader="read_skill",
                digest=digest,
            )
        )
    return tuple(records)


def _build_session_snapshot(
    *,
    preset: str,
    max_turns: int,
    tool_timeout_s: float,
    max_output_tokens: int | None,
    context_window: int | None,
    no_compact: bool,
    enable_skills: bool,
    no_project_instructions: bool,
    model: Any,
    prompt: PromptSnapshot,
    tools: Sequence[AgentTool],
    skills: Sequence[Any],
    budget: ContextBudget | None,
    tool_sources: Mapping[str, str] | None = None,
) -> SessionSnapshot:
    """Assemble the immutable snapshot persisted when a session is created."""
    config = RunConfig(
        preset=preset,
        max_turns=max_turns,
        max_tool_concurrency=4,
        tool_timeout_s=tool_timeout_s,
        max_output_tokens=max_output_tokens,
        context_window=context_window,
        no_compact=no_compact,
        enable_skills=enable_skills,
        no_project_instructions=no_project_instructions,
    )
    return SessionSnapshot(
        config=config,
        model=model,
        prompt=prompt,
        tools=build_tool_snapshots(tools, sources=tool_sources),
        skills=_skill_snapshots(skills),
        budget=budget,
        namespace=prompt.namespace,
        prefix_hash=prompt.prefix_hash,
    )


def _content_preview(content: InputContent, *, verbose: bool) -> str:
    """Render message content with placeholder-only images."""
    if isinstance(content, str):
        text = content
    else:
        parts: list[str] = []
        for block in iter_content_blocks(content):
            if isinstance(block, TextContent):
                parts.append(block.text)
            elif isinstance(block, ImageContent):
                parts.append(
                    f"[image: {block.mime_type}, {block.width}x{block.height}]"
                )
        text = "\n".join(parts)
    if verbose:
        return _terminal_safe(text)
    cleaned = _terminal_safe(text)
    if len(cleaned) > 400:
        return cleaned[:397] + "..."
    return cleaned


def _print_history(
    messages: Sequence[Any],
    *,
    out: TextIO,
    verbose: bool = False,
    show_thinking: bool = False,
) -> None:
    """Print committed history with reasoning, images and output hidden by default."""
    from agent_core.ai import AssistantMessage as _AssistantMessage
    from agent_core.ai import ToolResultMessage as _ToolResultMessage
    from agent_core.ai import UserMessage as _UserMessage

    for index, message in enumerate(messages):
        if isinstance(message, _UserMessage):
            name = f" name={message.name}" if message.name else ""
            print(
                f"[{index}] user{name}: "
                + _content_preview(message.content, verbose=verbose),
                file=out,
            )
        elif isinstance(message, _AssistantMessage):
            header = f"[{index}] assistant"
            if message.stop_reason:
                header += f" stop={message.stop_reason}"
            print(f"{header}:", file=out)
            if message.thinking:
                if show_thinking:
                    print(
                        "  thinking: "
                        + _terminal_safe(message.thinking).replace("\n", "\n    "),
                        file=out,
                    )
                else:
                    print("  thinking: [hidden]", file=out)
            if message.content:
                print(
                    "  "
                    + _content_preview(message.content, verbose=verbose).replace(
                        "\n", "\n  "
                    ),
                    file=out,
                )
            for call in message.tool_calls:
                arguments = _sanitize_inline(
                    json.dumps(call.arguments, ensure_ascii=False, sort_keys=True)
                )
                arguments = _clip(arguments, 200)
                error = f" parse_error={call.parse_error!r}" if call.parse_error else ""
                print(
                    f"  call id={call.id} name={call.name} args={arguments}{error}",
                    file=out,
                )
        elif isinstance(message, _ToolResultMessage):
            status = "error" if message.is_error else "ok"
            print(
                f"[{index}] tool_result name={message.tool_name} "
                f"id={message.tool_call_id} status={status}:",
                file=out,
            )
            text = _content_preview(message.content, verbose=verbose)
            shown = (
                text if verbose else _clip(text.splitlines()[0] if text else "", 160)
            )
            omitted = "" if verbose else " [full output hidden; use --verbose]"
            print(f"  {shown}{omitted}", file=out)
        else:  # pragma: no cover - only the three message types are stored
            print(f"[{index}] {type(message).__name__}", file=out)


async def _list_sessions_command(manager: SessionManager, *, out: TextIO) -> int:
    """Print session summaries to stdout."""
    sessions = await manager.list_sessions()
    if not sessions:
        print("No sessions.", file=out)
        return 0
    for summary in sessions:
        state = "closed" if summary.closed else "open"
        last = summary.last_run_result or "-"
        print(
            f"{summary.session_id} updated={summary.updated_at} {state} "
            f"preset={summary.preset} "
            f"model={summary.provider_id}/{summary.model_id} "
            f"messages={summary.message_count} runs={summary.run_count} "
            f"last={last} workspace={summary.workspace}",
            file=out,
        )
    return 0


async def _show_session_command(
    manager: SessionManager,
    session_id: str,
    *,
    out: TextIO,
    args: argparse.Namespace,
) -> int:
    """Print one session's metadata, runs, checkpoint and committed history."""
    detail = await manager.get_session(session_id)
    history = await manager.load_history(session_id)
    record = detail.session
    snapshot = detail.snapshot
    print(f"Session: {record.session_id}", file=out)
    print(f"Workspace: {record.workspace}", file=out)
    print(f"Source: {record.source}", file=out)
    print(f"Preset: {snapshot.config.preset}", file=out)
    print(
        f"Model: {snapshot.model.provider_id}/{snapshot.model.model_id} "
        f"({snapshot.model.model}, api={snapshot.model.api})",
        file=out,
    )
    print(
        f"Created: {record.created_at} Updated: {record.updated_at} "
        f"Closed: {record.closed_at or 'no'}",
        file=out,
    )
    print(
        f"Cloud authorized: {'yes' if record.allow_cloud else 'no'} | "
        f"Messages: {detail.message_count} | Runs: {len(detail.runs)}",
        file=out,
    )
    if history.checkpoint is not None:
        cp = history.checkpoint
        print(
            f"Checkpoint: version={cp.version} covered_until={cp.covered_until} "
            f"prefix={cp.prefix_hash[:12]} tokens={cp.tokens_before}->{cp.tokens_after}",
            file=out,
        )
    else:
        print(
            f"Checkpoint: none (max version {history.max_checkpoint_version})",
            file=out,
        )
    for run in detail.runs:
        error = run.error or "-"
        if run.result == "cancelled":
            prefix = f"Turn {run.turns} · " if run.turns else ""
            error = f"{prefix}CancelledError"
            if run.error == "store_error":
                error += " (store_error)"
        print(
            f"Run: {run.run_id} started={run.started_at} "
            f"ended={run.ended_at or 'active'} result={run.result or '-'} "
            f"stop={run.stop_reason or '-'} turns={run.turns} "
            f"error={error}",
            file=out,
        )
    print("History:", file=out)
    _print_history(
        history.messages,
        out=out,
        verbose=bool(args.verbose),
        show_thinking=bool(args.show_thinking),
    )
    return 0


async def _close_session_command(
    manager: SessionManager, session_id: str, *, out: TextIO
) -> int:
    """Close one session idempotently and report it."""
    record = await manager.close(session_id)
    print(f"Closed session {record.session_id}.", file=out)
    return 0


async def run_question(
    question: str,
    *,
    client: AIClient,
    ref: ModelRef,
    workspace: Path,
    preset: str = "readonly",
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    find_rg: Callable[[], str | None] | None = None,
    search_provider: SearchProvider | None = None,
    fetch_provider: FetchProvider | None = None,
    max_turns: int = 15,
    tool_timeout_s: float = DEFAULT_TOOL_TIMEOUT_S,
    show_thinking: bool = False,
    verbose: bool = False,
    context_window: int | None = None,
    max_output_tokens: int | None = None,
    no_compact: bool = False,
    no_project_instructions: bool = False,
    show_context: bool = False,
    enable_skills: bool = True,
    user_skills_dir: Path | None = None,
    mcp_config: MCPConfig | None = None,
    clock: Callable[[], float] | None = None,
    turn_hash: bool = True,
    kv_node: str = "local",
    turn_hash_log: Path | None = None,
    session_db: Path | None = None,
    session_manager: SessionManager | None = None,
    resume_session_id: str | None = None,
    allow_cloud: bool = False,
    session_source: str = "cli",
) -> int:
    """Run one question through the agent loop and return a process exit code.

    Args:
        question: User question passed as the initial message.
        client: Open AI client that provides the chat model.
        ref: Chat model reference to bind.
        workspace: Workspace directory for file tools.
        preset: Tool preset to assemble.
        stdout: Stream for visible answer text; defaults to ``sys.stdout``.
        stderr: Stream for tool summaries, notices and errors; defaults to
            ``sys.stderr``.
        find_rg: Optional ripgrep lookup override for tests.
        search_provider: Search backend for the research preset.
        fetch_provider: Fetch backend for the research preset.
        max_turns: Maximum logical model calls.
        tool_timeout_s: Default execution timeout per tool call in seconds.
        show_thinking: Show reasoning text on stderr when the provider streams
            it. The model's reasoning configuration is not changed.
        verbose: Show returned tool text on stderr. Detailed output may contain
            sensitive content from local files, commands or web pages.
        context_window: Explicit total context window. It can supply a
            missing model window or shrink an existing one; enlarging a
            configured window is rejected.
        max_output_tokens: Override the main request output limit and the
            reserved output budget for this run.
        no_compact: Disable automatic compaction and overflow recovery.
        no_project_instructions: Do not inject the workspace root AGENTS.md.
        show_context: Print prefix digest, token estimates and compaction
            details on stderr without exposing prompt or summary text.
        enable_skills: Discover project and user skills and bind the shared
            ``read_skill`` loader; ``False`` omits both, as ``--no-skills``
            does for untrusted workspaces and baseline runs.
        user_skills_dir: Overrides the user-level skills directory for
            tests; ``None`` uses ``~/.agents/skills``.
        mcp_config: Explicit MCP server configuration. Tools of reachable
            servers join the snapshot; failures become diagnostics and the
            built-in tools keep working. ``None`` never touches MCP.
        clock: Monotonic clock used to measure tool elapsed time; defaults to
            :func:`time.monotonic`. Tests can inject a controlled clock.
        turn_hash: Observe the turn level hash of each main request against an
            in-memory node index. Prediction only: requests, order and results
            are unchanged, and inputs containing images are skipped.
        kv_node: Node id owning the prefix records of this run.
        turn_hash_log: File receiving one JSON line of prediction and backend
            cache feedback per main request.
        session_db: Open a standalone manager for this database path.
        session_manager: Existing manager to reuse instead of opening a database.
            Omit both manager and path for an ephemeral run.
        resume_session_id: Session to continue with a manager or database path.
        allow_cloud: Explicit cloud model grant for a new or ephemeral run.
        session_source: Source label stored on a new session.

    Returns:
        ``0`` when the run completed with a final answer, ``1`` for model or
        agent failures and exhausted turns.

    Raises:
        asyncio.CancelledError: If the surrounding task is cancelled; active
            streams and tools clean up before it propagates.
        ValueError: If configuration options conflict or the timeout is invalid.
        SessionRuntimeError: If access or workspace validation fails.
        ImportError: If ``mcp_config`` is set but the optional
            ``integrations`` extra is not installed; the message carries the
            install hint.
    """
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    validate_tool_timeout(tool_timeout_s)
    if session_db is not None:
        if session_manager is not None:
            raise ValueError("provide either session_manager or session_db")
        session_manager = await SessionManager.open(session_db)
    if resume_session_id is not None and session_manager is None:
        raise ValueError("resume requires a session database")
    root = workspace
    resolver = getattr(client, "resolve", None)
    entry = resolver(ref) if callable(resolver) else None
    config = getattr(entry, "config", None)
    model_name = getattr(config, "model", None)
    model_supports_images = bool(getattr(config, "supports_images", False))

    current_model = build_model_snapshot(client, ref)
    session_detail = None
    if resume_session_id is not None:
        assert session_manager is not None
        session_detail = await session_manager.get_session(resume_session_id)
        saved_config = session_detail.snapshot.config
        check_session_authorization(
            session_detail.snapshot.model,
            current_model,
            allow_cloud=session_detail.session.allow_cloud,
        )
        root = Path(session_detail.session.workspace)
        if not root.is_dir() or root.resolve(strict=True) != root:
            raise SessionRuntimeError(f"Saved workspace is missing or changed: {root}")
        preset = saved_config.preset
        max_turns = saved_config.max_turns
        tool_timeout_s = saved_config.tool_timeout_s
        context_window = saved_config.context_window
        max_output_tokens = saved_config.max_output_tokens
        no_compact = saved_config.no_compact
        no_project_instructions = saved_config.no_project_instructions
        enable_skills = saved_config.enable_skills
    else:
        check_new_session_access(current_model, allow_cloud=allow_cloud)

    tools, notices = build_preset_tools(
        preset,
        root,
        find_rg=find_rg,
        search_provider=search_provider,
        fetch_provider=fetch_provider,
        supports_images=model_supports_images,
    )
    for notice in notices:
        print(notice, file=err)

    skill_infos: list[SkillInfo] = []
    discovered: list[Any] = []
    if enable_skills:
        discovery = discover_skills(root, user_dir=user_skills_dir)
        for warning in discovery.diagnostics:
            print(warning, file=err)
        discovered = list(discovery.skills)
        if session_detail is not None:
            authorized = authorized_skills(session_detail.snapshot, discovered)
            if authorized and any(
                tool.name == "read_skill" for tool in session_detail.snapshot.tools
            ):
                tools.append(create_read_skill_tool(authorized))
        elif discovered:
            tools.append(create_read_skill_tool(discovered))
            skill_infos = [
                SkillInfo(
                    name=skill.name,
                    description=skill.description,
                    location=SKILL_METADATA_FILENAME,
                    loader="read_skill",
                )
                for skill in discovered
            ]

    configured_window = getattr(config, "context_window", None)
    configured_output = getattr(config, "max_output_tokens", None)
    effective_window = configured_window
    if context_window is not None:
        if effective_window is None:
            effective_window = context_window
        elif context_window > effective_window:
            raise ValueError(
                f"--context-window {context_window} cannot exceed the configured "
                f"context_window {effective_window}"
            )
        else:
            effective_window = context_window
    effective_output = (
        max_output_tokens if max_output_tokens is not None else configured_output
    )
    budget: ContextBudget | None = None
    if session_detail is not None:
        budget = session_detail.snapshot.budget
        effective_window = session_detail.snapshot.config.context_window
    elif effective_window is not None:
        try:
            budget = ContextBudget.create(
                context_window=effective_window,
                max_output_tokens=effective_output,
                model_output_limit=configured_output,
            )
        except ValueError as exc:
            raise ValueError(f"invalid context configuration: {exc}") from exc

    tool_sources: dict[str, str] = {}
    async with _maybe_mcp_tools(mcp_config, tool_sources) as (
        mcp_tools,
        mcp_diagnostics,
    ):
        for line in mcp_diagnostics:
            print(line, file=err)
        tools.extend(mcp_tools)

        prompt: PromptSnapshot | None = None
        if session_detail is not None:
            prompt = session_detail.snapshot.prompt
        else:
            prompt_kwargs: dict[str, Any] = {
                "preset": preset,
                "tools": tools,
                "workspace": root,
                "skills": skill_infos,
                "model_name": model_name,
                "provider_id": ref.provider_id,
                "model_id": ref.model_id,
                "protocol": getattr(config, "api", "openai-completions"),
                "profile": getattr(config, "profile", None),
            }
            reasoning = getattr(config, "reasoning", None)
            if reasoning is not None:
                prompt_kwargs["reasoning"] = reasoning.default
            try:
                prompt = build_prompt(
                    **prompt_kwargs,
                    include_project_instructions=not no_project_instructions,
                )
            except ProjectInstructionsError as exc:
                print(
                    f"Project instructions skipped: {_terminal_safe(str(exc))}",
                    file=err,
                )
                no_project_instructions = True
                prompt = build_prompt(
                    **prompt_kwargs, include_project_instructions=False
                )
        assert prompt is not None
        system = prompt.system_text
        bound = client.bind(ref)

        observed_stream: StreamFn = bound
        if turn_hash:

            def emit_turn(observation: TurnObservation) -> None:
                if turn_hash_log is not None:
                    with turn_hash_log.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(observation.to_dict()) + "\n")
                _turn_hash_line(observation, err, show_context)

            observer = TurnHashObserver(
                index=NodePrefixIndex(),
                node_id=kv_node,
                isolation=prompt.namespace,
                config=config,
                provider_id=ref.provider_id,
                sink=emit_turn,
            )
            observed_stream = observer.wrap(bound)

        def main_stream(
            context: Context, options: RequestOptions
        ) -> AsyncIterator[StreamEvent]:
            if max_output_tokens is not None:
                options = replace(options, max_output_tokens=max_output_tokens)
            return observed_stream(context, options)

        context_manager: ContextManager | None = None
        if budget is not None and not no_compact:
            context_manager = ContextManager(
                budget=budget,
                stream_fn=bound,
                summarize_template=load_template("summarize.md"),
                update_summary_template=load_template("update_summary.md"),
                protocol=getattr(config, "api", None),
                profile=resolve_profile(config, provider_id=ref.provider_id),
                namespace=prompt.namespace,
                prefix_hash=prompt.prefix_hash,
            )
        if show_context and context_manager is None:
            print(
                f"[context] prefix={prompt.prefix_hash[:12]} "
                "context-management=disabled",
                file=err,
            )
        known_tools = [tool.definition.name for tool in tools]
        if session_detail is not None:
            known_tools = sorted(
                set(known_tools) | {tool.name for tool in session_detail.snapshot.tools}
            )
        renderer = _OutputRenderer(
            stdout=out,
            stderr=err,
            known_tools=known_tools,
            show_thinking=show_thinking,
            verbose=verbose,
            show_context=show_context,
            clock=time.monotonic if clock is None else clock,
        )
        try:
            if session_manager is not None:
                if resume_session_id is not None:
                    session_id = resume_session_id
                    print(f"[session] resumed id={session_id}", file=err)
                else:
                    assert prompt is not None
                    snapshot = _build_session_snapshot(
                        preset=preset,
                        max_turns=max_turns,
                        tool_timeout_s=tool_timeout_s,
                        max_output_tokens=effective_output,
                        context_window=effective_window,
                        no_compact=no_compact,
                        enable_skills=enable_skills,
                        no_project_instructions=no_project_instructions,
                        model=current_model,
                        prompt=prompt,
                        tools=tools,
                        skills=discovered,
                        budget=budget,
                        tool_sources=tool_sources,
                    )
                    session_id = await session_manager.create_session(
                        snapshot=snapshot,
                        workspace=root,
                        source=session_source,
                        allow_cloud=allow_cloud,
                    )
                    print(f"[session] id={session_id}", file=err, flush=True)

                def on_accepted(run_id: str) -> None:
                    print(f"[run] id={run_id}", file=err, flush=True)

                outcome = await session_manager.run(
                    session_id,
                    question,
                    model=current_model,
                    stream_fn=main_stream,
                    tools=tools,
                    context_manager=context_manager,
                    on_event=renderer.handle,
                    on_run_accepted=on_accepted,
                    tool_sources=tool_sources,
                )
                result = outcome.result
            else:
                result = await agent_loop(
                    [UserMessage(question)],
                    stream_fn=main_stream,
                    tools=tools,
                    system=system,
                    max_turns=max_turns,
                    tool_timeout_s=tool_timeout_s,
                    on_event=renderer.handle,
                    transform_context=(
                        context_manager.prepare if context_manager is not None else None
                    ),
                )
        except SessionRuntimeError as exc:
            renderer.finish(answer_finished=False)
            print(f"Error: {exc}", file=err)
            return 1
        except BaseException:
            renderer.finish(answer_finished=False)
            raise
        renderer.finish()

        if result.stop_reason is RunStopReason.COMPLETED:
            return 0
        if result.stop_reason is RunStopReason.MAX_TURNS:
            print(
                f"Agent stopped after {result.turns} turns without a final answer.",
                file=err,
            )
            return 1
        detail = (
            str(result.error)
            if result.error is not None
            else f"run ended with {result.stop_reason.value}"
        )
        print(f"Agent failed: {_terminal_safe(detail)}", file=err)
        return 1


def _validate_cli_args(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Validate mutually exclusive session modes and required questions."""
    modes = [
        bool(args.list_sessions),
        args.show_session is not None,
        args.close_session is not None,
    ]
    if sum(modes) > 1:
        parser.error(
            "--list-sessions, --show-session and --close-session are mutually exclusive"
        )
    if args.resume_session_id is not None and any(modes):
        parser.error("--resume cannot be combined with a session query mode")
    if args.ephemeral and (args.resume_session_id is not None or any(modes)):
        parser.error(
            "--ephemeral cannot be combined with session resume or query modes"
        )
    if any(modes):
        if args.question is not None:
            parser.error("a question cannot be combined with a session query mode")
        return
    if args.question is None:
        parser.error("a question is required unless a session query mode is used")


def _check_resume_conflicts(args: argparse.Namespace, detail: Any) -> None:
    """Reject explicit CLI overrides that conflict with a saved session."""
    snapshot = detail.snapshot
    saved = snapshot.config
    conflicts: list[str] = []
    if args.workspace is not None:
        workspace = str(args.workspace.expanduser().resolve(strict=False))
        if workspace != detail.session.workspace:
            conflicts.append("--workspace")
    if args.preset is not None and args.preset != saved.preset:
        conflicts.append("--preset")
    if args.provider is not None and args.provider != snapshot.model.provider_id:
        conflicts.append("--provider")
    if args.model is not None and args.model != snapshot.model.model_id:
        conflicts.append("--model")
    if args.tool_timeout is not None and args.tool_timeout != saved.tool_timeout_s:
        conflicts.append("--tool-timeout")
    if args.max_turns is not None and args.max_turns != saved.max_turns:
        conflicts.append("--max-turns")
    if args.context_window is not None and args.context_window != saved.context_window:
        conflicts.append("--context-window")
    if (
        args.max_output_tokens is not None
        and args.max_output_tokens != saved.max_output_tokens
    ):
        conflicts.append("--max-output-tokens")
    if args.no_compact and not saved.no_compact:
        conflicts.append("--no-compact")
    if args.no_project_instructions and not saved.no_project_instructions:
        conflicts.append("--no-project-instructions")
    if args.no_skills and saved.enable_skills:
        conflicts.append("--no-skills")
    if args.allow_cloud and not detail.session.allow_cloud:
        conflicts.append("--allow-cloud")
    if conflicts:
        raise ValueError(
            "cannot override saved session configuration on resume: "
            + ", ".join(conflicts)
        )


async def _run_cli(
    args: argparse.Namespace,
    *,
    client: AIClient | None,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """Open the provider/client resources needed by one CLI invocation."""
    session_db = (
        args.session_db.expanduser()
        if args.session_db is not None
        else default_session_db()
    )
    workspace = args.workspace if args.workspace is not None else Path.cwd()
    preset = args.preset if args.preset is not None else "readonly"
    provider = args.provider if args.provider is not None else "local-chat"
    model_id = args.model if args.model is not None else "fast"
    max_turns = args.max_turns if args.max_turns is not None else 15
    context_window = args.context_window
    max_output_tokens = args.max_output_tokens
    no_compact = args.no_compact
    no_project_instructions = args.no_project_instructions
    enable_skills = not args.no_skills

    manager = None if args.ephemeral else await SessionManager.open(session_db)
    if (
        args.list_sessions
        or args.show_session is not None
        or args.close_session is not None
    ):
        assert manager is not None
        if args.list_sessions:
            return await _list_sessions_command(manager, out=stdout)
        if args.show_session is not None:
            return await _show_session_command(
                manager, args.show_session, out=stdout, args=args
            )
        assert args.close_session is not None
        return await _close_session_command(manager, args.close_session, out=stdout)

    if args.resume_session_id is not None:
        assert manager is not None
        detail = await manager.get_session(args.resume_session_id)
        _check_resume_conflicts(args, detail)
        snapshot = detail.snapshot
        workspace = Path(detail.session.workspace)
        preset = snapshot.config.preset
        provider = snapshot.model.provider_id
        model_id = snapshot.model.model_id
        max_turns = snapshot.config.max_turns
        context_window = snapshot.config.context_window
        max_output_tokens = snapshot.config.max_output_tokens
        no_compact = snapshot.config.no_compact
        no_project_instructions = snapshot.config.no_project_instructions
        enable_skills = snapshot.config.enable_skills

    tavily: TavilyProvider | None = None
    search_provider: SearchProvider | None = None
    fetch_provider: FetchProvider | None = None
    if preset == "research":
        try:
            tavily = TavilyProvider()
            search_provider = tavily
            fetch_provider = tavily
        except ResearchConfigError as exc:
            print(
                f"Research providers unavailable: {_terminal_safe(str(exc))}",
                file=stderr,
            )
    mcp_config = (
        load_mcp_config(args.mcp_config) if args.mcp_config is not None else None
    )

    async def invoke(active_client: AIClient) -> int:
        ref = ModelRef(provider, model_id)
        return await run_question(
            args.question,
            client=active_client,
            ref=ref,
            workspace=workspace,
            preset=preset,
            stdout=stdout,
            stderr=stderr,
            search_provider=search_provider,
            fetch_provider=fetch_provider,
            max_turns=max_turns,
            show_thinking=args.show_thinking,
            verbose=args.verbose,
            context_window=context_window,
            max_output_tokens=max_output_tokens,
            no_compact=no_compact,
            no_project_instructions=no_project_instructions,
            show_context=args.show_context,
            enable_skills=enable_skills,
            mcp_config=mcp_config,
            turn_hash=not args.no_turn_hash,
            kv_node=args.kv_node,
            turn_hash_log=args.turn_hash_log,
            session_manager=manager,
            tool_timeout_s=args.tool_timeout or DEFAULT_TOOL_TIMEOUT_S,
            resume_session_id=args.resume_session_id,
            allow_cloud=args.allow_cloud,
        )

    try:
        if client is not None:
            return await invoke(client)
        async with AIClient.from_yaml(args.models) as opened:
            return await invoke(opened)
    finally:
        if tavily is not None:
            await tavily.aclose()


def main(
    argv: Sequence[str] | None = None,
    *,
    client: AIClient | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Parse arguments and run one question.

    Args:
        argv: Command-line arguments; ``None`` reads ``sys.argv[1:]``.
        client: Optional open client, useful for tests and embedding.
        stdout: Optional stream overriding ``sys.stdout``.
        stderr: Optional stream overriding ``sys.stderr``.

    Returns:
        ``0`` on a completed answer, ``1`` for runtime failures and ``130``
        after an interrupt once cleanup finished. Argument errors keep
        argparse's exit status ``2``.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_cli_args(parser, args)
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    try:
        return asyncio.run(_run_cli(args, client=client, stdout=out, stderr=err))
    except KeyboardInterrupt:
        print("Interrupted.", file=err)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=err)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

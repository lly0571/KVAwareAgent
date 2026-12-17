"""Workspace-bound bash command execution tool.

Runs one command with ``/bin/bash -c`` inside the bound workspace, merges
stdout and stderr, and keeps a bounded tail of the output. When the output
exceeds the tail limits, the complete output is saved to a controlled temp
file so the model can still reach it.

SECURITY: this tool can only be used in an explicitly enabled trusted or
isolated workspace. The path checks used by the file tools cannot constrain
an arbitrary shell command; constructing the tool at all represents the
application's explicit decision to enable shell execution.

English descriptions and prompt constants are adapted from Pi
(earendil-works/pi, commit a56b83d2, MIT License).
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import os
import shutil
import signal
import tempfile
from pathlib import Path
from typing import Any, BinaryIO

from agent_core.agent.types import AgentTool
from agent_core.ai.types import ToolDefinition
from kvagent.tools.coding._workspace import canonical_workspace

__all__ = [
    "MAX_OUTPUT_BYTES",
    "MAX_OUTPUT_LINES",
    "PROMPT_GUIDELINES",
    "PROMPT_SNIPPET",
    "create_bash_tool",
]

MAX_OUTPUT_LINES = 2000
"""Upper bound on the number of tail lines returned to the model."""

MAX_OUTPUT_BYTES = 50 * 1024
"""Upper bound on the UTF-8 bytes of the returned tail."""

_EXIT_CHECK_INTERVAL = 0.05
_PIPE_GRACE_SECONDS = 0.25

_READ_CHUNK = 65536
"""Size of one streaming read from the subprocess pipe."""

_TAIL_SLACK = 4
"""Extra bytes kept beyond the byte cap so the tail cut can land on a
UTF-8 character boundary instead of splitting a multi-byte sequence."""

PROMPT_SNIPPET = "Execute bash commands (ls, grep, find, etc.)"
"""One-line prompt contribution for the bash tool."""

PROMPT_GUIDELINES = [
    "Use bash only in the explicitly enabled trusted or isolated workspace.",
    "Prefer the dedicated file tools for reading and editing files.",
]
"""Model-facing guidelines paired with :data:`PROMPT_SNIPPET`."""

_DESCRIPTION = (
    "Execute a bash command in the bound workspace directory. Returns "
    "combined stdout and stderr. Output is truncated to the last "
    f"{MAX_OUTPUT_LINES} lines or {MAX_OUTPUT_BYTES // 1024}KiB (whichever "
    "is hit first). If truncated, the full output is saved to a temp file. "
    "Optionally provide a timeout in seconds."
)

_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "command": {
            "type": "string",
            "description": "Shell command to execute",
        },
        "timeout": {
            "type": "number",
            "exclusiveMinimum": 0,
            "description": "Timeout in seconds (optional, overrides the tool execution timeout)",
        },
    },
    "required": ["command"],
    "additionalProperties": False,
}


class _OutputCollector:
    """Bounded tail buffer plus an optional full-output temp file.

    The tail keeps at most the last :data:`MAX_OUTPUT_BYTES` bytes. The
    line limit is applied when the tail is rendered. All bytes are held in
    memory until one limit is crossed; from then on new chunks stream
    directly into a ``0600`` temp file so the full output is complete even
    when the limit was crossed mid-stream.
    """

    def __init__(self) -> None:
        self._tail = bytearray()
        self._pending = bytearray()
        self._total_bytes = 0
        self._total_lines = 0
        self._ends_with_newline = False
        self._exceeded = False
        self._full_path: Path | None = None
        self._full_handle: BinaryIO | None = None
        self._full_error: str | None = None

    @property
    def exceeded(self) -> bool:
        """Whether the output crossed either tail limit."""
        return self._exceeded

    @property
    def full_path(self) -> Path | None:
        """Temp file holding the complete output, when it was saved."""
        return self._full_path if self._full_handle is None else None

    @property
    def full_error(self) -> str | None:
        """Why the full output could not be saved, when saving failed."""
        return self._full_error

    def feed(self, chunk: bytes) -> None:
        """Record one chunk of combined output."""
        self._total_bytes += len(chunk)
        self._total_lines += chunk.count(b"\n")
        self._ends_with_newline = chunk.endswith(b"\n")
        self._tail.extend(chunk)
        cap = MAX_OUTPUT_BYTES + _TAIL_SLACK
        if len(self._tail) > cap:
            del self._tail[: len(self._tail) - cap]
        if self._exceeded:
            self._write_full(chunk)
            return
        self._pending.extend(chunk)
        if self._total_bytes > MAX_OUTPUT_BYTES or self._total_lines > MAX_OUTPUT_LINES:
            self._exceeded = True
            self._open_full_file()

    def finalize(self) -> None:
        """Re-check the line limit after the stream ended.

        A final line without a trailing newline is one line, so the total
        line count can cross the limit only once the stream is complete.
        """
        if not self._exceeded and self._total_bytes > 0:
            final_lines = self._total_lines + (0 if self._ends_with_newline else 1)
            if final_lines > MAX_OUTPUT_LINES:
                self._exceeded = True
                self._open_full_file()

    def close(self) -> None:
        """Flush and close the full-output temp file, if any."""
        if self._full_handle is None:
            return
        try:
            self._full_handle.flush()
            self._full_handle.close()
        except OSError as exc:
            self._discard_full_file(exc)
        else:
            self._full_handle = None

    def tail_text(self) -> str:
        """Render the tail: at most ``MAX_OUTPUT_LINES`` lines, ``MAX_OUTPUT_BYTES`` bytes.

        The byte cut lands on a UTF-8 boundary so multi-byte characters are
        never split. Invalid bytes from the command are replaced.
        """
        buf = bytes(self._tail)
        if buf.endswith(b"\n"):
            # A trailing newline terminates the last line; it is not an
            # extra empty line.
            lines = buf.split(b"\n")[:-1]
        else:
            lines = buf.split(b"\n")
        if len(lines) > MAX_OUTPUT_LINES:
            buf = b"\n".join(lines[-MAX_OUTPUT_LINES:]) + b"\n"
        if len(buf) > MAX_OUTPUT_BYTES:
            buf = buf[-MAX_OUTPUT_BYTES:]
            # Skip leading continuation bytes so the cut starts on a
            # character boundary instead of splitting a multi-byte sequence.
            while buf and (buf[0] & 0xC0) == 0x80:
                buf = buf[1:]
        return buf.decode("utf-8", errors="replace")

    def _open_full_file(self) -> None:
        """Create the temp file and flush everything buffered so far."""
        try:
            descriptor, name = tempfile.mkstemp(prefix="kvagent-bash-", suffix=".log")
            self._full_path = Path(name)
            try:
                os.fchmod(descriptor, 0o600)
                self._full_handle = os.fdopen(descriptor, "wb")
            except OSError:
                with contextlib.suppress(OSError):
                    os.close(descriptor)
                raise
        except OSError as exc:
            self._discard_full_file(exc)
        else:
            self._write_full(self._pending)
        finally:
            self._pending.clear()

    def _write_full(self, data: bytes | bytearray) -> None:
        """Stop logging on I/O failure, but keep collecting the output tail."""
        if self._full_handle is None:
            return
        try:
            if self._full_handle.write(data) != len(data):
                raise OSError("incomplete log write")
        except OSError as exc:
            self._discard_full_file(exc)

    def _discard_full_file(self, error: OSError) -> None:
        """Record the first failure and remove only this command's partial log."""
        self._full_error = f"could not save full output: {error}"
        if self._full_handle is not None:
            with contextlib.suppress(OSError):
                self._full_handle.close()
            self._full_handle = None
        if self._full_path is not None:
            try:
                self._full_path.unlink(missing_ok=True)
            except OSError as exc:
                self._full_error += f" (partial log cleanup failed: {exc})"
            self._full_path = None


async def _terminate(proc: asyncio.subprocess.Process) -> None:
    """Kill the whole process group and reap the child."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    # A detached descendant may keep the pipe open even after killpg.
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(proc.wait(), timeout=_PIPE_GRACE_SECONDS)


async def _drain(stream: asyncio.StreamReader, collector: _OutputCollector) -> None:
    """Read the pipe until EOF, feeding every chunk to ``collector``."""
    while True:
        chunk = await stream.read(_READ_CHUNK)
        if not chunk:
            break
        collector.feed(chunk)


async def _await_completion(
    proc: asyncio.subprocess.Process,
    drain_task: asyncio.Task[None],
) -> None:
    """Wait for the pipe EOF and the process exit, killing stragglers.

    Args:
        proc: The running subprocess.
        drain_task: Task streaming the output pipe into the collector.
    """
    # A wait() started before exit can be held up by inherited stdout.
    # returncode is set by the child watcher independently of pipe EOF.
    while proc.returncode is None:
        done, _ = await asyncio.wait({drain_task}, timeout=_EXIT_CHECK_INTERVAL)
        if done:
            await drain_task
            await proc.wait()
            return
    if not drain_task.done():
        await _terminate(proc)
    # An unrelated process outside the group can still hold the write end.
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(drain_task, timeout=_PIPE_GRACE_SECONDS)


async def _run(
    proc: asyncio.subprocess.Process,
    collector: _OutputCollector,
    timeout_seconds: float | None,
) -> int:
    """Run the command to completion and return its exit code.

    Args:
        proc: The started subprocess with a merged output pipe.
        collector: Bounded output collector fed while streaming.
        timeout_seconds: Optional deadline in seconds; ``None`` waits
            forever.

    Returns:
        The process exit code (negative for signal termination).

    Raises:
        TimeoutError: If the deadline elapses; the process group is killed
            and the child reaped before the error surfaces.
        asyncio.CancelledError: If the surrounding task is cancelled; the
            process group is killed and the child reaped before the
            cancellation propagates.
    """
    assert proc.stdout is not None
    drain_task = asyncio.create_task(_drain(proc.stdout, collector))
    try:
        async with asyncio.timeout(timeout_seconds):
            await _await_completion(proc, drain_task)
    except BaseException:
        await _terminate(proc)
        if not drain_task.done():
            with contextlib.suppress(Exception):
                await asyncio.wait_for(drain_task, timeout=_PIPE_GRACE_SECONDS)
        raise
    returncode = proc.returncode
    if returncode is None:
        # Both completion paths require an observed shell exit.
        raise RuntimeError("subprocess exited without reporting a code")
    return returncode


def _describe_exit(returncode: int) -> str:
    """Describe an exit code, naming terminating signals."""
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = f"signal {-returncode}"
        return f"signal {name}"
    return f"exit code {returncode}"


def _output_section(tail: str, notice: str) -> str:
    """Format the output block appended to error messages."""
    if not tail and not notice:
        return ""
    return "\n" + tail + notice


def create_bash_tool(workspace: Path) -> AgentTool:
    """Build a ``bash`` tool bound to one workspace directory.

    The factory itself represents the application's explicit decision to
    enable shell execution. Only construct it for trusted or isolated
    workspaces: the workspace path checks used by the file tools do not
    constrain arbitrary shell commands, and the command may touch anything
    the process user can reach.

    Args:
        workspace: Directory used as the command's working directory.

    Returns:
        An :class:`~agent_core.agent.AgentTool` whose ``execute`` accepts
        ``{"command": str, "timeout": float | None}``. A non-zero exit
        raises a plain exception carrying the exit code and the output
        tail, which the loop backfills as ``is_error=True``.

    Raises:
        WorkspacePathError: If ``workspace`` is not an existing directory.
    """
    root = canonical_workspace(workspace)

    async def execute(arguments: dict[str, Any]) -> str:
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("command must be a non-empty string")
        timeout = arguments.get("timeout")
        if timeout is not None:
            if (
                isinstance(timeout, bool)
                or not isinstance(timeout, (int, float))
                or not math.isfinite(timeout)
                or timeout <= 0
            ):
                raise ValueError("timeout must be a positive finite number of seconds")

        bash = shutil.which("bash")
        if bash is None:
            raise RuntimeError("bash executable not found on PATH")

        proc = await asyncio.create_subprocess_exec(
            bash,
            "-c",
            command,
            cwd=str(root),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        collector = _OutputCollector()
        timed_out = False
        returncode = 0
        try:
            try:
                returncode = await _run(proc, collector, timeout)
            except TimeoutError:
                timed_out = True
        finally:
            collector.finalize()
            collector.close()
            # Close the pipe transports so no descriptor leaks on any path.
            transport = getattr(proc, "_transport", None)
            if transport is not None:
                transport.close()

        tail = collector.tail_text()
        notice = ""
        if collector.exceeded:
            notice = (
                f"\n[Output truncated to the last {MAX_OUTPUT_LINES} lines "
                f"or {MAX_OUTPUT_BYTES // 1024}KiB.]"
            )
            if collector.full_path is not None:
                notice += f"\nFull output saved to: {collector.full_path}"
            elif collector.full_error is not None:
                notice += f"\n{collector.full_error}"

        if timed_out:
            raise RuntimeError(
                f"Command timed out after {timeout:g} seconds; the process "
                f"group was killed.{_output_section(tail, notice)}"
            )
        if returncode != 0:
            raise RuntimeError(
                f"Command failed with {_describe_exit(returncode)}."
                f"{_output_section(tail, notice)}"
            )
        if not tail and not notice:
            return "(no output)"
        return (tail or "") + notice

    return AgentTool(
        definition=ToolDefinition(
            name="bash",
            description=_DESCRIPTION,
            parameters=_PARAMETERS,
        ),
        execute=execute,
        timeout_parameter="timeout",
    )

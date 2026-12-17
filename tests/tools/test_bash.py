"""Acceptance tests for the workspace-bound bash tool."""

from __future__ import annotations

import asyncio
import os
import stat
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from unittest.mock import Mock

import pytest

from kvagent.tools.coding.bash import (
    MAX_OUTPUT_BYTES,
    MAX_OUTPUT_LINES,
    PROMPT_GUIDELINES,
    PROMPT_SNIPPET,
    create_bash_tool,
)
from kvagent.tools.coding.edit import create_edit_tool
from kvagent.tools.coding.write import create_write_tool


@pytest.fixture(autouse=True)
def isolate_bash_temp_files(tmp_path: Path, monkeypatch):
    """Keep output logs in this test's own directory."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def test_prompt_constants():
    assert PROMPT_SNIPPET
    assert PROMPT_GUIDELINES


def _process_gone(marker: str) -> bool:
    """Wait briefly until no process command line contains ``marker``."""
    for _ in range(100):
        probe = subprocess.run(["pgrep", "-f", marker], capture_output=True)
        if probe.returncode != 0:
            return True
        time.sleep(0.05)
    return False


def _resolved_text(path: Path) -> str:
    """Resolve a path synchronously (helper for async tests)."""
    return str(path.resolve())


def _temp_file_state(path: Path) -> tuple[bool, int, bytes]:
    """Report existence, permission bits and bytes of a temp file."""
    return (
        path.exists(),
        stat.S_IMODE(path.stat().st_mode),
        path.read_bytes(),
    )


async def test_bash_pwd_is_workspace(tmp_path: Path):
    tool = create_bash_tool(tmp_path)
    result = await tool.execute({"command": "pwd"})
    assert isinstance(result, str)
    assert result.strip() == _resolved_text(tmp_path)


async def test_bash_merges_stdout_and_stderr(tmp_path: Path):
    tool = create_bash_tool(tmp_path)
    result = await tool.execute({"command": "echo out; echo err >&2"})
    assert "out" in result
    assert "err" in result


async def test_bash_no_output(tmp_path: Path):
    tool = create_bash_tool(tmp_path)
    result = await tool.execute({"command": "true"})
    assert result == "(no output)"


async def test_bash_nonzero_exit_reports_code_and_output(tmp_path: Path):
    tool = create_bash_tool(tmp_path)
    with pytest.raises(RuntimeError) as excinfo:
        await tool.execute({"command": "echo boom; echo bad >&2; exit 3"})
    message = str(excinfo.value)
    assert "exit code 3" in message
    assert "boom" in message
    assert "bad" in message


async def test_bash_signal_exit_described(tmp_path: Path):
    tool = create_bash_tool(tmp_path)
    with pytest.raises(RuntimeError, match="signal SIGKILL"):
        await tool.execute({"command": "kill -9 $$"})


async def test_bash_empty_command_rejected(tmp_path: Path):
    tool = create_bash_tool(tmp_path)
    with pytest.raises(ValueError):
        await tool.execute({"command": ""})
    with pytest.raises(ValueError):
        await tool.execute({"command": "   "})
    with pytest.raises(ValueError):
        await tool.execute({})


async def test_bash_invalid_timeout_rejected(tmp_path: Path):
    tool = create_bash_tool(tmp_path)
    with pytest.raises(ValueError):
        await tool.execute({"command": "true", "timeout": 0})
    with pytest.raises(ValueError):
        await tool.execute({"command": "true", "timeout": -1})
    with pytest.raises(ValueError):
        await tool.execute({"command": "true", "timeout": True})
    with pytest.raises(ValueError):
        await tool.execute({"command": "true", "timeout": "5"})


async def test_bash_environment_inherited(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("KVAGENT_BASH_TEST", "hello42")
    tool = create_bash_tool(tmp_path)
    result = await tool.execute({"command": "echo $KVAGENT_BASH_TEST"})
    assert isinstance(result, str)
    assert result.strip() == "hello42"


async def test_bash_long_single_line_tail_utf8_safe(tmp_path: Path):
    # 180000 bytes of "漢字" with no newline: one very long line.
    tool = create_bash_tool(tmp_path)
    result = await tool.execute({"command": "printf '漢字%.0s' {1..30000}"})
    assert isinstance(result, str)
    assert "\ufffd" not in result
    tail = result.split("\n[Output truncated")[0]
    assert len(tail.encode("utf-8")) <= MAX_OUTPUT_BYTES
    assert tail.startswith("漢字")
    assert "Full output saved to:" in result


async def test_bash_many_lines_keeps_tail(tmp_path: Path):
    tool = create_bash_tool(tmp_path)
    result = await tool.execute({"command": "seq 1 3000"})
    assert isinstance(result, str)
    first_line = result.split("\n[Output truncated")[0].split("\n")[0]
    assert first_line == str(3000 - MAX_OUTPUT_LINES + 1)
    assert "3000" in result


async def test_bash_full_output_temp_file_complete(tmp_path: Path):
    tool = create_bash_tool(tmp_path)
    result = await tool.execute({"command": "head -c 102400 /dev/zero | tr '\\0' 'a'"})
    assert isinstance(result, str)
    assert "Full output saved to:" in result
    path_text = result.split("Full output saved to: ")[1].split("\n")[0]
    path = Path(path_text)
    assert path.parent == tmp_path
    exists, mode, data = _temp_file_state(path)
    assert exists
    assert mode & 0o777 == 0o600
    assert data == b"a" * 102400


async def test_bash_temp_file_failure_still_returns_tail(tmp_path: Path, monkeypatch):
    def fail_mkstemp(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(tempfile, "mkstemp", fail_mkstemp)
    tool = create_bash_tool(tmp_path)
    result = await tool.execute({"command": "head -c 61440 /dev/zero | tr '\\0' 'b'"})
    assert isinstance(result, str)
    assert "could not save full output" in result
    tail = result.split("\n[Output truncated")[0]
    assert len(tail) == MAX_OUTPUT_BYTES
    assert set(tail) == {"b"}


async def test_bash_timeout_kills_process_group(tmp_path: Path):
    # Unique decimal durations let pgrep find the orphaned children too.
    uniq = uuid.uuid4().int % 10**6
    d1 = f"{uniq // 100}.{uniq % 100:02d}"
    d2 = f"{uniq // 97}.{(uniq + 1) % 100:02d}"
    tool = create_bash_tool(tmp_path)
    started = time.monotonic()
    with pytest.raises(RuntimeError) as excinfo:
        await tool.execute({"command": f"sleep {d1} & sleep {d2}", "timeout": 0.5})
    message = str(excinfo.value)
    assert "timed out after 0.5 seconds" in message
    assert "process group was killed" in message
    assert time.monotonic() - started < 10
    assert _process_gone(d1)
    assert _process_gone(d2)


async def test_bash_cancel_terminates_process_group(tmp_path: Path):
    uniq = uuid.uuid4().int % 10**6
    d1 = f"{uniq // 100}.{uniq % 100:02d}"
    d2 = f"{uniq // 97}.{(uniq + 1) % 100:02d}"
    tool = create_bash_tool(tmp_path)
    task = asyncio.ensure_future(tool.execute({"command": f"sleep {d1} & sleep {d2}"}))
    await asyncio.sleep(0.3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _process_gone(d1)
    assert _process_gone(d2)


async def test_bash_write_edit_check_read_chain(tmp_path: Path):
    """Cross-tool chain: write, edit, bash check, then read back."""
    write = create_write_tool(tmp_path)
    edit = create_edit_tool(tmp_path)
    bash = create_bash_tool(tmp_path)

    await write.execute(
        {"path": "src/app.py", "content": "def greet():\n    return 'hi'\n"}
    )
    await edit.execute(
        {
            "path": "src/app.py",
            "edits": [{"oldText": "'hi'", "newText": "'hello'"}],
        }
    )
    result = await bash.execute({"command": "grep -n hello src/app.py && echo OK"})
    assert "OK" in result
    assert "return 'hello'" in result

    content = (tmp_path / "src/app.py").read_text(encoding="utf-8")
    assert content == "def greet():\n    return 'hello'\n"
    try:
        from kvagent.tools.coding.read import create_read_tool
    except ImportError:
        pass  # read tool not implemented yet; raw bytes verified above.
    else:
        read = create_read_tool(tmp_path)
        assert await read.execute({"path": "src/app.py"}) == content


async def test_background_process_holding_pipe_does_not_delay_shell_exit(
    tmp_path: Path,
):
    tool = create_bash_tool(tmp_path)
    # The short foreground sleep lets the parent start waiting before bash exits.
    result = await asyncio.wait_for(
        tool.execute({"command": "sleep 10 & echo ready; sleep 0.05; exit 0"}),
        timeout=2,
    )
    assert isinstance(result, str)
    assert result.strip() == "ready"


@pytest.mark.parametrize("stage", ["open", "first", "later", "short", "flush", "close"])
async def test_bash_log_failure_preserves_tail_and_status(tmp_path, monkeypatch, stage):
    real_fdopen = os.fdopen
    opened = []

    def failing_fdopen(fd, mode):
        if stage == "open":
            raise OSError("log unavailable")
        handle = real_fdopen(fd, mode)
        opened.append(handle)
        wrapper = Mock(wraps=handle)
        if stage == "first":
            wrapper.write.side_effect = OSError("first write failed")
        elif stage == "later":

            def fail_after_first(data):
                if wrapper.write.call_count > 1:
                    raise OSError("later write failed")
                return handle.write(data)

            wrapper.write.side_effect = fail_after_first
        elif stage == "short":
            wrapper.write.return_value = 1
        elif stage == "flush":
            wrapper.flush.side_effect = OSError("flush failed")
        elif stage == "close":

            def fail_close():
                handle.close()
                raise OSError("close failed")

            wrapper.close.side_effect = fail_close
        return wrapper

    monkeypatch.setattr(os, "fdopen", failing_fdopen)
    tool = create_bash_tool(tmp_path)
    with pytest.raises(RuntimeError, match="exit code 7") as failure:
        await tool.execute({"command": "head -c 200000 /dev/zero; echo END; exit 7"})
    text = str(failure.value)
    assert "END" in text and "could not save full output" in text
    assert "Full output saved" not in text
    assert not list(tmp_path.glob("kvagent-bash-*"))
    assert all(handle.closed for handle in opened)

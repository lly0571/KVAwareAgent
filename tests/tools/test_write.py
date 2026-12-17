"""Acceptance tests for the workspace-bound write tool."""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path

import pytest

from kvagent.tools.coding._workspace import WorkspacePathError
from kvagent.tools.coding.edit import create_edit_tool
from kvagent.tools.coding.write import (
    PROMPT_GUIDELINES,
    PROMPT_SNIPPET,
    create_write_tool,
)


def _tmp_files(directory: Path) -> list[Path]:
    """List leftover temporary files next to a target (sync helper)."""
    return [p for p in directory.iterdir() if p.name.endswith(".tmp")]


async def read_back(workspace: Path, relative: str) -> str:
    """Read a file back through the read tool when it is available.

    Falls back to raw bytes while ``coding/read.py`` is not implemented yet,
    so the suite stays green until the read tool lands.
    """
    try:
        from kvagent.tools.coding.read import create_read_tool
    except ImportError:
        return (workspace / relative).read_text(encoding="utf-8")
    tool = create_read_tool(workspace)
    result = await tool.execute({"path": relative})
    assert isinstance(result, str)
    return result


def test_prompt_constants():
    assert PROMPT_SNIPPET
    assert PROMPT_GUIDELINES


async def test_write_creates_file_and_parent_dirs(tmp_path: Path):
    tool = create_write_tool(tmp_path)
    result = await tool.execute({"path": "a/b/c.txt", "content": "hello"})
    assert "Successfully wrote 5 bytes" in result
    assert (tmp_path / "a/b/c.txt").read_text(encoding="utf-8") == "hello"


async def test_write_overwrites_existing(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_text("old content", encoding="utf-8")
    tool = create_write_tool(tmp_path)
    await tool.execute({"path": "f.txt", "content": "new"})
    assert target.read_text(encoding="utf-8") == "new"


async def test_write_empty_content(tmp_path: Path):
    tool = create_write_tool(tmp_path)
    result = await tool.execute({"path": "empty.txt", "content": ""})
    assert "Successfully wrote 0 bytes" in result
    assert (tmp_path / "empty.txt").read_bytes() == b""


async def test_write_utf8_multibyte(tmp_path: Path):
    tool = create_write_tool(tmp_path)
    content = "中文 🚀 café"
    await tool.execute({"path": "uni.txt", "content": content})
    data = (tmp_path / "uni.txt").read_bytes()
    assert data == content.encode("utf-8")
    assert await read_back(tmp_path, "uni.txt") == content


async def test_write_absolute_path_inside_workspace(tmp_path: Path):
    tool = create_write_tool(tmp_path)
    await tool.execute({"path": str(tmp_path / "abs.txt"), "content": "x"})
    assert (tmp_path / "abs.txt").read_text(encoding="utf-8") == "x"


async def test_write_rejects_path_outside_workspace(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    tool = create_write_tool(workspace)
    with pytest.raises(WorkspacePathError):
        await tool.execute({"path": "../escape.txt", "content": "x"})
    with pytest.raises(WorkspacePathError):
        await tool.execute({"path": "/etc/kvagent-escape.txt", "content": "x"})
    assert not (tmp_path / "escape.txt").exists()


async def test_write_rejects_directory_target(tmp_path: Path):
    (tmp_path / "dir").mkdir()
    tool = create_write_tool(tmp_path)
    with pytest.raises(WorkspacePathError):
        await tool.execute({"path": "dir", "content": "x"})


async def test_write_rejects_symlink_escaping_workspace(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, workspace / "link")
    tool = create_write_tool(workspace)
    with pytest.raises(WorkspacePathError):
        await tool.execute({"path": "link/file.txt", "content": "x"})
    assert list(outside.iterdir()) == []


async def test_write_rejects_symlinked_parent_escaping(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, workspace / "dirlink")
    tool = create_write_tool(workspace)
    with pytest.raises(WorkspacePathError):
        await tool.execute({"path": "dirlink/sub/file.txt", "content": "x"})
    assert list(outside.rglob("*")) == []


async def test_write_rejects_non_string_arguments(tmp_path: Path):
    tool = create_write_tool(tmp_path)
    with pytest.raises(ValueError):
        await tool.execute({"path": 1, "content": "x"})
    with pytest.raises(ValueError):
        await tool.execute({"path": "f.txt", "content": b"x"})


async def test_write_failure_cleans_temp_file(tmp_path: Path, monkeypatch):
    target = tmp_path / "f.txt"
    target.write_text("original", encoding="utf-8")
    tool = create_write_tool(tmp_path)

    def fail_replace(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError):
        await tool.execute({"path": "f.txt", "content": "new content"})
    assert target.read_text(encoding="utf-8") == "original"
    assert _tmp_files(tmp_path) == []


async def test_write_atomic_replace_semantics(tmp_path: Path, monkeypatch):
    target = tmp_path / "f.txt"
    target.write_text("original", encoding="utf-8")
    tool = create_write_tool(tmp_path)
    observed: dict[str, object] = {}
    real_replace = os.replace

    def spy_replace(src, dst):
        # Before the replace runs, the target must still hold the old bytes
        # and the temp file next to it must hold the complete new content.
        observed["target_before"] = Path(dst).read_bytes()
        observed["temp_content"] = Path(src).read_bytes()
        observed["temp_dir"] = Path(src).parent
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", spy_replace)
    await tool.execute({"path": "f.txt", "content": "replacement"})
    assert observed["target_before"] == b"original"
    assert observed["temp_content"] == b"replacement"
    assert observed["temp_dir"] == tmp_path
    assert target.read_bytes() == b"replacement"


async def test_write_concurrent_same_path_serialized(tmp_path: Path):
    tool = create_write_tool(tmp_path)
    payload = "x" * 200_000

    async def writer(marker: str) -> None:
        await tool.execute({"path": "shared.txt", "content": marker + payload})

    await asyncio.gather(writer("A"), writer("B"))
    content = (tmp_path / "shared.txt").read_text(encoding="utf-8")
    # The final file is one complete write, never an interleaving.
    assert len(content) == 1 + len(payload)
    assert content.startswith(("A", "B"))
    assert content[1:] == payload


async def test_write_read_back_via_read_tool(tmp_path: Path):
    tool = create_write_tool(tmp_path)
    content = "line one\nline two\n"
    await tool.execute({"path": "notes.md", "content": content})
    assert (tmp_path / "notes.md").read_text(encoding="utf-8") == content
    # Uses the read tool once coding/read.py lands; raw bytes until then.
    assert await read_back(tmp_path, "notes.md") == content


@pytest.mark.parametrize("mask", [0o077, 0o027, 0o002])
async def test_new_file_honors_umask_and_replacement_keeps_mode(
    tmp_path: Path, mask: int
):
    target = tmp_path / "file"
    write = create_write_tool(tmp_path)
    old_mask = os.umask(mask)
    try:
        await write.execute({"path": "file", "content": "first"})
        assert target.stat().st_mode & 0o777 == 0o666 & ~mask
        target.chmod(0o640)
        await write.execute({"path": "file", "content": "next"})
        assert target.stat().st_mode & 0o777 == 0o640
    finally:
        os.umask(old_mask)


@pytest.mark.parametrize("first_tool", ["write", "edit"])
async def test_cancelled_writer_keeps_lock_until_replace_finishes(
    tmp_path: Path, monkeypatch, first_tool: str
):
    target = tmp_path / "shared.txt"
    target.write_text("old", encoding="utf-8")
    started = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    replace = os.replace

    def pause_replace(src, dst):
        if Path(src).read_bytes() == b"first":
            loop.call_soon_threadsafe(started.set)
            assert release.wait(5)
        replace(src, dst)

    monkeypatch.setattr(os, "replace", pause_replace)
    write = create_write_tool(tmp_path)
    if first_tool == "edit":
        work = create_edit_tool(tmp_path).execute(
            {"path": target.name, "edits": [{"oldText": "old", "newText": "first"}]}
        )
    else:
        work = write.execute({"path": target.name, "content": "first"})
    first = asyncio.ensure_future(work)
    await asyncio.wait_for(started.wait(), timeout=2)
    try:
        first.cancel()
        await asyncio.sleep(0)
        first.cancel()
        await asyncio.sleep(0)
        assert not first.done()
        second = asyncio.ensure_future(
            write.execute({"path": target.name, "content": "second"})
        )
        await asyncio.sleep(0)
        assert not second.done()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    await second
    assert target.read_bytes() == b"second"
    assert not _tmp_files(tmp_path)

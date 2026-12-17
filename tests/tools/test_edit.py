"""Acceptance tests for the workspace-bound edit tool."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from kvagent.tools.coding import edit as edit_module
from kvagent.tools.coding._workspace import WorkspacePathError
from kvagent.tools.coding.edit import (
    PROMPT_GUIDELINES,
    PROMPT_SNIPPET,
    create_edit_tool,
)


async def read_back(workspace: Path, relative: str) -> str:
    """Read a file back through the read tool when it is available.

    Falls back to raw bytes while ``coding/read.py`` is not implemented yet.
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


async def test_edit_multiline_replacement(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    result = await tool.execute(
        {
            "path": "f.txt",
            "edits": [{"oldText": "beta\ngamma", "newText": "BETA\nGAMMA"}],
        }
    )
    assert "Successfully replaced 1 block(s)" in result
    assert target.read_text(encoding="utf-8") == "alpha\nBETA\nGAMMA\n"


async def test_edit_preserves_crlf_bytes(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_bytes(b"a\r\nb\r\nc\r\n")
    tool = create_edit_tool(tmp_path)
    # oldText uses LF; it must match the CRLF file and the untouched lines
    # must keep their exact original bytes and endings.
    await tool.execute(
        {
            "path": "f.txt",
            "edits": [{"oldText": "b\r\nc", "newText": "B\nC"}],
        }
    )
    assert target.read_bytes() == b"a\r\nB\r\nC\r\n"


async def test_edit_multiline_new_text_uses_dominant_ending(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_bytes(b"x\r\ny\r\n")
    tool = create_edit_tool(tmp_path)
    await tool.execute(
        {
            "path": "f.txt",
            "edits": [{"oldText": "x", "newText": "one\ntwo"}],
        }
    )
    assert target.read_bytes() == b"one\r\ntwo\r\ny\r\n"


async def test_edit_mixed_endings_unchanged_regions_kept(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_bytes(b"keep\r\nmixed\nedit\r\n")
    tool = create_edit_tool(tmp_path)
    await tool.execute(
        {
            "path": "f.txt",
            "edits": [{"oldText": "edit", "newText": "fixed"}],
        }
    )
    # Dominant ending is CRLF, but untouched regions keep their own bytes.
    assert target.read_bytes() == b"keep\r\nmixed\nfixed\r\n"


async def test_edit_regex_special_characters(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_text("value = a.b[c]\n", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    await tool.execute(
        {
            "path": "f.txt",
            "edits": [{"oldText": "a.b[c]", "newText": "x(y)*"}],
        }
    )
    assert target.read_text(encoding="utf-8") == "value = x(y)*\n"


async def test_edit_backslashes_literal(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_text("path = C:\\dir\\file\n", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    await tool.execute(
        {
            "path": "f.txt",
            "edits": [{"oldText": "C:\\dir\\file", "newText": "/tmp/file"}],
        }
    )
    assert target.read_text(encoding="utf-8") == "path = /tmp/file\n"


async def test_edit_new_text_containing_other_target_not_replaced_twice(
    tmp_path: Path,
):
    target = tmp_path / "f.txt"
    target.write_text("aXb", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    # "a" -> "b" would create a second "b" if edits were applied
    # incrementally; both matches come from the original content.
    await tool.execute(
        {
            "path": "f.txt",
            "edits": [
                {"oldText": "a", "newText": "b"},
                {"oldText": "b", "newText": "c"},
            ],
        }
    )
    assert target.read_text(encoding="utf-8") == "bXc"


async def test_edit_multiple_edits_composed_by_position(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    result = await tool.execute(
        {
            "path": "f.txt",
            "edits": [
                {"oldText": "one", "newText": "1"},
                {"oldText": "three", "newText": "3"},
            ],
        }
    )
    assert "Successfully replaced 2 block(s)" in result
    assert target.read_text(encoding="utf-8") == "1\ntwo\n3\nfour\n"


async def test_edit_rejects_empty_edits_list(tmp_path: Path):
    (tmp_path / "f.txt").write_text("x", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    with pytest.raises(ValueError):
        await tool.execute({"path": "f.txt", "edits": []})


async def test_edit_rejects_empty_old_text(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_text("x", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    with pytest.raises(ValueError, match="must not be empty"):
        await tool.execute(
            {"path": "f.txt", "edits": [{"oldText": "", "newText": "y"}]}
        )
    assert target.read_text(encoding="utf-8") == "x"


async def test_edit_rejects_not_found(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_text("hello", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    with pytest.raises(ValueError, match="Could not find"):
        await tool.execute(
            {"path": "f.txt", "edits": [{"oldText": "missing", "newText": "y"}]}
        )
    assert target.read_text(encoding="utf-8") == "hello"


async def test_edit_rejects_duplicate_hit(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_text("aa\naa\n", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    with pytest.raises(ValueError, match="2 occurrences"):
        await tool.execute(
            {"path": "f.txt", "edits": [{"oldText": "aa", "newText": "b"}]}
        )
    assert target.read_text(encoding="utf-8") == "aa\naa\n"


async def test_edit_rejects_overlapping_occurrences(tmp_path: Path):
    # "aa" occurs at offsets 0 and 1 inside "aaa"; both must be counted.
    target = tmp_path / "f.txt"
    target.write_text("aaa", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    with pytest.raises(ValueError, match="2 occurrences"):
        await tool.execute(
            {"path": "f.txt", "edits": [{"oldText": "aa", "newText": "b"}]}
        )


async def test_edit_rejects_overlapping_intervals(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_text("abcd", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    with pytest.raises(ValueError, match="overlap"):
        await tool.execute(
            {
                "path": "f.txt",
                "edits": [
                    {"oldText": "abc", "newText": "X"},
                    {"oldText": "bcd", "newText": "Y"},
                ],
            }
        )
    assert target.read_text(encoding="utf-8") == "abcd"


async def test_edit_rejects_invalid_structure(tmp_path: Path):
    (tmp_path / "f.txt").write_text("x", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    with pytest.raises(ValueError):
        await tool.execute({"path": "f.txt", "edits": "oldText"})
    with pytest.raises(ValueError):
        await tool.execute({"path": "f.txt", "edits": ["not-an-object"]})
    with pytest.raises(ValueError):
        await tool.execute({"path": "f.txt", "edits": [{"oldText": 1, "newText": "y"}]})
    with pytest.raises(ValueError):
        await tool.execute(
            {"path": "f.txt", "edits": [{"oldText": "x", "newText": None}]}
        )


async def test_edit_batch_failure_leaves_file_unchanged(tmp_path: Path):
    target = tmp_path / "f.txt"
    original = b"one\ntwo\nthree\n"
    target.write_bytes(original)
    tool = create_edit_tool(tmp_path)
    # The second edit is a duplicate, so the whole batch must fail.
    with pytest.raises(ValueError):
        await tool.execute(
            {
                "path": "f.txt",
                "edits": [
                    {"oldText": "one", "newText": "1"},
                    {"oldText": "three", "newText": "three"},
                    {"oldText": "three", "newText": "3"},
                ],
            }
        )
    assert target.read_bytes() == original


async def test_edit_conflict_with_external_modification(tmp_path: Path, monkeypatch):
    target = tmp_path / "f.txt"
    target.write_text("hello world", encoding="utf-8")
    tool = create_edit_tool(tmp_path)

    real_confirm = edit_module._confirm_unchanged

    async def inject_change(path, expected):
        # Simulate an external writer between the first read and the
        # comparison step.
        path.write_text("tampered by someone else", encoding="utf-8")
        await real_confirm(path, expected)

    monkeypatch.setattr(edit_module, "_confirm_unchanged", inject_change)
    with pytest.raises(ValueError, match="changed on disk"):
        await tool.execute(
            {
                "path": "f.txt",
                "edits": [{"oldText": "hello", "newText": "HELLO"}],
            }
        )
    # The injected content must not be overwritten by the edit.
    assert target.read_text(encoding="utf-8") == "tampered by someone else"


async def test_edit_rejects_missing_file(tmp_path: Path):
    tool = create_edit_tool(tmp_path)
    with pytest.raises(WorkspacePathError):
        await tool.execute(
            {
                "path": "missing.txt",
                "edits": [{"oldText": "a", "newText": "b"}],
            }
        )


async def test_edit_rejects_path_outside_workspace(tmp_path: Path):
    tool = create_edit_tool(tmp_path)
    with pytest.raises(WorkspacePathError):
        await tool.execute(
            {"path": "/etc/passwd", "edits": [{"oldText": "a", "newText": "b"}]}
        )


async def test_edit_rejects_non_utf8_file(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_bytes(b"\xff\xfe not utf-8")
    tool = create_edit_tool(tmp_path)
    with pytest.raises(ValueError, match="not valid UTF-8"):
        await tool.execute(
            {"path": "f.txt", "edits": [{"oldText": "x", "newText": "y"}]}
        )
    assert target.read_bytes() == b"\xff\xfe not utf-8"


async def test_edit_preserves_bom(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_bytes("\ufeffhello world".encode("utf-8"))
    tool = create_edit_tool(tmp_path)
    await tool.execute(
        {"path": "f.txt", "edits": [{"oldText": "world", "newText": "earth"}]}
    )
    assert target.read_bytes() == "\ufeffhello earth".encode("utf-8")


async def test_edit_preserves_permission_bits(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_text("secret", encoding="utf-8")
    os.chmod(target, 0o600)
    tool = create_edit_tool(tmp_path)
    await tool.execute(
        {"path": "f.txt", "edits": [{"oldText": "secret", "newText": "open"}]}
    )
    mode = stat.S_IMODE(target.stat().st_mode)
    assert mode == 0o600
    assert target.read_text(encoding="utf-8") == "open"


async def test_edit_diff_truncated(tmp_path: Path):
    target = tmp_path / "big.txt"
    old_lines = "".join(f"line {i}\n" for i in range(300))
    target.write_text(old_lines, encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    result = await tool.execute(
        {
            "path": "big.txt",
            "edits": [
                {
                    "oldText": "".join(f"line {i}\n" for i in range(150)),
                    "newText": "".join(f"LINE {i}\n" for i in range(150)),
                }
            ],
        }
    )
    assert isinstance(result, str)
    assert "[diff truncated" in result
    diff_part = result.split("\n", 1)[1]
    assert len(diff_part.encode("utf-8")) <= 8 * 1024 + 256
    assert target.read_text(encoding="utf-8").startswith("LINE 0\n")


async def test_edit_no_diff_for_identical_replacement(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_text("same", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    result = await tool.execute(
        {"path": "f.txt", "edits": [{"oldText": "same", "newText": "same"}]}
    )
    assert "Successfully replaced 1 block(s)" in result
    assert target.read_text(encoding="utf-8") == "same"


async def test_edit_read_back_via_read_tool(tmp_path: Path):
    target = tmp_path / "f.txt"
    target.write_text("alpha\nbeta\n", encoding="utf-8")
    tool = create_edit_tool(tmp_path)
    await tool.execute(
        {"path": "f.txt", "edits": [{"oldText": "beta", "newText": "BETA"}]}
    )
    assert (tmp_path / "f.txt").read_text(encoding="utf-8") == "alpha\nBETA\n"
    # Uses the read tool once coding/read.py lands; raw bytes until then.
    assert await read_back(tmp_path, "f.txt") == "alpha\nBETA\n"

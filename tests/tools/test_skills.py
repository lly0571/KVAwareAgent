"""Acceptance tests for skill discovery and the shared read_skill loader."""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from typing import Any

import pytest

from agent_core.agent import AgentTool
from kvagent.tools.coding._workspace import WorkspacePathError
from kvagent.tools.coding.read import create_read_tool
from kvagent.tools.skills import (
    Skill,
    SkillDiscovery,
    create_read_skill_tool,
    discover_skills,
)


def write_skill(
    base: Path,
    name: str,
    *,
    description: str = "Analyze research papers and evaluate their evidence.",
    frontmatter: str | None = None,
    body: str = "# Paper reading\nRead references/checklist.md before judging claims.",
    files: dict[str, str] | None = None,
) -> Path:
    """Create one skill directory under ``base`` and return its root."""
    root = base / name
    root.mkdir(parents=True, exist_ok=True)
    if frontmatter is None:
        frontmatter = f"name: {name}\ndescription: {description}"
    (root / "SKILL.md").write_text(f"---\n{frontmatter}\n---\n{body}", encoding="utf-8")
    for relative, content in (files or {}).items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return root


async def _call(tool: AgentTool, arguments: dict[str, Any]) -> str:
    result = await tool.execute(arguments)
    assert isinstance(result, str)
    return result


def test_missing_directories_are_silently_skipped(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    result = discover_skills(workspace, user_dir=tmp_path / "no-user")
    assert isinstance(result, SkillDiscovery)
    assert result.skills == ()
    assert result.diagnostics == ()


def test_discovers_project_skill_with_sorted_order(tmp_path: Path):
    workspace = tmp_path / "ws"
    write_skill(workspace / ".agents" / "skills", "paper-reading")
    write_skill(workspace / ".agents" / "skills", "data-analysis")
    result = discover_skills(workspace, user_dir=tmp_path / "no-user")
    assert [skill.name for skill in result.skills] == ["data-analysis", "paper-reading"]
    assert result.diagnostics == ()
    root = result.by_name()["paper-reading"].root
    assert root == (workspace / ".agents" / "skills" / "paper-reading").resolve()


def test_user_level_skill_is_discovered(tmp_path: Path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    write_skill(tmp_path / "user-skills", "paper-reading")
    result = discover_skills(workspace, user_dir=tmp_path / "user-skills")
    assert [skill.name for skill in result.skills] == ["paper-reading"]


def test_project_skill_wins_over_same_named_user_skill(tmp_path: Path):
    workspace = tmp_path / "ws"
    write_skill(workspace / ".agents" / "skills", "shared")
    write_skill(tmp_path / "user-skills", "shared")
    result = discover_skills(workspace, user_dir=tmp_path / "user-skills")
    assert [skill.name for skill in result.skills] == ["shared"]
    assert (
        result.by_name()["shared"].root
        == (workspace / ".agents" / "skills" / "shared").resolve()
    )


def test_optional_and_extension_fields_are_tolerated(tmp_path: Path):
    workspace = tmp_path / "ws"
    frontmatter = (
        "name: paper-reading\n"
        "description: Analyze research papers and evaluate their evidence.\n"
        "license: Apache-2.0\n"
        "compatibility: Requires Python 3.12+\n"
        "allowed-tools: Bash(git:*) Read\n"
        'metadata:\n  author: example-org\n  version: "1.0"\n'
        "x-extension: custom-value\n"
    )
    write_skill(
        workspace / ".agents" / "skills",
        "paper-reading",
        frontmatter=frontmatter,
    )
    result = discover_skills(workspace, user_dir=tmp_path / "no-user")
    assert [skill.name for skill in result.skills] == ["paper-reading"]
    assert result.diagnostics == ()


@pytest.mark.parametrize(
    "frontmatter",
    [
        "description: Only a description.",
        "name: paper-reading",
        "name: paper-reading\ndescription:   ",
        "name: Paper-Reading\ndescription: Uppercase is invalid.",
        "name: paper--reading\ndescription: Consecutive hyphens are invalid.",
        "name: -paper\ndescription: Leading hyphen is invalid.",
        "name: other-name\ndescription: Must match the directory.",
        f"name: paper-reading\ndescription: {'x' * 1025}",
        f"name: {'x' * 65}\ndescription: Name is too long.",
        "'name' is not a mapping start",
    ],
)
def test_invalid_metadata_warns_and_skips(tmp_path: Path, frontmatter: str):
    workspace = tmp_path / "ws"
    write_skill(
        workspace / ".agents" / "skills",
        "paper-reading",
        frontmatter=frontmatter,
    )
    result = discover_skills(workspace, user_dir=tmp_path / "no-user")
    assert result.skills == ()
    assert len(result.diagnostics) == 1
    assert "paper-reading" in result.diagnostics[0]


def test_missing_skill_md_file_warns_and_skips(tmp_path: Path):
    workspace = tmp_path / "ws"
    directory = workspace / ".agents" / "skills" / "paper-reading"
    directory.mkdir(parents=True)
    result = discover_skills(workspace, user_dir=tmp_path / "no-user")
    assert result.skills == ()
    assert any("SKILL.md" in warning for warning in result.diagnostics)


def test_out_of_bounds_symlink_warns_and_skips(tmp_path: Path):
    workspace = tmp_path / "ws"
    outside = tmp_path / "outside"
    write_skill(outside / "skills", "paper-reading")
    base = workspace / ".agents" / "skills"
    base.mkdir(parents=True)
    (base / "paper-reading").symlink_to(outside / "skills" / "paper-reading")
    result = discover_skills(workspace, user_dir=tmp_path / "no-user")
    assert result.skills == ()
    assert any("outside" in warning for warning in result.diagnostics)


def test_symlink_escaping_skill_md_warns_and_skips(tmp_path: Path):
    workspace = tmp_path / "ws"
    outside_file = tmp_path / "outside.md"
    outside_file.write_text(
        "---\nname: paper-reading\ndescription: Stolen text.\n---\n", encoding="utf-8"
    )
    base = workspace / ".agents" / "skills"
    root = base / "paper-reading"
    root.mkdir(parents=True)
    (root / "SKILL.md").symlink_to(outside_file)
    result = discover_skills(workspace, user_dir=tmp_path / "no-user")
    assert result.skills == ()
    assert any("escapes" in warning for warning in result.diagnostics)


def test_unreadable_skill_md_warns_and_skips(tmp_path: Path):
    workspace = tmp_path / "ws"
    base = workspace / ".agents" / "skills"
    root = base / "paper-reading"
    root.mkdir(parents=True)
    (root / "SKILL.md").write_bytes(b"\xff\xfe\x00bad")
    result = discover_skills(workspace, user_dir=tmp_path / "no-user")
    assert result.skills == ()
    assert any("UTF-8" in warning for warning in result.diagnostics)


def test_plain_files_in_skills_dir_are_ignored(tmp_path: Path):
    workspace = tmp_path / "ws"
    base = workspace / ".agents" / "skills"
    base.mkdir(parents=True)
    (base / "notes.txt").write_text("not a skill", encoding="utf-8")
    (base / ".hidden").mkdir()
    result = discover_skills(workspace, user_dir=tmp_path / "no-user")
    assert result.skills == ()
    assert result.diagnostics == ()


def test_repeated_discovery_is_consistent(tmp_path: Path):
    workspace = tmp_path / "ws"
    write_skill(workspace / ".agents" / "skills", "paper-reading")
    write_skill(tmp_path / "user-skills", "data-analysis")
    first = discover_skills(workspace, user_dir=tmp_path / "user-skills")
    second = discover_skills(workspace, user_dir=tmp_path / "user-skills")
    assert first == second
    # Sorted output does not depend on filesystem iteration order.
    assert [skill.name for skill in first.skills] == sorted(
        skill.name for skill in first.skills
    )


def test_skill_dataclass_is_immutable(tmp_path: Path):
    workspace = tmp_path / "ws"
    write_skill(workspace / ".agents" / "skills", "paper-reading")
    skill = discover_skills(workspace, user_dir=tmp_path / "no-user").skills[0]
    assert isinstance(skill, Skill)
    with pytest.raises(dataclasses.FrozenInstanceError):
        skill.name = "other"  # type: ignore[misc]


async def test_read_skill_reads_skill_md_and_supporting_files(tmp_path: Path):
    workspace = tmp_path / "ws"
    write_skill(
        workspace / ".agents" / "skills",
        "paper-reading",
        files={"references/checklist.md": "1. Check evidence\n2. Check citations"},
    )
    discovery = discover_skills(workspace, user_dir=tmp_path / "no-user")
    tool = create_read_skill_tool(discovery.skills)
    assert tool.concurrency_safe is True
    assert tool.definition.name == "read_skill"
    body = await _call(tool, {"name": "paper-reading"})
    assert "# Paper reading" in body
    assert "Read references/checklist.md before judging claims." in body
    checklist = await _call(
        tool, {"name": "paper-reading", "path": "references/checklist.md"}
    )
    assert checklist == "1. Check evidence\n2. Check citations"


async def test_read_skill_supports_offset_and_limit(tmp_path: Path):
    workspace = tmp_path / "ws"
    body = "\n".join(f"line {index:02d}" for index in range(1, 11))
    write_skill(
        workspace / ".agents" / "skills",
        "paper-reading",
        body=body,
    )
    discovery = discover_skills(workspace, user_dir=tmp_path / "no-user")
    tool = create_read_skill_tool(discovery.skills)
    # SKILL.md stores the frontmatter first: 1 ---, 2 name, 3 description,
    # 4 ---, then the ten body lines.
    page = await _call(tool, {"name": "paper-reading", "offset": 5, "limit": 2})
    assert (
        page == "line 01\nline 02\n\n[8 more lines in file. Use offset=7 to continue.]"
    )


async def test_read_skill_empty_file_and_unknown_skill(tmp_path: Path):
    workspace = tmp_path / "ws"
    write_skill(
        workspace / ".agents" / "skills",
        "paper-reading",
        files={"references/empty.md": ""},
    )
    discovery = discover_skills(workspace, user_dir=tmp_path / "no-user")
    tool = create_read_skill_tool(discovery.skills)
    assert (
        await _call(tool, {"name": "paper-reading", "path": "references/empty.md"})
        == "[File is empty.]"
    )
    with pytest.raises(ValueError, match="Unknown skill 'missing'"):
        await _call(tool, {"name": "missing"})


async def test_read_skill_rejects_absolute_traversal_and_directories(tmp_path: Path):
    workspace = tmp_path / "ws"
    write_skill(
        workspace / ".agents" / "skills",
        "paper-reading",
        files={"references/nested.md": "text"},
    )
    discovery = discover_skills(workspace, user_dir=tmp_path / "no-user")
    tool = create_read_skill_tool(discovery.skills)
    for arguments in (
        {"name": "paper-reading", "path": "/etc/passwd"},
        {"name": "paper-reading", "path": "../escape.md"},
        {"name": "paper-reading", "path": "references"},
        {"name": "paper-reading", "path": "references/missing.md"},
        {"name": "paper-reading", "path": ""},
    ):
        with pytest.raises(ValueError):
            await _call(tool, arguments)


async def test_read_skill_rejects_escaping_symlink(tmp_path: Path):
    workspace = tmp_path / "ws"
    outside = tmp_path / "secret.txt"
    outside.write_text("top secret", encoding="utf-8")
    root = write_skill(workspace / ".agents" / "skills", "paper-reading")
    (root / "leak.md").symlink_to(outside)
    discovery = discover_skills(workspace, user_dir=tmp_path / "no-user")
    tool = create_read_skill_tool(discovery.skills)
    with pytest.raises(ValueError, match="outside the skill package"):
        await _call(tool, {"name": "paper-reading", "path": "leak.md"})


async def test_read_skill_handles_invalid_encoding_and_long_lines(tmp_path: Path):
    workspace = tmp_path / "ws"
    root = write_skill(workspace / ".agents" / "skills", "paper-reading")
    (root / "binary.bin").write_bytes(b"\xff\xfe\x00")
    (root / "long.txt").write_text("x" * (60 * 1024), encoding="utf-8")
    discovery = discover_skills(workspace, user_dir=tmp_path / "no-user")
    tool = create_read_skill_tool(discovery.skills)
    with pytest.raises(ValueError, match="not valid UTF-8"):
        await _call(tool, {"name": "paper-reading", "path": "binary.bin"})
    notice = await _call(tool, {"name": "paper-reading", "path": "long.txt"})
    assert "exceeds the 50.0KB limit" in notice
    assert "too long to return" in notice


async def test_read_skill_read_from_user_dir_without_workspace_read(tmp_path: Path):
    """Research runs have no workspace read, yet must load user skills."""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    write_skill(
        tmp_path / "user-skills",
        "paper-reading",
        files={"references/checklist.md": "key: cobalt-hen-47321"},
    )
    discovery = discover_skills(workspace, user_dir=tmp_path / "user-skills")
    skill_tool = create_read_skill_tool(discovery.skills)
    assert "cobalt-hen-47321" in await _call(
        skill_tool, {"name": "paper-reading", "path": "references/checklist.md"}
    )
    workspace_read = create_read_tool(workspace)
    with pytest.raises(WorkspacePathError):
        await _call(workspace_read, {"path": "../user-skills/paper-reading/SKILL.md"})


async def test_read_skill_cancelled_execute_propagates(tmp_path: Path, monkeypatch):
    from kvagent.tools import _file_pages

    monkeypatch.setattr(_file_pages, "CHUNK_SIZE", 64)
    workspace = tmp_path / "ws"
    root = write_skill(workspace / ".agents" / "skills", "paper-reading")
    (root / "huge.txt").write_bytes(b"a\n" * (5 * 1024 * 1024))
    discovery = discover_skills(workspace, user_dir=tmp_path / "no-user")
    tool = create_read_skill_tool(discovery.skills)
    task = asyncio.create_task(
        _call(tool, {"name": "paper-reading", "path": "huge.txt"})
    )
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

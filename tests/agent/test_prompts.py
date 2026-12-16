"""Prompt assembly, project instructions and static prefix snapshots."""

from __future__ import annotations

import pytest

from agent_core.ai import ToolDefinition
from kvagent.prompts import (
    ProjectInstructionsError,
    SkillInfo,
    build_prompt,
    load_project_instructions,
    load_template,
)
from kvagent.tools.coding.read import PROMPT_GUIDELINES, PROMPT_SNIPPET
from kvagent.tools.coding.write import PROMPT_SNIPPET as WRITE_SNIPPET
from kvagent.tools.research import WEB_SEARCH_PROMPT_SNIPPET


def _tool(name: str, description: str = "External tool.") -> ToolDefinition:
    return ToolDefinition(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
    )


def test_prompt_sections_follow_fixed_order_and_use_tool_constants(tmp_path):
    (tmp_path / "README.md").write_text("readme\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "README.md").write_text("docs\n", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("# Project rules\n", encoding="utf-8")
    tools = [_tool("zeta"), _tool("read"), _tool("alpha")]
    snapshot = build_prompt(
        preset="readonly",
        tools=tools,
        workspace=tmp_path,
        model_name="real-model",
        provider_id="local",
        model_id="fast",
        append_system_prompt="Extra note",
        skills=[
            SkillInfo(
                name="deploy",
                description="Deploy the app",
                location=".agents/skills/deploy/SKILL.md",
                loader="read",
            ),
            SkillInfo(
                name="hidden",
                description="Needs bash",
                location="/skills/hidden/SKILL.md",
                loader="bash",
            ),
        ],
    )

    names = [section.name for section in snapshot.sections]
    assert names == [
        "preamble",
        "tools",
        "rules",
        "docs",
        "addendum",
        "project_context",
        "skills",
        "model",
        "cwd",
    ]
    text = snapshot.system_text
    assert text.startswith("You are a read-only coding assistant")
    assert "Extra note" in text
    assert f"- read: {PROMPT_SNIPPET}" in text
    for guideline in PROMPT_GUIDELINES:
        assert guideline in text
    assert "- alpha:" in text and "- zeta:" in text
    assert text.index("- read:") < text.index("- alpha:") < text.index("- zeta:")
    assert "Use the read tool." not in text
    assert "<tools>" in text and "</tools>" in text
    assert "Project rules" in text
    assert "deploy" in text and "hidden" not in text
    assert "Model: real-model" in text
    assert "Provider: local" in text
    assert "Model configuration: fast" in text
    assert str(tmp_path.resolve()) in text
    assert snapshot.project_instructions is not None
    assert len(snapshot.project_instructions.digest) == 64
    assert snapshot.tools and [tool.name for tool in snapshot.tools] == [
        "read",
        "alpha",
        "zeta",
    ]


def test_three_presets_advertise_only_their_tools(tmp_path):
    readonly = build_prompt(
        preset="readonly", tools=[_tool("read"), _tool("grep")], workspace=tmp_path
    )
    coding = build_prompt(
        preset="coding",
        tools=[_tool("read"), _tool("write")],
        workspace=tmp_path,
    )
    research = build_prompt(
        preset="research",
        tools=[_tool("web_search")],
        workspace=tmp_path,
    )
    assert "read-only coding assistant" in readonly.system_text
    assert "read: Read file contents" in readonly.system_text
    assert "grep: Search file contents" in readonly.system_text
    assert "coding assistant" in coding.system_text
    assert f"- write: {WRITE_SNIPPET}" in coding.system_text
    assert "Allowed tools" not in coding.system_text
    assert "research assistant" in research.system_text
    assert f"- web_search: {WEB_SEARCH_PROMPT_SNIPPET}" in research.system_text
    assert "<cwd>" not in research.system_text
    assert "AGENTS.md" not in research.system_text


def test_customizations_have_distinct_precedence(tmp_path):
    tools = [_tool("read")]
    base = build_prompt(preset="coding", tools=tools, workspace=tmp_path)
    appended = build_prompt(
        preset="coding",
        tools=tools,
        workspace=tmp_path,
        append_system_prompt="Use short answers.",
    )
    assert "<addendum>\nUse short answers.\n</addendum>" in appended.system_text
    assert [section.name for section in appended.sections] == [
        "preamble",
        "tools",
        "rules",
        "addendum",
        "cwd",
    ]
    assert appended.sections[0] == base.sections[0]
    assert appended.sections[-1:] == base.sections[-1:]
    custom = build_prompt(
        preset="coding",
        tools=tools,
        workspace=tmp_path,
        custom_prompt="Custom role only.",
        append_system_prompt="Keep me",
    )
    assert custom.system_text.startswith("Custom role only.")
    assert "<tools>" not in custom.system_text
    assert "<rules>" not in custom.system_text
    assert "<docs>" not in custom.system_text
    assert "<addendum>\nKeep me\n</addendum>" in custom.system_text
    assert "<model>" not in custom.system_text
    forced = build_prompt(
        preset="coding",
        tools=tools,
        workspace=tmp_path,
        force_system_prompt="Exact system text",
        custom_prompt="ignored",
        append_system_prompt="ignored",
    )
    assert forced.system_text == "Exact system text"
    assert forced.sections[0].name == "preamble"
    assert [section.name for section in forced.sections] == ["preamble"]


def test_project_instructions_can_be_disabled_and_do_not_search_parents(tmp_path):
    child = tmp_path / "child"
    child.mkdir()
    (tmp_path / "AGENTS.md").write_text("parent rules", encoding="utf-8")
    assert load_project_instructions(child) is None
    (child / "AGENTS.md").write_text("child rules", encoding="utf-8")
    loaded = load_project_instructions(child)
    assert loaded is not None and loaded.content == "child rules"
    assert loaded.path == str((child / "AGENTS.md").resolve())
    enabled = build_prompt(preset="coding", tools=[], workspace=child)
    assert "child rules" in enabled.system_text
    disabled = build_prompt(
        preset="coding",
        tools=[],
        workspace=child,
        include_project_instructions=False,
    )
    assert "child rules" not in disabled.system_text
    assert disabled.project_instructions is None
    research = build_prompt(preset="research", tools=[], workspace=child)
    assert "child rules" not in research.system_text


def test_project_instructions_reject_escaping_symlink(tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "AGENTS.md").symlink_to(outside)
    with pytest.raises(ProjectInstructionsError, match="outside the workspace"):
        load_project_instructions(workspace)
    with pytest.raises(ProjectInstructionsError):
        build_prompt(preset="coding", tools=[], workspace=workspace)


def test_project_instructions_report_unreadable_paths(tmp_path):
    workspace = tmp_path / "workspace"
    (workspace / "AGENTS.md").mkdir(parents=True)
    with pytest.raises(ProjectInstructionsError, match="not a regular file"):
        load_project_instructions(workspace)
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "AGENTS.md").symlink_to(tmp_path / "missing.txt")
    with pytest.raises(ProjectInstructionsError, match="resolve"):
        load_project_instructions(broken)


def test_prefix_hash_tracks_static_inputs_not_dict_order_or_messages(tmp_path):
    def make(**overrides):
        parameters = {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
        }
        if overrides.pop("reverse", False):
            parameters = {
                "properties": {"b": {"type": "integer"}, "a": {"type": "string"}},
                "type": "object",
            }
        tool = ToolDefinition(
            name="lookup", description="Lookup.", parameters=parameters
        )
        kwargs = {
            "preset": "coding",
            "tools": [tool],
            "workspace": tmp_path,
            "model_name": "m",
            "provider_id": "p",
            "model_id": "config",
        }
        kwargs.update(overrides)
        return build_prompt(**kwargs)

    (tmp_path / "AGENTS.md").write_text("rules v1", encoding="utf-8")
    first = make(reverse=True)
    second = make()
    assert first.prefix_hash == second.prefix_hash
    assert first.system_text == second.system_text
    assert first.prefix_hash == second.prefix_hash

    different_model = make(model_name="other")
    different_tool = make(tools=[_tool("lookup"), _tool("extra")])
    different_profile = make(profile="deepseek-reasoning-effort")
    assert different_model.prefix_hash != first.prefix_hash
    assert different_tool.prefix_hash != first.prefix_hash
    assert different_profile.prefix_hash != first.prefix_hash

    (tmp_path / "AGENTS.md").write_text("rules v2", encoding="utf-8")
    changed_project = make()
    assert changed_project.prefix_hash != first.prefix_hash

    other = tmp_path / "elsewhere"
    other.mkdir()
    moved = make(workspace=other)
    assert moved.prefix_hash != changed_project.prefix_hash


def test_bundled_templates_contain_required_summary_sections():
    for name in ("summarize.md", "update_summary.md"):
        text = load_template(name)
        for heading in (
            "Goal",
            "Constraints & Preferences",
            "Progress",
            "Key Decisions",
            "Next Steps",
            "Critical Context",
            "Sources",
        ):
            assert heading in text, (name, heading)
    coding_template = load_template("coding.md")
    assert "{role}" in coding_template and "{workspace}" in coding_template
    assert "research assistant" in load_template("research.md")


def test_external_tool_falls_back_to_description_and_skill_needs_loader(tmp_path):
    external = _tool("mcp_thing", "Thing from MCP")
    snapshot = build_prompt(
        preset="coding",
        tools=[external],
        workspace=tmp_path,
        skills=[
            SkillInfo(
                name="needs-read",
                description="Skill description",
                location=".agents/skills/needs-read/SKILL.md",
                loader="read",
            )
        ],
    )
    assert "- mcp_thing: Thing from MCP" in snapshot.system_text
    assert "<skills>" not in snapshot.system_text
    snapshot = build_prompt(
        preset="coding",
        tools=[external],
        workspace=tmp_path,
        skills=[
            SkillInfo(
                name="with-mcp",
                description="Skill description",
                location=".agents/skills/with-mcp/SKILL.md",
                loader="mcp_thing",
            )
        ],
    )
    assert "<skills>" in snapshot.system_text
    assert "with-mcp" in snapshot.system_text
    assert ".agents/skills/with-mcp/SKILL.md" in snapshot.system_text
    assert "mcp_thing" in snapshot.system_text

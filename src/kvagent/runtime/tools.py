"""Bind fixed session tool declarations to currently authorized executors."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

from agent_core.agent import AgentTool
from agent_core.ai.errors import ConfigError
from agent_core.ai.types import ToolDefinition
from agent_core.ai.utils.serialize import canonical_json
from kvagent.store.snapshot import SessionSnapshot, ToolSnapshot
from kvagent.tools.skills import Skill

__all__ = [
    "authorized_skills",
    "bind_tools",
    "build_tool_snapshots",
    "definition_digest",
    "infer_tool_source",
    "skill_digest",
]

_BUILTIN_NAMES = frozenset(
    {"read", "grep", "write", "edit", "bash", "web_search", "web_fetch"}
)


def infer_tool_source(name: str) -> str:
    """Classify an executable tool by its implementation origin."""
    if name in _BUILTIN_NAMES:
        return "builtin"
    if name == "read_skill":
        return "skill"
    if name.startswith("mcp__"):
        return "mcp:unknown"
    return "custom"


def _definition_payload(definition: ToolDefinition) -> dict[str, object]:
    return {
        "name": definition.name,
        "description": definition.description,
        "parameters": definition.parameters,
    }


def definition_digest(definition: ToolDefinition) -> str:
    """Return a canonical digest of a complete tool declaration."""
    return hashlib.sha256(
        canonical_json(_definition_payload(definition)).encode("utf-8")
    ).hexdigest()


def build_tool_snapshots(
    tools: Sequence[AgentTool],
    *,
    sources: Mapping[str, str] | None = None,
) -> tuple[ToolSnapshot, ...]:
    """Freeze current declarations and their implementation sources."""
    snapshots: list[ToolSnapshot] = []
    seen: set[str] = set()
    for tool in tools:
        definition = tool.definition
        if definition.name in seen:
            raise ConfigError(f"duplicate tool name {definition.name!r}")
        seen.add(definition.name)
        source = (
            sources[definition.name]
            if sources is not None and definition.name in sources
            else infer_tool_source(definition.name)
        )
        snapshots.append(
            ToolSnapshot(
                name=definition.name,
                source=source,
                definition=copy.deepcopy(definition),
            )
        )
    return tuple(snapshots)


def bind_tools(
    snapshot: SessionSnapshot,
    current_tools: Sequence[AgentTool],
    *,
    sources: Mapping[str, str] | None = None,
) -> tuple[AgentTool, ...]:
    """Return executors allowed by the saved declarations and current grant.

    A current tool is executable only when the session declared the same
    name and implementation source with an identical definition. Missing,
    changed or newly added tools never enter the execution table.
    """
    saved = {tool.name: tool for tool in snapshot.tools}
    active: list[AgentTool] = []
    seen: set[str] = set()
    for tool in current_tools:
        name = tool.definition.name
        if name in seen:
            raise ConfigError(f"duplicate tool name {name!r}")
        seen.add(name)
        declared = saved.get(name)
        if declared is None:
            continue
        source = (
            sources[name]
            if sources is not None and name in sources
            else infer_tool_source(name)
        )
        if source == "mcp:unknown" or source != declared.source:
            continue
        if canonical_json(_definition_payload(tool.definition)) != canonical_json(
            _definition_payload(declared.definition)
        ):
            continue
        active.append(tool)
    return tuple(active)


def skill_digest(skill: Skill) -> str:
    """Return the SHA-256 of a skill's ``SKILL.md`` bytes."""
    return hashlib.sha256((skill.root / "SKILL.md").read_bytes()).hexdigest()


def authorized_skills(
    snapshot: SessionSnapshot, discovered: Sequence[Skill]
) -> tuple[Skill, ...]:
    """Filter discovered skills to the saved source, metadata and list.

    The session must have declared the ``read_skill`` loader; only skills
    whose canonical root, name, description and ``SKILL.md`` digest still
    match the saved snapshot remain loadable.
    """
    if not any(
        tool.name == "read_skill" and tool.source == "skill" for tool in snapshot.tools
    ):
        return ()
    saved = {skill.name: skill for skill in snapshot.skills}
    active: list[Skill] = []
    for skill in discovered:
        record = saved.get(skill.name)
        if record is None:
            continue
        root = str(Path(skill.root).resolve())
        if record.root != root or record.description != skill.description:
            continue
        if record.loader != "read_skill":
            continue
        try:
            digest = skill_digest(skill)
        except OSError:
            continue
        if digest != record.digest:
            continue
        active.append(skill)
    return tuple(active)

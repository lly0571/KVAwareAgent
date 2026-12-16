"""Agent Skills discovery and the shared ``read_skill`` loader.

``discover_skills`` scans the project and user directories following the
Agent Skills specification; ``create_read_skill_tool`` binds the discovered
skills into the one loader the model may call. The MCP package stays a
separate opt-in module so default environments never import its SDK.
"""

from kvagent.tools.skills.discovery import (
    SKILL_METADATA_FILENAME,
    Skill,
    SkillDiscovery,
    default_user_skills_dir,
    discover_skills,
)
from kvagent.tools.skills.read_skill import (
    PROMPT_SNIPPET,
    create_read_skill_tool,
)

__all__ = [
    "PROMPT_SNIPPET",
    "SKILL_METADATA_FILENAME",
    "Skill",
    "SkillDiscovery",
    "create_read_skill_tool",
    "default_user_skills_dir",
    "discover_skills",
]

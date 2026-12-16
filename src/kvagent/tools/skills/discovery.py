"""Discovery and parsing of local Agent Skills directories.

Implements the project- and user-level scan described by the Agent Skills
specification (https://agentskills.io/specification). Discovery reads only the
YAML frontmatter of each ``SKILL.md``; supporting files are read later through
the ``read_skill`` tool and no code is executed.

Skill layout (only ``SKILL.md`` is required)::

    .agents/skills/paper-reading/
    ├── SKILL.md
    ├── references/checklist.md
    └── scripts/extract.py
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "SKILL_METADATA_FILENAME",
    "Skill",
    "SkillDiscovery",
    "default_user_skills_dir",
    "discover_skills",
]

SKILL_METADATA_FILENAME = "SKILL.md"
"""The only file every skill must provide."""

_SKILL_NAME_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
"""Skill names: lowercase letters, digits and single inner hyphens."""

_MAX_NAME_LENGTH = 64
"""Spec upper bound for the ``name`` field."""

_MAX_DESCRIPTION_LENGTH = 1024
"""Spec upper bound for the ``description`` field."""

_FRONTMATTER_SCAN_LIMIT = 64 * 1024
"""Bytes of ``SKILL.md`` inspected while searching for the frontmatter."""


@dataclass(frozen=True)
class Skill:
    """One discovered skill directory.

    Attributes:
        name: Validated ``name`` field; equal to the directory name.
        description: Validated ``description`` field from the frontmatter.
        root: Canonical directory containing this skill's ``SKILL.md``.
    """

    name: str
    description: str
    root: Path


@dataclass(frozen=True)
class SkillDiscovery:
    """Ordered discovery result with diagnostics for skipped entries.

    Attributes:
        skills: Valid skills sorted by name. Project-level skills win over
            user-level skills with the same name.
        diagnostics: Human-readable warnings, one per skipped directory, in
            scan order (project first, then user). They never contain skill
            body text.
    """

    skills: tuple[Skill, ...]
    diagnostics: tuple[str, ...] = ()

    def __iter__(self):
        return iter(self.skills)

    def __len__(self) -> int:
        return len(self.skills)

    def by_name(self) -> dict[str, Skill]:
        """Return the skills keyed by their unique names."""
        return {skill.name: skill for skill in self.skills}


def default_user_skills_dir() -> Path:
    """Return the user-level skills directory under the home directory."""
    return Path.home() / ".agents" / "skills"


def _parse_frontmatter(text: str) -> dict[str, Any] | None:
    """Extract the leading YAML frontmatter mapping from ``SKILL.md`` text.

    Args:
        text: Full file content, decoded as UTF-8.

    Returns:
        The frontmatter mapping, or ``None`` when the file has no valid
        ``---`` delimited mapping. Unknown and optional fields are tolerated.
    """
    if not text.startswith("---"):
        return None
    lines = text.splitlines()
    if lines[0].strip() != "---":
        return None
    for index in range(1, len(lines)):
        if lines[index].strip() in ("---", "..."):
            block = "\n".join(lines[1:index])
            break
    else:
        return None
    try:
        metadata = yaml.safe_load(block)
    except yaml.YAMLError:
        return None
    return metadata if isinstance(metadata, dict) else None


def _validate_metadata(
    metadata: dict[str, Any], directory: str
) -> tuple[str, str] | None:
    """Validate the fields discovery depends on.

    Args:
        metadata: Parsed frontmatter mapping.
        directory: Name of the directory holding ``SKILL.md``.

    Returns:
        ``(name, description)`` when both fields are valid and ``name``
        matches the directory, else ``None``.
    """
    name = metadata.get("name")
    description = metadata.get("description")
    if not isinstance(name, str) or not isinstance(description, str):
        return None
    if not name or len(name) > _MAX_NAME_LENGTH:
        return None
    if not description.strip() or len(description) > _MAX_DESCRIPTION_LENGTH:
        return None
    # A valid name cannot start or end with a hyphen or repeat one, and the
    # spec requires it to match the parent directory name.
    if _SKILL_NAME_RE.fullmatch(name) is None or name != directory:
        return None
    return name, description


def _scan_skills_dir(base: Path, *, origin: str) -> tuple[dict[str, Skill], list[str]]:
    """Scan one skills directory and return valid skills plus warnings.

    Args:
        base: Either a project's ``.agents/skills`` or the user-level
            directory. Missing directories are skipped silently.
        origin: Label used in diagnostics, such as ``project`` or ``user``.

    Returns:
        A mapping from skill name to skill for valid entries, and warnings
        for directories that were skipped. A broken entry never prevents
        other skills from loading.
    """
    resolved_base = base.resolve()
    if not resolved_base.is_dir():
        return {}, []
    skills: dict[str, Skill] = {}
    diagnostics: list[str] = []
    try:
        entries = sorted(resolved_base.iterdir())
    except OSError as exc:
        return {}, [f"Cannot scan {origin} skills directory {base}: {exc}"]
    for entry in entries:
        loaded = _load_skill_entry(entry, origin=origin, resolved_base=resolved_base)
        if isinstance(loaded, Skill):
            # Names equal directory names, so duplicates cannot occur here.
            skills[loaded.name] = loaded
        elif loaded is not None:
            diagnostics.append(loaded)
    return skills, diagnostics


def _load_skill_entry(
    entry: Path, *, origin: str, resolved_base: Path
) -> Skill | str | None:
    """Load one candidate skill directory.

    Args:
        entry: Directory (possibly a symlink) inside the skills base.
        origin: ``project`` or ``user`` label for diagnostics.
        resolved_base: Resolved scan root that symlinked skills must stay in.

    Returns:
        A valid :class:`Skill`, a diagnostic string when the entry must be
        skipped, or ``None`` for plain non-directories such as stray files.
    """
    label = f"{origin} skills/{entry.name}"
    if entry.name.startswith("."):
        return None
    if not entry.is_dir():
        return None
    try:
        root = entry.resolve()
    except OSError as exc:
        return f"Skipping {label}: cannot resolve directory ({exc})"
    if not root.is_relative_to(resolved_base):
        return f"Skipping {label}: resolves outside the skills directory"
    metadata_path = root / SKILL_METADATA_FILENAME
    try:
        if not metadata_path.is_file():
            return f"Skipping {label}: missing {SKILL_METADATA_FILENAME}"
        resolved_metadata = metadata_path.resolve()
        if not resolved_metadata.is_relative_to(root):
            return f"Skipping {label}: {SKILL_METADATA_FILENAME} escapes the skill"
        raw = resolved_metadata.read_text(encoding="utf-8")[:_FRONTMATTER_SCAN_LIMIT]
    except OSError as exc:
        return f"Skipping {label}: cannot read {SKILL_METADATA_FILENAME} ({exc})"
    except UnicodeDecodeError:
        return f"Skipping {label}: {SKILL_METADATA_FILENAME} is not valid UTF-8"
    metadata = _parse_frontmatter(raw)
    if metadata is None:
        return f"Skipping {label}: missing or invalid YAML frontmatter"
    validated = _validate_metadata(metadata, entry.name)
    if validated is None:
        return (
            f"Skipping {label}: 'name' must be lowercase letters, digits and "
            "single hyphens, match the directory, and 'description' must be "
            f"1-{_MAX_DESCRIPTION_LENGTH} characters"
        )
    name, description = validated
    return Skill(name=name, description=description, root=root)


def discover_skills(
    workspace: Path,
    *,
    user_dir: Path | None = None,
) -> SkillDiscovery:
    """Discover skills in the project and user directories.

    Args:
        workspace: Project root; ``<workspace>/.agents/skills`` is scanned.
        user_dir: Overrides the user-level directory (``~/.agents/skills`` by
            default). Pass an isolated directory in tests so developer
            machines' real skills are never loaded.

    Returns:
        Valid skills sorted by name with one diagnostic per skipped entry.
        Project-level skills take precedence over user-level skills with the
        same name; diagnostics are ordered project first. Discovery reads
        only frontmatter and never reads supporting files or runs code.
    """
    project_base = workspace / ".agents" / "skills"
    user_base = user_dir if user_dir is not None else default_user_skills_dir()
    project_skills, project_diagnostics = _scan_skills_dir(
        project_base, origin="project"
    )
    user_skills, user_diagnostics = _scan_skills_dir(user_base, origin="user")
    merged = dict(user_skills)
    merged.update(project_skills)
    skills = tuple(sorted(merged.values(), key=lambda skill: skill.name))
    return SkillDiscovery(
        skills=skills,
        diagnostics=tuple(project_diagnostics + user_diagnostics),
    )

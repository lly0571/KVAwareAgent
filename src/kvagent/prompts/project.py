"""Load trusted workspace instructions from a root ``AGENTS.md`` file.

Only the exact root file is considered: parent directories are never
searched. A symlink that resolves outside the workspace is rejected so a
project instruction file cannot read arbitrary local files by accident.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "ProjectInstructions",
    "ProjectInstructionsError",
    "load_project_instructions",
]


class ProjectInstructionsError(ValueError):
    """A project instruction file exists but cannot be read safely."""


@dataclass(frozen=True)
class ProjectInstructions:
    """A loaded project instruction file and its provenance.

    Attributes:
        path: Canonical path of the file that was read.
        content: Full UTF-8 text of the file.
        digest: Hex SHA-256 of the UTF-8 content.
    """

    path: str
    content: str
    digest: str


def load_project_instructions(workspace: Path) -> ProjectInstructions | None:
    """Load ``<workspace>/AGENTS.md`` when present.

    Missing files return ``None``. Unreadable files, non-regular files and
    symlinks resolving outside the workspace raise
    :class:`ProjectInstructionsError` with an actionable message.

    Args:
        workspace: Workspace directory whose root may contain ``AGENTS.md``.

    Returns:
        The loaded instructions, or ``None`` when the file is absent.

    Raises:
        ProjectInstructionsError: If the file cannot be resolved, read or
            decoded, or if it escapes the workspace.
    """
    root = Path(workspace).expanduser().resolve(strict=False)
    candidate = root / "AGENTS.md"
    try:
        exists = candidate.exists() or candidate.is_symlink()
    except OSError as exc:
        raise ProjectInstructionsError(
            f"Cannot inspect project instructions at {candidate}: {exc}"
        ) from exc
    if not exists:
        return None
    try:
        resolved = candidate.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ProjectInstructionsError(
            f"Cannot resolve project instructions at {candidate}: {exc}"
        ) from exc
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ProjectInstructionsError(
            f"Project instructions {candidate} resolve outside the workspace"
        ) from exc
    if not resolved.is_file():
        raise ProjectInstructionsError(
            f"Project instructions path is not a regular file: {candidate}"
        )
    try:
        raw = resolved.read_bytes()
    except OSError as exc:
        raise ProjectInstructionsError(
            f"Cannot read project instructions at {candidate}: {exc}"
        ) from exc
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProjectInstructionsError(
            f"Project instructions at {candidate} are not valid UTF-8: {exc}"
        ) from exc
    if not content.strip():
        return None
    return ProjectInstructions(
        path=str(resolved),
        content=content,
        digest=hashlib.sha256(raw).hexdigest(),
    )

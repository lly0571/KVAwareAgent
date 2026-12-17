"""Shared fixtures for the Agent and CLI tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from kvagent.tools.skills import discovery as skill_discovery


@pytest.fixture(autouse=True)
def _isolated_user_skills(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point user-level skill discovery at an empty test directory.

    The example CLI discovers ``~/.agents/skills`` by default, so without
    this fixture every prompt-equality test would depend on the developer
    machine's real skills. Individual tests opt into concrete skills by
    passing ``user_skills_dir`` to ``run_question``.
    """
    empty = tmp_path / "user-skills"
    empty.mkdir()
    monkeypatch.setattr(skill_discovery, "default_user_skills_dir", lambda: empty)
    # The CLI now defaults to persistent sessions under ~/.kvagent. Never let
    # tests touch the developer's real session database.
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

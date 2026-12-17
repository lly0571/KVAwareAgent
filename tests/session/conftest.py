"""Shared fixtures for session store, runtime and CLI tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from kvagent.tools.skills import discovery as skill_discovery


@pytest.fixture(autouse=True)
def _isolated_home_and_skills(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    empty = tmp_path / "user-skills"
    empty.mkdir()
    monkeypatch.setattr(skill_discovery, "default_user_skills_dir", lambda: empty)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))

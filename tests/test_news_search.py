"""Offline checks for the optional news retrieval example."""

import runpy
import sys
from pathlib import Path

import pytest


def test_news_example_imports_without_database_driver(monkeypatch: pytest.MonkeyPatch):
    # Exercise a fresh import even when integration test collection already ran.
    monkeypatch.setitem(sys.modules, "psycopg", None)
    monkeypatch.setitem(sys.modules, "psycopg.rows", None)
    example = Path(__file__).resolve().parents[1] / "examples" / "news_search.py"
    runpy.run_path(str(example))

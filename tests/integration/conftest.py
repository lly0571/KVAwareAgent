"""Shared fixtures for integration tests against real local services.

These tests make real requests. They are skipped, not failed, when a
service or the database is unreachable so the offline suite stays green on
machines without the services. A skipped test is not a pass: acceptance
runs must confirm that every integration test actually executed.
"""

from __future__ import annotations

import os
import socket
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from urllib.parse import urlparse

import pytest
import pytest_asyncio

from agent_core.ai import AIClient

MODELS_YAML = Path(__file__).resolve().parents[2] / "examples" / "models.yaml"
DSN_ENV = "KVAGENT_NEWS_DSN"

SERVICE_URLS = {
    "chat": "http://localhost:18001",
    "embedding": "http://localhost:18000",
    "rerank": "http://localhost:18002",
    "decision": "http://localhost:8000",
}


def reachable(url: str, timeout: float = 1.5) -> bool:
    """Return whether the host and port of ``url`` accept TCP connections."""
    parsed = urlparse(url)
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def require_service(name: str) -> None:
    """Skip the current test when ``name`` is not a known, reachable service."""
    url = SERVICE_URLS.get(name)
    if url is None:
        raise ValueError(f"Unknown service {name!r}")
    if not reachable(url):
        pytest.skip(f"{name} service at {url} is unreachable")


def news_dsn() -> str:
    """Return the news database DSN or skip the test."""
    dsn = os.environ.get(DSN_ENV)
    if not dsn:
        pytest.skip(f"set {DSN_ENV} to run news database tests")
    return dsn


@pytest.fixture(scope="session")
def services() -> Mapping[str, str]:
    """Known service base URLs."""
    return SERVICE_URLS


@pytest.fixture
def require():
    """Expose :func:`require_service` as a fixture for readability."""
    return require_service


@pytest_asyncio.fixture
async def client() -> AsyncIterator[AIClient]:
    """Client loaded from ``examples/models.yaml`` with real local providers."""
    async with AIClient.from_yaml(MODELS_YAML) as instance:
        yield instance


@pytest.fixture
def dsn() -> str:
    """News database DSN from the environment (skips when unset)."""
    pytest.importorskip(
        "psycopg", reason="install the news extra with uv sync --locked --extra news"
    )
    return news_dsn()

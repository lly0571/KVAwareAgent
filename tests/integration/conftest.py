"""Shared fixtures for integration tests against real local services.

Tests skip unreachable services. Check the skip summary before reporting
a successful acceptance run.
"""

from __future__ import annotations

import socket
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from urllib.parse import urlparse

import pytest
import pytest_asyncio

from agent_core.ai import AIClient

MODELS_YAML = Path(__file__).resolve().parents[2] / "examples" / "models.yaml"

SERVICE_URLS = {
    "chat": "http://localhost:18001",
    "embedding": "http://localhost:18000",
    "gptoss": "http://localhost:18002",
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

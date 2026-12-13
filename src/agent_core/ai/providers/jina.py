"""Provider for Jina-compatible rerank services."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

from agent_core.ai.models import (
    JinaProviderConfig,
    ProviderConfigBase,
)
from agent_core.ai.providers.common import auth_headers
from agent_core.ai.registry import PROVIDER_REGISTRY, Provider, ProviderSpec
from agent_core.ai.transport.http import HttpTransport
from agent_core.ai.types import RetryPolicy

__all__ = ["JINA_PROVIDER_TYPE", "JinaProvider", "JINA_RERANK_PATH"]

JINA_PROVIDER_TYPE = "jina"
JINA_RERANK_PATH = "/rerank"
DEFAULT_TIMEOUT = 120.0


@dataclass
class JinaProvider:
    """Holds the HTTP transport for a rerank service.

    Attributes:
        transport: Shared client used for every ``/rerank`` request.
        retry: Default retry policy applied when a call does not set one.
        timeout: Default total request timeout in seconds.
    """

    transport: HttpTransport
    retry: RetryPolicy
    timeout: float

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self.transport.close()


def _factory(config: ProviderConfigBase, env: Mapping[str, str]) -> Provider:
    cfg = cast(JinaProviderConfig, config)
    timeout = cfg.timeout or DEFAULT_TIMEOUT
    transport = HttpTransport(
        base_url=cfg.base_url, headers=auth_headers(cfg, env), timeout=timeout
    )
    return JinaProvider(transport, retry=cfg.retry, timeout=timeout)


PROVIDER_REGISTRY.register(
    ProviderSpec(
        type_id=JINA_PROVIDER_TYPE, config_cls=JinaProviderConfig, factory=_factory
    )
)

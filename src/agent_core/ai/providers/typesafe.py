"""Provider for System One structured decision services."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

from agent_core.ai.models import ProviderConfigBase, TypesafeProviderConfig
from agent_core.ai.providers.common import auth_headers
from agent_core.ai.registry import PROVIDER_REGISTRY, Provider, ProviderSpec
from agent_core.ai.transport.http import HttpTransport
from agent_core.ai.types import RetryPolicy

__all__ = ["SYSTEM_ONE_PATH", "TYPESAFE_PROVIDER_TYPE", "TypesafeProvider"]

TYPESAFE_PROVIDER_TYPE = "typesafe"
SYSTEM_ONE_PATH = "/systemone"
DEFAULT_TIMEOUT = 120.0


@dataclass
class TypesafeProvider:
    """Holds the HTTP transport for a System One service.

    Attributes:
        transport: Shared client used for every ``/systemone`` request.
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
    cfg = cast(TypesafeProviderConfig, config)
    timeout = cfg.timeout or DEFAULT_TIMEOUT
    transport = HttpTransport(
        base_url=cfg.base_url, headers=auth_headers(cfg, env), timeout=timeout
    )
    return TypesafeProvider(transport, retry=cfg.retry, timeout=timeout)


PROVIDER_REGISTRY.register(
    ProviderSpec(
        type_id=TYPESAFE_PROVIDER_TYPE,
        config_cls=TypesafeProviderConfig,
        factory=_factory,
    )
)

"""Provider for OpenAI-compatible services built on the official SDK.

The provider owns one :class:`openai.AsyncOpenAI` client per configuration
and never performs network I/O while building. The SDK is created with
``max_retries=0`` because the AI Layer owns retries through
:class:`~agent_core.ai.transport.retry.RetryExecutor`; every SDK call here
corresponds to exactly one network attempt.

Local deployments such as vLLM do not require an API key. When no key is
configured, the literal placeholder ``"not-needed"`` is passed because the
SDK refuses an empty key; the ``OPENAI_API_KEY`` environment variable is
never consulted implicitly.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import cast

import openai

from agent_core.ai.models import OpenAICompatibleProviderConfig, ProviderConfigBase
from agent_core.ai.providers.common import resolve_api_key
from agent_core.ai.registry import PROVIDER_REGISTRY, Provider, ProviderSpec
from agent_core.ai.types import RetryPolicy

__all__ = ["OPENAI_COMPATIBLE_PROVIDER_TYPE", "OpenAICompatibleProvider"]

OPENAI_COMPATIBLE_PROVIDER_TYPE = "openai-compatible"
"""Registered provider type id."""

DEFAULT_TIMEOUT = 600.0
"""Total request timeout used when the configuration sets none."""

_NO_KEY_PLACEHOLDER = "not-needed"
"""API key passed to the SDK when no key is configured (local servers)."""

Sleep = Callable[[float], Awaitable[None]]
"""Suspends the caller for the given number of seconds."""


@dataclass
class OpenAICompatibleProvider:
    """A configured OpenAI-compatible service instance.

    Attributes:
        client: The SDK client; all chat and embedding calls go through it.
        retry: Default retry policy for requests that do not override it.
        timeout: Default total request timeout in seconds, including retries.
        sleep: Awaitable used between retry attempts; ``None`` uses
            :func:`asyncio.sleep`. Tests inject an instant implementation.
    """

    client: openai.AsyncOpenAI
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    timeout: float = DEFAULT_TIMEOUT
    sleep: Sleep | None = None

    async def close(self) -> None:
        """Close the underlying client. Safe to call more than once."""
        await self.client.close()


def _factory(config: ProviderConfigBase, env: Mapping[str, str]) -> Provider:
    """Build an :class:`OpenAICompatibleProvider` from its configuration.

    Args:
        config: Validated provider configuration of type
            :class:`~agent_core.ai.models.OpenAICompatibleProviderConfig`.
        env: Environment used for credential lookups.

    Returns:
        The provider with a fresh SDK client.
    """
    cfg = cast(OpenAICompatibleProviderConfig, config)
    key = resolve_api_key(cfg, env) or _NO_KEY_PLACEHOLDER
    timeout = cfg.timeout or DEFAULT_TIMEOUT
    client = openai.AsyncOpenAI(
        base_url=cfg.base_url,
        api_key=key,
        max_retries=0,
        default_headers=dict(cfg.headers) or None,
        timeout=timeout,
    )
    return OpenAICompatibleProvider(client=client, retry=cfg.retry, timeout=timeout)


PROVIDER_REGISTRY.register(
    ProviderSpec(
        type_id=OPENAI_COMPATIBLE_PROVIDER_TYPE,
        config_cls=OpenAICompatibleProviderConfig,
        factory=_factory,
    )
)

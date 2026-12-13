"""Provider factories: one module per service type.

Importing this package registers every built-in provider type in
:data:`~agent_core.ai.registry.PROVIDER_REGISTRY`. A factory receives a
validated configuration and an environment mapping, creates any clients
without doing network I/O, and returns a :class:`~agent_core.ai.registry.Provider`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from agent_core.ai.models import ProviderConfigBase
from agent_core.ai.providers import (  # noqa: F401
    faux,
    jina,
    openai_compatible,
    typesafe,
)
from agent_core.ai.registry import PROVIDER_REGISTRY, Provider, ProviderSpec

__all__ = ["AutoProvider", "PROVIDER_REGISTRY", "ProviderSpec"]


class AutoProvider:
    """Builds a provider from its configuration using the registered factory."""

    @staticmethod
    def from_config(
        config: ProviderConfigBase, env: Mapping[str, str] | None = None
    ) -> Provider:
        """Return a new provider for ``config``.

        Args:
            config: A validated provider configuration.
            env: Environment for credential lookups. Defaults to
                ``os.environ``.

        Returns:
            The provider built by the factory registered for ``config.type``.

        Raises:
            ConfigError: If the type is unknown.
            AuthenticationError: If a required credential is missing.
        """
        spec = PROVIDER_REGISTRY.get(config.type)
        return spec.factory(config, os.environ if env is None else env)

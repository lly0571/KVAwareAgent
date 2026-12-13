"""Credential resolution shared by HTTP-based providers."""

from __future__ import annotations

from collections.abc import Mapping

from agent_core.ai.errors import AuthenticationError
from agent_core.ai.models import HTTPProviderConfig

__all__ = ["auth_headers", "resolve_api_key"]


def resolve_api_key(config: HTTPProviderConfig, env: Mapping[str, str]) -> str | None:
    """Return the API key configured for ``config``.

    A literal ``api_key`` wins over ``api_key_env``. When ``api_key_env``
    names a variable that is unset or empty, building the provider fails
    instead of sending an unauthenticated request to a service that needs a
    key. Providers with neither field get ``None``, which local services
    accept.

    Args:
        config: The provider configuration.
        env: Environment used for the lookup.

    Returns:
        The key, or ``None`` when none is configured.

    Raises:
        AuthenticationError: If ``api_key_env`` is set but missing in ``env``.
    """
    if config.api_key:
        return config.api_key
    if config.api_key_env is not None:
        value = env.get(config.api_key_env)
        if not value:
            raise AuthenticationError(
                f"Environment variable '{config.api_key_env}' is not set; it "
                f"is required by provider with base_url {config.base_url}"
            )
        return value
    return None


def auth_headers(config: HTTPProviderConfig, env: Mapping[str, str]) -> dict[str, str]:
    """Return the headers to send on every request.

    Combines the static ``headers`` with a bearer ``Authorization`` header
    when a key resolves.

    Args:
        config: The provider configuration.
        env: Environment used for credential lookups.

    Returns:
        Headers; empty when nothing is configured.

    Raises:
        AuthenticationError: If a required credential is missing.
    """
    headers = dict(config.headers)
    api_key = resolve_api_key(config, env)
    if api_key:
        headers.setdefault("Authorization", f"Bearer {api_key}")
    return headers

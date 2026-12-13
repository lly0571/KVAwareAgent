"""API adapters: one module per protocol, each registering an ``APISpec``.

Importing this package registers every built-in adapter in
:data:`~agent_core.ai.registry.API_REGISTRY`. Vendor SDK usage stays inside
these modules.
"""

from agent_core.ai.api import (  # noqa: F401
    jina_rerank,
    openai_completions,
    openai_embeddings,
    typesafe_system_one,
)
from agent_core.ai.registry import API_REGISTRY, APISpec

__all__ = ["API_REGISTRY", "APISpec", "get_api"]


def get_api(api_id: str) -> APISpec:
    """Return the registered spec for ``api_id``.

    Raises:
        ConfigError: If ``api_id`` is unknown.
    """
    return API_REGISTRY.get(api_id)

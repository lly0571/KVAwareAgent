"""Registries for API adapters and provider factories.

Provider *types* (how to connect: authentication, client reuse, shutdown) and
API *protocols* (how to talk: request, stream and error translation) are
registered separately. A provider type may serve several protocols and a
protocol may be served by several provider types.

Importing :mod:`agent_core.ai` imports every built-in adapter and provider
module, which registers them here. Third parties may register extra entries
before building a catalog.

Raises:
    ConfigError: Registering a duplicate id or looking up an unknown one.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pydantic import BaseModel

from agent_core.ai.errors import ConfigError
from agent_core.ai.events import StreamEvent
from agent_core.ai.types import (
    Capability,
    Context,
    DecisionResult,
    EmbeddingPurpose,
    EmbeddingResult,
    Question,
    RequestOptions,
    RerankResult,
)

if TYPE_CHECKING:
    from agent_core.ai.models import ModelEntry, ProviderConfigBase

__all__ = [
    "API_REGISTRY",
    "PROVIDER_REGISTRY",
    "APISpec",
    "APIRegistry",
    "ChatAdapter",
    "DecisionAdapter",
    "EmbeddingAdapter",
    "Provider",
    "ProviderFactory",
    "ProviderRegistry",
    "ProviderSpec",
    "RerankAdapter",
]

# ---------------------------------------------------------------------------
# Adapter protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class Provider(Protocol):
    """A configured service instance that owns its clients and credentials.

    Implementations create HTTP or SDK clients once, reuse them across
    requests, and release them in :meth:`close`.
    """

    async def close(self) -> None:
        """Release every client held by this provider.

        Calling close more than once must be safe.
        """
        ...


@runtime_checkable
class ChatAdapter(Protocol):
    """Translates a :class:`~agent_core.ai.types.Context` into a stream.

    ``stream`` is an async generator function, so calling it returns an
    async iterator without doing any work until the first iteration.
    """

    def stream(
        self,
        provider: Provider,
        entry: ModelEntry,
        context: Context,
        options: RequestOptions,
    ) -> AsyncIterator[StreamEvent]:
        """Run one chat request and yield stream events.

        Args:
            provider: Provider instance built from the same configuration.
            entry: The resolved model configuration.
            context: System text, tools and message history.
            options: Per-call overrides; ``None`` fields use model defaults.

        Yields:
            Events, ending with exactly one ``StreamDone`` or ``StreamError``.
        """
        ...


@runtime_checkable
class EmbeddingAdapter(Protocol):
    """Turns texts into vectors with one backend protocol."""

    async def embed(
        self,
        provider: Provider,
        entry: ModelEntry,
        texts: Sequence[str],
        purpose: EmbeddingPurpose,
        options: RequestOptions | None,
    ) -> EmbeddingResult:
        """Embed ``texts`` preserving their order."""
        ...


@runtime_checkable
class RerankAdapter(Protocol):
    """Ranks documents against a query with one backend protocol."""

    async def rerank(
        self,
        provider: Provider,
        entry: ModelEntry,
        query: str,
        documents: Sequence[str],
        top_k: int | None,
        options: RequestOptions | None,
    ) -> RerankResult:
        """Rank ``documents`` by relevance to ``query``."""
        ...


@runtime_checkable
class DecisionAdapter(Protocol):
    """Asks typed questions about one state with one backend protocol."""

    async def decide(
        self,
        provider: Provider,
        entry: ModelEntry,
        state: str | Mapping[str, object],
        questions: Mapping[str, Question],
        options: RequestOptions | None,
        instructions: str | None = None,
    ) -> DecisionResult:
        """Answer every question about ``state`` in a single request.

        Args:
            provider: Provider instance built from the same configuration.
            entry: The resolved model configuration.
            state: Text or JSON object the questions are about.
            questions: Questions keyed by unique id.
            options: Per-call overrides, may be ``None``.
            instructions: Request-level instructions; ``None`` uses the model
                default.
        """
        ...


# ---------------------------------------------------------------------------
# API registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class APISpec:
    """One registered API protocol.

    Attributes:
        id: Value of the ``api`` field in a model configuration.
        capability: Capability this protocol provides.
        config_cls: Pydantic model used to validate configurations that
            select this protocol.
        adapter: Object implementing the protocol for ``capability``.
    """

    id: str
    capability: Capability
    config_cls: type[BaseModel]
    adapter: ChatAdapter | EmbeddingAdapter | RerankAdapter | DecisionAdapter


class APIRegistry:
    """Holds :class:`APISpec` objects keyed by id."""

    def __init__(self) -> None:
        self._specs: dict[str, APISpec] = {}

    def register(self, spec: APISpec) -> None:
        """Add a spec, rejecting duplicate ids.

        Raises:
            ConfigError: If ``spec.id`` is already registered.
        """
        if spec.id in self._specs:
            raise ConfigError(f"API '{spec.id}' is already registered")
        self._specs[spec.id] = spec

    def get(self, api_id: str) -> APISpec:
        """Return the spec for ``api_id``.

        Raises:
            ConfigError: If no adapter registered ``api_id``.
        """
        try:
            return self._specs[api_id]
        except KeyError:
            known = ", ".join(sorted(self._specs)) or "none"
            raise ConfigError(
                f"Unknown api '{api_id}'. Registered apis: {known}"
            ) from None

    def config_cls(self, api_id: str) -> type[BaseModel]:
        """Return the configuration class validated for ``api_id``."""
        return self.get(api_id).config_cls

    def specs(self) -> Mapping[str, APISpec]:
        """Return a read-only view of every registered spec."""
        return self._specs

    def clear(self) -> None:
        """Remove every spec. Intended for tests and interpreter shutdown."""
        self._specs.clear()


API_REGISTRY = APIRegistry()
"""Process-wide registry of API adapters."""


# ---------------------------------------------------------------------------
# Provider registry
# ---------------------------------------------------------------------------

ProviderFactory = Callable[["ProviderConfigBase", Mapping[str, str]], Provider]
"""Builds a provider from a validated configuration and an environment.

The factory reads credentials from the environment mapping, creates any
clients, and never performs network I/O.
"""


@dataclass(frozen=True)
class ProviderSpec:
    """One registered provider type.

    Attributes:
        type_id: Value of the ``type`` field in a provider configuration.
        config_cls: Pydantic model validating configurations of this type.
        factory: Builds a :class:`Provider` from such a configuration.
    """

    type_id: str
    config_cls: type[ProviderConfigBase]
    factory: ProviderFactory


class ProviderRegistry:
    """Holds :class:`ProviderSpec` objects keyed by type id."""

    def __init__(self) -> None:
        self._specs: dict[str, ProviderSpec] = {}

    def register(self, spec: ProviderSpec) -> None:
        """Add a spec, rejecting duplicate type ids.

        Raises:
            ConfigError: If ``spec.type_id`` is already registered.
        """
        if spec.type_id in self._specs:
            raise ConfigError(f"Provider type '{spec.type_id}' is already registered")
        self._specs[spec.type_id] = spec

    def get(self, type_id: str) -> ProviderSpec:
        """Return the spec for ``type_id``.

        Raises:
            ConfigError: If no module registered ``type_id``.
        """
        try:
            return self._specs[type_id]
        except KeyError:
            known = ", ".join(sorted(self._specs)) or "none"
            raise ConfigError(
                f"Unknown provider type '{type_id}'. Registered types: {known}"
            ) from None

    def specs(self) -> Mapping[str, ProviderSpec]:
        """Return a read-only view of every registered spec."""
        return self._specs

    def clear(self) -> None:
        """Remove every spec. Intended for tests and interpreter shutdown."""
        self._specs.clear()


PROVIDER_REGISTRY = ProviderRegistry()
"""Process-wide registry of provider types."""

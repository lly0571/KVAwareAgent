"""Public entry point of the AI Layer.

:class:`AIClient` loads a model catalog, lazily builds one provider per
configured service and dispatches each call to the adapter registered for the
model's ``api``. It never selects nodes, executes tools or touches storage.

Example:
    .. code-block:: python

        async with AIClient.from_yaml("models.yaml") as client:
            message = await client.complete(chat_ref, context)
            async for event in client.stream(chat_ref, context):
                ...
            embeddings = await client.embed(embedding_ref, texts, purpose="query")
            ranking = await client.rerank(rerank_ref, query, documents, top_k=5)
            decision = await client.decide(decision_ref, state, questions)
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from agent_core.ai import api as _api  # noqa: F401  (registers adapters)
from agent_core.ai import providers as _providers  # noqa: F401  (registers types)
from agent_core.ai.errors import ConfigError, ProtocolError
from agent_core.ai.events import StreamDone, StreamError, StreamEvent
from agent_core.ai.models import ModelCatalog, ModelEntry, ModelRef
from agent_core.ai.registry import (
    API_REGISTRY,
    PROVIDER_REGISTRY,
    ChatAdapter,
    DecisionAdapter,
    EmbeddingAdapter,
    Provider,
    RerankAdapter,
)
from agent_core.ai.types import (
    AssistantMessage,
    Capability,
    Context,
    DecisionResult,
    EmbeddingPurpose,
    EmbeddingResult,
    Question,
    RequestOptions,
    RerankResult,
    RetryPolicy,
    Usage,
)

if TYPE_CHECKING:
    from pathlib import Path

__all__ = ["AIClient", "BoundModel"]


class AIClient:
    """Calls configured models through their registered adapters.

    Providers are built on first use and reused; credentials are read from
    ``env`` at that moment. The client is safe for concurrent requests.

    Args:
        catalog: Loaded model catalog.
        env: Environment used for ``api_key_env`` lookups. Defaults to
            ``os.environ``.
        providers: Pre-built providers keyed by provider id, used as is
            instead of building from the catalog. Tests inject a
            :class:`~agent_core.ai.providers.faux.FauxProvider` this way.
    """

    def __init__(
        self,
        catalog: ModelCatalog,
        *,
        env: Mapping[str, str] | None = None,
        providers: Mapping[str, Provider] | None = None,
    ) -> None:
        self.catalog = catalog
        self._env = os.environ if env is None else env
        self._providers: dict[str, Provider] = dict(providers or {})

    @classmethod
    def from_yaml(
        cls, path: str | Path, *, env: Mapping[str, str] | None = None
    ) -> AIClient:
        """Build a client from a YAML model catalog.

        Args:
            path: YAML file with a top-level ``providers`` mapping.
            env: Environment for credential lookups.

        Returns:
            A client whose providers are built lazily.

        Raises:
            ConfigError: If the file cannot be read or the content is invalid.
        """
        return cls(ModelCatalog.from_yaml(path), env=env)

    @classmethod
    def from_dict(
        cls, data: Mapping[str, object], *, env: Mapping[str, str] | None = None
    ) -> AIClient:
        """Build a client from an already parsed catalog.

        Args:
            data: Mapping with a ``providers`` key.
            env: Environment for credential lookups.

        Returns:
            A client whose providers are built lazily.

        Raises:
            ConfigError: If the structure or any value is invalid.
        """
        return cls(ModelCatalog.from_dict(data), env=env)

    # -- lifecycle ---------------------------------------------------------

    def provider(self, provider_id: str) -> Provider:
        """Return the provider instance for ``provider_id``, building it once.

        Raises:
            ConfigError: If the provider is not configured or cannot be built,
                for example when a required ``api_key_env`` is missing.
        """
        if provider_id not in self._providers:
            config = self.catalog.provider_config(provider_id)
            spec = PROVIDER_REGISTRY.get(config.type)
            self._providers[provider_id] = spec.factory(config, self._env)
        return self._providers[provider_id]

    async def close(self) -> None:
        """Close every provider built so far. Safe to call repeatedly."""
        providers, self._providers = list(self._providers.values()), {}
        for provider in providers:
            await provider.close()

    async def __aenter__(self) -> AIClient:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    # -- resolution --------------------------------------------------------

    def resolve(self, ref: ModelRef) -> ModelEntry:
        """Return the catalog entry for ``ref``.

        Raises:
            ConfigError: If the provider or model id is not configured.
        """
        return self.catalog.resolve(ref)

    def _dispatch(
        self, ref: ModelRef, capability: Capability
    ) -> tuple[ModelEntry, Provider, Any]:
        entry = self.catalog.require(ref, capability)
        spec = API_REGISTRY.get(entry.config.api)
        adapter = spec.adapter
        ok = {
            "chat": lambda: isinstance(adapter, ChatAdapter),
            "embedding": lambda: isinstance(adapter, EmbeddingAdapter),
            "rerank": lambda: isinstance(adapter, RerankAdapter),
            "decision": lambda: isinstance(adapter, DecisionAdapter),
        }[capability]()
        if not ok:
            raise ConfigError(
                f"API '{spec.id}' is registered for '{capability}' but its "
                "adapter does not implement that protocol"
            )
        return entry, self.provider(ref.provider_id), adapter

    # -- chat --------------------------------------------------------------

    def stream(
        self,
        ref: ModelRef,
        context: Context,
        *,
        options: RequestOptions | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Start a chat request and return its event iterator.

        Configuration errors raise immediately; protocol errors arrive as a
        final :class:`~agent_core.ai.events.StreamError`. Cancelling the task
        iterating the stream closes the underlying connection and re-raises
        ``CancelledError``; events already yielded remain valid.

        Args:
            ref: Chat model to call.
            context: System text, tools and history.
            options: Per-call overrides.

        Returns:
            An async iterator ending with one terminal event.

        Raises:
            ConfigError: If the reference is unknown or misconfigured.
            CapabilityError: If the model is not a chat model.
        """
        entry, provider, adapter = self._dispatch(ref, "chat")
        return adapter.stream(provider, entry, context, options or RequestOptions())

    def stream_once(
        self,
        ref: ModelRef,
        context: Context,
        *,
        options: RequestOptions | None = None,
    ) -> AsyncIterator[StreamEvent]:
        """Run a single chat attempt without retries.

        Intended for higher-level routers that manage retries and failover
        themselves so only one layer ever retries a request.

        Args:
            ref: Chat model to call.
            context: System text, tools and history.
            options: Per-call overrides; any ``retry`` policy is replaced with
                zero retries.

        Returns:
            An async iterator ending with one terminal event from a single
            attempt.
        """
        base = options or RequestOptions()
        no_retry = replace(base, retry=RetryPolicy(max_retries=0))
        return self.stream(ref, context, options=no_retry)

    async def complete(
        self,
        ref: ModelRef,
        context: Context,
        *,
        options: RequestOptions | None = None,
    ) -> AssistantMessage:
        """Run a chat request to completion and return the assistant message.

        This consumes :meth:`stream`; reasoning text and tool calls are part
        of the returned message.

        Args:
            ref: Chat model to call.
            context: System text, tools and history.
            options: Per-call overrides.

        Returns:
            The complete :class:`~agent_core.ai.types.AssistantMessage`.

        Raises:
            AIError: The terminal :class:`~agent_core.ai.events.StreamError`.
        """
        async for event in self.stream(ref, context, options=options):
            if isinstance(event, StreamDone):
                return event.message
            if isinstance(event, StreamError):
                raise event.error
        raise ProtocolError("Stream ended without a terminal event")

    def bind(self, ref: ModelRef) -> BoundModel:
        """Bind a chat model for repeated calls.

        The returned object is callable as ``stream_fn(context, options)``,
        the shape the Agent Core expects, and never touches the catalog.

        Args:
            ref: Chat model to bind.

        Returns:
            A :class:`BoundModel` for ``ref``.
        """
        return BoundModel(self, ref)

    # -- embedding ---------------------------------------------------------

    async def embed(
        self,
        ref: ModelRef,
        texts: Sequence[str],
        *,
        purpose: EmbeddingPurpose = "document",
        options: RequestOptions | None = None,
    ) -> EmbeddingResult:
        """Embed texts, preserving their order.

        Args:
            ref: Embedding model to call.
            texts: Inputs to embed. An empty sequence returns no vectors
                without a request.
            purpose: Whether the texts are queries or documents; selects the
                configured instruction prefix.
            options: Per-call overrides.

        Returns:
            Vectors in input order.

        Raises:
            AIError: Request failures or dimension mismatches.
            CapabilityError: If the model is not an embedding model.
        """
        entry, provider, adapter = self._dispatch(ref, "embedding")
        if not texts:
            dimensions = getattr(entry.config, "dimensions", None) or 0
            return EmbeddingResult(embeddings=[], dimensions=dimensions, usage=Usage())
        return await adapter.embed(provider, entry, list(texts), purpose, options)

    # -- rerank ------------------------------------------------------------

    async def rerank(
        self,
        ref: ModelRef,
        query: str,
        documents: Sequence[str],
        *,
        top_k: int | None = None,
        options: RequestOptions | None = None,
    ) -> RerankResult:
        """Rank documents by relevance to a query.

        Args:
            ref: Rerank model to call.
            query: The query to rank against.
            documents: Candidate documents in their original order.
            top_k: Number of results to keep. ``None`` keeps every document.
            options: Per-call overrides.

        Returns:
            Items sorted by descending score with original indices.

        Raises:
            AIError: Request failures or invalid rankings.
            CapabilityError: If the model is not a rerank model.
        """
        entry, provider, adapter = self._dispatch(ref, "rerank")
        return await adapter.rerank(
            provider, entry, query, list(documents), top_k, options
        )

    # -- decision ----------------------------------------------------------

    async def decide(
        self,
        ref: ModelRef,
        state: str | Mapping[str, Any],
        questions: Mapping[str, Question],
        *,
        instructions: str | None = None,
        options: RequestOptions | None = None,
    ) -> DecisionResult:
        """Ask typed questions about one state in a single request.

        Args:
            ref: Decision model to call.
            state: Material the questions are about: plain text or a JSON
                object.
            questions: Questions keyed by id. Every id gets exactly one
                answer or the call fails.
            instructions: Request-level instructions overriding the model
                default. Rejected for models with a fixed prompt.
            options: Per-call overrides.

        Returns:
            One typed answer per question.

        Raises:
            AIError: Refusals, protocol errors or missing answers. A failure
                is never reported as a negative answer.
            CapabilityError: If the model is not a decision model.
        """
        entry, provider, adapter = self._dispatch(ref, "decision")
        return await adapter.decide(
            provider, entry, state, questions, options, instructions
        )


class BoundModel:
    """A chat model bound to a client, callable like ``stream_fn``.

    Attributes:
        client: The owning client.
        ref: The bound reference.
    """

    def __init__(self, client: AIClient, ref: ModelRef) -> None:
        self.client = client
        self.ref = ref

    def __call__(
        self, context: Context, options: RequestOptions | None = None
    ) -> AsyncIterator[StreamEvent]:
        """Alias of :meth:`stream` matching the ``stream_fn`` signature."""
        return self.client.stream(self.ref, context, options=options)

    def stream(
        self, context: Context, options: RequestOptions | None = None
    ) -> AsyncIterator[StreamEvent]:
        """Start a stream for the bound model."""
        return self.client.stream(self.ref, context, options=options)

    async def complete(
        self, context: Context, options: RequestOptions | None = None
    ) -> AssistantMessage:
        """Run the bound model to completion."""
        return await self.client.complete(self.ref, context, options=options)

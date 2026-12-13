"""OpenAI-compatible embeddings adapter.

Talks to the ``/embeddings`` endpoint through the OpenAI SDK. The provider
is duck-typed: it must expose an ``openai.AsyncOpenAI`` client built with
``max_retries=0`` (the adapter owns retries), a default :class:`RetryPolicy`
and a default timeout.

The backend rejects a ``dimensions`` request parameter, so ``dimensions``
is only used to validate the vectors that come back.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Sequence
from typing import Any, Protocol, cast

import openai

from agent_core.ai.api.openai_common import map_openai_error, usage_from_openai
from agent_core.ai.errors import APITimeoutError, ConfigError, ProtocolError
from agent_core.ai.models import EmbeddingModelConfig, ModelEntry
from agent_core.ai.registry import API_REGISTRY, APISpec, Provider
from agent_core.ai.transport.retry import RetryExecutor
from agent_core.ai.types import (
    EmbeddingPurpose,
    EmbeddingResult,
    RequestOptions,
    RetryPolicy,
)
from agent_core.ai.utils.extra_body import resolve_extra_body
from agent_core.ai.utils.usage import usage_from_details

__all__ = ["OpenAIEmbeddingsAdapter"]

_USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
)


class _EmbeddingsProvider(Protocol):
    """Duck-typed view of an OpenAI-compatible provider.

    Attributes:
        client: SDK client with implicit retries disabled.
        retry: Default retry policy for calls that do not override it.
        timeout: Default total request timeout in seconds.
    """

    client: openai.AsyncOpenAI
    retry: RetryPolicy
    timeout: float


def _merge_usage(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum per-batch usage reports field by field.

    A field stays ``None`` when no batch reported it; an explicit zero is
    kept.

    Args:
        parts: One loosely typed report per batch.

    Returns:
        Keyword arguments for
        :func:`~agent_core.ai.utils.usage.usage_from_details`.
    """
    merged: dict[str, Any] = {}
    for field in _USAGE_FIELDS:
        values = [part.get(field) for part in parts]
        if all(value is None for value in values):
            merged[field] = None
        else:
            merged[field] = sum(value for value in values if value is not None)
    return merged


class OpenAIEmbeddingsAdapter:
    """Embeds texts through an OpenAI-compatible ``/embeddings`` endpoint.

    Inputs are split into batches of ``config.batch_size`` and sent
    sequentially; vectors are reassembled in input order. The whole call
    shares one deadline: ``options.timeout`` when set, otherwise the
    provider default.

    Args:
        sleep: Awaitable used to wait between retries; injectable for tests.
        random_fn: Returns a uniform float in ``[0, 1)`` for jitter.
        now: Monotonic clock used for deadline checks.
    """

    def __init__(
        self,
        *,
        sleep: Callable[[float], Any] | None = None,
        random_fn: Callable[[], float] = random.random,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sleep = sleep
        self._random = random_fn
        self._now = now

    async def embed(
        self,
        provider: Provider,
        entry: ModelEntry,
        texts: Sequence[str],
        purpose: EmbeddingPurpose,
        options: RequestOptions | None,
    ) -> EmbeddingResult:
        """Embed ``texts`` preserving their order.

        Args:
            provider: OpenAI-compatible provider instance.
            entry: The resolved model configuration.
            texts: Inputs to embed; order is preserved in the result.
            purpose: ``"query"`` or ``"document"``; selects which
                instruction prefix is prepended.
            options: Per-call overrides, may be ``None``.

        Returns:
            One vector per input text, in input order.

        Raises:
            ConfigError: If the purpose is unknown or the instruction for
                the purpose is set but empty.
            APITimeoutError: If the shared deadline is exhausted.
            ProtocolError: If a batch response is malformed.
        """
        config = cast(EmbeddingModelConfig, entry.config)
        svc = cast(_EmbeddingsProvider, provider)
        if purpose not in ("query", "document"):
            raise ConfigError(f"Unknown embedding purpose {purpose!r}")
        instruction = (
            config.query_instruction
            if purpose == "query"
            else config.document_instruction
        )
        if instruction is not None and not instruction.strip():
            raise ConfigError(
                f"{purpose}_instruction is set but empty; unset it or give it content"
            )

        extra = resolve_extra_body(
            config,
            options,
            managed={"model": config.model},
            reserved=("input", "dimensions"),
        )
        timeout = (
            options.timeout
            if options is not None and options.timeout is not None
            else svc.timeout
        )
        policy = (
            options.retry
            if options is not None and options.retry is not None
            else svc.retry
        )
        executor_kwargs: dict[str, Any] = {"random_fn": self._random, "now": self._now}
        if self._sleep is not None:
            executor_kwargs["sleep"] = self._sleep
        executor = RetryExecutor(policy, **executor_kwargs)

        deadline = self._now() + timeout
        start = self._now()

        async def run_batch(batch: Sequence[str]) -> Any:
            async def attempt(index: int) -> Any:
                remaining = deadline - self._now()
                if remaining <= 0:
                    raise APITimeoutError(
                        f"Embedding deadline exceeded before batch attempt {index + 1}"
                    )
                inputs = (
                    [instruction + text for text in batch]
                    if instruction
                    else list(batch)
                )
                try:
                    return await svc.client.embeddings.create(
                        model=config.model,
                        input=inputs,
                        timeout=remaining,
                        extra_body=extra or None,
                    )
                except openai.APIError as exc:
                    raise map_openai_error(exc) from exc

            return await executor.run(attempt, deadline=deadline)

        embeddings: list[list[float]] = []
        usage_parts: list[dict[str, Any]] = []
        last: Any = None
        for offset in range(0, len(texts), config.batch_size):
            batch = list(texts[offset : offset + config.batch_size])
            response = await run_batch(batch)
            embeddings.extend(self._validate_batch(response, len(batch), config))
            usage_parts.append(usage_from_openai(response.usage))
            last = response

        merged = _merge_usage(usage_parts)
        duration_ms = (self._now() - start) * 1000.0
        dimensions = len(embeddings[0]) if embeddings else (config.dimensions or 0)
        return EmbeddingResult(
            embeddings=embeddings,
            dimensions=dimensions,
            usage=usage_from_details(**merged, duration_ms=duration_ms),
            model=(last.model or config.model) if last is not None else config.model,
            request_id=getattr(last, "id", None),
        )

    def _validate_batch(
        self, response: Any, expected: int, config: EmbeddingModelConfig
    ) -> list[list[float]]:
        """Check one batch response and return vectors in input order.

        Args:
            response: Parsed SDK response for one batch.
            expected: Number of vectors the batch asked for.
            config: Model configuration used for the dimension check.

        Returns:
            Vectors ordered by their ``index`` field.

        Raises:
            ProtocolError: If the vector count, indices or lengths are wrong.
        """
        data = response.data
        if len(data) != expected:
            raise ProtocolError(
                f"Embedding response has {len(data)} vectors for {expected} inputs"
            )
        indices = [item.index for item in data]
        if any(
            isinstance(index, bool) or not isinstance(index, int) for index in indices
        ):
            raise ProtocolError("Embedding response indices must be integers")
        if sorted(indices) != list(range(expected)):
            raise ProtocolError(
                f"Embedding response indices {indices} are not exactly "
                f"0..{expected - 1}"
            )
        lengths = {len(item.embedding) for item in data}
        if len(lengths) != 1:
            raise ProtocolError(
                "Embedding vectors within one batch have different lengths"
            )
        dimension = next(iter(lengths))
        if config.dimensions is not None and dimension != config.dimensions:
            raise ProtocolError(
                f"Embedding dimension {dimension} does not match configured "
                f"{config.dimensions}"
            )
        ordered: list[list[float]] = [[] for _ in range(expected)]
        for item in data:
            ordered[item.index] = list(item.embedding)
        return ordered


API_REGISTRY.register(
    APISpec(
        id="openai-embeddings",
        capability="embedding",
        config_cls=EmbeddingModelConfig,
        adapter=OpenAIEmbeddingsAdapter(),
    )
)

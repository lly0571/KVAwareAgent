"""Jina-compatible rerank adapter.

Talks to the ``/rerank`` endpoint through :class:`HttpTransport`. The
provider is duck-typed: it must expose a ``transport``, a default
:class:`RetryPolicy` and a default timeout.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, cast

from agent_core.ai.errors import ConfigError, ProtocolError
from agent_core.ai.models import ModelEntry, RerankModelConfig
from agent_core.ai.providers.jina import JINA_RERANK_PATH
from agent_core.ai.registry import API_REGISTRY, APISpec, Provider
from agent_core.ai.transport.http import HttpTransport
from agent_core.ai.types import (
    RequestOptions,
    RerankItem,
    RerankResult,
    RetryPolicy,
)
from agent_core.ai.utils.extra_body import resolve_extra_body
from agent_core.ai.utils.usage import usage_from_details

__all__ = ["JinaRerankAdapter"]


class _RerankProvider(Protocol):
    """Duck-typed view of a Jina-compatible provider.

    Attributes:
        transport: Shared HTTP client used for every request.
        retry: Default retry policy for calls that do not override it.
        timeout: Default total request timeout in seconds.
    """

    transport: HttpTransport
    retry: RetryPolicy
    timeout: float


class JinaRerankAdapter:
    """Ranks documents against a query through a Jina-compatible endpoint.

    The response is validated strictly: indices must be unique and in range,
    the result count must match the request, and every score must be finite.
    Items are then sorted by descending score, keeping the original input
    order among equal scores.
    """

    async def rerank(
        self,
        provider: Provider,
        entry: ModelEntry,
        query: str,
        documents: Sequence[str],
        top_k: int | None,
        options: RequestOptions | None,
    ) -> RerankResult:
        """Rank ``documents`` by relevance to ``query``.

        Args:
            provider: Jina-compatible provider instance.
            entry: The resolved model configuration.
            query: The query text.
            documents: Candidate documents; must not be empty.
            top_k: Maximum results to return; ``None`` returns all.
            options: Per-call overrides, may be ``None``.

        Returns:
            Ranked items referencing the original input positions.

        Raises:
            ConfigError: If there is nothing to rank, ``top_k`` is below 1,
                or the input exceeds ``max_documents``.
            ProtocolError: If the response is malformed.
        """
        config = cast(RerankModelConfig, entry.config)
        svc = cast(_RerankProvider, provider)
        if not documents:
            raise ConfigError("Rerank needs at least one document")
        if top_k is not None and top_k < 1:
            raise ConfigError(f"top_k must be >= 1, got {top_k}")
        if config.max_documents is not None and len(documents) > config.max_documents:
            raise ConfigError(
                f"{len(documents)} documents exceed max_documents "
                f"{config.max_documents}"
            )

        body: dict[str, Any] = {
            "model": config.model,
            "query": query,
            "documents": list(documents),
        }
        if top_k is not None:
            body["top_n"] = top_k
        body.update(
            resolve_extra_body(config, options, managed=body, reserved=("top_n",))
        )

        policy = (
            options.retry
            if options is not None and options.retry is not None
            else svc.retry
        )
        start = time.monotonic()
        data = await svc.transport.request_json(
            "POST",
            JINA_RERANK_PATH,
            json_body=body,
            options=options,
            policy=policy,
            default_timeout=svc.timeout,
        )
        duration_ms = (time.monotonic() - start) * 1000.0
        return self._parse(data, len(documents), top_k, duration_ms)

    def _parse(
        self, data: Any, count: int, top_k: int | None, duration_ms: float
    ) -> RerankResult:
        """Validate one rerank response and build the result.

        Args:
            data: Parsed JSON body.
            count: Number of input documents.
            top_k: Requested result count, if any.
            duration_ms: Wall-clock milliseconds of the call.

        Returns:
            The ranked result with usage and backend identifiers.

        Raises:
            ProtocolError: If the response violates the rerank protocol.
        """
        if not isinstance(data, Mapping):
            raise ProtocolError("Rerank response must be a JSON object")
        raw_results = data.get("results")
        if not isinstance(raw_results, list):
            raise ProtocolError("Rerank response is missing a 'results' list")
        expected = min(top_k, count) if top_k is not None else count
        if len(raw_results) != expected:
            raise ProtocolError(
                f"Rerank response has {len(raw_results)} results, expected {expected}"
            )
        seen: set[int] = set()
        items: list[RerankItem] = []
        for raw in raw_results:
            if not isinstance(raw, Mapping):
                raise ProtocolError(f"Each rerank result must be an object: {raw!r}")
            index = raw.get("index")
            if isinstance(index, bool) or not isinstance(index, int):
                raise ProtocolError(f"Rerank result index {index!r} is not an integer")
            if not 0 <= index < count:
                raise ProtocolError(
                    f"Rerank result index {index} is out of range 0..{count - 1}"
                )
            if index in seen:
                raise ProtocolError(f"Duplicate rerank result index {index}")
            seen.add(index)
            score = raw.get("relevance_score")
            if (
                isinstance(score, bool)
                or not isinstance(score, int | float)
                or not math.isfinite(score)
            ):
                raise ProtocolError(
                    f"Rerank relevance_score {score!r} is not a finite number"
                )
            items.append(
                RerankItem(
                    index=index,
                    score=float(score),
                    document=_document_text(raw.get("document")),
                )
            )
        items.sort(key=lambda item: item.score, reverse=True)

        usage_raw = data.get("usage")
        usage = usage_from_details(
            input_tokens=(
                usage_raw.get("prompt_tokens")
                if isinstance(usage_raw, Mapping)
                else None
            ),
            output_tokens=None,
            duration_ms=duration_ms,
        )
        model = data.get("model")
        request_id = data.get("id")
        return RerankResult(
            results=items,
            usage=usage,
            model=model if isinstance(model, str) else None,
            request_id=request_id if isinstance(request_id, str) else None,
        )


def _document_text(document: Any) -> str | None:
    """Return the echoed document text, if the response includes one."""
    if isinstance(document, str):
        return document
    if isinstance(document, Mapping):
        text = document.get("text")
        if isinstance(text, str):
            return text
    return None


API_REGISTRY.register(
    APISpec(
        id="jina-rerank",
        capability="rerank",
        config_cls=RerankModelConfig,
        adapter=JinaRerankAdapter(),
    )
)

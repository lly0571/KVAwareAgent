"""Offline in-process provider with programmable scripts.

The faux provider lets tests and examples exercise the full client, retry
and adapter stack without any network I/O. Responses are scripted on the
:class:`FauxProvider` object; the YAML configuration only lists model ids
and their protocols. A YAML-driven faux configuration therefore fails with
``ConfigError("no faux script for model 'x'")`` until scripts are injected
programmatically::

    client = AIClient(catalog, providers={"faux": FauxProvider(scripts={...})})

Each adapter mirrors the observable protocol of its real counterpart: the
same event order, the same retry rule (no retry once output was delivered),
the same terminal events and the same configuration validation.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from agent_core.ai.compat import resolve_reasoning
from agent_core.ai.errors import AIError, ConfigError, ProtocolError
from agent_core.ai.events import (
    StreamDone,
    StreamError,
    StreamEvent,
    StreamStart,
    TextDelta,
    TextEnd,
    TextStart,
    ThinkingDelta,
    ThinkingEnd,
    ThinkingStart,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
)
from agent_core.ai.models import (
    ChatModelConfig,
    DecisionModelConfig,
    EmbeddingModelConfig,
    FauxProviderConfig,
    ModelEntry,
    ProviderConfigBase,
    RerankModelConfig,
)
from agent_core.ai.registry import (
    API_REGISTRY,
    PROVIDER_REGISTRY,
    APISpec,
    Provider,
    ProviderSpec,
)
from agent_core.ai.transport.retry import DEFAULT_RETRY_POLICY, RetryExecutor
from agent_core.ai.types import (
    Answer,
    AssistantMessage,
    Context,
    DecisionResult,
    EmbeddingPurpose,
    EmbeddingResult,
    Question,
    RequestOptions,
    RerankItem,
    RerankResult,
    RetryPolicy,
    StopReason,
    ToolCall,
    Usage,
)
from agent_core.ai.utils.extra_body import resolve_extra_body
from agent_core.ai.utils.multimodal import validate_chat_request

__all__ = [
    "FauxChatScript",
    "FauxDecisionScript",
    "FauxEmbeddingScript",
    "FauxProvider",
    "FauxRerankScript",
    "FauxScript",
]

# ---------------------------------------------------------------------------
# Scripts
# ---------------------------------------------------------------------------


@dataclass
class FauxChatScript:
    """One scripted chat response.

    Attributes:
        text: Visible answer text streamed as deltas.
        thinking: Hidden reasoning text streamed before the answer.
        tool_calls: Tool calls as mappings with ``name`` and ``arguments``
            (a dict or a raw JSON string) and an optional ``id``. Missing
            ids default to ``faux-call-{index}``.
        chunk_size: Maximum characters per delta.
        delay: Seconds awaited between deltas; ``0`` disables sleeping.
        fail_before_output: Error raised before the first delta of the
            attempt, exercising the retry path.
        fail_after_output: Error raised after all deltas were emitted,
            exercising the no-retry-after-output path.
        hang_after: Number of deltas after which the stream waits forever
            on :attr:`FauxProvider.hang_event`, for cancellation tests.
        usage: Usage reported on ``StreamDone``; ``None`` synthesizes one.
        stop_reason: Stop reason override; ``None`` derives ``tool_calls``
            when tool calls exist and ``stop`` otherwise.
    """

    text: str = ""
    thinking: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    chunk_size: int = 4
    delay: float = 0.0
    fail_before_output: AIError | None = None
    fail_after_output: AIError | None = None
    hang_after: int | None = None
    usage: Usage | None = None
    stop_reason: str | None = None


@dataclass
class FauxEmbeddingScript:
    """One scripted embedding response.

    Vectors are deterministic from the (instruction-prefixed) text, so
    equal texts produce equal vectors and different texts differ.

    Attributes:
        dimensions: Length of every produced vector.
        fail: Error raised on the request, exercising the retry path.
        usage: Usage reported on the result; ``None`` synthesizes one.
    """

    dimensions: int = 3
    fail: AIError | None = None
    usage: Usage | None = None


@dataclass
class FauxRerankScript:
    """One scripted rerank response.

    Attributes:
        scores: Score per input document; ``None`` scores documents by
            descending position (``-i``). A length that does not match the
            input raises :class:`~agent_core.ai.errors.ProtocolError`,
            mimicking a bad backend.
        fail: Error raised on the request, exercising the retry path.
        usage: Usage reported on the result; ``None`` synthesizes one.
    """

    scores: list[float] | None = None
    fail: AIError | None = None
    usage: Usage | None = None


@dataclass
class FauxDecisionScript:
    """One scripted decision response.

    Attributes:
        answers: Answers keyed by question id. Every requested id must have
            one, otherwise the adapter raises ``ProtocolError``.
        diagnostics: Optional per-question diagnostics echoed back.
        fail: Error raised on the request, exercising the retry path.
        usage: Usage reported on the result; ``None`` synthesizes one.
        omit: Question ids dropped from the result to simulate a missing
            answer.
    """

    answers: Mapping[str, Answer] = field(default_factory=dict)
    diagnostics: Mapping[str, Any] | None = None
    fail: AIError | None = None
    usage: Usage | None = None
    omit: frozenset[str] = frozenset()


FauxScript = (
    FauxChatScript | FauxEmbeddingScript | FauxRerankScript | FauxDecisionScript
)
"""Any scripted response accepted by :class:`FauxProvider`."""

_SCRIPT_TYPES: dict[str, type] = {
    "chat": FauxChatScript,
    "embedding": FauxEmbeddingScript,
    "rerank": FauxRerankScript,
    "decision": FauxDecisionScript,
}


# ---------------------------------------------------------------------------
# Provider
# ---------------------------------------------------------------------------


class FauxProvider:
    """In-process provider serving scripted responses.

    Scripts are keyed by ``model_id``. A single script is reused for every
    call; a sequence is a queue consumed per attempt (the last entry
    repeats), which lets tests script a failing attempt followed by a
    successful one.

    Args:
        scripts: Scripts keyed by model id.
        retry: Default retry policy for calls that do not override it.
        timeout: Default total seconds allowed per call, including retries.
        sleep: Awaitable used for retry backoff and inter-delta delays;
            ``None`` uses :func:`asyncio.sleep`.
    """

    def __init__(
        self,
        *,
        scripts: Mapping[str, FauxScript | Sequence[FauxScript]] | None = None,
        retry: RetryPolicy | None = None,
        timeout: float = 30.0,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._scripts: dict[str, deque[FauxScript]] = {}
        for model_id, script in (scripts or {}).items():
            if isinstance(
                script,
                (
                    FauxChatScript,
                    FauxEmbeddingScript,
                    FauxRerankScript,
                    FauxDecisionScript,
                ),
            ):
                self._scripts[model_id] = deque([script])
            else:
                self._scripts[model_id] = deque(script)
        self.retry = retry
        self.timeout = timeout
        self.sleep = sleep
        self.hang_event = asyncio.Event()
        self.calls: list[dict[str, Any]] = []
        self.requests = 0
        self.requests_by_kind: dict[str, int] = {}
        self.closed = False

    async def close(self) -> None:
        """Mark the provider closed. Safe to call more than once."""
        self.closed = True

    def release(self) -> None:
        """Unblock a stream waiting on :attr:`hang_event`."""
        self.hang_event.set()

    def take_script(self, model_id: str, kind: str) -> FauxScript:
        """Return the next script for ``model_id`` and validate its kind.

        Args:
            model_id: Model id the call targets.
            kind: Capability of the call, one of ``chat``, ``embedding``,
                ``rerank`` or ``decision``.

        Returns:
            The script to serve this attempt with.

        Raises:
            ConfigError: If no script is configured for ``model_id`` or the
                next script has the wrong kind for ``kind``.
        """
        queue = self._scripts.get(model_id)
        if queue is None:
            raise ConfigError(f"no faux script for model '{model_id}'")
        script = queue.popleft() if len(queue) > 1 else queue[0]
        expected = _SCRIPT_TYPES[kind]
        if not isinstance(script, expected):
            raise ConfigError(
                f"faux script for model '{model_id}' is "
                f"{type(script).__name__}, expected {expected.__name__} "
                f"for capability '{kind}'"
            )
        return script

    def record_call(self, model_id: str, kind: str, **request: Any) -> None:
        """Record one call so tests can assert on what was sent.

        Args:
            model_id: Model id the call targets.
            kind: Capability of the call.
            **request: Request data plus the ``options`` object.
        """
        self.calls.append({"model_id": model_id, "kind": kind, **request})

    def count_attempt(self, kind: str) -> None:
        """Count one attempt, including retried ones."""
        self.requests += 1
        self.requests_by_kind[kind] = self.requests_by_kind.get(kind, 0) + 1


def _factory(config: ProviderConfigBase, env: Mapping[str, str]) -> Provider:
    """Build an empty faux provider from a validated configuration.

    Args:
        config: The faux provider configuration.
        env: Environment mapping; unused because faux never authenticates.

    Returns:
        A :class:`FauxProvider` without scripts.
    """
    return FauxProvider()


# ---------------------------------------------------------------------------
# Chat adapter
# ---------------------------------------------------------------------------


def _chunks(text: str, size: int) -> list[str]:
    """Split ``text`` into pieces of at most ``size`` characters."""
    return [text[i : i + size] for i in range(0, len(text), size)]


def _parse_arguments(raw: str) -> tuple[dict[str, Any], str | None]:
    """Parse raw tool arguments, reporting failures like real adapters.

    Args:
        raw: Raw argument text, usually JSON.

    Returns:
        The parsed arguments and ``None``, or an empty dict and the error
        message when parsing failed.
    """
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, f"invalid tool arguments: {exc}"
    if not isinstance(parsed, dict):
        return {}, "tool arguments must be a JSON object"
    return parsed, None


class FauxChatAdapter:
    """Streams scripted chat responses with the real protocol semantics."""

    def stream(
        self,
        provider: Provider,
        entry: ModelEntry,
        context: Context,
        options: RequestOptions,
    ) -> AsyncIterator[StreamEvent]:
        """Run one scripted chat request and yield stream events.

        Validation runs at call time, before iteration starts.

        Args:
            provider: Must be a :class:`FauxProvider`.
            entry: The resolved chat model configuration.
            context: System text, tools and message history.
            options: Per-call overrides.

        Returns:
            An async iterator ending with one terminal event.

        Raises:
            ConfigError: If the provider or configuration is wrong, the
                history is invalid, the reasoning override is unsupported
                or no matching script is configured.
        """
        if not isinstance(provider, FauxProvider):
            raise ConfigError("faux-chat requires a FauxProvider instance")
        config = entry.config
        if not isinstance(config, ChatModelConfig):
            raise ConfigError(
                f"faux-chat requires a ChatModelConfig, got {type(config).__name__}"
            )
        validate_chat_request(config, context.messages, has_tools=bool(context.tools))
        resolve_reasoning(config, options)
        return self._stream(provider, entry, config, context, options)

    async def _stream(
        self,
        provider: FauxProvider,
        entry: ModelEntry,
        config: ChatModelConfig,
        context: Context,
        options: RequestOptions,
    ) -> AsyncIterator[StreamEvent]:
        """Run the retry loop and emit events for one chat call."""
        provider.record_call(entry.model_id, "chat", options=options, context=context)
        executor = RetryExecutor(
            options.retry or provider.retry or DEFAULT_RETRY_POLICY,
            sleep=provider.sleep or asyncio.sleep,
        )
        timeout = options.timeout or provider.timeout
        deadline = time.monotonic() + timeout if timeout else None
        sleep_fn = provider.sleep or asyncio.sleep
        started = time.monotonic()
        attempt = 0
        delivered = False
        content_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        while True:
            script = provider.take_script(entry.model_id, "chat")
            assert isinstance(script, FauxChatScript)
            provider.count_attempt("chat")
            attempt_id = uuid.uuid4().hex
            content_parts.clear()
            thinking_parts.clear()
            tool_calls.clear()
            first = True
            try:
                if script.fail_before_output is not None:
                    raise script.fail_before_output
                async for event in self._attempt(
                    provider,
                    script,
                    attempt_id,
                    content_parts,
                    thinking_parts,
                    tool_calls,
                    sleep_fn,
                ):
                    if first:
                        first = False
                        yield StreamStart(attempt_id, model=config.model)
                    if isinstance(
                        event,
                        (ThinkingDelta, TextDelta, ToolCallStart, ToolCallDelta),
                    ):
                        delivered = True
                    yield event
                stop_reason = cast(
                    StopReason,
                    script.stop_reason
                    or ("tool_calls" if script.tool_calls else "stop"),
                )
                usage = script.usage or Usage(
                    input_tokens=10,
                    output_tokens=len(script.text) // 4 + 1,
                    duration_ms=(time.monotonic() - started) * 1000,
                )
                message = AssistantMessage(
                    content=script.text,
                    tool_calls=list(tool_calls),
                    thinking=script.thinking or None,
                    stop_reason=stop_reason,
                    usage=usage,
                )
                yield StreamDone(attempt_id, message, attempts=attempt + 1)
                return
            except AIError as error:
                decision = executor.decide(attempt, error, deadline=deadline)
                if delivered or decision.delay is None:
                    if error.partial_message is None and (
                        content_parts or thinking_parts or tool_calls
                    ):
                        error.partial_message = AssistantMessage(
                            content="".join(content_parts),
                            thinking="".join(thinking_parts) or None,
                            tool_calls=list(tool_calls),
                        )
                    yield StreamError(attempt_id, error, attempts=attempt + 1)
                    return
                attempt = decision.next_attempt
                await sleep_fn(decision.delay)

    async def _attempt(
        self,
        provider: FauxProvider,
        script: FauxChatScript,
        attempt_id: str,
        content_parts: list[str],
        thinking_parts: list[str],
        tool_calls: list[ToolCall],
        sleep_fn: Callable[[float], Awaitable[None]],
    ) -> AsyncIterator[StreamEvent]:
        """Yield the events of one attempt, raising on scripted failures."""
        delta_count = 0

        async def pause() -> None:
            if script.delay > 0:
                await sleep_fn(script.delay)

        async def maybe_hang() -> None:
            if script.hang_after is not None and delta_count >= script.hang_after:
                await provider.hang_event.wait()

        if script.thinking:
            yield ThinkingStart(attempt_id)
            for piece in _chunks(script.thinking, script.chunk_size):
                thinking_parts.append(piece)
                yield ThinkingDelta(attempt_id, piece)
                delta_count += 1
                await pause()
                await maybe_hang()
            yield ThinkingEnd(attempt_id)

        if script.text:
            yield TextStart(attempt_id)
            for piece in _chunks(script.text, script.chunk_size):
                content_parts.append(piece)
                yield TextDelta(attempt_id, piece)
                delta_count += 1
                await pause()
                await maybe_hang()
            yield TextEnd(attempt_id)

        for index, spec in enumerate(script.tool_calls):
            name = spec["name"]
            call_id = spec.get("id") or f"faux-call-{index}"
            raw = spec["arguments"]
            if isinstance(raw, dict):
                raw = json.dumps(raw)
            yield ToolCallStart(attempt_id, index, call_id, name)
            for piece in _chunks(raw, script.chunk_size):
                yield ToolCallDelta(attempt_id, index, piece)
                delta_count += 1
                await pause()
                await maybe_hang()
            arguments, parse_error = _parse_arguments(raw)
            tool_call = ToolCall(
                id=call_id,
                name=name,
                raw_arguments=raw,
                arguments=arguments,
                parse_error=parse_error,
            )
            tool_calls.append(tool_call)
            yield ToolCallEnd(attempt_id, index, tool_call)

        if script.fail_after_output is not None:
            raise script.fail_after_output


# ---------------------------------------------------------------------------
# Embedding adapter
# ---------------------------------------------------------------------------


def _faux_vector(text: str, dimensions: int) -> list[float]:
    """Expand the SHA-256 of ``text`` into ``dimensions`` floats in [-1, 1]."""
    block = hashlib.sha256(text.encode("utf-8")).digest()
    values: list[float] = []
    while len(values) < dimensions:
        values.extend(b / 127.5 - 1.0 for b in block)
        block = hashlib.sha256(block).digest()
    return values[:dimensions]


def _prefixed_text(
    text: str, purpose: EmbeddingPurpose, config: EmbeddingModelConfig
) -> str:
    """Prepend the configured instruction for ``purpose``, on a new line."""
    if purpose == "query" and config.query_instruction:
        return f"{config.query_instruction}\n{text}"
    if purpose == "document" and config.document_instruction:
        return f"{config.document_instruction}\n{text}"
    return text


class FauxEmbeddingAdapter:
    """Produces deterministic vectors from scripted inputs."""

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
            provider: Must be a :class:`FauxProvider`.
            entry: The resolved embedding model configuration.
            texts: Inputs to embed.
            purpose: Selects the configured instruction prefix.
            options: Per-call overrides, may be ``None``.

        Returns:
            Vectors in input order.

        Raises:
            ConfigError: If the provider or configuration is wrong or no
                matching script is configured.
            ProtocolError: If the configured dimensions disagree with the
                scripted ones.
            AIError: The scripted failure, after retries are exhausted.
        """
        if not isinstance(provider, FauxProvider):
            raise ConfigError("faux-embedding requires a FauxProvider instance")
        config = entry.config
        if not isinstance(config, EmbeddingModelConfig):
            raise ConfigError(
                "faux-embedding requires an EmbeddingModelConfig, got "
                f"{type(config).__name__}"
            )
        extra = resolve_extra_body(
            config,
            options,
            managed={"model": config.model},
            reserved=("input", "dimensions"),
        )
        script = provider.take_script(entry.model_id, "embedding")
        assert isinstance(script, FauxEmbeddingScript)
        provider.record_call(
            entry.model_id,
            "embedding",
            options=options,
            texts=list(texts),
            extra_body=extra,
        )
        if config.dimensions is not None and config.dimensions != script.dimensions:
            raise ProtocolError(
                f"model '{entry.model_id}' expects {config.dimensions} "
                f"dimensions but the script produces {script.dimensions}"
            )
        executor = RetryExecutor(
            (options.retry if options is not None else None)
            or provider.retry
            or DEFAULT_RETRY_POLICY,
            sleep=provider.sleep or asyncio.sleep,
        )
        timeout = (options.timeout if options is not None else None) or provider.timeout
        deadline = time.monotonic() + timeout if timeout else None
        started = time.monotonic()

        async def operation(attempt: int) -> list[list[float]]:
            provider.count_attempt("embedding")
            if script.fail is not None:
                raise script.fail
            return [
                _faux_vector(_prefixed_text(text, purpose, config), script.dimensions)
                for text in texts
            ]

        embeddings = await executor.run(operation, deadline=deadline)
        usage = script.usage or Usage(
            input_tokens=sum(len(text) for text in texts) // 4,
            output_tokens=len(texts),
            duration_ms=(time.monotonic() - started) * 1000,
        )
        return EmbeddingResult(
            embeddings=embeddings,
            dimensions=script.dimensions,
            usage=usage,
            model=config.model,
            request_id="faux-embed",
        )


# ---------------------------------------------------------------------------
# Rerank adapter
# ---------------------------------------------------------------------------


class FauxRerankAdapter:
    """Ranks documents with scripted scores."""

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
            provider: Must be a :class:`FauxProvider`.
            entry: The resolved rerank model configuration.
            query: The query to rank against.
            documents: Candidate documents in their original order.
            top_k: Number of results to keep; ``None`` keeps every document.
            options: Per-call overrides, may be ``None``.

        Returns:
            Items sorted by descending score with original indices.

        Raises:
            ConfigError: If the provider or configuration is wrong, the
                document list is empty or exceeds ``max_documents``.
            ProtocolError: If scripted scores do not match the input length.
            AIError: The scripted failure, after retries are exhausted.
        """
        if not isinstance(provider, FauxProvider):
            raise ConfigError("faux-rerank requires a FauxProvider instance")
        config = entry.config
        if not isinstance(config, RerankModelConfig):
            raise ConfigError(
                f"faux-rerank requires a RerankModelConfig, got {type(config).__name__}"
            )
        if not documents:
            raise ConfigError("rerank requires at least one document")
        if config.max_documents is not None and len(documents) > config.max_documents:
            raise ConfigError(
                f"model '{entry.model_id}' accepts at most "
                f"{config.max_documents} documents, got {len(documents)}"
            )
        extra = resolve_extra_body(
            config,
            options,
            managed={
                "model": config.model,
                "query": query,
                "documents": list(documents),
                "top_n": top_k,
            },
        )
        script = provider.take_script(entry.model_id, "rerank")
        assert isinstance(script, FauxRerankScript)
        provider.record_call(
            entry.model_id,
            "rerank",
            options=options,
            query=query,
            documents=list(documents),
            extra_body=extra,
        )
        if script.scores is not None and len(script.scores) != len(documents):
            raise ProtocolError(
                f"scripted {len(script.scores)} scores for {len(documents)} documents"
            )
        executor = RetryExecutor(
            (options.retry if options is not None else None)
            or provider.retry
            or DEFAULT_RETRY_POLICY,
            sleep=provider.sleep or asyncio.sleep,
        )
        timeout = (options.timeout if options is not None else None) or provider.timeout
        deadline = time.monotonic() + timeout if timeout else None
        started = time.monotonic()

        async def operation(attempt: int) -> list[RerankItem]:
            provider.count_attempt("rerank")
            if script.fail is not None:
                raise script.fail
            scores = (
                script.scores
                if script.scores is not None
                else [-float(i) for i in range(len(documents))]
            )
            items = [
                RerankItem(index=i, score=scores[i], document=documents[i])
                for i in range(len(documents))
            ]
            items.sort(key=lambda item: item.score, reverse=True)
            return items[:top_k] if top_k is not None else items

        results = await executor.run(operation, deadline=deadline)
        usage = script.usage or Usage(
            input_tokens=(len(query) + sum(len(doc) for doc in documents)) // 4,
            output_tokens=len(documents),
            duration_ms=(time.monotonic() - started) * 1000,
        )
        return RerankResult(
            results=results,
            usage=usage,
            model=config.model,
            request_id="faux-rerank",
        )


# ---------------------------------------------------------------------------
# Decision adapter
# ---------------------------------------------------------------------------


class FauxDecisionAdapter:
    """Answers typed questions with scripted answers."""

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
            provider: Must be a :class:`FauxProvider`.
            entry: The resolved decision model configuration.
            state: Text or JSON object the questions are about.
            questions: Questions keyed by unique id.
            options: Per-call overrides, may be ``None``.
            instructions: Request-level instructions; ``None`` uses the
                model default.

        Returns:
            One typed answer per question.

        Raises:
            ConfigError: If the provider or configuration is wrong, the
                questions are invalid or instructions are not supported.
            ProtocolError: If a requested answer is missing or omitted.
            AIError: The scripted failure, after retries are exhausted.
        """
        if not isinstance(provider, FauxProvider):
            raise ConfigError("faux-decision requires a FauxProvider instance")
        config = entry.config
        if not isinstance(config, DecisionModelConfig):
            raise ConfigError(
                "faux-decision requires a DecisionModelConfig, got "
                f"{type(config).__name__}"
            )
        if not questions:
            raise ConfigError("decision requires at least one question")
        for question_id in questions:
            if not isinstance(question_id, str) or not question_id:
                raise ConfigError("decision question ids must be non-empty strings")
        effective = instructions if instructions is not None else config.instructions
        if effective and not config.supports_instructions:
            raise ConfigError(f"model '{entry.model_id}' does not support instructions")
        extra = resolve_extra_body(
            config,
            options,
            managed={
                "model": config.model,
                "state": state,
                "instructions": effective,
                "request_id": options.request_id if options else None,
            },
            reserved=("questions",),
        )
        script = provider.take_script(entry.model_id, "decision")
        assert isinstance(script, FauxDecisionScript)
        provider.record_call(
            entry.model_id,
            "decision",
            options=options,
            state=state,
            questions=dict(questions),
            extra_body=extra,
        )
        executor = RetryExecutor(
            (options.retry if options is not None else None)
            or provider.retry
            or DEFAULT_RETRY_POLICY,
            sleep=provider.sleep or asyncio.sleep,
        )
        timeout = (options.timeout if options is not None else None) or provider.timeout
        deadline = time.monotonic() + timeout if timeout else None
        started = time.monotonic()

        async def operation(attempt: int) -> dict[str, Answer]:
            provider.count_attempt("decision")
            if script.fail is not None:
                raise script.fail
            answers: dict[str, Answer] = {}
            for question_id in questions:
                if question_id in script.omit or question_id not in script.answers:
                    raise ProtocolError(f"missing answer for question '{question_id}'")
                answers[question_id] = script.answers[question_id]
            return answers

        answers = await executor.run(operation, deadline=deadline)
        usage = script.usage or Usage(
            input_tokens=len(str(state)) // 4,
            output_tokens=len(questions),
            duration_ms=(time.monotonic() - started) * 1000,
        )
        request_id = (
            f"decision-{options.request_id}"
            if options is not None and options.request_id
            else "faux-decision"
        )
        return DecisionResult(
            answers=answers,
            usage=usage,
            model=config.model,
            request_id=request_id,
            diagnostics=script.diagnostics,
        )


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

PROVIDER_REGISTRY.register(
    ProviderSpec(type_id="faux", config_cls=FauxProviderConfig, factory=_factory)
)
API_REGISTRY.register(
    APISpec(
        id="faux-chat",
        capability="chat",
        config_cls=ChatModelConfig,
        adapter=FauxChatAdapter(),
    )
)
API_REGISTRY.register(
    APISpec(
        id="faux-embedding",
        capability="embedding",
        config_cls=EmbeddingModelConfig,
        adapter=FauxEmbeddingAdapter(),
    )
)
API_REGISTRY.register(
    APISpec(
        id="faux-rerank",
        capability="rerank",
        config_cls=RerankModelConfig,
        adapter=FauxRerankAdapter(),
    )
)
API_REGISTRY.register(
    APISpec(
        id="faux-decision",
        capability="decision",
        config_cls=DecisionModelConfig,
        adapter=FauxDecisionAdapter(),
    )
)

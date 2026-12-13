"""Shared fixtures for offline OpenAI-compatible adapter tests.

All tests run against :mod:`httpx.MockTransport`; no real service is ever
contacted. Helpers build an :class:`OpenAICompatibleProvider` whose SDK
client uses a mock transport, encode SSE bodies, and record the request
bodies the handler saw so tests can snapshot them.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Coroutine
from typing import Any

import httpx
import openai
import pytest

from agent_core.ai.models import ChatModelConfig, ModelEntry, ModelRef
from agent_core.ai.providers.openai_compatible import OpenAICompatibleProvider
from agent_core.ai.types import RetryPolicy

Handler = Callable[[httpx.Request], httpx.Response]
AsyncHandler = Callable[[httpx.Request], Coroutine[None, None, httpx.Response]]


def sse(*chunks: dict[str, Any], done: bool = True) -> bytes:
    """Encode chunk payloads as an SSE body.

    Args:
        *chunks: Chat-completion chunk payloads serialized as ``data:`` lines.
        done: Whether to append the final ``data: [DONE]`` line.

    Returns:
        The encoded body bytes.
    """
    parts = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    if done:
        parts.append("data: [DONE]\n\n")
    return "".join(parts).encode("utf-8")


def delta_chunk(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
    id: str = "chatcmpl-test",
) -> dict[str, Any]:
    """Build one chat-completion chunk carrying a delta."""
    delta: dict[str, Any] = {"role": "assistant"}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning"] = reasoning
    if reasoning_content is not None:
        delta["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    return {
        "id": id,
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def usage_chunk(usage: dict[str, Any], id: str = "chatcmpl-test") -> dict[str, Any]:
    """Build the final usage-only chunk with empty choices."""
    return {
        "id": id,
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "m",
        "choices": [],
        "usage": usage,
    }


def full_usage(
    *,
    prompt_tokens: int = 10,
    completion_tokens: int = 20,
    cached_tokens: int | None = None,
    created_cache_tokens: int | None = None,
    reasoning_tokens: int | None = None,
) -> dict[str, Any]:
    """Build a complete usage payload including required total_tokens."""
    details: dict[str, Any] = {}
    if cached_tokens is not None:
        details["cached_tokens"] = cached_tokens
    if created_cache_tokens is not None:
        details["created_cache_tokens"] = created_cache_tokens
    usage: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if details:
        usage["prompt_tokens_details"] = details
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    return usage


class RecordingSleep:
    """Awaitable sleep that records delays instead of waiting."""

    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.calls.append(delay)


class RequestRecorder:
    """Records request bodies seen by a mock handler."""

    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    def handler_for(self, responses: list[Handler]) -> Handler:
        """Wrap a sequence of handlers, recording each request body.

        Args:
            responses: One handler per request; the last one repeats.

        Returns:
            A handler that records bodies and delegates in order.
        """

        def handler(request: httpx.Request) -> httpx.Response:
            self.bodies.append(json.loads(request.content))
            index = min(len(self.bodies) - 1, len(responses) - 1)
            return responses[index](request)

        return handler


def make_provider(
    handler: Handler | AsyncHandler,
    *,
    retry: RetryPolicy | None = None,
    timeout: float = 600.0,
    sleep: Callable[[float], Any] | None = None,
) -> OpenAICompatibleProvider:
    """Build a provider whose SDK client uses the mock transport."""
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test/v1"
    )
    sdk = openai.AsyncOpenAI(http_client=client, api_key="test", max_retries=0)
    return OpenAICompatibleProvider(
        client=sdk, retry=retry or RetryPolicy(), timeout=timeout, sleep=sleep
    )


def make_entry(**config_kwargs: Any) -> ModelEntry:
    """Build a chat :class:`ModelEntry` with the given model config."""
    config = ChatModelConfig(model="m", api="openai-completions", **config_kwargs)
    return ModelEntry(
        ref=ModelRef("p", "m"),
        provider_type="openai-compatible",
        config=config,
        capability="chat",
    )


def sse_response(body: bytes) -> httpx.Response:
    """Build a 200 streaming SSE response."""
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=body
    )


@pytest.fixture
def recorder() -> RequestRecorder:
    """A fresh request recorder per test."""
    return RequestRecorder()

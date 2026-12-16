"""Explicit context-overflow classification on HTTP and SSE error paths."""

from __future__ import annotations

import httpx
import pytest

from agent_core.ai.api.openai_completions import OpenAICompletionsAdapter
from agent_core.ai.errors import (
    APIStatusError,
    ContextOverflowError,
    RateLimitError,
)
from agent_core.ai.events import StreamError
from agent_core.ai.transport.http import error_for_status
from agent_core.ai.types import Context, RequestOptions, RetryPolicy, UserMessage
from tests.ai.conftest import (
    RecordingSleep,
    delta_chunk,
    make_entry,
    make_provider,
    sse,
    sse_response,
)

ADAPTER = OpenAICompletionsAdapter()
RETRY = RetryPolicy(max_retries=2, base_delay=0.1, jitter=0.0)


async def collect(provider):
    return [
        event
        async for event in ADAPTER.stream(
            provider,
            make_entry(),
            Context(messages=[UserMessage("go")]),
            RequestOptions(),
        )
    ]


def status_handler(status: int, body: dict[str, object]):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body)

    return handler


@pytest.mark.parametrize(
    "payload",
    [
        {"error": {"message": "bad", "code": "context_length_exceeded"}},
        {
            "error": {
                "message": "This model's maximum context length is 128 tokens. "
                "However, you requested 200 tokens.",
                "type": "invalid_request_error",
            }
        },
        {
            "error": {
                "message": "Input length 200 exceeds model's maximum context length",
                "type": "BadRequestError",
            }
        },
        {"error": {"message": "prompt is too long: 200 tokens > 128 maximum"}},
    ],
)
async def test_http_explicit_context_overflow_is_not_retried(payload):
    sleep = RecordingSleep()
    provider = make_provider(status_handler(400, payload), retry=RETRY, sleep=sleep)
    events = await collect(provider)
    await provider.close()
    assert len(events) == 1
    assert isinstance(events[0], StreamError)
    assert isinstance(events[0].error, ContextOverflowError)
    assert events[0].error.retryable is False
    assert events[0].attempts == 1
    assert events[0].error.status_code == 400
    assert sleep.calls == []


async def test_context_overflow_overrides_custom_http_retry_status():
    retry = RetryPolicy(retryable_status=frozenset({400}), max_retries=2)
    sleep = RecordingSleep()
    payload: dict[str, object] = {
        "error": {"message": "bad", "code": "context_length_exceeded"}
    }
    provider = make_provider(status_handler(400, payload), retry=retry, sleep=sleep)
    try:
        events = await collect(provider)
    finally:
        await provider.close()
    assert len(events) == 1
    assert isinstance(events[0], StreamError)
    assert isinstance(events[0].error, ContextOverflowError)
    assert events[0].attempts == 1
    assert sleep.calls == []
    overflow = error_for_status(
        400, "maximum context length exceeded", retryable_status=retry.retryable_status
    )
    assert isinstance(overflow, ContextOverflowError)
    assert not overflow.retryable
    assert error_for_status(
        400, "other error", retryable_status=retry.retryable_status
    ).retryable


async def test_generic_http_400_stays_api_status_error():
    sleep = RecordingSleep()
    provider = make_provider(
        status_handler(400, {"error": {"message": "unknown field foo"}}),
        retry=RETRY,
        sleep=sleep,
    )
    events = await collect(provider)
    await provider.close()
    last = events[-1]
    assert isinstance(last, StreamError)
    assert isinstance(last.error, APIStatusError)
    assert not isinstance(last.error, ContextOverflowError)
    assert last.attempts == 1


async def test_http_rate_limit_stays_rate_limit_even_with_overflow_words():
    error = error_for_status(429, "This model's maximum context length is 128 tokens")
    assert isinstance(error, RateLimitError)
    assert not isinstance(error, ContextOverflowError)
    generic = error_for_status(400, "invalid tool schema")
    assert isinstance(generic, APIStatusError)
    overflow = error_for_status(
        400, "This model's maximum context length is 128 tokens"
    )
    assert isinstance(overflow, ContextOverflowError)


async def test_sse_context_overflow_before_output_is_not_retried():
    sleep = RecordingSleep()
    body = sse(
        {
            "error": {
                "message": "prompt is too long: 200 tokens > 128 maximum",
                "code": 400,
            }
        }
    )
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return sse_response(body)

    provider = make_provider(handler, retry=RETRY, sleep=sleep)
    events = await collect(provider)
    await provider.close()
    last = events[-1]
    assert calls == 1
    assert isinstance(last, StreamError)
    assert isinstance(last.error, ContextOverflowError)
    assert last.attempts == 1
    assert sleep.calls == []


async def test_sse_context_overflow_after_deltas_keeps_partial_message():
    body = sse(
        delta_chunk(content="partial"),
        {
            "error": {
                "message": "maximum context length exceeded",
                "code": "context_length_exceeded",
            }
        },
    )
    provider = make_provider(
        lambda _request: sse_response(body), retry=RETRY, sleep=RecordingSleep()
    )
    events = await collect(provider)
    await provider.close()
    last = events[-1]
    assert isinstance(last, StreamError)
    assert isinstance(last.error, ContextOverflowError)
    assert last.error.partial_message is not None
    assert last.error.partial_message.content == "partial"
    assert last.attempts == 1


async def test_output_length_finish_reason_is_not_context_overflow():
    body = sse(
        delta_chunk(content="cut"),
        delta_chunk(finish_reason="length"),
    )
    provider = make_provider(
        lambda _request: sse_response(body), retry=RETRY, sleep=RecordingSleep()
    )
    events = await collect(provider)
    await provider.close()
    assert not any(
        isinstance(event, StreamError) and isinstance(event.error, ContextOverflowError)
        for event in events
    )

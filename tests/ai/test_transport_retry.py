"""Offline tests for transport helpers and retry policy execution."""

from __future__ import annotations

import asyncio
import email.utils
import time

import httpx
import pytest

from agent_core.ai.errors import (
    AIError,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    ProtocolError,
    RateLimitError,
    ServerError,
)
from agent_core.ai.transport.http import (
    HttpTransport,
    error_for_exception,
    error_for_status,
    extract_error_message,
    parse_retry_after,
)
from agent_core.ai.transport.retry import RetryExecutor
from agent_core.ai.types import RequestOptions, RetryPolicy


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.t = start

    def now(self) -> float:
        return self.t

    async def sleep(self, seconds: float) -> None:
        self.t += seconds


def test_retry_executor_exponential_growth_capped_by_max_delay() -> None:
    policy = RetryPolicy(max_retries=4, base_delay=1.0, max_delay=3.0, jitter=0.0)
    executor = RetryExecutor(policy, random_fn=lambda: 0.0)
    err = ServerError("boom", status_code=503)

    d0 = executor.decide(0, err)
    d1 = executor.decide(1, err)
    d2 = executor.decide(2, err)
    d3 = executor.decide(3, err)
    d4 = executor.decide(4, err)

    assert d0.delay == 1.0 and d0.next_attempt == 1
    assert d1.delay == 2.0 and d1.next_attempt == 2
    assert d2.delay == 3.0 and d2.next_attempt == 3
    assert d3.delay == 3.0 and d3.next_attempt == 4
    assert d4.delay is None


def test_retry_executor_jitter_and_retry_after() -> None:
    policy = RetryPolicy(max_retries=2, base_delay=1.0, max_delay=10.0, jitter=0.5)
    executor = RetryExecutor(policy, random_fn=lambda: 0.5)
    err = RateLimitError("slow down", status_code=429, retry_after=5.0)
    # Computed delay = 1.0 + 1.0 * 0.5 * 0.5 = 1.25; Retry-After 5.0 wins.
    decision = executor.decide(0, err)
    assert decision.delay == 5.0

    err_short = RateLimitError("slow down", status_code=429, retry_after=0.1)
    assert executor.decide(0, err_short).delay == pytest.approx(1.25)


def test_retry_executor_respects_deadline_and_status_policy() -> None:
    clock = _FakeClock(start=50.0)
    policy = RetryPolicy(
        max_retries=3,
        base_delay=2.0,
        jitter=0.0,
        retryable_status=frozenset({503}),
    )
    executor = RetryExecutor(policy, now=clock.now, random_fn=lambda: 0.0)

    assert executor.is_retryable(ServerError("x", status_code=503)) is True
    assert executor.is_retryable(RateLimitError("x", status_code=429)) is False
    assert executor.is_retryable(APIConnectionError("x")) is True
    assert executor.is_retryable(APIStatusError("x", status_code=400)) is False

    # Deadline at 51.5 cannot fit a 2.0s delay.
    assert (
        executor.decide(0, ServerError("x", status_code=503), deadline=51.5).delay
        is None
    )
    assert (
        executor.decide(0, ServerError("x", status_code=503), deadline=55.0).delay
        == 2.0
    )


async def test_retry_executor_run_can_retry_false_stops_immediately() -> None:
    clock = _FakeClock()
    sleeps: list[float] = []

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)
        await clock.sleep(s)

    executor = RetryExecutor(
        RetryPolicy(max_retries=3, base_delay=0.5, jitter=0.0),
        sleep=fake_sleep,
        now=clock.now,
    )
    attempts = 0

    async def op(index: int) -> str:
        nonlocal attempts
        attempts += 1
        raise ServerError("fail", status_code=503)

    with pytest.raises(ServerError):
        await executor.run(op, can_retry=lambda: False)
    assert attempts == 1
    assert sleeps == []


async def test_retry_executor_run_retries_until_success() -> None:
    sleeps: list[float] = []

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    executor = RetryExecutor(
        RetryPolicy(max_retries=2, base_delay=0.25, jitter=0.0),
        sleep=fake_sleep,
    )
    seen: list[int] = []

    async def op(index: int) -> str:
        seen.append(index)
        if index < 2:
            raise APIConnectionError("reset")
        return "ok"

    assert await executor.run(op) == "ok"
    assert seen == [0, 1, 2]
    assert sleeps == [0.25, 0.5]


def test_parse_retry_after_seconds_and_http_date() -> None:
    assert parse_retry_after(None) is None
    assert parse_retry_after("") is None
    assert parse_retry_after("not-a-date") is None
    assert parse_retry_after("12.5") == 12.5
    assert parse_retry_after("-3") == 0.0

    future = email.utils.formatdate(time.time() + 30.0, usegmt=True)
    parsed = parse_retry_after(future)
    assert parsed is not None and 20.0 <= parsed <= 35.0


def test_error_for_status_and_exception_mapping() -> None:
    assert isinstance(error_for_status(401, "no key"), AuthenticationError)
    assert isinstance(error_for_status(403, "forbidden"), AuthenticationError)
    assert isinstance(error_for_status(404, "missing"), NotFoundError)

    e429 = error_for_status(429, "limit", retry_after=3.0)
    assert isinstance(e429, RateLimitError)
    assert e429.retryable is True
    assert e429.retry_after == 3.0

    e503 = error_for_status(503, "busy")
    assert isinstance(e503, ServerError)
    assert e503.retryable is True

    e400 = error_for_status(400, "bad")
    assert isinstance(e400, APIStatusError)
    assert e400.retryable is False

    assert isinstance(error_for_exception(httpx.ReadTimeout("slow")), APITimeoutError)
    assert isinstance(
        error_for_exception(httpx.ConnectError("down")), APIConnectionError
    )
    assert extract_error_message({"error": {"message": "nested"}}) == "nested"
    assert extract_error_message({"detail": "fast"}) == "fast"
    assert extract_error_message("raw text") == "raw text"


async def test_http_transport_json_empty_non_json_and_errors() -> None:
    responses = [
        httpx.Response(200, json={"ok": True}),
        httpx.Response(200, text=""),
        httpx.Response(200, text="not json"),
        httpx.Response(400, json={"error": {"message": "bad payload"}}),
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        resp = responses[idx]
        idx += 1
        return resp

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test/v1"
    )
    transport = HttpTransport(client=client)

    assert await transport.request_json(
        "POST", "/x", json_body={}, options=None, policy=RetryPolicy(max_retries=0)
    ) == {"ok": True}
    assert (
        await transport.request_json(
            "POST", "/x", json_body={}, options=None, policy=RetryPolicy(max_retries=0)
        )
        == {}
    )
    with pytest.raises(ProtocolError):
        await transport.request_json(
            "POST", "/x", json_body={}, options=None, policy=RetryPolicy(max_retries=0)
        )
    with pytest.raises(APIStatusError, match="bad payload") as exc_info:
        await transport.request_json(
            "POST", "/x", json_body={}, options=None, policy=RetryPolicy(max_retries=0)
        )
    assert exc_info.value.retryable is False

    # Closing a transport with an injected client must not close the client.
    await transport.close()
    assert not client.is_closed
    await client.aclose()


async def test_http_transport_retries_503_and_respects_timeout_budget() -> None:
    clock = _FakeClock(start=10.0)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": {"message": "try again"}})
        return httpx.Response(200, json={"result": "ok"})

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test/v1"
    )
    transport = HttpTransport(
        client=client, sleep=clock.sleep, random_fn=lambda: 0.0, now=clock.now
    )
    data = await transport.request_json(
        "POST",
        "/x",
        json_body={},
        options=RequestOptions(timeout=5.0),
        policy=RetryPolicy(max_retries=2, base_delay=0.5, jitter=0.0),
    )
    assert data == {"result": "ok"}
    assert calls == 2

    # Exhausted timeout budget raises APITimeoutError before attempt.
    def slow_handler(request: httpx.Request) -> httpx.Response:
        clock.t += 2.0
        raise httpx.ReadTimeout("timeout")

    client2 = httpx.AsyncClient(
        transport=httpx.MockTransport(slow_handler), base_url="http://test/v1"
    )
    transport2 = HttpTransport(
        client=client2, sleep=clock.sleep, random_fn=lambda: 0.0, now=clock.now
    )
    with pytest.raises(AIError) as exc_info:
        await transport2.request_json(
            "POST",
            "/x",
            json_body={},
            options=RequestOptions(timeout=1.0),
            policy=RetryPolicy(max_retries=2, base_delay=0.5, jitter=0.0),
        )
    assert isinstance(exc_info.value, APITimeoutError)
    await client.aclose()
    await client2.aclose()


async def test_http_transport_closes_owned_client_idempotently() -> None:
    transport = HttpTransport(base_url="http://test/v1")
    assert not transport.client.is_closed
    await transport.close()
    assert transport.client.is_closed
    await transport.close()


@pytest.mark.parametrize(
    "provider_timeout, options, total",
    [(None, None, 2.5), (3.0, None, 3.0), (1.0, RequestOptions(timeout=2.5), 2.5)],
)
async def test_http_default_budget_covers_requests_and_retry_after(
    provider_timeout, options, total
):
    clock = _FakeClock()
    timeouts = []

    def handler(request: httpx.Request) -> httpx.Response:
        timeouts.append(request.extensions["timeout"]["read"])
        clock.t += 0.5
        return httpx.Response(
            429, json={"message": "busy"}, headers={"retry-after": "1"}
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        transport = HttpTransport(
            client=client, timeout=2.5, sleep=clock.sleep, now=clock.now
        )
        with pytest.raises(RateLimitError):
            await transport.request_json(
                "POST",
                "/x",
                json_body={},
                options=options,
                default_timeout=provider_timeout,
            )
    assert timeouts == [total, total - 1.5]
    assert clock.t == 102.0


@pytest.mark.parametrize("slow_phase", ["request", "backoff"])
async def test_http_default_budget_interrupts_waits(slow_phase):
    calls = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if slow_phase == "request":
            await asyncio.sleep(0.3)
            return httpx.Response(200, json={})
        return httpx.Response(503, json={"message": "busy"})

    async def slow_sleep(delay: float) -> None:
        await asyncio.sleep(0.3)
        pytest.fail("Backoff outlived the request deadline")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="http://test"
    ) as client:
        transport = HttpTransport(client=client, sleep=slow_sleep)
        with pytest.raises(APITimeoutError):
            await transport.request_json(
                "POST",
                "/x",
                json_body={},
                options=RequestOptions(),
                default_timeout=0.1,
                policy=RetryPolicy(base_delay=0.01),
            )
    assert calls == 1

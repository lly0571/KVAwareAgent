"""Offline tests for the Tavily provider using httpx.MockTransport."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from kvagent.tools.research.providers.tavily import (
    MAX_SEARCH_RESULTS,
    TavilyProvider,
)
from kvagent.tools.research.types import (
    ExtractionError,
    ProviderAuthError,
    ProviderConnectionError,
    ProviderError,
    ProviderProtocolError,
    ProviderRateLimitError,
    ProviderResponseTooLargeError,
    ProviderServerError,
    ProviderTimeoutError,
    ResearchConfigError,
)

KEY = "tvly-test-key-abc123"


@contextlib.asynccontextmanager
async def provider_with(handler: Any, **kwargs: Any) -> AsyncIterator[TavilyProvider]:
    """Yield a provider backed by a MockTransport client the test owns."""
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        yield TavilyProvider(api_key=KEY, http_client=client, **kwargs)
    finally:
        await client.aclose()


def json_response(payload: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload)


SEARCH_BODY = {
    "query": "quantum computing basics",
    "results": [
        {
            "title": "Intro",
            "url": "https://a.example/intro",
            "content": "First snippet.",
            "score": 0.91,
        },
        {
            "title": "Deeper",
            "url": "https://b.example/deep",
            "content": "Second snippet.",
            "score": 0.42,
        },
        {
            "title": "",
            "url": "https://c.example/plain",
            "content": "No score here.",
        },
    ],
    "response_time": 1.2,
}


async def test_search_request_fields_and_mapping():
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return json_response(SEARCH_BODY)

    async with provider_with(handler) as provider:
        results = await provider.search("quantum computing basics", limit=3)

    request = captured[0]
    assert request.method == "POST"
    assert str(request.url) == "https://api.tavily.com/search"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(request.content)
    assert body == {
        "query": "quantum computing basics",
        "max_results": 3,
        "search_depth": "basic",
        "include_answer": False,
        "include_raw_content": False,
    }
    # Backend order is preserved and fields are mapped.
    assert [(r.title, r.url, r.snippet, r.score) for r in results] == [
        ("Intro", "https://a.example/intro", "First snippet.", 0.91),
        ("Deeper", "https://b.example/deep", "Second snippet.", 0.42),
        ("", "https://c.example/plain", "No score here.", None),
    ]


async def test_search_empty_results_returns_empty_list():
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response({"results": []})

    async with provider_with(handler) as provider:
        assert await provider.search("nothing", limit=5) == []


async def test_missing_api_key_raises_config_error(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(ResearchConfigError, match="TAVILY_API_KEY"):
        TavilyProvider()
    with pytest.raises(ResearchConfigError):
        TavilyProvider(env={})


async def test_api_key_from_env_mapping():
    async with provider_with(
        lambda request: json_response({"results": []}),
    ) as provider:
        assert "tvly-test-key-abc123" not in repr(provider)
    provider = TavilyProvider(env={"TAVILY_API_KEY": "env-key"})
    assert "env-key" not in repr(provider)
    await provider.aclose()


async def test_auth_failures():
    for status in (401, 403):

        def handler(request: httpx.Request, status: int = status) -> httpx.Response:
            return httpx.Response(status, text="invalid api key")

        async with provider_with(handler) as provider:
            with pytest.raises(ProviderAuthError) as excinfo:
                await provider.search("q", limit=1)
        assert KEY not in str(excinfo.value)
        assert excinfo.value.status_code == status


async def test_rate_limit_and_server_errors():
    def rate_limited(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="slow down")

    def broken(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="upstream down")

    async with provider_with(rate_limited) as provider:
        with pytest.raises(ProviderRateLimitError) as excinfo:
            await provider.search("q", limit=1)
    assert excinfo.value.status_code == 429
    assert excinfo.value.retryable is True

    async with provider_with(broken) as provider:
        with pytest.raises(ProviderServerError):
            await provider.search("q", limit=1)


async def test_timeout_maps_to_provider_timeout_error():
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return json_response({"results": []})

    async with provider_with(slow, timeout=0.05) as provider:
        with pytest.raises(ProviderTimeoutError):
            await provider.search("q", limit=1)


async def test_cancellation_propagates_untouched():
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return json_response({"results": []})

    async with provider_with(slow) as provider:
        task = asyncio.create_task(provider.search("q", limit=1))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_malformed_responses():
    def not_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>gateway</html>")

    def missing_results(request: httpx.Request) -> httpx.Response:
        return json_response({"answer": "no list"})

    def wrong_type(request: httpx.Request) -> httpx.Response:
        return json_response({"results": {"not": "a list"}})

    def entry_missing_url(request: httpx.Request) -> httpx.Response:
        return json_response({"results": [{"title": "x"}]})

    for handler in (not_json, missing_results, wrong_type, entry_missing_url):
        async with provider_with(handler) as provider:
            with pytest.raises(ProviderProtocolError):
                await provider.search("q", limit=1)


async def test_response_size_limit_aborts_stream():
    def huge(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 4096)

    async with provider_with(huge, max_response_bytes=1024) as provider:
        with pytest.raises(ProviderResponseTooLargeError):
            await provider.search("q", limit=1)


async def test_query_and_limit_validation():
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response({"results": []})

    async with provider_with(handler, max_query_chars=10) as provider:
        with pytest.raises(ValueError):
            await provider.search("", limit=1)
        with pytest.raises(ValueError):
            await provider.search("x" * 11, limit=1)
        with pytest.raises(ValueError):
            await provider.search("ok", limit=0)
        with pytest.raises(ValueError):
            await provider.search("ok", limit=MAX_SEARCH_RESULTS + 1)
        with pytest.raises(ValueError):
            await provider.search("ok", limit="5")  # type: ignore[arg-type]


async def test_url_validation():
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response({"results": [], "failed_results": []})

    async with provider_with(handler, max_url_length=20) as provider:
        for bad in ("", "ftp://example.com", "example.com", "https://", "a b"):
            with pytest.raises(ValueError):
                await provider.fetch(bad)
        with pytest.raises(ValueError):
            await provider.fetch("https://" + "x" * 30)


async def test_extract_request_fields_and_mapping():
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return json_response(
            {
                "results": [
                    {
                        "url": "https://a.example/page",
                        "raw_content": "# Hello\n\nBody text.",
                        "title": "Hello Page",
                    }
                ],
                "failed_results": [],
            }
        )

    async with provider_with(handler) as provider:
        document = await provider.fetch("https://a.example/page")

    request = captured[0]
    assert str(request.url) == "https://api.tavily.com/extract"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert json.loads(request.content) == {
        "urls": ["https://a.example/page"],
        "format": "markdown",
        "extract_depth": "basic",
    }
    assert document.url == "https://a.example/page"
    assert document.content == "# Hello\n\nBody text."
    assert document.title == "Hello Page"


async def test_extract_failed_results_is_extraction_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return json_response(
            {
                "results": [],
                "failed_results": [
                    {"url": "https://a.example/bad", "error": f"private detail {KEY}"}
                ],
            }
        )

    async with provider_with(handler) as provider:
        with pytest.raises(ExtractionError, match="could not extract") as failure:
            await provider.fetch("https://a.example/bad")
    assert KEY not in str(failure.value)
    assert "private detail" not in str(failure.value)


async def test_extract_missing_or_empty_content_is_extraction_error():
    def no_content(request: httpx.Request) -> httpx.Response:
        return json_response(
            {"results": [{"url": "https://a.example/p", "title": "T"}]}
        )

    def empty_content(request: httpx.Request) -> httpx.Response:
        return json_response(
            {"results": [{"url": "https://a.example/p", "raw_content": "   "}]}
        )

    def url_not_returned(request: httpx.Request) -> httpx.Response:
        return json_response(
            {"results": [{"url": "https://other.example", "raw_content": "x"}]}
        )

    for handler in (no_content, empty_content, url_not_returned):
        async with provider_with(handler) as provider:
            with pytest.raises(ExtractionError):
                await provider.fetch("https://a.example/p")


async def test_concurrent_calls_share_one_client():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path == "/extract":
            return json_response(
                {
                    "results": [
                        {
                            "url": "https://a.example/p",
                            "raw_content": "body",
                        }
                    ],
                    "failed_results": [],
                }
            )
        return json_response({"results": []})

    async with provider_with(handler) as provider:
        await asyncio.gather(
            provider.search("one", limit=1),
            provider.search("two", limit=1),
            provider.fetch("https://a.example/p"),
        )
    assert sorted(seen) == [
        "https://api.tavily.com/extract",
        "https://api.tavily.com/search",
        "https://api.tavily.com/search",
    ]


async def test_aclose_closes_owned_client_only_once():
    provider = TavilyProvider(api_key=KEY)
    client = provider._client  # noqa: SLF001 - ownership check in test
    assert not client.is_closed
    await provider.aclose()
    assert client.is_closed
    await provider.aclose()  # repeated close is safe


async def test_injected_client_is_not_closed_by_provider():
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: json_response({"results": []}))
    )
    provider = TavilyProvider(api_key=KEY, http_client=client)
    await provider.aclose()
    assert not client.is_closed
    await client.aclose()


async def test_async_context_manager_closes_owned_client():
    async with TavilyProvider(api_key=KEY) as provider:
        client = provider._client  # noqa: SLF001
    assert client.is_closed


def test_empty_env_does_not_inherit_host_key(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "host-only-test-key")
    with pytest.raises(ResearchConfigError, match="TAVILY_API_KEY"):
        TavilyProvider(env={})


@pytest.mark.parametrize(
    ("status", "error_type", "retryable"),
    [
        (400, ProviderError, False),
        (401, ProviderAuthError, False),
        (403, ProviderAuthError, False),
        (429, ProviderRateLimitError, True),
        (503, ProviderServerError, True),
    ],
)
async def test_http_errors_ignore_untrusted_body(status, error_type, retryable):
    def handler(request: httpx.Request) -> httpx.Response:
        detail = "private detail " + request.headers["authorization"]
        return httpx.Response(status, text=detail)

    async with provider_with(handler, max_response_bytes=8) as provider:
        with pytest.raises(error_type) as failure:
            await provider.search("q")
    error = failure.value
    assert type(error) is error_type
    assert error.status_code == status
    assert error.retryable is retryable
    assert f"HTTP {status}" in str(error)
    assert KEY not in str(error)
    assert "private detail" not in str(error)


async def test_transport_failure_does_not_echo_header():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("proxy " + request.headers["authorization"])

    async with provider_with(handler) as provider:
        with pytest.raises(ProviderConnectionError) as failure:
            await provider.fetch("https://a.example/page")
    assert failure.value.retryable
    assert KEY not in str(failure.value)
    assert "proxy" not in str(failure.value)

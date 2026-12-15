"""Tavily backend for the Research tools.

One :class:`TavilyProvider` satisfies both :class:`~...types.SearchProvider`
and :class:`~...types.FetchProvider` over a single shared
``httpx.AsyncClient``. It maps ``search`` onto Tavily's ``POST /search`` and
``fetch`` onto ``POST /extract`` (Markdown output, one URL per call).

Credentials come only from the ``api_key`` argument or the ``TAVILY_API_KEY``
environment variable. The key is sent as an ``Authorization: Bearer`` header
and never appears in logs, ``repr`` or error messages.

Client ownership: when the provider creates its own client it closes it in
:func:`aclose`. When an ``http_client`` is injected (tests, or an application
that shares one client across providers) the caller keeps ownership and
:func:`aclose` leaves it open.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

import httpx

from kvagent.tools.research.types import (
    Document,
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
    SearchResult,
)

__all__ = [
    "API_KEY_ENV_VAR",
    "DEFAULT_BASE_URL",
    "DEFAULT_MAX_QUERY_CHARS",
    "DEFAULT_MAX_RESPONSE_BYTES",
    "DEFAULT_MAX_URL_LENGTH",
    "DEFAULT_TIMEOUT_SECONDS",
    "MAX_SEARCH_RESULTS",
    "MIN_SEARCH_RESULTS",
    "TavilyProvider",
]

API_KEY_ENV_VAR = "TAVILY_API_KEY"
"""Environment variable read when no ``api_key`` is passed explicitly."""

DEFAULT_BASE_URL = "https://api.tavily.com"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_QUERY_CHARS = 4000
DEFAULT_MAX_URL_LENGTH = 2048
DEFAULT_MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MIN_SEARCH_RESULTS = 1
MAX_SEARCH_RESULTS = 20


class TavilyProvider:
    """Tavily Search and Extract backend with bounded resource use.

    Args:
        api_key: Explicit Tavily API key. Takes precedence over the
            environment. Never logged or included in ``repr``.
        env: Mapping consulted for :data:`API_KEY_ENV_VAR` when ``api_key``
            is ``None``. Defaults to ``os.environ``. Pass an empty mapping in
            tests to isolate from the host environment.
        http_client: Shared client to use. When given, the caller owns it and
            :func:`aclose` does not close it. When ``None``, the provider
            creates its own client with ``timeout`` and closes it itself.
        base_url: API root; the trailing slash is optional.
        timeout: Total seconds allowed for one request, including reading
            the response body.
        max_query_chars: Longest accepted search query.
        max_url_length: Longest accepted fetch URL.
        max_response_bytes: Largest accepted response body; larger streams
            are aborted mid-read.

    Raises:
        ResearchConfigError: If no API key can be resolved.
        ValueError: If a constructor limit is not positive.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        env: Mapping[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_query_chars: int = DEFAULT_MAX_QUERY_CHARS,
        max_url_length: int = DEFAULT_MAX_URL_LENGTH,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if max_query_chars < 1 or max_url_length < 1 or max_response_bytes < 1:
            raise ValueError("resource limits must be positive")
        environment = os.environ if env is None else env
        resolved_key = api_key or environment.get(API_KEY_ENV_VAR, "")
        if not resolved_key:
            raise ResearchConfigError(
                "TavilyProvider requires an API key. Pass api_key=... or set "
                f"the {API_KEY_ENV_VAR} environment variable."
            )
        self._api_key = resolved_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._max_query_chars = max_query_chars
        self._max_url_length = max_url_length
        self._max_response_bytes = max_response_bytes
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=timeout)
        self._closed = False

    def __repr__(self) -> str:
        # Never expose the API key.
        return f"TavilyProvider(base_url={self._base_url!r})"

    async def __aenter__(self) -> TavilyProvider:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the provider-owned HTTP client. Safe to call repeatedly.

        An injected client is owned by the caller and is left open.
        """
        if self._owns_client and not self._closed:
            self._closed = True
            await self._client.aclose()

    # -- SearchProvider -------------------------------------------------

    async def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        """Search the web and return ranked results in backend order.

        Args:
            query: Search text. Must be a non-empty string of at most
                ``max_query_chars`` characters.
            limit: Number of results requested, within
                ``MIN_SEARCH_RESULTS``..``MAX_SEARCH_RESULTS``.

        Returns:
            The backend's results, possibly empty.

        Raises:
            ValueError: If the query or limit is invalid.
            ResearchError: If the backend call fails.
        """
        text = self._validate_query(query)
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or not MIN_SEARCH_RESULTS <= limit <= MAX_SEARCH_RESULTS
        ):
            raise ValueError(
                f"limit must be an integer in "
                f"{MIN_SEARCH_RESULTS}..{MAX_SEARCH_RESULTS}, got {limit!r}"
            )
        payload = {
            "query": text,
            "max_results": limit,
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
        }
        data = await self._request("search", payload)
        results = data.get("results")
        if not isinstance(results, list):
            raise ProviderProtocolError(
                "Tavily search response is missing a 'results' list"
            )
        items: list[SearchResult] = []
        for entry in results:
            if not isinstance(entry, dict):
                raise ProviderProtocolError("Tavily search result is not an object")
            url = entry.get("url")
            if not isinstance(url, str) or not url:
                raise ProviderProtocolError("Tavily search result is missing 'url'")
            title = entry.get("title")
            snippet = entry.get("content")
            score = entry.get("score")
            items.append(
                SearchResult(
                    title=title if isinstance(title, str) else "",
                    url=url,
                    snippet=snippet if isinstance(snippet, str) else "",
                    score=(
                        float(score)
                        if isinstance(score, (int, float))
                        and not isinstance(score, bool)
                        else None
                    ),
                )
            )
        return items

    # -- FetchProvider ------------------------------------------------

    async def fetch(self, source: str) -> Document:
        """Extract one web page as Markdown.

        Args:
            source: An ``http`` or ``https`` URL of at most
                ``max_url_length`` characters.

        Returns:
            The document with the page's raw Markdown content and title when
            the backend provides one.

        Raises:
            ValueError: If the source is not an acceptable URL.
            ExtractionError: If HTTP 200 arrived but the page produced no
                content (failed or empty extraction).
            ResearchError: If the backend call fails.
        """
        url = self._validate_url(source)
        payload = {
            "urls": [url],
            "format": "markdown",
            "extract_depth": "basic",
        }
        data = await self._request("extract", payload)
        results = data.get("results")
        if not isinstance(results, list):
            raise ProviderProtocolError(
                "Tavily extract response is missing a 'results' list"
            )
        for entry in results:
            if isinstance(entry, dict) and entry.get("url") == url:
                raw = entry.get("raw_content")
                if not isinstance(raw, str) or not raw.strip():
                    raise ExtractionError("Tavily returned no content for this page.")
                title = entry.get("title")
                return Document(
                    url=url,
                    content=raw,
                    title=title if isinstance(title, str) and title else None,
                )
        failed = data.get("failed_results")
        if isinstance(failed, list):
            for entry in failed:
                if isinstance(entry, dict) and entry.get("url") == url:
                    raise ExtractionError(
                        "Tavily could not extract this page. Try another source."
                    )
        raise ExtractionError("Tavily did not return the requested page.")

    # -- Internals ------------------------------------------------------

    def _validate_query(self, query: str) -> str:
        """Return the query text after bounds checks."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if len(query) > self._max_query_chars:
            raise ValueError(f"query exceeds {self._max_query_chars} characters")
        return query

    def _validate_url(self, source: str) -> str:
        """Return the URL after format and length checks."""
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a non-empty string")
        if len(source) > self._max_url_length:
            raise ValueError(f"source exceeds {self._max_url_length} characters")
        if any(character.isspace() for character in source):
            raise ValueError("source must not contain whitespace")
        parts = urlsplit(source)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("source must be an http(s) URL")
        return source

    async def _request(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST one JSON request and return the parsed JSON object.

        The whole exchange, including reading the response body, is bounded
        by ``timeout`` and ``max_response_bytes``. External cancellation is
        propagated untouched.
        """
        url = f"{self._base_url}/{path.lstrip('/')}"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            async with asyncio.timeout(self._timeout):
                request = self._client.build_request(
                    "POST", url, json=payload, headers=headers
                )
                response = await self._client.send(request, stream=True)
                try:
                    # Classify before reading: even a large proxy error must
                    # retain its HTTP status and never enter tool history.
                    self._raise_for_status(response.status_code)
                    body = await self._read_limited(response)
                finally:
                    await response.aclose()
                try:
                    data = json.loads(body)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    raise ProviderProtocolError(
                        f"Tavily returned a non-JSON response (HTTP {response.status_code})",
                        status_code=response.status_code,
                    ) from None
        except (TimeoutError, httpx.TimeoutException):
            raise ProviderTimeoutError(
                f"Tavily request timed out after {self._timeout:g}s",
                retryable=True,
            ) from None
        except httpx.HTTPError:
            raise ProviderConnectionError(
                "Could not reach the Tavily API.",
                retryable=True,
            ) from None
        if not isinstance(data, dict):
            raise ProviderProtocolError("Tavily response is not a JSON object")
        return data

    async def _read_limited(self, response: httpx.Response) -> bytes:
        """Read the response body, aborting past ``max_response_bytes``."""
        chunks: list[bytes] = []
        total = 0
        async for chunk in response.aiter_bytes():
            total += len(chunk)
            if total > self._max_response_bytes:
                raise ProviderResponseTooLargeError(
                    f"Tavily response exceeds the {self._max_response_bytes}-byte limit"
                )
            chunks.append(chunk)
        return b"".join(chunks)

    @staticmethod
    def _raise_for_status(status: int) -> None:
        """Map both endpoints' HTTP failures to model-safe provider errors."""
        if 200 <= status < 300:
            return
        if status in (401, 403):
            raise ProviderAuthError(
                f"Tavily rejected the API key (HTTP {status}). Check "
                f"{API_KEY_ENV_VAR}.",
                status_code=status,
            )
        if status == 429:
            raise ProviderRateLimitError(
                f"Tavily rate limit reached (HTTP {status}).",
                status_code=status,
                retryable=True,
            )
        if status >= 500:
            raise ProviderServerError(
                f"Tavily service error (HTTP {status}).",
                status_code=status,
                retryable=True,
            )
        raise ProviderError(
            f"Tavily request failed (HTTP {status}).",
            status_code=status,
        )

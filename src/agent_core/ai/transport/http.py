"""Shared HTTP utilities: error classification and a reusable HTTPX client.

SDK-based adapters only use :func:`error_for_status` and
:func:`parse_retry_after` to map vendor exceptions. Raw HTTP adapters
(:mod:`~agent_core.ai.api.jina_rerank`,
:mod:`~agent_core.ai.api.typesafe_system_one`) also use
:class:`HttpTransport`, which owns an ``httpx.AsyncClient``, applies the
request timeout and retry policy, and parses JSON responses.
"""

from __future__ import annotations

import asyncio
import email.utils
import random
import time
from collections.abc import Callable, Collection, Mapping
from typing import Any

import httpx

from agent_core.ai.errors import (
    AIError,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    ContextOverflowError,
    NotFoundError,
    ProtocolError,
    RateLimitError,
    ServerError,
)
from agent_core.ai.transport.retry import DEFAULT_RETRY_POLICY, RetryExecutor
from agent_core.ai.types import RequestOptions, RetryPolicy

__all__ = [
    "DEFAULT_RETRYABLE_STATUS",
    "HttpTransport",
    "error_for_exception",
    "error_for_status",
    "is_context_overflow_message",
    "extract_error_message",
    "parse_retry_after",
]

DEFAULT_RETRYABLE_STATUS: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
"""HTTP statuses that are retryable by default."""

_SERVER_ERROR_STATUS: frozenset[int] = frozenset({500, 502, 503, 504, 507, 529})
"""Server-side failures reported as :class:`ServerError`."""


def parse_retry_after(value: str | None) -> float | None:
    """Parse a ``Retry-After`` header into seconds.

    Args:
        value: Header value, either delay seconds or an HTTP date.

    Returns:
        Seconds to wait, or ``None`` when absent or unparseable.
    """
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        parsed = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return max(0.0, parsed.timestamp() - time.time())


def is_context_overflow_message(message: str) -> bool:
    """Return whether ``message`` is an explicit context-window rejection.

    Only recognizable service signals are accepted. Generic request errors,
    output-length truncation and KV quota failures intentionally do not
    match.

    Args:
        message: Human-readable backend error text or error code.

    Returns:
        ``True`` for explicit context length / prompt-too-long signals.
    """
    text = message.casefold()
    if "context_length_exceeded" in text:
        return True
    if "maximum context length" in text:
        return True
    if "context length" in text and ("exceed" in text or "too long" in text):
        return True
    if "prompt is too long" in text or "input is too long" in text:
        return True
    if "input length" in text and ("exceed" in text or "maximum" in text):
        return True
    return False


def error_for_status(
    status: int,
    message: str,
    *,
    retry_after: float | None = None,
    request_id: str | None = None,
    retryable_status: Collection[int] = DEFAULT_RETRYABLE_STATUS,
    cause: BaseException | None = None,
) -> AIError:
    """Build the typed error for an HTTP status.

    Args:
        status: HTTP status code.
        message: Error description from the body or a default.
        retry_after: Seconds requested by ``Retry-After``.
        request_id: Backend request id if known.
        retryable_status: Statuses considered retryable.
        cause: Underlying exception, if any.

    Returns:
        The most specific :class:`~agent_core.ai.errors.AIError` subclass.
    """
    retryable = status in retryable_status
    common: dict[str, Any] = {
        "retryable": retryable,
        "status_code": status,
        "request_id": request_id,
        "retry_after": retry_after,
        "cause": cause,
    }
    if status in (400, 413, 422) and is_context_overflow_message(message):
        common["retryable"] = False
        return ContextOverflowError(message, **common)
    if status in (401, 403):
        return AuthenticationError(message, **common)
    if status == 404:
        return NotFoundError(message, **common)
    if status == 429:
        return RateLimitError(message, **common)
    if status in _SERVER_ERROR_STATUS:
        return ServerError(message, **common)
    return APIStatusError(message, **common)


def error_for_exception(exc: Exception) -> AIError:
    """Map a transport exception to an :class:`~agent_core.ai.errors.AIError`.

    Args:
        exc: ``httpx`` exception, a timeout, or any connection error.

    Returns:
        ``APITimeoutError`` for timeouts, ``APIConnectionError`` otherwise.
    """
    if isinstance(exc, httpx.TimeoutException | TimeoutError):
        return APITimeoutError(f"Request timed out: {exc}", cause=exc)
    return APIConnectionError(f"Connection failed: {exc}", cause=exc)


def extract_error_message(body: Any) -> str:
    """Pull a human-readable message out of an error body.

    Args:
        body: Parsed JSON or raw text of an error response.

    Returns:
        ``error.message``, ``detail``, ``message`` or a short text fallback.
    """
    if isinstance(body, Mapping):
        error = body.get("error")
        if isinstance(error, Mapping) and error.get("message"):
            return str(error["message"])
        if isinstance(error, str) and error:
            return error
        for key in ("detail", "message"):
            if body.get(key):
                return str(body[key])
    return str(body)[:500]


def _parse_body(response: httpx.Response) -> Any:
    text = response.text
    if not text.strip():
        return None
    try:
        return response.json()
    except ValueError:
        raise ProtocolError(
            f"Non-JSON response from {response.request.url}: {text[:200]}",
            status_code=response.status_code,
            request_id=response.headers.get("x-request-id"),
        ) from None


class HttpTransport:
    """Owns one ``httpx.AsyncClient`` for a service endpoint.

    The client reuses connections across requests. Every request goes
    through :class:`~agent_core.ai.transport.retry.RetryExecutor`; the
    implicit retries of the underlying client are never used.

    Args:
        base_url: Service root, including any version path.
        headers: Headers sent with every request, including auth.
        timeout: Default total request timeout in seconds.
        client: Pre-configured client, mainly for tests with a mock transport.
        sleep: Awaitable used to wait between retries.
        random_fn: Returns a uniform float in ``[0, 1)`` for jitter.
        now: Monotonic clock used for deadline checks.
    """

    def __init__(
        self,
        *,
        base_url: str = "",
        headers: Mapping[str, str] | None = None,
        timeout: float = 120.0,
        client: httpx.AsyncClient | None = None,
        sleep: Callable[[float], Any] | None = None,
        random_fn: Callable[[], float] = random.random,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._owns_client = client is None
        self._default_timeout = timeout
        self._client = client or httpx.AsyncClient(
            base_url=base_url, headers=headers, timeout=timeout
        )
        self._sleep = sleep
        self._random = random_fn
        self._now = now
        self._closed = False

    @property
    def client(self) -> httpx.AsyncClient:
        """The underlying client. Adapters must not close it."""
        return self._client

    def _executor_for(self, policy: RetryPolicy) -> RetryExecutor:
        kwargs: dict[str, Any] = {"random_fn": self._random, "now": self._now}
        if self._sleep is not None:
            kwargs["sleep"] = self._sleep
        return RetryExecutor(policy, **kwargs)

    async def close(self) -> None:
        """Close the client if this transport created it."""
        if self._closed:
            return
        self._closed = True
        if self._owns_client:
            await self._client.aclose()

    async def request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: Any,
        options: RequestOptions | None,
        policy: RetryPolicy | None = None,
        default_timeout: float | None = None,
    ) -> Any:
        """Send a JSON request and return the parsed JSON response.

        The call timeout or provider default covers all attempts and waits.

        Args:
            method: HTTP method.
            path: Path relative to ``base_url``.
            json_body: Request body, serialized as JSON.
            options: Call options; only ``timeout`` is used here.
            policy: Retry policy for this call.
            default_timeout: Provider timeout used when the call sets none.

        Returns:
            The decoded JSON body. An empty body decodes to ``{}``.

        Raises:
            AIError: Classified request failures, transport errors and
                malformed JSON bodies.
        """
        retry_policy = policy or DEFAULT_RETRY_POLICY
        executor = self._executor_for(retry_policy)
        total = self._default_timeout if default_timeout is None else default_timeout
        if options is not None and options.timeout is not None:
            total = options.timeout
        deadline = self._now() + total

        async def attempt(index: int) -> Any:
            remaining = deadline - self._now()
            if remaining <= 0:
                raise APITimeoutError(
                    f"Request deadline exceeded before attempt {index + 1}"
                )
            try:
                response = await self._client.request(
                    method, path, json=json_body, timeout=remaining
                )
            except httpx.HTTPError as exc:
                raise error_for_exception(exc) from exc
            return self._handle(response, retry_policy.retryable_status)

        # HTTPX limits individual I/O operations. Bound the whole retry loop too.
        try:
            async with asyncio.timeout(total):
                result = await executor.run(attempt, deadline=deadline)
        except TimeoutError as exc:
            raise APITimeoutError("HTTP request deadline exceeded", cause=exc) from exc
        if self._now() >= deadline:
            raise APITimeoutError("HTTP request deadline exceeded")
        return result

    def _handle(
        self, response: httpx.Response, retryable_status: frozenset[int]
    ) -> Any:
        request_id = response.headers.get("x-request-id")
        body = _parse_body(response)
        if response.status_code >= 400:
            message = extract_error_message(body)
            if not message:
                message = f"HTTP {response.status_code}"
            raise error_for_status(
                response.status_code,
                message,
                retry_after=parse_retry_after(response.headers.get("retry-after")),
                request_id=request_id,
                retryable_status=retryable_status,
            )
        return {} if body is None else body

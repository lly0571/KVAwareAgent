"""Helpers shared by the OpenAI-SDK based adapters (chat and embeddings).

Only this module and the two adapters touch ``openai`` types.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import openai

from agent_core.ai.errors import (
    AIError,
    APIConnectionError,
    APITimeoutError,
    ContextOverflowError,
    ProtocolError,
    ServiceRefusalError,
)
from agent_core.ai.transport.http import (
    error_for_status,
    extract_error_message,
    is_context_overflow_message,
    parse_retry_after,
)

__all__ = ["map_openai_error", "usage_from_openai"]


_ERROR_STATUSES = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_denied_error": 403,
    "not_found_error": 404,
    "rate_limit_error": 429,
    "rate_limit_exceeded": 429,
    "server_error": 500,
    "internal_server_error": 500,
    "service_unavailable": 503,
}


def _stream_error_status(body: object) -> int | None:
    """Resolve explicit HTTP codes before falling back to named SSE errors."""
    if not isinstance(body, Mapping):
        return None
    for key in ("status_code", "status", "code"):
        value = body.get(key)
        if isinstance(value, str) and len(value) == 3 and value.isdecimal():
            value = int(value)
        if isinstance(value, int) and 400 <= value <= 599:
            return value
    for key in ("code", "type"):
        value = body.get(key)
        if isinstance(value, str) and value in _ERROR_STATUSES:
            return _ERROR_STATUSES[value]
    return None


def _body_error_code(body: Any) -> str | None:
    """Extract an error code from a mapping-shaped error body."""
    if not isinstance(body, Mapping):
        return None
    nested = body.get("error")
    if isinstance(nested, Mapping):
        code = nested.get("code")
        if isinstance(code, str):
            return code
        return None
    code = body.get("code")
    return code if isinstance(code, str) else None


def _overflow_from_body(body: Any, status: int | None) -> ContextOverflowError | None:
    """Build a context-overflow error only for explicit service signals."""
    code = _body_error_code(body)
    message = extract_error_message(body) if body is not None else ""
    if code is not None and "context_length_exceeded" in code.casefold():
        return ContextOverflowError(
            message or "context_length_exceeded", status_code=status
        )
    if status in (None, 400, 413, 422) and is_context_overflow_message(message):
        return ContextOverflowError(message, status_code=status)
    return None


def map_openai_error(exc: openai.APIError) -> AIError:
    """Map an exception raised by the OpenAI SDK to an ``AIError``.

    The SDK is built with ``max_retries=0``, so one exception equals one
    attempt.

    Args:
        exc: The SDK exception.

    Returns:
        A transport, protocol or service error. Unknown service errors
        are not retried automatically.
    """
    request_id = getattr(exc, "request_id", None)
    if isinstance(exc, openai.APITimeoutError):
        return APITimeoutError(
            f"Request timed out: {exc}", request_id=request_id, cause=exc
        )
    if isinstance(exc, openai.APIStatusError):
        body: Any = getattr(exc, "body", None)
        message = extract_error_message(body) if body is not None else str(exc)
        overflow = _overflow_from_body(body, exc.status_code)
        if overflow is not None:
            overflow.request_id = request_id
            overflow.cause = exc
            return overflow
        retry_after = None
        response = getattr(exc, "response", None)
        if response is not None:
            retry_after = parse_retry_after(response.headers.get("retry-after"))
        return error_for_status(
            exc.status_code,
            message or str(exc),
            retry_after=retry_after,
            request_id=request_id,
            cause=exc,
        )
    if isinstance(exc, openai.APIConnectionError):
        return APIConnectionError(
            f"Connection failed: {exc}", request_id=request_id, cause=exc
        )
    if isinstance(exc, openai.APIResponseValidationError):
        return ProtocolError(str(exc), request_id=request_id, cause=exc)
    # An error event inside a successful SSE response raises plain APIError.
    status = _stream_error_status(exc.body)
    overflow = _overflow_from_body(exc.body, status)
    if overflow is not None:
        overflow.request_id = request_id
        overflow.cause = exc
        return overflow
    if status is not None:
        return error_for_status(status, str(exc), request_id=request_id, cause=exc)
    return ServiceRefusalError(str(exc), request_id=request_id, cause=exc)


def usage_from_openai(usage: Any) -> dict[str, Any]:
    """Extract token counts from an SDK usage object into keyword arguments.

    Args:
        usage: ``CompletionUsage``-like object or ``None``.

    Returns:
        Keyword arguments for
        :func:`~agent_core.ai.utils.usage.usage_from_details`. Fields the
        backend did not report stay ``None``.
    """
    if usage is None:
        return {}
    prompt_details = getattr(usage, "prompt_tokens_details", None)
    completion_details = getattr(usage, "completion_tokens_details", None)
    return {
        "input_tokens": getattr(usage, "prompt_tokens", None),
        "output_tokens": getattr(usage, "completion_tokens", None),
        "cache_read_tokens": getattr(prompt_details, "cached_tokens", None),
        "cache_write_tokens": getattr(prompt_details, "created_cache_tokens", None),
        "reasoning_tokens": getattr(completion_details, "reasoning_tokens", None),
    }

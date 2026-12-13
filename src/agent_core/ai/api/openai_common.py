"""Helpers shared by the OpenAI-SDK based adapters (chat and embeddings).

Only this module and the two adapters touch ``openai`` types.
"""

from __future__ import annotations

from typing import Any

import openai

from agent_core.ai.errors import (
    AIError,
    APIConnectionError,
    APITimeoutError,
    ProtocolError,
)
from agent_core.ai.transport.http import (
    error_for_status,
    extract_error_message,
    parse_retry_after,
)

__all__ = ["map_openai_error", "usage_from_openai"]


def map_openai_error(exc: openai.APIError) -> AIError:
    """Map an exception raised by the OpenAI SDK to an ``AIError``.

    The SDK is built with ``max_retries=0``, so one exception equals one
    attempt.

    Args:
        exc: The SDK exception.

    Returns:
        ``APITimeoutError``, ``APIConnectionError`` or the status-specific
        error for ``APIStatusError``.
    """
    request_id = getattr(exc, "request_id", None)
    if isinstance(exc, openai.APITimeoutError):
        return APITimeoutError(
            f"Request timed out: {exc}", request_id=request_id, cause=exc
        )
    if isinstance(exc, openai.APIStatusError):
        body: Any = getattr(exc, "body", None)
        message = extract_error_message(body) if body is not None else str(exc)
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
    if isinstance(exc, openai.OpenAIError):
        return APIConnectionError(
            f"OpenAI SDK error: {exc}", request_id=request_id, cause=exc
        )
    return ProtocolError(
        f"Unexpected SDK error: {exc!r}", request_id=request_id, cause=exc
    )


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

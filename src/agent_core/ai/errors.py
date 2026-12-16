"""Error hierarchy for the AI Layer.

Every failure raised by the public API is an :class:`AIError`. The
``retryable`` flag describes the error itself; the retry executor separately
refuses to retry once a stream has delivered output. ``partial_message``
preserves what was received before a stream broke.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_core.ai.types import AssistantMessage

__all__ = [
    "AIError",
    "APIConnectionError",
    "APIStatusError",
    "APITimeoutError",
    "AuthenticationError",
    "CapabilityError",
    "ConfigError",
    "ContextOverflowError",
    "NotFoundError",
    "ProtocolError",
    "RateLimitError",
    "ServerError",
    "ServiceRefusalError",
    "StreamInterruptedError",
]


class AIError(Exception):
    """Base class for all AI Layer errors.

    Attributes:
        message: Human-readable description.
        retryable: Whether an identical request may succeed if repeated.
        status_code: HTTP status code, when the backend returned one.
        request_id: Backend request id, when known.
        retry_after: Seconds the backend asked to wait, from ``Retry-After``.
        partial_message: Output received before a stream failed.
        cause: The underlying exception, if any.
    """

    default_retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        retryable: bool | None = None,
        status_code: int | None = None,
        request_id: str | None = None,
        retry_after: float | None = None,
        partial_message: AssistantMessage | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = self.default_retryable if retryable is None else retryable
        self.status_code = status_code
        self.request_id = request_id
        self.retry_after = retry_after
        self.partial_message = partial_message
        self.cause = cause

    def __str__(self) -> str:
        text = self.message
        if self.status_code is not None:
            text = f"{text} (HTTP {self.status_code})"
        if self.request_id:
            text = f"{text} [request_id={self.request_id}]"
        return text


class ConfigError(AIError):
    """Invalid or missing configuration, raised before any request is sent."""


class ContextOverflowError(AIError):
    """The backend explicitly refused the input because it exceeds the window.

    This error is never retried automatically and callers must not treat a
    generic HTTP 400, output truncation or KV quota failure as this signal.
    """

    default_retryable = False


class CapabilityError(ConfigError):
    """The model configuration does not provide the requested capability."""


class AuthenticationError(AIError):
    """The backend rejected or the configuration lacked credentials."""


class NotFoundError(AIError):
    """The backend does not know the model or endpoint."""


class RateLimitError(AIError):
    """The backend throttled the request (HTTP 429)."""

    default_retryable = True


class ServerError(AIError):
    """The backend failed temporarily (retryable 5xx)."""

    default_retryable = True


class APIStatusError(AIError):
    """The backend returned a non-retryable HTTP error."""


class APIConnectionError(AIError):
    """The connection failed, was reset, or dropped mid-request."""

    default_retryable = True


class APITimeoutError(AIError):
    """The request timed out, possibly after delivering partial output."""

    default_retryable = True


class StreamInterruptedError(AIError):
    """The stream ended abnormally after it had started."""


class ProtocolError(AIError):
    """The backend response was malformed or missing required data."""


class ServiceRefusalError(AIError):
    """The backend explicitly refused to answer the request.

    A refusal is never interpreted as a negative answer.
    """

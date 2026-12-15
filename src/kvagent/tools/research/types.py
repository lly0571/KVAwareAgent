"""Data contracts and error hierarchy shared by the Research tools.

The tools in this package are backend-agnostic: an application injects a
:class:`SearchProvider` and a :class:`FetchProvider`, and the tool schemas
stay stable no matter which backend is wired in. Online backends such as
Tavily use the page URL as the ``source`` that can be passed directly to
``web_fetch``; a fixed-corpus backend uses stable document IDs instead and
must reject arbitrary URLs itself.

Every failure raised by this package is a :class:`ResearchError`. Backend
failures are :class:`ProviderError` subclasses so callers can distinguish
authentication, rate limiting, timeouts and malformed responses without
parsing messages. Invalid arguments coming from the model or the caller
raise the built-in :class:`ValueError` instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

__all__ = [
    "Document",
    "ExtractionError",
    "FetchProvider",
    "ProviderAuthError",
    "ProviderConnectionError",
    "ProviderError",
    "ProviderProtocolError",
    "ProviderRateLimitError",
    "ProviderResponseTooLargeError",
    "ProviderServerError",
    "ProviderTimeoutError",
    "ResearchConfigError",
    "ResearchError",
    "SearchProvider",
    "SearchResult",
]


@dataclass(frozen=True)
class SearchResult:
    """One ranked hit returned by a web search.

    Attributes:
        title: Page title as reported by the backend; may be empty.
        url: Canonical page URL. In online mode this is the ``source`` that
            can be passed directly to ``web_fetch``. A fixed-corpus backend
            uses a stable document ID here instead.
        snippet: Short summary for triage, not the full page content.
        score: Backend relevance score, or ``None`` when unavailable.
    """

    title: str
    url: str
    snippet: str
    score: float | None = None


@dataclass(frozen=True)
class Document:
    """Full text of one fetched source.

    Attributes:
        url: Source identifier the document was fetched for. In online mode
            this is the page URL; a fixed-corpus backend uses a stable
            document ID.
        content: Full extracted text, Markdown for online backends.
        title: Page title when the backend provides one, else ``None``.
    """

    url: str
    content: str
    title: str | None = None


@runtime_checkable
class SearchProvider(Protocol):
    """Backend that turns a query into ranked search results."""

    async def search(self, query: str, limit: int) -> list[SearchResult]:
        """Return up to ``limit`` results for ``query`` in backend order.

        Args:
            query: Search text supplied by the model.
            limit: Maximum number of results requested, bounded by the
                backend.

        Returns:
            Ranked results, possibly empty. Order is the backend's order.

        Raises:
            ResearchError: If the backend call fails or the response is
                malformed.
        """
        ...


@runtime_checkable
class FetchProvider(Protocol):
    """Backend that turns a source identifier into full document text."""

    async def fetch(self, source: str) -> Document:
        """Return the document identified by ``source``.

        Args:
            source: A URL in online mode, or a stable document ID for a
                fixed corpus. The backend decides which forms it accepts.

        Returns:
            The document with its full text.

        Raises:
            ResearchError: If the source is invalid or the backend could not
                produce content for it.
        """
        ...


class ResearchError(Exception):
    """Base class for every Research tool failure."""


class ResearchConfigError(ResearchError):
    """Provider configuration is missing or invalid, e.g. no API key.

    This is a deployment problem, not a per-request failure: retrying the
    same call cannot help until the configuration is fixed.
    """


class ProviderError(ResearchError):
    """A backend call failed. The message is safe to show to the model.

    Attributes:
        status_code: HTTP status code, when the backend returned one.
        retryable: Whether an identical request may succeed if repeated.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


class ProviderAuthError(ProviderError):
    """The backend rejected the credentials (HTTP 401/403)."""


class ProviderRateLimitError(ProviderError):
    """The backend rate limited the request (HTTP 429)."""


class ProviderServerError(ProviderError):
    """The backend returned a server error (HTTP 5xx)."""


class ProviderConnectionError(ProviderError):
    """The backend could not be reached (DNS, TLS, connection reset)."""


class ProviderTimeoutError(ProviderError):
    """The backend did not answer within the configured timeout."""


class ProviderProtocolError(ProviderError):
    """The backend answered with malformed or unexpected data."""


class ProviderResponseTooLargeError(ProviderError):
    """The backend response exceeded the configured byte limit."""


class ExtractionError(ResearchError):
    """The backend answered successfully but produced no content.

    HTTP 200 with a failed or empty extraction is a normal tool failure the
    agent loop can backfill, not a provider outage.
    """

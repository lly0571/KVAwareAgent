"""Public errors raised by the session runtime."""

from __future__ import annotations

__all__ = [
    "SessionRuntimeError",
    "SessionNotFound",
    "SessionClosed",
    "SessionBusy",
    "SessionConflict",
    "RunNotFound",
    "SessionAuthorizationError",
    "SessionModelChanged",
    "ConversationCorrupt",
]


class SessionRuntimeError(Exception):
    """Base class for session runtime failures."""


class SessionNotFound(SessionRuntimeError):
    """The requested session does not exist."""


class SessionClosed(SessionRuntimeError):
    """The session is closed and refuses new runs."""


class SessionBusy(SessionRuntimeError):
    """Another task currently holds the session."""


class SessionConflict(SessionRuntimeError):
    """A request conflicts with the current session run identity."""


class RunNotFound(SessionRuntimeError):
    """The requested run does not exist."""


class SessionAuthorizationError(SessionRuntimeError):
    """The current model policy or session grant forbids a request."""


class SessionModelChanged(SessionAuthorizationError):
    """The configured model identity differs from the saved session model."""


class ConversationCorrupt(SessionRuntimeError):
    """Committed history is damaged and cannot be resumed safely."""

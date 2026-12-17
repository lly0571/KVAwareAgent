"""Errors raised by the SQLite session store."""

from __future__ import annotations

__all__ = [
    "SessionStoreError",
    "SchemaVersionError",
    "SnapshotNotFoundError",
    "SessionNotFoundError",
    "SessionClosedError",
    "ActiveRunError",
    "RunTerminalError",
    "CorruptHistoryError",
]


class SessionStoreError(Exception):
    """Base class for persistent session storage failures."""


class SchemaVersionError(SessionStoreError):
    """The database uses a schema version incompatible with this code."""


class SnapshotNotFoundError(SessionStoreError):
    """A referenced immutable configuration snapshot is missing."""


class SessionNotFoundError(SessionStoreError):
    """The requested session does not exist."""


class SessionClosedError(SessionStoreError):
    """The session is closed and refuses new runs."""


class ActiveRunError(SessionStoreError):
    """The session already has a run that is not finished."""


class RunTerminalError(SessionStoreError):
    """A write attempted to change a run that is already terminal."""


class CorruptHistoryError(SessionStoreError):
    """Committed messages are missing, out of order or fail validation."""

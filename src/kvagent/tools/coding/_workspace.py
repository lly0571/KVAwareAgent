"""Workspace path boundaries, write serialization and atomic replacement."""

from __future__ import annotations

import asyncio
import contextlib
import os
import secrets
import stat
import threading
from collections.abc import AsyncIterator
from pathlib import Path

__all__ = [
    "WorkspacePathError",
    "atomic_write",
    "canonical_workspace",
    "path_write_lock",
    "resolve_read_path",
    "resolve_write_path",
]


class WorkspacePathError(ValueError):
    """A requested path is invalid, missing or outside the bound workspace."""


def canonical_workspace(workspace: Path) -> Path:
    """Return the resolved directory a set of tools is bound to.

    Args:
        workspace: Directory supplied by the application.

    Returns:
        The same directory with symlinks and relative segments resolved.

    Raises:
        WorkspacePathError: If the path is not an existing directory.
    """
    root = Path(workspace).expanduser().resolve(strict=False)
    if not root.is_dir():
        raise WorkspacePathError(f"Workspace is not an existing directory: {root}")
    return root


def _check_within(root: Path, candidate: Path, raw: str) -> None:
    """Raise when ``candidate`` leaves ``root`` after symlink resolution."""
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise WorkspacePathError(
            f"Path {raw!r} resolves outside the workspace"
        ) from exc


def _path_text(raw: object) -> str:
    """Validate the model-supplied path text before touching the filesystem."""
    if not isinstance(raw, str) or not raw.strip():
        raise WorkspacePathError("path must be a non-empty string")
    if "\x00" in raw:
        raise WorkspacePathError("path must not contain NUL characters")
    return raw


def _resolve_candidate(root: Path, raw: str) -> Path:
    """Join ``raw`` to ``root`` and resolve every existing component."""
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        return candidate.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise WorkspacePathError(f"Cannot resolve path {raw!r}: {exc}") from exc


def resolve_read_path(root: Path, raw: str) -> Path:
    """Resolve a readable file inside ``root`` and validate its type.

    Args:
        root: Canonical workspace directory from :func:`canonical_workspace`.
        raw: Model-supplied relative or absolute path.

    Returns:
        The resolved canonical regular file path.

    Raises:
        WorkspacePathError: If the path is empty, escapes the workspace, does
            not exist or is not a regular file.
    """
    text = _path_text(raw)
    resolved = _resolve_candidate(root, text)
    _check_within(root, resolved, text)
    try:
        info = resolved.stat()
    except FileNotFoundError as exc:
        raise WorkspacePathError(f"File not found: {text}") from exc
    except OSError as exc:
        raise WorkspacePathError(f"Cannot access {text!r}: {exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise WorkspacePathError(f"Not a regular file: {text}")
    return resolved


def resolve_write_path(root: Path, raw: str) -> Path:
    """Resolve a writable target inside ``root``, allowing new files.

    An existing symlink is followed only when its target stays inside the
    workspace. A new leaf is resolved through its existing ancestors so a
    symlinked parent cannot escape the workspace either.

    Args:
        root: Canonical workspace directory from :func:`canonical_workspace`.
        raw: Model-supplied relative or absolute path.

    Returns:
        The canonical path that will be replaced or created.

    Raises:
        WorkspacePathError: If the path is empty, escapes the workspace, is
            the workspace root, or names an existing non-regular file.
    """
    text = _path_text(raw)
    resolved = _resolve_candidate(root, text)
    _check_within(root, resolved, text)
    if resolved == root:
        raise WorkspacePathError("path must name a file inside the workspace")
    if resolved.exists():
        if resolved.is_dir():
            raise WorkspacePathError(f"Cannot write to directory: {text}")
        if not resolved.is_file():
            raise WorkspacePathError(f"Not a regular file: {text}")
    else:
        # An existing non-directory ancestor will make directory creation fail
        # with a clear error; check it here before any partial creation.
        parent = resolved.parent
        while not parent.exists() and parent != root:
            parent = parent.parent
        if parent != root and not parent.is_dir():
            raise WorkspacePathError(f"Parent is not a directory: {raw}")
        if not resolved.parent.exists() and not root.exists():
            raise WorkspacePathError(f"Workspace does not exist: {root}")
    return resolved


_locks: dict[str, asyncio.Lock] = {}
_locks_guard = threading.Lock()


@contextlib.asynccontextmanager
async def path_write_lock(path: Path) -> AsyncIterator[None]:
    """Serialize writes and edits to one canonical path in this process.

    Args:
        path: Canonical target path returned by :func:`resolve_write_path`.

    Yields:
        ``None`` while holding the path's lock.
    """
    key = str(path)
    with _locks_guard:
        lock = _locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            _locks[key] = lock
    async with lock:
        yield


def _atomic_write_sync(path: Path, data: bytes, mode: int | None) -> None:
    """Write ``data`` through a same-directory temporary file and replace."""
    # For new files the kernel applies the process umask and default ACLs.
    # Replacements stay private until the original permissions are restored.
    temporary_path = path.with_name(f".{secrets.token_hex(16)}.tmp")
    descriptor = os.open(
        temporary_path,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o666 if mode is None else 0o600,
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
            if mode is not None:
                os.fchmod(handle.fileno(), mode)
        os.replace(temporary_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary_path.unlink()
        raise


async def atomic_write(
    path: Path,
    data: bytes,
    *,
    mode: int | None = None,
) -> None:
    """Atomically replace ``path`` with ``data`` from the event loop.

    The temporary file is created next to the target so ``os.replace`` stays
    on one filesystem. Failed writes remove the temporary file and leave the
    original untouched.

    Args:
        path: Canonical destination path whose parent already exists.
        data: Complete new file contents.
        mode: Permission bits to apply; defaults to keeping an existing
            file's mode or using normal creation permissions for a new file.

    Raises:
        OSError: If the directory, temporary file or replacement fails.
    """
    if mode is None:
        try:
            mode = stat.S_IMODE((await asyncio.to_thread(path.stat)).st_mode)
        except FileNotFoundError:
            pass
    # A cancelled waiter cannot stop a running thread. Keep the caller's
    # path lock until replacement or cleanup finishes, even on repeated cancel.
    worker = asyncio.create_task(
        asyncio.to_thread(_atomic_write_sync, path, data, mode)
    )
    try:
        await asyncio.shield(worker)
    except asyncio.CancelledError as cancelled:
        while not worker.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({worker})
        if not worker.cancelled() and (failure := worker.exception()) is not None:
            cancelled.add_note(f"Write failed during cancellation: {failure!r}")
        raise

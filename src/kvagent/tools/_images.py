"""Bounded workspace image reading and content-based file-kind detection.

The file handle is always closed in a worker thread before Pillow decoding
begins. Reading is chunked and counts bytes so a source larger than the cap
stops early; the same cancellation event stops reading before decoding or
encoding returns a result.
"""

from __future__ import annotations

import threading
from pathlib import Path

from agent_core.ai.images import (
    MAX_SOURCE_BYTES,
    PreparedImage,
    looks_like_image,
    prepare_image,
)

__all__ = [
    "CHUNK_SIZE",
    "HEADER_SIZE",
    "detect_file_kind_sync",
    "read_image_file_sync",
]

CHUNK_SIZE = 64 * 1024
"""Raw bytes read per chunk while collecting one image file."""

HEADER_SIZE = 64
"""Maximum bytes read to detect a supported image from content."""

_UNSUPPORTED_MAGIC = (
    b"II*\x00",
    b"MM\x00*",
    b"\x00\x00\x01\x00",
)
"""Common non-supported image signatures reported explicitly."""


def detect_file_kind_sync(
    path: Path,
    cancel: threading.Event,
    done: threading.Event | None = None,
) -> str | None:
    """Return ``image``, ``unsupported_image`` or ``text`` from a bounded header.

    Returns ``None`` when cancelled before a decision was made.
    """
    try:
        if cancel.is_set():
            return None
        with path.open("rb") as handle:
            if cancel.is_set():
                return None
            header = handle.read(HEADER_SIZE)
        if cancel.is_set():
            return None
        if looks_like_image(header):
            return "image"
        if header.startswith(_UNSUPPORTED_MAGIC) or (
            len(header) >= 12 and header[4:8] == b"ftyp"
        ):
            return "unsupported_image"
        return "text"
    finally:
        if done is not None:
            done.set()


def read_image_file_sync(
    path: Path,
    cancel: threading.Event,
    done: threading.Event | None = None,
) -> PreparedImage | None:
    """Read one bounded image file and normalize it in a worker thread.

    Args:
        path: Canonical regular file inside the workspace.
        cancel: Event set by the caller to abort before decoding or encoding.
        done: Optional event set when the worker finishes and the file handle
            is closed, for cancellation tests.

    Returns:
        The normalized image, or ``None`` when cancelled.

    Raises:
        ValueError: If the file exceeds the source byte limit or cannot be
            decoded/normalized.
        ImageDependencyError: If Pillow is not installed.
    """
    try:
        if cancel.is_set():
            return None
        info = path.stat()
        if info.st_size > MAX_SOURCE_BYTES:
            raise ValueError("Image source exceeds the 16 MiB limit")
        chunks: list[bytes] = []
        total = 0
        with path.open("rb") as handle:
            while True:
                if cancel.is_set():
                    return None
                chunk = handle.read(CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_SOURCE_BYTES:
                    raise ValueError("Image source exceeds the 16 MiB limit")
                chunks.append(chunk)
        if cancel.is_set():
            return None
        data = b"".join(chunks)
        prepared = prepare_image(data)
        if cancel.is_set():
            return None
        return prepared
    finally:
        if done is not None:
            done.set()

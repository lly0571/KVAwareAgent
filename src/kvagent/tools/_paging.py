"""Line pagination shared by workspace reads and fetched documents."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_MAX_LINES = 2000
"""Upper bound on the number of complete lines returned by one page."""

DEFAULT_MAX_BYTES = 50 * 1024
"""Upper bound on the UTF-8 bytes of the returned content, excluding notices."""


@dataclass(frozen=True)
class Page:
    """One page of complete lines selected from a text.

    Attributes:
        content: Selected lines joined with newline characters and without a notice.
        start_line: One-based line number of the first selected line.
        end_line: One-based line number of the last selected line, or
            ``start_line - 1`` when no line fits.
        total_lines: Total number of lines in the source text.
        next_offset: Next one-based offset to continue from, or ``None`` when
            the page reached the end or cannot make progress.
        bytes_limit_hit: Whether the byte limit stopped the page.
        line_limit_hit: Whether the line-count limit stopped the page.
        first_line_bytes: UTF-8 length of the first selected line when that
            single line exceeds the byte limit.
    """

    content: str
    start_line: int
    end_line: int
    total_lines: int
    next_offset: int | None = None
    bytes_limit_hit: bool = False
    line_limit_hit: bool = False
    first_line_bytes: int | None = None


def paginate(
    text: str,
    *,
    offset: int = 1,
    limit: int | None = None,
    max_lines: int = DEFAULT_MAX_LINES,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> Page:
    """Select a page of complete lines from ``text``.

    The requested range starts at the one-based ``offset`` and spans at most
    ``limit`` lines. It is then cut by ``max_lines`` and ``max_bytes``,
    whichever is reached first. Lines are split on newlines like Pi's text
    reader, so a trailing newline produces a final empty line and empty text
    has one empty line.

    Args:
        text: Complete UTF-8 text to page through.
        offset: One-based line number to start reading from.
        limit: Optional number of lines the caller asked for. ``None`` means
            the rest of the file, still bounded by ``max_lines``.
        max_lines: Hard upper bound on returned lines.
        max_bytes: Hard upper bound on UTF-8 bytes of ``content``.

    Returns:
        The selected page and continuation information. When the first
        selected line alone exceeds ``max_bytes``, ``content`` is empty,
        ``next_offset`` is ``None`` and ``first_line_bytes`` holds its size so
        the caller can avoid suggesting the same page again.

    Raises:
        ValueError: If an offset, limit or cap is not positive.
    """
    if offset < 1:
        raise ValueError("offset must be a positive integer")
    if limit is not None and limit < 1:
        raise ValueError("limit must be a positive integer")
    if max_lines < 1 or max_bytes < 1:
        raise ValueError("pagination caps must be positive integers")

    lines = text.split("\n")
    total = len(lines)
    start_index = offset - 1
    if start_index >= total:
        raise ValueError(f"Offset {offset} is beyond end of file ({total} lines total)")

    requested_end = total if limit is None else min(total, start_index + limit)
    line_cap = min(requested_end - start_index, max_lines)

    selected: list[str] = []
    used_bytes = 0
    first_line_bytes: int | None = None
    bytes_limit_hit = False
    line_limit_hit = False

    for line in lines[start_index : start_index + line_cap]:
        line_bytes = len(line.encode("utf-8"))
        if not selected and line_bytes > max_bytes:
            first_line_bytes = line_bytes
            bytes_limit_hit = True
            break
        addition = line if not selected else "\n" + line
        addition_bytes = len(addition.encode("utf-8"))
        if used_bytes + addition_bytes > max_bytes:
            bytes_limit_hit = True
            break
        selected.append(line)
        used_bytes += addition_bytes

    if not selected:
        if first_line_bytes is None:
            # The loop was empty only if the caps exceeded the range, which
            # cannot happen, so this guards against future changes.
            raise ValueError("no lines were selected")
    elif (
        not bytes_limit_hit
        and len(selected) == max_lines
        and start_index + len(selected) < requested_end
    ):
        line_limit_hit = True

    shown = len(selected)
    end_index = start_index + shown
    next_offset: int | None = None
    if first_line_bytes is None and end_index < total:
        next_offset = end_index + 1

    return Page(
        content="\n".join(selected) if shown or first_line_bytes is None else "",
        start_line=offset,
        end_line=offset + shown - 1,
        total_lines=total,
        next_offset=next_offset,
        bytes_limit_hit=bytes_limit_hit,
        line_limit_hit=line_limit_hit,
        first_line_bytes=first_line_bytes,
    )

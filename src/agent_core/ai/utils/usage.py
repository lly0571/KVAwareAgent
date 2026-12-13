"""Helpers for token accounting.

Backends report usage with different field names and at different times
during a stream. These helpers convert raw counts into the unified
:class:`~agent_core.ai.types.Usage` and merge partial reports without ever
inventing numbers: a field that no report provided stays ``None``.
"""

from __future__ import annotations

from typing import Any

from agent_core.ai.types import Usage

__all__ = ["merge_usage", "usage_from_details"]


def _count(value: Any) -> int | None:
    """Return ``value`` as a non-negative int, or ``None`` if not reported."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int) and value >= 0:
        return value
    return None


def usage_from_details(
    *,
    input_tokens: Any = None,
    output_tokens: Any = None,
    cache_read_tokens: Any = None,
    cache_write_tokens: Any = None,
    reasoning_tokens: Any = None,
    duration_ms: Any = None,
) -> Usage:
    """Build a :class:`~agent_core.ai.types.Usage` from loosely typed counts.

    ``reasoning_tokens`` is a subset of ``output_tokens`` and is recorded as
    reported; it is never added to the output total.

    Args:
        input_tokens: Prompt tokens, including cache hits.
        output_tokens: Generated tokens, including reasoning.
        cache_read_tokens: Prompt tokens served from cache.
        cache_write_tokens: Prompt tokens written to cache.
        reasoning_tokens: Generated tokens spent on reasoning.
        duration_ms: Wall-clock milliseconds.

    Returns:
        A usage record whose unreported fields are ``None``.
    """
    duration = None
    if isinstance(duration_ms, int | float) and not isinstance(duration_ms, bool):
        duration = float(duration_ms)
    return Usage(
        input_tokens=_count(input_tokens),
        output_tokens=_count(output_tokens),
        cache_read_tokens=_count(cache_read_tokens),
        cache_write_tokens=_count(cache_write_tokens),
        reasoning_tokens=_count(reasoning_tokens),
        duration_ms=duration,
    )


def merge_usage(base: Usage | None, update: Usage | None) -> Usage | None:
    """Combine two usage reports about the same request.

    Each field is taken from ``update`` when it is not ``None`` and from
    ``base`` otherwise. Streams use this to fill fields that only the final
    chunk reports, such as cache counts.

    Args:
        base: Earlier report, may be ``None``.
        update: Later report, may be ``None``.

    Returns:
        The merged report, or ``None`` when both inputs are ``None``.
    """
    if base is None:
        return update
    if update is None:
        return base
    fields = (
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
        "duration_ms",
    )
    return Usage(
        **{
            name: (
                getattr(update, name)
                if getattr(update, name) is not None
                else getattr(base, name)
            )
            for name in fields
        }
    )

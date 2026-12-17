"""Turn level hash chain over the logical input of a Chat request.

Each node of the chain stands for the complete logical input before one
main inference: the root covers the static prompt, and every later node
appends the messages of exactly one turn. A parent hash is mixed into
every segment, so identical tool results reached through different
histories never count as a common prefix.

See ``plans/phase5-turn-level-hash/README.md`` for the rationale.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from agent_core.ai.utils.serialize import canonical_json

__all__ = [
    "TURN_CHAIN_VERSION",
    "build_chain",
    "compute_root_hash",
    "compute_turn_hash",
    "split_turn_segments",
]

TURN_CHAIN_VERSION = 1
"""Bumped whenever the payload layout or encoding rules change."""

_ROOT_KIND = "turn_chain_root"
_TURN_KIND = "turn_chain_node"


def _digest(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def compute_root_hash(
    *,
    prefix_hash: str,
    namespace: str | None,
    template: Mapping[str, Any] | None = None,
) -> str:
    """Hash the static scope every turn chain starts from.

    Args:
        prefix_hash: Static digest of system text and tool definitions.
        namespace: Cache isolation scope: protocol, model, profile and
            effective reasoning level.
        template: Effective template parameters that the static digest does
            not cover, such as merged ``extra_body`` fields.

    Returns:
        The 64-character hexadecimal root digest.
    """
    return _digest(
        {
            "v": TURN_CHAIN_VERSION,
            "kind": _ROOT_KIND,
            "prefix": prefix_hash,
            "isolation": namespace,
            "template": template,
        }
    )


def compute_turn_hash(
    parent_hash: str, wire_messages: Sequence[Mapping[str, Any]]
) -> str:
    """Hash one turn appended to ``parent_hash``.

    Args:
        parent_hash: Digest of the input this turn continues from.
        wire_messages: Wire messages of the turn, in request order.

    Returns:
        The 64-character hexadecimal node digest.
    """
    return _digest(
        {
            "v": TURN_CHAIN_VERSION,
            "kind": _TURN_KIND,
            "parent": parent_hash,
            "messages": list(wire_messages),
        }
    )


def split_turn_segments(
    wire_messages: Sequence[Mapping[str, Any]],
) -> list[list[Mapping[str, Any]]]:
    """Group wire messages into turn boundaries.

    The first segment holds everything before the first assistant message,
    such as the initial request or a compaction summary followed by a new
    question. Every later segment starts at an assistant message and runs
    until the next one, so a tool batch and any follow-up user message stay
    with the call that produced them.

    Args:
        wire_messages: Wire messages in request order.

    Returns:
        Turn segments; empty for an empty history.
    """
    segments: list[list[Mapping[str, Any]]] = []
    for message in wire_messages:
        if message.get("role") == "assistant" or not segments:
            segments.append([])
        segments[-1].append(message)
    return segments


def build_chain(
    root_hash: str, segments: Sequence[Sequence[Mapping[str, Any]]]
) -> list[str]:
    """Fold ``segments`` onto ``root_hash``.

    Args:
        root_hash: Digest of the static scope.
        segments: Turn segments in request order.

    Returns:
        ``[root, turn 1, ..., turn n]`` digests.
    """
    chain = [root_hash]
    parent = root_hash
    for segment in segments:
        parent = compute_turn_hash(parent, segment)
        chain.append(parent)
    return chain

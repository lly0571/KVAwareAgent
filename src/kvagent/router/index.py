"""Per-node index of recently processed input prefixes.

The index stores digests and token counts only, never message bodies. It
lives in memory: a node restart clears its records, and entries expire by
time or by capacity. Deleting a local record never touches engine KV.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass

__all__ = ["NodePrefixIndex", "PrefixMatch", "PrefixNodeRecord"]

USAGE_SOURCE = "usage"
ESTIMATE_SOURCE = "estimate"
"""Values ``estimate_source`` takes: reported usage or a pre-check estimate."""

_Key = tuple[str, str]
"""Index key: node id and node hash."""


@dataclass(frozen=True)
class PrefixNodeRecord:
    """One input boundary a node has processed.

    Attributes:
        node_hash: Turn chain digest of the boundary.
        parent_hash: Digest of the preceding boundary; ``None`` for the root.
        cumulative_input_tokens: Input tokens up to this boundary, when
            known.
        estimate_source: Whether ``cumulative_input_tokens`` is reported
            ``usage`` or a pre-check ``estimate``.
        isolation: Cache isolation scope the digest was computed under.
        completed_at: Monotonic time the request finished.
    """

    node_hash: str
    parent_hash: str | None
    cumulative_input_tokens: int | None
    estimate_source: str
    isolation: str
    completed_at: float


@dataclass(frozen=True)
class PrefixMatch:
    """Longest indexed boundary of a candidate chain.

    Attributes:
        node_hash: Digest of the matched boundary.
        depth: Number of turns above the root; ``0`` is the static scope.
        record: The indexed record behind the match.
    """

    node_hash: str
    depth: int
    record: PrefixNodeRecord


class NodePrefixIndex:
    """Bounded in-memory table of prefixes seen per node."""

    def __init__(
        self,
        *,
        capacity: int = 4096,
        ttl_seconds: float = 1800.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._capacity = capacity
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        # least recently completed first.
        self._records: OrderedDict[_Key, PrefixNodeRecord] = OrderedDict()

    def __len__(self) -> int:
        return len(self._records)

    def _expire(self, now: float) -> None:
        stale = [
            key
            for key, record in self._records.items()
            if now - record.completed_at > self._ttl_seconds
        ]
        for key in stale:
            del self._records[key]

    def query(self, node_id: str, chain: Sequence[str]) -> PrefixMatch | None:
        """Find the deepest indexed boundary of ``chain``.

        Args:
            node_id: Node whose records to search.
            chain: Candidate digests from the root to the current input.

        Returns:
            The deepest valid match, or ``None`` on a cold start. The root
            is only matched when it has been recorded on this node.
        """
        now = self._clock()
        self._expire(now)
        for depth in range(len(chain) - 1, -1, -1):
            record = self._records.get((node_id, chain[depth]))
            if record is not None:
                return PrefixMatch(node_hash=chain[depth], depth=depth, record=record)
        return None

    def record(
        self,
        node_id: str,
        node_hash: str,
        *,
        parent_hash: str | None,
        cumulative_input_tokens: int | None,
        estimate_source: str = ESTIMATE_SOURCE,
        isolation: str,
    ) -> PrefixNodeRecord:
        """Register one successfully processed input boundary.

        Recording the same boundary again refreshes its completion time and
        token count.
        """
        now = self._clock()
        self._expire(now)
        key = (node_id, node_hash)
        self._records.pop(key, None)
        while len(self._records) >= self._capacity:
            self._records.popitem(last=False)
        record = PrefixNodeRecord(
            node_hash=node_hash,
            parent_hash=parent_hash,
            cumulative_input_tokens=cumulative_input_tokens,
            estimate_source=estimate_source,
            isolation=isolation,
            completed_at=now,
        )
        self._records[key] = record
        return record

    def clear(self, node_id: str) -> None:
        """Forget every record of ``node_id``, as after a node restart."""
        for key in [key for key in self._records if key[0] == node_id]:
            del self._records[key]

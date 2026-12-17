"""Application-side prefix tracking for KV-aware scheduling.

The package turns the logical input of main Chat requests into a turn
level hash chain and keeps per-node records of processed prefixes. It
observes and predicts only: Agent Core and the AI Layer never depend on
it, and it never changes request order or admission budgets.
"""

from kvagent.router.chain import (
    TURN_CHAIN_VERSION,
    build_chain,
    compute_root_hash,
    compute_turn_hash,
    split_turn_segments,
)
from kvagent.router.index import (
    ESTIMATE_SOURCE,
    USAGE_SOURCE,
    NodePrefixIndex,
    PrefixMatch,
    PrefixNodeRecord,
)
from kvagent.router.observer import (
    IMAGES_SKIPPED,
    TurnHashObserver,
    TurnObservation,
)

__all__ = [
    "ESTIMATE_SOURCE",
    "IMAGES_SKIPPED",
    "TURN_CHAIN_VERSION",
    "USAGE_SOURCE",
    "NodePrefixIndex",
    "PrefixMatch",
    "PrefixNodeRecord",
    "TurnHashObserver",
    "TurnObservation",
    "build_chain",
    "compute_root_hash",
    "compute_turn_hash",
    "split_turn_segments",
]

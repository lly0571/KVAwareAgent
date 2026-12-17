"""Per-node prefix index: lookup order, isolation, expiry and capacity."""

from __future__ import annotations

import pytest

from kvagent.router.index import (
    ESTIMATE_SOURCE,
    USAGE_SOURCE,
    NodePrefixIndex,
)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_index(**kwargs):
    clock = Clock()
    index = NodePrefixIndex(clock=clock, **kwargs)
    return index, clock


def add(
    index: NodePrefixIndex,
    node: str,
    digest: str,
    parent=None,
    tokens=None,
    source=ESTIMATE_SOURCE,
):
    return index.record(
        node,
        digest,
        parent_hash=parent,
        cumulative_input_tokens=tokens,
        estimate_source=source,
        isolation="ns",
    )


def test_cold_start_matches_nothing():
    index, _ = make_index()
    assert index.query("n1", ["h0", "h1"]) is None
    assert len(index) == 0


def test_query_returns_the_deepest_boundary():
    index, _ = make_index()
    add(index, "n1", "h0", parent=None, tokens=2000)
    add(index, "n1", "h2", parent="h1", tokens=8000)
    deepest = index.query("n1", ["h0", "h1", "h2", "h3"])
    assert deepest is not None and deepest.node_hash == "h2"
    root_match = index.query("n1", ["h0", "h1"])
    assert root_match is not None and root_match.depth == 0
    assert index.query("n1", ["other", "else"]) is None
    assert index.query("n1", []) is None


def test_records_are_isolated_per_node():
    index, _ = make_index()
    add(index, "gpu-0", "h1", parent="h0", tokens=10)
    assert index.query("gpu-1", ["h0", "h1"]) is None
    add(index, "gpu-1", "h1", parent="h0", tokens=99)
    match = index.query("gpu-1", ["h0", "h1"])
    assert match is not None and match.record.cumulative_input_tokens == 99


def test_records_keep_source_and_isolation():
    index, _ = make_index()
    add(index, "n", "h1", parent="h0", tokens=500, source=USAGE_SOURCE)
    match = index.query("n", ["h0", "h1"])
    assert match is not None
    assert match.record.estimate_source == USAGE_SOURCE
    assert match.record.isolation == "ns"
    assert match.record.parent_hash == "h0"


def test_expired_records_are_dropped():
    index, clock = make_index(ttl_seconds=100)
    add(index, "n", "h1", parent="h0", tokens=1)
    clock.now += 100
    assert index.query("n", ["h0", "h1"]) is not None
    clock.now += 0.001
    assert index.query("n", ["h0", "h1"]) is None
    assert len(index) == 0


def test_capacity_evicts_the_oldest_record():
    index, clock = make_index(capacity=2)
    add(index, "n", "h1", parent="h0", tokens=1)
    clock.now += 1
    add(index, "n", "h2", parent="h1", tokens=2)
    clock.now += 1
    add(index, "n", "h3", parent="h2", tokens=3)
    assert len(index) == 2
    assert index.query("n", ["h0", "h1"]) is None
    kept = index.query("n", ["h0", "h1", "h2"])
    assert kept is not None and kept.node_hash == "h2"


def test_rerecording_refreshes_time_and_tokens():
    index, clock = make_index(ttl_seconds=10)
    add(index, "n", "h1", parent="h0", tokens=1)
    clock.now += 8
    add(index, "n", "h1", parent="h0", tokens=7, source=USAGE_SOURCE)
    clock.now += 5
    match = index.query("n", ["h0", "h1"])
    assert match is not None
    assert match.record.completed_at == 1008.0
    assert match.record.cumulative_input_tokens == 7


def test_clear_forgets_only_that_node():
    index, _ = make_index()
    add(index, "gpu-0", "h1", parent="h0", tokens=1)
    add(index, "gpu-1", "h1", parent="h0", tokens=1)
    index.clear("gpu-0")
    assert index.query("gpu-0", ["h0", "h1"]) is None
    assert index.query("gpu-1", ["h0", "h1"]) is not None
    index.clear("gpu-1")
    assert len(index) == 0


def test_unknown_tokens_are_kept_unknown():
    index, _ = make_index()
    add(index, "n", "h1", parent="h0", tokens=None)
    match = index.query("n", ["h0", "h1"])
    assert match is not None and match.record.cumulative_input_tokens is None


@pytest.mark.parametrize("kwargs", [{"capacity": 0}, {"ttl_seconds": 0}])
def test_invalid_limits_are_rejected(kwargs):
    with pytest.raises(ValueError):
        NodePrefixIndex(**kwargs)

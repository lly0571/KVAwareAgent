"""End-to-end acceptance over the real PostgreSQL ``news_2025`` database.

Pipeline: Qwen3 Embedding → pgvector max inner product → dedupe to 20 news
→ Jina Rerank top 5 → Elephant System One (choice/bool/score) → Qwen Chat
answer with citations. The database is accessed read-only through
``KVAGENT_NEWS_DSN``.
"""

from __future__ import annotations

import json

import pytest

from agent_core.ai import (
    BoolAnswer,
    ChoiceAnswer,
    ScoreAnswer,
)
from examples.news_search import RECALL, TOP_K, citations, run_pipeline

pytestmark = pytest.mark.integration

TOPICS = [
    ("台风带来的降雨影响了哪些地区？", {"台风", "降雨"}),
    ("医保药品目录调整对患者有什么影响？", {"医保"}),
    ("中小学课后托管服务开展情况如何？", {"托管"}),
]


@pytest.mark.parametrize("query,keywords", TOPICS, ids=[t[0][:6] for t in TOPICS])
@pytest.mark.asyncio
async def test_pipeline_maps_recall_to_sources_and_cites_them(
    client, dsn, require, query, keywords
):
    for service in ("chat", "embedding", "rerank", "decision"):
        require(service)
    report = await run_pipeline(client, dsn, query)

    stages = {stage.name: stage for stage in report.stages}
    assert set(stages) == {"embed", "pgvector", "rerank", "decision", "chat"}

    # Recall: deduplicated news ids, each mapped back to a real row.
    assert 0 < len(report.recalled) <= RECALL
    assert len({n.news_id for n in report.recalled}) == len(report.recalled)
    assert stages["pgvector"].count == len(report.recalled)
    assert stages["embed"].usage is not None and stages["embed"].usage.input_tokens

    # Rerank: original indices map to recalled news, top_k kept, sorted desc.
    assert 0 < len(report.ranked) <= TOP_K
    scores = [n.score for n in report.ranked if n.score is not None]
    assert len(scores) == len(report.ranked), "every ranked item carries a score"
    assert scores == sorted(scores, reverse=True)
    assert all(n.news_id in {r.news_id for r in report.recalled} for n in report.ranked)
    assert stages["rerank"].usage is not None and stages["rerank"].usage.input_tokens

    # Decision: valid structured judgement over the ranked evidence.
    decision = report.decision
    assert decision is not None and set(decision.answers) == {
        "relation",
        "sufficient",
        "relevance",
    }
    relation = decision.answers["relation"]
    sufficient = decision.answers["sufficient"]
    relevance = decision.answers["relevance"]
    assert isinstance(relation, ChoiceAnswer) and relation.choice in {
        "support",
        "partial",
        "irrelevant",
    }
    assert isinstance(sufficient, BoolAnswer)
    assert (
        isinstance(relevance, ScoreAnswer)
        and 0 <= relevance.score <= len(relevance.probabilities) - 1
    )
    for answer in decision.answers.values():
        probs = (
            {"true": sufficient.probability, "false": 1 - sufficient.probability}
            if isinstance(answer, BoolAnswer)
            else dict(answer.probabilities)
        )
        assert abs(sum(probs.values()) - 1) < 1e-3
        assert all(0 <= p <= 1 for p in probs.values())

    # Chat: cites existing evidence only.
    answer = report.answer
    assert answer is not None and answer.content.strip()
    cited = citations(answer.content)
    assert cited, "answer must cite at least one source"
    assert all(1 <= c <= len(report.ranked) for c in cited), (cited, len(report.ranked))
    assert answer.stop_reason == "stop"

    # Record the run; keyword hits are informational (news coverage varies).
    titles = " ".join(n.title for n in report.ranked)
    hits = sorted(k for k in keywords if k in titles or k in answer.content)
    summary = {
        "query": query,
        "stages": {
            name: {
                "latency_ms": round(stage.latency_ms, 1),
                "count": stage.count,
                "tokens": None
                if stage.usage is None
                else {
                    "in": stage.usage.input_tokens,
                    "out": stage.usage.output_tokens,
                    "reasoning": stage.usage.reasoning_tokens,
                    "cache_read": stage.usage.cache_read_tokens,
                },
            }
            for name, stage in stages.items()
        },
        "ranked": [(n.title[:30], round(n.score or 0, 3)) for n in report.ranked],
        "decision": {
            "relation": relation.choice,
            "sufficient": round(sufficient.probability, 3),
            "relevance": round(relevance.score, 3),
        },
        "citations": cited,
        "keyword_hits": hits,
    }
    print("\n" + json.dumps(summary, ensure_ascii=False, indent=1))
    assert hits, f"no keyword from {keywords} found in ranked titles or answer"

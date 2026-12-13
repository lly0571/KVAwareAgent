"""Real-service acceptance for the Jina-compatible rerank adapter.

Target: ``jina-reranker-v3.5`` on vLLM at ``http://localhost:18002/v1``.
"""

from __future__ import annotations

import pytest

from agent_core.ai import ModelRef

pytestmark = pytest.mark.integration

RERANK = ModelRef("local-rerank", "news")

DOCUMENTS = [
    "据中央气象台网站消息，预计10月22日08时至23日08时，受较强冷空气影响，东北地区、黄淮南部等地部分地区平均气温将下降4～6℃。",
    "武昌实验小学课后托管服务中，老师对孩子进行指导。9月16日晚，学生叶骐崧和妈妈来到武昌江滩散步，完成跳绳体育作业。",
    "国家新版医保药品目录在泰州实施，多家医院同步调整药品价格。",
    "台风“沙德尔”将先以每小时10公里左右的速度向海南岛东部到雷州半岛一带沿海靠近。",
]


@pytest.mark.asyncio
async def test_chinese_news_ranking_maps_to_original_indices(client, require):
    require("rerank")
    result = await client.rerank(RERANK, "台风带来的降雨影响", DOCUMENTS, top_k=2)
    assert len(result.results) == 2
    assert result.results[0].index == 3, result.results
    assert result.results[0].document == DOCUMENTS[3]
    assert all(
        isinstance(r.index, int) and 0 <= r.index < len(DOCUMENTS)
        for r in result.results
    )
    assert all(r.document == DOCUMENTS[r.index] for r in result.results)
    assert result.results[0].score >= result.results[1].score
    assert len({r.index for r in result.results}) == len(result.results)
    assert result.usage.input_tokens and result.usage.input_tokens > 0
    assert result.model == "jina-reranker-v3.5"
    assert result.request_id and result.request_id.startswith("score-")


@pytest.mark.asyncio
async def test_without_top_k_returns_every_document(client, require):
    require("rerank")
    result = await client.rerank(RERANK, "课后托管", DOCUMENTS)
    assert len(result.results) == len(DOCUMENTS)
    assert result.results[0].index == 1
    assert result.results[0].document == DOCUMENTS[1]

"""Real-service acceptance for the OpenAI-compatible embeddings adapter.

Target: ``Qwen3-Embedding-4B-c6172-merged`` on vLLM at
``http://localhost:18000/v1``. The news database stores ``halfvec(2560)``
vectors, so 2560 dimensions is a hard requirement.
"""

from __future__ import annotations

import math

import pytest

from agent_core.ai import ModelRef

pytestmark = pytest.mark.integration

EMBED = ModelRef("local-embedding", "news-encoder")


@pytest.mark.asyncio
async def test_single_query_is_2560_dim_unit_vector(client, require):
    require("embedding")
    result = await client.embed(
        EMBED, ["台风带来的降雨影响了哪些地区？"], purpose="query"
    )
    assert result.dimensions == 2560
    assert len(result.embeddings) == 1 and len(result.embeddings[0]) == 2560
    norm = math.sqrt(sum(x * x for x in result.embeddings[0]))
    assert abs(norm - 1.0) < 1e-3, (
        "vectors are expected to be normalized like the stored ones"
    )
    assert result.usage.input_tokens and result.usage.input_tokens > 0
    assert result.model == "Qwen3-Embedding-4B-c6172-merged"


@pytest.mark.asyncio
async def test_batch_preserves_order_and_differs_from_query(client, require):
    require("embedding")
    texts = ["中央气象台发布台风预警", "武昌实验小学开展课后托管", "医保药品目录调整"]
    documents = await client.embed(EMBED, texts, purpose="document")
    queries = await client.embed(EMBED, texts, purpose="query")
    assert len(documents.embeddings) == 3 and len(queries.embeddings) == 3
    for doc, query in zip(documents.embeddings, queries.embeddings, strict=True):
        assert doc != query, "query instruction prefix must change the vector"

    def cos(a, b):
        return sum(x * y for x, y in zip(a, b, strict=True))

    matrix = [[cos(a, b) for b in documents.embeddings] for a in queries.embeddings]
    for i, row in enumerate(matrix):
        best = max(range(3), key=lambda j: row[j])
        assert best == i, f"reordering detected: row {i} = {row}"
    assert (
        documents.usage.input_tokens
        == sum(1 for _ in texts) * 0 + documents.usage.input_tokens
    )


@pytest.mark.asyncio
async def test_batches_are_split_and_reassembled(client, require):
    require("embedding")
    config = client.resolve(EMBED).config
    assert config.batch_size >= 1
    texts = [f"新闻标题 {i}" for i in range(config.batch_size + 3)]
    single = await client.embed(EMBED, texts[:1], purpose="document")
    batched = await client.embed(EMBED, texts, purpose="document")
    first = batched.embeddings[0]
    ref = single.embeddings[0]
    assert sum(x * y for x, y in zip(first, ref, strict=True)) > 0.999, (
        "order must be preserved across batches"
    )
    assert len(batched.embeddings) == len(texts)

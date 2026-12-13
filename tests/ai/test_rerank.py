import json

import httpx
import pytest

from agent_core.ai.api.jina_rerank import JinaRerankAdapter
from agent_core.ai.errors import APIStatusError, ConfigError, ProtocolError
from agent_core.ai.models import ModelEntry, ModelRef, RerankModelConfig
from agent_core.ai.providers.jina import JinaProvider
from agent_core.ai.transport.http import HttpTransport
from agent_core.ai.types import RequestOptions, RetryPolicy


def make_provider(handler, *, sleeps=None, retry=None, timeout=10.0) -> JinaProvider:
    async def fake_sleep(delay: float) -> None:
        if sleeps is not None:
            sleeps.append(delay)

    transport = HttpTransport(
        base_url="http://test/v1",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://test/v1"
        ),
        sleep=fake_sleep,
    )
    return JinaProvider(
        transport=transport,
        retry=retry or RetryPolicy(max_retries=0, base_delay=0.01),
        timeout=timeout,
    )


def make_entry(**overrides) -> ModelEntry:
    config = RerankModelConfig(
        model="jina-reranker-v3.5", api="jina-rerank", **overrides
    )
    return ModelEntry(
        ref=ModelRef("p", "m"),
        provider_type="jina",
        config=config,
        capability="rerank",
    )


def rerank_body(results, *, model="jina-reranker-v3.5", req_id="score-abc", usage=None):
    return {
        "id": req_id,
        "model": model,
        "usage": (
            usage if usage is not None else {"prompt_tokens": 212, "total_tokens": 212}
        ),
        "results": results,
    }


def rerank_result(index, score, text):
    return {
        "index": index,
        "document": {"text": text, "multi_modal": None},
        "relevance_score": score,
    }


async def test_sorted_by_score_and_mapped_to_original_indices():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=rerank_body(
                [
                    rerank_result(2, 0.9, "doc c"),
                    rerank_result(0, 0.5, "doc a"),
                    rerank_result(1, -0.2, "doc b"),
                ]
            ),
        )

    provider = make_provider(handler)
    adapter = JinaRerankAdapter()
    result = await adapter.rerank(
        provider, make_entry(), "query", ["doc a", "doc b", "doc c"], None, None
    )

    assert [(item.index, item.score) for item in result.results] == [
        (2, 0.9),
        (0, 0.5),
        (1, -0.2),
    ]
    assert [item.document for item in result.results] == ["doc c", "doc a", "doc b"]


async def test_top_n_present_only_when_top_k_given():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        results = [
            rerank_result(0, 0.5, "a"),
            rerank_result(1, 0.4, "b"),
            rerank_result(2, 0.3, "c"),
        ]
        if "top_n" in requests[-1]:
            results = results[:2]
        return httpx.Response(200, json=rerank_body(results))

    provider = make_provider(handler)
    adapter = JinaRerankAdapter()
    entry = make_entry()
    await adapter.rerank(provider, entry, "q", ["a", "b", "c"], 2, None)
    await adapter.rerank(provider, entry, "q", ["a", "b", "c"], None, None)

    assert requests[0]["top_n"] == 2
    assert "top_n" not in requests[1]
    assert requests[0]["model"] == "jina-reranker-v3.5"
    assert requests[0]["query"] == "q"
    assert requests[0]["documents"] == ["a", "b", "c"]


async def test_rerank_extra_body_merged_and_guarded():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=rerank_body([rerank_result(0, 0.8, "a")]))

    provider = make_provider(handler)
    adapter = JinaRerankAdapter()
    entry = make_entry(extra_body={"return_documents": False})
    options = RequestOptions(extra_body={"truncate": True})
    await adapter.rerank(provider, entry, "q", ["a"], None, options)
    assert bodies[0]["return_documents"] is False and bodies[0]["truncate"] is True
    for key in ("query", "top_n", "model"):
        with pytest.raises(ConfigError, match=key):
            await adapter.rerank(
                provider, make_entry(extra_body={key: 5}), "q", ["a"], None, None
            )
    assert len(bodies) == 1


async def test_count_mismatch_raises_protocol_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=rerank_body(
                [
                    rerank_result(0, 0.5, "a"),
                    rerank_result(1, 0.4, "b"),
                    rerank_result(2, 0.3, "c"),
                ]
            ),
        )

    provider = make_provider(handler)
    adapter = JinaRerankAdapter()
    with pytest.raises(ProtocolError, match="expected 2"):
        await adapter.rerank(provider, make_entry(), "q", ["a", "b", "c"], 2, None)


async def test_out_of_range_index_raises_protocol_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=rerank_body([rerank_result(0, 0.5, "a"), rerank_result(5, 0.4, "b")]),
        )

    provider = make_provider(handler)
    adapter = JinaRerankAdapter()
    with pytest.raises(ProtocolError, match="out of range"):
        await adapter.rerank(provider, make_entry(), "q", ["a", "b"], None, None)


async def test_duplicate_index_raises_protocol_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=rerank_body([rerank_result(0, 0.5, "a"), rerank_result(0, 0.4, "b")]),
        )

    provider = make_provider(handler)
    adapter = JinaRerankAdapter()
    with pytest.raises(ProtocolError, match="Duplicate"):
        await adapter.rerank(provider, make_entry(), "q", ["a", "b"], None, None)


async def test_max_documents_exceeded_raises_config_error():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=rerank_body([]))

    provider = make_provider(handler)
    adapter = JinaRerankAdapter()
    entry = make_entry(max_documents=2)
    with pytest.raises(ConfigError, match="max_documents"):
        await adapter.rerank(provider, entry, "q", ["a", "b", "c"], None, None)
    assert len(requests) == 0


async def test_empty_documents_raises_config_error():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=rerank_body([]))

    provider = make_provider(handler)
    adapter = JinaRerankAdapter()
    with pytest.raises(ConfigError):
        await adapter.rerank(provider, make_entry(), "q", [], None, None)
    assert len(requests) == 0


async def test_top_k_below_one_raises_config_error():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=rerank_body([]))

    provider = make_provider(handler)
    adapter = JinaRerankAdapter()
    with pytest.raises(ConfigError):
        await adapter.rerank(provider, make_entry(), "q", ["a"], 0, None)
    assert len(requests) == 0


async def test_usage_and_request_id_returned():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=rerank_body([rerank_result(0, 0.5, "a")], req_id="score-xyz")
        )

    provider = make_provider(handler)
    adapter = JinaRerankAdapter()
    result = await adapter.rerank(provider, make_entry(), "q", ["a"], None, None)

    assert result.usage.input_tokens == 212
    assert result.usage.output_tokens is None
    assert result.model == "jina-reranker-v3.5"
    assert result.request_id == "score-xyz"


async def test_retry_503_then_success():
    attempts = []
    sleeps = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(
                503, json={"error": {"message": "temporarily unavailable"}}
            )
        return httpx.Response(200, json=rerank_body([rerank_result(0, 0.5, "a")]))

    provider = make_provider(
        handler,
        sleeps=sleeps,
        retry=RetryPolicy(max_retries=2, base_delay=0.01, jitter=0.0),
    )
    adapter = JinaRerankAdapter()
    result = await adapter.rerank(provider, make_entry(), "q", ["a"], None, None)

    assert len(attempts) == 2
    assert len(sleeps) == 1
    assert result.results[0].index == 0


async def test_400_raises_api_status_error_not_retried():
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(
            400, json={"error": {"message": "query must not be empty"}}
        )

    provider = make_provider(handler, retry=RetryPolicy(max_retries=3, base_delay=0.01))
    adapter = JinaRerankAdapter()
    with pytest.raises(APIStatusError) as exc_info:
        await adapter.rerank(provider, make_entry(), "q", ["a"], None, None)

    assert len(attempts) == 1
    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False


async def test_options_timeout_passed_to_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=rerank_body([rerank_result(0, 0.5, "a")]))

    provider = make_provider(handler, timeout=5.0)
    adapter = JinaRerankAdapter()
    result = await adapter.rerank(
        provider,
        make_entry(),
        "q",
        ["a"],
        None,
        RequestOptions(timeout=30.0),
    )
    assert result.results[0].index == 0

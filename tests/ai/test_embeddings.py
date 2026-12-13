import json
from dataclasses import dataclass

import httpx
import openai
import pytest

from agent_core.ai.api.openai_embeddings import OpenAIEmbeddingsAdapter
from agent_core.ai.errors import (
    APIStatusError,
    APITimeoutError,
    ConfigError,
    ProtocolError,
)
from agent_core.ai.models import EmbeddingModelConfig, ModelEntry, ModelRef
from agent_core.ai.types import RequestOptions, RetryPolicy


@dataclass
class StubProvider:
    client: openai.AsyncOpenAI
    retry: RetryPolicy
    timeout: float

    async def close(self) -> None:
        await self.client.close()


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, delta: float) -> None:
        self.t += delta


def make_provider(handler, *, retry=None, timeout=10.0) -> StubProvider:
    client = openai.AsyncOpenAI(
        api_key="test",
        base_url="http://test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://test/v1"
        ),
    )
    return StubProvider(
        client=client,
        retry=retry or RetryPolicy(max_retries=0, base_delay=0.01),
        timeout=timeout,
    )


def make_entry(**overrides) -> ModelEntry:
    config = EmbeddingModelConfig(model="bge-m3", api="openai-embeddings", **overrides)
    return ModelEntry(
        ref=ModelRef("p", "m"),
        provider_type="openai-compatible",
        config=config,
        capability="embedding",
    )


def embedding_body(data, *, model="bge-m3", req_id="emb-1", usage=None):
    body = {"object": "list", "data": data, "model": model, "id": req_id}
    if usage is not _OMIT:
        body["usage"] = (
            usage
            if usage is not None
            else {
                "prompt_tokens": 10,
                "completion_tokens": 0,
                "total_tokens": 10,
            }
        )
    return body


class _Omit:
    pass


_OMIT = _Omit()


def vector_item(index, vector):
    return {"object": "embedding", "index": index, "embedding": vector}


async def test_single_request_body_and_result():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200, json=embedding_body([vector_item(0, [0.1, 0.2, 0.3])])
        )

    provider = make_provider(handler)
    adapter = OpenAIEmbeddingsAdapter()
    entry = make_entry(dimensions=3)
    result = await adapter.embed(provider, entry, ["hello"], "query", RequestOptions())

    assert len(requests) == 1
    body = requests[0]
    assert body["model"] == "bge-m3"
    assert body["input"] == ["hello"]
    assert "dimensions" not in body
    assert result.embeddings == [[0.1, 0.2, 0.3]]
    assert result.dimensions == 3
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 0
    assert result.model == "bge-m3"
    assert result.request_id == "emb-1"


async def test_standard_response_without_id():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": "bge-m3",
                "data": [vector_item(0, [0.1, 0.2])],
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            },
        )

    provider = make_provider(handler)
    result = await OpenAIEmbeddingsAdapter().embed(
        provider, make_entry(), ["hello"], "document", None
    )
    await provider.close()
    assert result.request_id is None
    assert result.embeddings == [[0.1, 0.2]]
    assert result.usage.input_tokens == 2


async def test_batched_requests_reassemble_by_index():
    requests = []
    vectors = {f"t{i}": [float(i), float(i) + 1.0] for i in range(5)}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        data = [
            vector_item(pos, vectors[text]) for pos, text in enumerate(body["input"])
        ]
        data.reverse()
        return httpx.Response(200, json=embedding_body(data))

    provider = make_provider(handler)
    adapter = OpenAIEmbeddingsAdapter()
    entry = make_entry(batch_size=2)
    result = await adapter.embed(
        provider, entry, [f"t{i}" for i in range(5)], "document", None
    )

    assert len(requests) == 3
    assert requests[0]["input"] == ["t0", "t1"]
    assert requests[1]["input"] == ["t2", "t3"]
    assert requests[2]["input"] == ["t4"]
    assert result.embeddings == [vectors[f"t{i}"] for i in range(5)]
    assert result.dimensions == 2


async def test_embedding_extra_body_merged_per_batch_and_guarded():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=embedding_body([vector_item(0, [0.5])]))

    provider = make_provider(handler)
    adapter = OpenAIEmbeddingsAdapter()
    entry = make_entry(batch_size=1, extra_body={"params": {"a": 1, "b": 2}})
    options = RequestOptions(extra_body={"params": {"b": 0}, "normalize": False})
    await adapter.embed(provider, entry, ["a", "b"], "query", options)
    assert len(bodies) == 2
    for body in bodies:
        assert body["params"] == {"a": 1, "b": 0}
        assert body["normalize"] is False
    assert entry.config.extra_body == {"params": {"a": 1, "b": 2}}
    with pytest.raises(ConfigError, match="input"):
        await adapter.embed(
            provider, entry, ["a"], "query", RequestOptions(extra_body={"input": []})
        )
    assert len(bodies) == 2
    await provider.close()


async def test_query_and_document_instruction_prefixes():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=embedding_body([vector_item(0, [0.0])]))

    provider = make_provider(handler)
    adapter = OpenAIEmbeddingsAdapter()
    entry = make_entry(
        query_instruction="Represent the query.\nQuery:",
        document_instruction="Represent the document.\n",
    )
    await adapter.embed(provider, entry, ["q text"], "query", None)
    await adapter.embed(provider, entry, ["d text"], "document", None)

    assert requests[0]["input"] == ["Represent the query.\nQuery:q text"]
    assert requests[1]["input"] == ["Represent the document.\nd text"]


async def test_dimension_mismatch_raises_protocol_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=embedding_body([vector_item(0, [0.1, 0.2])]))

    provider = make_provider(handler)
    adapter = OpenAIEmbeddingsAdapter()
    entry = make_entry(dimensions=2560)
    with pytest.raises(ProtocolError, match="does not match configured"):
        await adapter.embed(provider, entry, ["hello"], "query", None)


async def test_wrong_vector_count_raises_protocol_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=embedding_body([vector_item(0, [0.1])]))

    provider = make_provider(handler)
    adapter = OpenAIEmbeddingsAdapter()
    entry = make_entry(batch_size=2)
    with pytest.raises(ProtocolError, match="vectors for 2 inputs"):
        await adapter.embed(provider, entry, ["a", "b"], "query", None)


async def test_bad_indices_raise_protocol_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=embedding_body([vector_item(0, [0.1]), vector_item(0, [0.2])]),
        )

    provider = make_provider(handler)
    adapter = OpenAIEmbeddingsAdapter()
    entry = make_entry(batch_size=2)
    with pytest.raises(ProtocolError, match="indices"):
        await adapter.embed(provider, entry, ["a", "b"], "query", None)


async def test_usage_summed_across_batches():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        data = [vector_item(pos, [0.0]) for pos in range(len(body["input"]))]
        return httpx.Response(
            200,
            json=embedding_body(
                data,
                usage={"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
            ),
        )

    provider = make_provider(handler)
    adapter = OpenAIEmbeddingsAdapter()
    entry = make_entry(batch_size=1)
    result = await adapter.embed(provider, entry, ["a", "b"], "query", None)

    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 0


async def test_usage_stays_none_when_backend_reports_none():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=embedding_body([vector_item(0, [0.0])], usage=_OMIT)
        )

    provider = make_provider(handler)
    adapter = OpenAIEmbeddingsAdapter()
    result = await adapter.embed(provider, make_entry(), ["a"], "query", None)

    assert result.usage.input_tokens is None
    assert result.usage.output_tokens is None


async def test_retry_503_then_success():
    attempts = []
    sleeps = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(
                503, json={"error": {"message": "service unavailable"}}
            )
        return httpx.Response(200, json=embedding_body([vector_item(0, [0.5])]))

    provider = make_provider(
        handler, retry=RetryPolicy(max_retries=2, base_delay=0.01, jitter=0.0)
    )
    adapter = OpenAIEmbeddingsAdapter(sleep=fake_sleep, random_fn=lambda: 0.0)
    result = await adapter.embed(provider, make_entry(), ["a"], "query", None)

    assert len(attempts) == 2
    assert len(sleeps) == 1
    assert result.embeddings == [[0.5]]


async def test_400_raises_api_status_error_not_retried():
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(400, json={"error": {"message": "input too long"}})

    provider = make_provider(handler, retry=RetryPolicy(max_retries=3, base_delay=0.01))
    adapter = OpenAIEmbeddingsAdapter(random_fn=lambda: 0.0)
    with pytest.raises(APIStatusError) as exc_info:
        await adapter.embed(provider, make_entry(), ["a"], "query", None)

    assert len(attempts) == 1
    assert exc_info.value.status_code == 400
    assert exc_info.value.retryable is False


async def test_timeout_budget_raises_api_timeout_error():
    clock = FakeClock()
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        clock.advance(1.5)
        return httpx.Response(200, json=embedding_body([vector_item(0, [0.1])]))

    provider = make_provider(handler, timeout=10.0)
    adapter = OpenAIEmbeddingsAdapter(now=clock)
    entry = make_entry(batch_size=1)
    with pytest.raises(APITimeoutError):
        await adapter.embed(
            provider, entry, ["a", "b"], "query", RequestOptions(timeout=1.0)
        )

    assert len(requests) == 1


async def test_empty_instruction_raises_config_error():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=embedding_body([vector_item(0, [0.1])]))

    provider = make_provider(handler)
    adapter = OpenAIEmbeddingsAdapter()
    entry = make_entry(query_instruction="")
    with pytest.raises(ConfigError):
        await adapter.embed(provider, entry, ["a"], "query", None)
    assert len(requests) == 0


async def test_unknown_purpose_raises_config_error():
    provider = make_provider(lambda request: httpx.Response(200, json={}))
    adapter = OpenAIEmbeddingsAdapter()
    with pytest.raises(ConfigError):
        await adapter.embed(provider, make_entry(), ["a"], "passage", None)  # type: ignore[arg-type]

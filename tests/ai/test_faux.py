"""Offline tests for the faux provider and its adapters."""

import asyncio

import pytest

from agent_core.ai import AIClient
from agent_core.ai.errors import (
    CapabilityError,
    ConfigError,
    ProtocolError,
    RateLimitError,
    ServerError,
)
from agent_core.ai.events import (
    StreamDone,
    StreamError,
    StreamStart,
)
from agent_core.ai.models import ModelCatalog, ModelRef
from agent_core.ai.providers.faux import (
    FauxChatScript,
    FauxDecisionScript,
    FauxEmbeddingScript,
    FauxProvider,
    FauxRerankScript,
)
from agent_core.ai.types import (
    BoolAnswer,
    BoolQuestion,
    Context,
    RequestOptions,
    RetryPolicy,
    ToolResultMessage,
    UserMessage,
)

CATALOG = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {
                "chat": {"model": "faux-chat-1", "api": "faux-chat"},
                "embed": {
                    "model": "faux-embed-1",
                    "api": "faux-embedding",
                    "query_instruction": "Query: ",
                    "document_instruction": "Doc: ",
                },
                "rerank": {"model": "faux-rerank-1", "api": "faux-rerank"},
                "decide": {"model": "faux-decide-1", "api": "faux-decision"},
            },
        }
    }
}

CHAT = ModelRef("faux", "chat")
EMBED = ModelRef("faux", "embed")
RERANK = ModelRef("faux", "rerank")
DECIDE = ModelRef("faux", "decide")


async def _no_sleep(_seconds: float) -> None:
    """Sleep stand-in that returns immediately."""


def make_client(scripts=None, *, catalog=None, **provider_kwargs):
    catalog = catalog if catalog is not None else ModelCatalog.from_dict(CATALOG)
    provider = FauxProvider(scripts=scripts or {}, sleep=_no_sleep, **provider_kwargs)
    return AIClient(catalog, providers={"faux": provider}), provider


def event_kinds(events):
    return [type(event).__name__ for event in events]


def chunk_count(text, size=4):
    return (len(text) + size - 1) // size


async def test_chat_event_order_with_thinking_and_tool_calls():
    script = FauxChatScript(
        text="hello world",
        thinking="hmm",
        tool_calls=[
            {"name": "search", "arguments": {"q": "kv"}},
            {"name": "calc", "arguments": '{"a": 1}', "id": "call-2"},
        ],
    )
    client, _ = make_client({"chat": script})
    events = [
        e async for e in client.stream(CHAT, Context(messages=[UserMessage("hi")]))
    ]
    expected = (
        ["StreamStart"]
        + ["ThinkingStart"]
        + ["ThinkingDelta"] * chunk_count("hmm")
        + ["ThinkingEnd"]
        + ["TextStart"]
        + ["TextDelta"] * chunk_count("hello world")
        + ["TextEnd"]
        + ["ToolCallStart"]
        + ["ToolCallDelta"] * chunk_count('{"q": "kv"}')
        + ["ToolCallEnd"]
        + ["ToolCallStart"]
        + ["ToolCallDelta"] * chunk_count('{"a": 1}')
        + ["ToolCallEnd"]
        + ["StreamDone"]
    )
    assert event_kinds(events) == expected
    done = events[-1]
    assert isinstance(done, StreamDone)
    message = done.message
    assert message.content == "hello world"
    assert message.thinking == "hmm"
    assert message.stop_reason == "tool_calls"
    assert len(message.tool_calls) == 2
    first, second = message.tool_calls
    assert first.name == "search"
    assert first.id == "faux-call-0"
    assert first.arguments == {"q": "kv"}
    assert first.parse_error is None
    assert second.name == "calc"
    assert second.id == "call-2"
    assert second.arguments == {"a": 1}
    assert message.usage is not None
    assert message.usage.output_tokens == len("hello world") // 4 + 1


async def test_string_arguments_are_parsed_or_report_as_parse_error():
    script = FauxChatScript(
        text="x",
        tool_calls=[
            {"name": "bad", "arguments": "not json{"},
            {"name": "good", "arguments": '{"k": [1, 2]}'},
        ],
    )
    client, _ = make_client({"chat": script})
    events = [e async for e in client.stream(CHAT, Context())]
    done = events[-1]
    assert isinstance(done, StreamDone)
    bad, good = done.message.tool_calls
    assert bad.parse_error is not None
    assert bad.arguments == {}
    assert bad.raw_arguments == "not json{"
    assert good.parse_error is None
    assert good.arguments == {"k": [1, 2]}


async def test_fail_before_output_retries_until_success():
    fail = RateLimitError("slow down")
    scripts = {
        "chat": [
            FauxChatScript(fail_before_output=fail),
            FauxChatScript(text="ok"),
        ]
    }
    client, provider = make_client(
        scripts, retry=RetryPolicy(max_retries=2, base_delay=0.001, jitter=0)
    )
    events = [e async for e in client.stream(CHAT, Context())]
    assert sum(isinstance(e, StreamStart) for e in events) == 1
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.message.content == "ok"
    assert done.attempts == 2
    assert provider.requests == 2


async def test_fail_after_output_is_not_retried():
    script = FauxChatScript(
        text="partial output", fail_after_output=ServerError("boom")
    )
    client, provider = make_client(
        {"chat": script}, retry=RetryPolicy(max_retries=3, base_delay=0.001, jitter=0)
    )
    events = [e async for e in client.stream(CHAT, Context())]
    error_event = events[-1]
    assert isinstance(error_event, StreamError)
    assert error_event.attempts == 1
    assert provider.requests == 1
    assert error_event.error.partial_message is not None
    assert error_event.error.partial_message.content == "partial output"


async def test_non_retryable_failure_ends_immediately():
    script = FauxChatScript(fail_before_output=ProtocolError("bad backend"))
    client, provider = make_client(
        {"chat": script}, retry=RetryPolicy(max_retries=3, base_delay=0.001, jitter=0)
    )
    events = [e async for e in client.stream(CHAT, Context())]
    assert len(events) == 1
    error_event = events[0]
    assert isinstance(error_event, StreamError)
    assert error_event.attempts == 1
    assert provider.requests == 1


async def test_hang_after_cancellation_propagates():
    script = FauxChatScript(text="abcdefghij", chunk_size=2, hang_after=2)
    client, provider = make_client({"chat": script})
    events = []

    async def consume():
        async for event in client.stream(CHAT, Context()):
            events.append(event)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert event_kinds(events) == [
        "StreamStart",
        "TextStart",
        "TextDelta",
        "TextDelta",
    ]
    provider.release()


async def test_wrong_script_kind_raises_config_error():
    client, _ = make_client({"chat": FauxEmbeddingScript()})
    with pytest.raises(ConfigError, match="FauxEmbeddingScript"):
        async for _ in client.stream(CHAT, Context()):
            pass


async def test_missing_script_raises_config_error():
    client, _ = make_client({})
    with pytest.raises(ConfigError, match="no faux script"):
        async for _ in client.stream(CHAT, Context()):
            pass


async def test_invalid_history_raises_config_error():
    client, _ = make_client({"chat": FauxChatScript(text="x")})
    context = Context(
        messages=[ToolResultMessage(tool_call_id="missing", tool_name="t", content="r")]
    )
    with pytest.raises(ConfigError):
        client.stream(CHAT, context)


async def test_non_chat_extensions_are_recorded_without_consuming_invalid_calls():
    client, provider = make_client(
        {
            "embed": FauxEmbeddingScript(dimensions=4),
            "rerank": FauxRerankScript(),
            "decide": FauxDecisionScript(
                answers={"q": BoolAnswer(probability=0.6, confidence=0.8)}
            ),
        }
    )
    with pytest.raises(ConfigError, match="model"):
        await client.embed(
            EMBED, ["a"], options=RequestOptions(extra_body={"model": "wrong"})
        )
    options = RequestOptions(extra_body={"test": {"value": 0}})
    await client.embed(EMBED, ["a"], options=options)
    await client.rerank(RERANK, "q", ["a"], options=options)
    await client.decide(DECIDE, "a", {"q": BoolQuestion("yes?")}, options=options)
    assert [call["extra_body"] for call in provider.calls] == [options.extra_body] * 3


async def test_embedding_order_determinism_and_instruction_prefixes():
    client, provider = make_client({"embed": FauxEmbeddingScript(dimensions=4)})
    result = await client.embed(EMBED, ["a", "b"], purpose="document")
    assert len(result.embeddings) == 2
    assert all(len(vec) == 4 for vec in result.embeddings)
    assert result.embeddings[0] != result.embeddings[1]
    assert result.request_id == "faux-embed"

    again = await client.embed(EMBED, ["a"], purpose="document")
    assert again.embeddings[0] == result.embeddings[0]

    query = await client.embed(EMBED, ["a"], purpose="query")
    assert query.embeddings[0] != result.embeddings[0]
    assert provider.calls[0]["texts"] == ["a", "b"]


async def test_embedding_dimension_mismatch_raises_protocol_error():
    catalog = ModelCatalog.from_dict(
        {
            "providers": {
                "faux": {
                    "type": "faux",
                    "models": {
                        "embed": {
                            "model": "faux-embed-1",
                            "api": "faux-embedding",
                            "dimensions": 5,
                        }
                    },
                }
            }
        }
    )
    client, _ = make_client(
        {"embed": FauxEmbeddingScript(dimensions=3)}, catalog=catalog
    )
    with pytest.raises(ProtocolError):
        await client.embed(EMBED, ["a"], purpose="query")


async def test_rerank_sorting_top_k_and_limits():
    client, _ = make_client({"rerank": FauxRerankScript(scores=[0.1, 0.9, 0.5])})
    result = await client.rerank(RERANK, "q", ["d1", "d2", "d3"])
    assert [(item.index, item.score) for item in result.results] == [
        (1, 0.9),
        (2, 0.5),
        (0, 0.1),
    ]
    assert result.results[0].document == "d2"

    truncated = await client.rerank(RERANK, "q", ["d1", "d2", "d3"], top_k=2)
    assert len(truncated.results) == 2
    assert truncated.results[0].index == 1


async def test_rerank_default_scores_follow_position():
    client, _ = make_client({"rerank": FauxRerankScript()})
    result = await client.rerank(RERANK, "q", ["a", "b", "c"])
    assert [item.index for item in result.results] == [0, 1, 2]
    assert [item.score for item in result.results] == [0.0, -1.0, -2.0]


async def test_rerank_invalid_scores_and_limits_raise():
    client, _ = make_client({"rerank": FauxRerankScript(scores=[0.5])})
    with pytest.raises(ProtocolError):
        await client.rerank(RERANK, "q", ["a", "b"])

    with pytest.raises(ConfigError):
        await client.rerank(RERANK, "q", [])

    catalog = ModelCatalog.from_dict(
        {
            "providers": {
                "faux": {
                    "type": "faux",
                    "models": {
                        "rerank": {
                            "model": "faux-rerank-1",
                            "api": "faux-rerank",
                            "max_documents": 2,
                        }
                    },
                }
            }
        }
    )
    limited, _ = make_client({"rerank": FauxRerankScript()}, catalog=catalog)
    with pytest.raises(ConfigError, match="at most"):
        await limited.rerank(RERANK, "q", ["a", "b", "c"])


async def test_decision_missing_answer_raises_protocol_error():
    script = FauxDecisionScript(
        answers={"q1": BoolAnswer(probability=0.9, confidence=0.8)},
        omit=frozenset({"q2"}),
    )
    client, _ = make_client({"decide": script})
    questions = {"q1": BoolQuestion("yes?"), "q2": BoolQuestion("no?")}
    with pytest.raises(ProtocolError, match="missing answer"):
        await client.decide(DECIDE, "state", questions)


async def test_decision_happy_path_and_instructions_unsupported():
    script = FauxDecisionScript(
        answers={"q1": BoolAnswer(probability=0.9, confidence=0.8)},
        diagnostics={"q1": {"mass": 0.9}},
    )
    client, provider = make_client({"decide": script})
    questions = {"q1": BoolQuestion("yes?")}
    result = await client.decide(DECIDE, "state", questions)
    assert set(result.answers) == {"q1"}
    assert result.diagnostics == {"q1": {"mass": 0.9}}
    assert result.request_id == "faux-decision"
    assert provider.calls[0]["questions"] == questions

    catalog = ModelCatalog.from_dict(
        {
            "providers": {
                "faux": {
                    "type": "faux",
                    "models": {
                        "decide": {
                            "model": "faux-decide-1",
                            "api": "faux-decision",
                            "supports_instructions": False,
                        }
                    },
                }
            }
        }
    )
    fixed, _ = make_client({"decide": script}, catalog=catalog)
    with pytest.raises(ConfigError, match="instructions"):
        await fixed.decide(DECIDE, "state", questions, instructions="be nice")

    with pytest.raises(ConfigError):
        await fixed.decide(DECIDE, "state", {})


async def test_decision_request_id_echoed():
    script = FauxDecisionScript(
        answers={"q1": BoolAnswer(probability=0.5, confidence=0.5)}
    )
    client, _ = make_client({"decide": script})
    result = await client.decide(
        DECIDE,
        "state",
        {"q1": BoolQuestion("yes?")},
        options=RequestOptions(request_id="abc"),
    )
    assert result.request_id == "decision-abc"


async def test_provider_close_is_idempotent():
    _, provider = make_client({"chat": FauxChatScript(text="x")})
    await provider.close()
    assert provider.closed
    await provider.close()
    assert provider.closed


async def test_capability_mismatch_raises_before_any_call():
    client, provider = make_client({"chat": FauxChatScript(text="x")})
    with pytest.raises(CapabilityError):
        await client.complete(EMBED, Context())
    assert provider.requests == 0

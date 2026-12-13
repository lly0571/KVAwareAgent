"""Offline tests for AIClient against the faux provider."""

import asyncio

import pytest

from agent_core.ai import AIClient
from agent_core.ai.errors import CapabilityError, ConfigError
from agent_core.ai.events import StreamDone, StreamError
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
    UserMessage,
)

CATALOG = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {
                "chat": {
                    "model": "faux-chat-1",
                    "api": "faux-chat",
                    "profile": "qwen-thinking-toggle",
                    "reasoning": {"supported": ["on", "off"], "default": "off"},
                },
                "chat2": {"model": "faux-chat-2", "api": "faux-chat"},
                "embed": {"model": "faux-embed-1", "api": "faux-embedding"},
                "rerank": {"model": "faux-rerank-1", "api": "faux-rerank"},
                "decide": {"model": "faux-decide-1", "api": "faux-decision"},
            },
        }
    }
}

CHAT = ModelRef("faux", "chat")
CHAT2 = ModelRef("faux", "chat2")
EMBED = ModelRef("faux", "embed")
RERANK = ModelRef("faux", "rerank")
DECIDE = ModelRef("faux", "decide")


async def _no_sleep(_seconds: float) -> None:
    """Sleep stand-in that returns immediately."""


def make_client(scripts=None, **provider_kwargs):
    catalog = ModelCatalog.from_dict(CATALOG)
    provider = FauxProvider(scripts=scripts or {}, sleep=_no_sleep, **provider_kwargs)
    return AIClient(catalog, providers={"faux": provider}), provider


async def test_complete_returns_assistant_message():
    client, provider = make_client({"chat": FauxChatScript(text="hi there")})
    message = await client.complete(CHAT, Context(messages=[UserMessage("hello")]))
    assert message.content == "hi there"
    assert message.stop_reason == "stop"
    assert message.usage is not None
    assert provider.calls[0]["kind"] == "chat"


async def test_stream_yields_exactly_one_terminal_event():
    client, _ = make_client({"chat": FauxChatScript(text="ok")})
    events = [e async for e in client.stream(CHAT, Context())]
    terminals = [e for e in events if isinstance(e, (StreamDone, StreamError))]
    assert len(terminals) == 1
    assert isinstance(terminals[0], StreamDone)


def test_stream_unknown_ref_raises_at_call_time():
    client, _ = make_client({"chat": FauxChatScript(text="ok")})
    with pytest.raises(ConfigError):
        client.stream(ModelRef("faux", "nope"), Context())


def test_bind_is_callable_as_stream_fn():
    client, _ = make_client({"chat": FauxChatScript(text="ok")})
    bound = client.bind(CHAT)
    iterator = bound(Context(), RequestOptions())
    assert hasattr(iterator, "__aiter__")
    assert hasattr(iterator, "__anext__")


async def test_bind_stream_consumes():
    client, _ = make_client({"chat": FauxChatScript(text="bound")})
    bound = client.bind(CHAT)
    events = [e async for e in bound(Context())]
    assert isinstance(events[-1], StreamDone)
    assert events[-1].message.content == "bound"


async def test_embed_empty_texts_returns_without_call():
    client, provider = make_client({"embed": FauxEmbeddingScript()})
    result = await client.embed(EMBED, [], purpose="query")
    assert result.embeddings == []
    assert provider.calls == []
    assert provider.requests == 0


async def test_rerank_routes_to_faux_adapter():
    client, provider = make_client({"rerank": FauxRerankScript(scores=[0.2, 0.8])})
    result = await client.rerank(RERANK, "q", ["a", "b"])
    assert result.results[0].index == 1
    assert provider.calls[0]["kind"] == "rerank"
    assert provider.calls[0]["query"] == "q"


async def test_decide_routes_to_faux_adapter():
    script = FauxDecisionScript(
        answers={"q1": BoolAnswer(probability=0.7, confidence=0.6)}
    )
    client, provider = make_client({"decide": script})
    result = await client.decide(DECIDE, "state", {"q1": BoolQuestion("yes?")})
    answer = result.answers["q1"]
    assert isinstance(answer, BoolAnswer)
    assert answer.probability == 0.7
    assert provider.calls[0]["kind"] == "decision"


async def test_require_capability_mismatch_raises_before_call():
    client, provider = make_client({"chat": FauxChatScript(text="x")})
    with pytest.raises(CapabilityError):
        await client.complete(EMBED, Context())
    assert provider.requests == 0
    assert provider.calls == []


async def test_close_closes_injected_providers_and_is_idempotent():
    client, provider = make_client({"chat": FauxChatScript(text="x")})
    await client.close()
    assert provider.closed
    await client.close()
    assert provider.closed


async def test_async_context_manager_closes():
    provider = FauxProvider(scripts={"chat": FauxChatScript(text="x")})
    async with AIClient(
        ModelCatalog.from_dict(CATALOG), providers={"faux": provider}
    ) as client:
        message = await client.complete(CHAT, Context())
        assert message.content == "x"
    assert provider.closed


async def test_concurrent_overrides_do_not_pollute_configuration():
    client, provider = make_client(
        {"chat": FauxChatScript(text="a"), "chat2": FauxChatScript(text="b")}
    )
    entry1 = client.catalog.resolve(CHAT)
    entry2 = client.catalog.resolve(CHAT2)
    before1 = entry1.config.model_dump()
    before2 = entry2.config.model_dump()

    async def call(index: int):
        if index % 2 == 0:
            options = RequestOptions(temperature=0.5, reasoning="on")
            return await client.complete(CHAT, Context(), options=options)
        options = RequestOptions(temperature=0.25)
        return await client.complete(CHAT2, Context(), options=options)

    results = await asyncio.gather(*(call(i) for i in range(8)))
    assert len(results) == 8
    assert len(provider.calls) == 8
    for call_record in provider.calls:
        options = call_record["options"]
        if call_record["model_id"] == "chat":
            assert options.temperature == 0.5
            assert options.reasoning == "on"
        else:
            assert options.temperature == 0.25
            assert options.reasoning is None
    assert entry1.config.model_dump() == before1
    assert entry2.config.model_dump() == before2


def test_provider_built_lazily_from_catalog_and_cached():
    client = AIClient(ModelCatalog.from_dict(CATALOG))
    first = client.provider("faux")
    second = client.provider("faux")
    assert isinstance(first, FauxProvider)
    assert first is second


async def test_stream_once_disables_retry():
    from agent_core.ai.errors import RateLimitError
    from agent_core.ai.events import StreamError
    from agent_core.ai.types import RetryPolicy

    faux = FauxProvider(
        scripts={
            "chat": [
                FauxChatScript(fail_before_output=RateLimitError("busy")),
                FauxChatScript(text="never reached"),
            ]
        },
        retry=RetryPolicy(max_retries=2, base_delay=0.01, jitter=0.0),
    )
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": faux})
    events = [
        event
        async for event in client.stream_once(
            ModelRef("faux", "chat"),
            Context(messages=[UserMessage("hi")]),
        )
    ]
    assert len(events) == 1
    assert isinstance(events[0], StreamError)
    assert events[0].attempts == 1
    assert faux.requests == 1

"""Turn hash observer over the real agent loop: records, predictions, safety."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any

import pytest

from agent_core.agent import AgentTool, RunStopReason, agent_loop
from agent_core.agent.context.estimation import HeuristicTokenEstimator
from agent_core.agent.context.types import PreparedContext
from agent_core.agent.types import ContinueReason
from agent_core.ai import (
    AIClient,
    AssistantMessage,
    Context,
    ImageContent,
    ModelCatalog,
    ModelRef,
    RequestOptions,
    TextContent,
    ToolCall,
    ToolDefinition,
    Usage,
    UserMessage,
)
from agent_core.ai.api.openai_completions import build_request_body
from agent_core.ai.errors import ContextOverflowError, ProtocolError
from agent_core.ai.events import StreamDone, StreamError, StreamStart
from agent_core.ai.models import ChatModelConfig, ReasoningConfig
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider
from kvagent.router import (
    ESTIMATE_SOURCE,
    IMAGES_SKIPPED,
    USAGE_SOURCE,
    NodePrefixIndex,
    TurnHashObserver,
    TurnObservation,
    compute_root_hash,
    compute_turn_hash,
)
from tests.router.test_chain import png_bytes
from tests.router.test_index import make_index

CATALOG = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {"chat": {"model": "faux-chat-1", "api": "faux-chat"}},
        }
    }
}
CHAT = ModelRef("faux", "chat")
ROOT = compute_root_hash(prefix_hash="p" * 64, namespace="ns")
TOOL_SCHEMA = {
    "type": "object",
    "properties": {"path": {"type": "string"}},
    "required": ["path"],
}


async def _no_sleep(_seconds: float) -> None:
    pass


def make_client(scripts: list[FauxChatScript]):
    provider = FauxProvider(scripts={"chat": scripts}, sleep=_no_sleep)
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    return client, provider


def read_tool() -> AgentTool:
    async def execute(arguments: dict[str, Any]) -> str:
        return f"content of {arguments['path']}"

    return AgentTool(
        definition=ToolDefinition(
            name="read", description="Read a file.", parameters=TOOL_SCHEMA
        ),
        execute=execute,
    )


def read_call(call_id: str, path: str) -> ToolCall:
    return ToolCall(
        id=call_id,
        name="read",
        raw_arguments=f'{{"path":"{path}"}}',
        arguments={"path": path},
    )


def make_observer(
    index: NodePrefixIndex | None = None, *, node_id: str = "gpu-0", **kwargs: Any
):
    index = index if index is not None else NodePrefixIndex()
    emitted: list[TurnObservation] = []
    observer = TurnHashObserver(
        index=index,
        node_id=node_id,
        root_hash=ROOT,
        isolation="ns",
        profile=None,
        inline_tool_images=False,
        sink=kwargs.pop("sink", emitted.append),
        **kwargs,
    )
    return observer, index, emitted


def scripted_stream(responses: list[AssistantMessage], *, failing: int | None = None):
    """Return a stream_fn yielding scripted responses, one per call.

    The zero-based request ``failing`` raises before any output instead.
    """
    calls: list[Context] = []

    def stream_fn(context: Context, options: Any) -> AsyncIterator[Any]:
        calls.append(context)
        response = responses[min(len(calls) - 1, len(responses) - 1)]

        async def gen() -> AsyncIterator[Any]:
            if len(calls) - 1 == failing:
                yield StreamStart("attempt")
                raise RuntimeError("boom")
            yield StreamStart("attempt")
            yield StreamDone("attempt", response)

        return gen()

    return stream_fn, calls


def capture(events: list[Any]):
    async def on_event(event: Any) -> None:
        events.append(type(event).__name__)

    return on_event


def batch(*calls: ToolCall) -> AssistantMessage:
    return AssistantMessage(tool_calls=list(calls), stop_reason="tool_calls")


async def run(stream_fn: Any, question: str = "find the room", **kwargs: Any):
    events: list[Any] = []
    result = await agent_loop(
        [UserMessage(question)],
        stream_fn=stream_fn,
        tools=[read_tool()],
        system="sys",
        on_event=capture(events),
        **kwargs,
    )
    return result, events


TOOL_SCRIPTS = [
    FauxChatScript(
        tool_calls=[
            {"name": "read", "arguments": {"path": "notes.txt"}, "id": "c1"},
            {"name": "read", "arguments": {"path": "rooms.txt"}, "id": "c2"},
        ]
    ),
    FauxChatScript(text="Room A"),
]


async def test_continuation_turn_matches_the_previous_input_boundary():
    client, _ = make_client(TOOL_SCRIPTS)
    observer, index, _ = make_observer()
    result, _ = await run(observer.wrap(client.bind(CHAT)))

    assert result.stop_reason is RunStopReason.COMPLETED
    first, second = observer.observations
    # Turn 1 is a cold start: nothing indexed, nothing predicted.
    assert first.match_depth == -1 and first.logical_shared_tokens == 0
    assert first.recorded and len(first.chain) == 2
    # Turn 2 carries the first request as its history.
    assert second.chain[:2] == first.chain
    assert len(second.chain) == 3
    assert second.match_depth == 1
    assert second.logical_shared_tokens == first.input_tokens
    assert second.expected_cached_tokens is None
    assert second.recorded
    assert len(index) == 3  # H0 plus both successful inputs


async def test_reported_usage_wins_over_the_estimate_and_keeps_zero():
    reported = Usage(input_tokens=900, output_tokens=5, cache_read_tokens=0)
    observer, index, _ = make_observer()
    client, _ = make_client([FauxChatScript(text="done", usage=reported)])
    await run(observer.wrap(client.bind(CHAT)))

    (observation,) = observer.observations
    assert observation.input_tokens == 900
    assert observation.cache_read_tokens == 0
    match = index.query("gpu-0", observation.chain)
    assert match is not None
    assert match.record.estimate_source == USAGE_SOURCE
    assert match.record.cumulative_input_tokens == 900


async def test_missing_usage_falls_back_to_the_estimate():
    response = AssistantMessage(content="done", stop_reason="stop", usage=None)
    stream_fn, _ = scripted_stream([response])
    observer, index, _ = make_observer()
    await run(observer.wrap(stream_fn))

    (observation,) = observer.observations
    assert observation.input_tokens is None
    assert observation.cache_read_tokens is None
    assert observation.logical_shared_tokens == 0
    match = index.query("gpu-0", observation.chain)
    assert match is not None
    assert match.record.estimate_source == ESTIMATE_SOURCE
    assert match.record.cumulative_input_tokens == observation.estimated_input_tokens


async def test_a_later_request_reuses_an_estimate_record():
    response = AssistantMessage(content="done", stop_reason="stop", usage=None)
    stream_fn, _ = scripted_stream([response])
    observer, _, _ = make_observer()
    await run(observer.wrap(stream_fn))
    await run(observer.wrap(stream_fn))

    first, second = observer.observations
    assert second.chain == first.chain and second.match_depth == 1
    assert second.match_source == ESTIMATE_SOURCE
    assert second.logical_shared_tokens == first.estimated_input_tokens
    # Shared tokens never exceed the current input estimate.
    estimate = second.estimated_input_tokens
    assert estimate is not None and second.logical_shared_tokens <= estimate


async def test_failed_request_adds_no_record():
    response = AssistantMessage(content="done", stop_reason="stop")
    stream_fn, _ = scripted_stream([response], failing=0)
    observer, index, emitted = make_observer()
    result, _ = await run(observer.wrap(stream_fn))

    assert result.stop_reason is RunStopReason.ERROR
    (observation,) = observer.observations
    assert not observation.recorded and observation.cache_read_tokens is None
    assert len(index) == 0
    assert emitted == [observation]


async def test_cancelled_request_adds_no_record():
    client, provider = make_client([FauxChatScript(text="never", hang_after=0)])
    observer, index, _ = make_observer()
    task = asyncio.create_task(run(observer.wrap(client.bind(CHAT))))
    for _ in range(100):
        if provider.calls:
            break
        await asyncio.sleep(0.01)
    assert provider.calls
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    (observation,) = observer.observations
    assert not observation.recorded
    assert len(index) == 0


async def test_overflow_retry_records_only_the_successful_projection():
    answer = AssistantMessage(content="done", stop_reason="stop")

    async def transform(context: Context, *, turn: int, continue_reason: Any):
        if continue_reason is ContinueReason.CONTEXT_RECOVERY:
            return PreparedContext(messages=[UserMessage("compacted")])
        return PreparedContext(messages=list(context.messages))

    def stream_fn(context: Context, options: Any) -> AsyncIterator[Any]:
        async def gen() -> AsyncIterator[Any]:
            if context.messages[0].content != "compacted":
                raise ContextOverflowError("too long")
            yield StreamDone("attempt", answer)

        return gen()

    observer, index, _ = make_observer()
    result, _ = await run(observer.wrap(stream_fn), transform_context=transform)

    assert result.stop_reason is RunStopReason.COMPLETED
    rejected, accepted = observer.observations
    assert not rejected.recorded and accepted.recorded
    assert len(index) == 2
    assert index.query("gpu-0", accepted.chain) is not None
    assert accepted.match_depth == -1
    # Only the static root is shared after the successful recovery.
    match = index.query("gpu-0", rejected.chain)
    assert match is not None and match.depth == 0


async def test_images_skip_matching_but_keep_the_request_running():
    image = ImageContent(data=png_bytes(), mime_type="image/png", width=1, height=1)
    response = AssistantMessage(content="a dot", stop_reason="stop")
    stream_fn, calls = scripted_stream([response])
    observer, index, _ = make_observer()
    question = UserMessage((TextContent(text="look"), image))
    result = await agent_loop(
        [question], stream_fn=observer.wrap(stream_fn), tools=[read_tool()]
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    (observation,) = observer.observations
    assert observation.skipped == IMAGES_SKIPPED
    assert observation.chain == () and not observation.recorded
    assert len(index) == 0
    assert calls[0].messages == [question]


async def test_cross_run_shared_index_matches_another_sessions_input():
    response = AssistantMessage(content="done", stop_reason="stop")
    stream_fn, _ = scripted_stream([response])
    observer, index, _ = make_observer()
    await run(observer.wrap(stream_fn), question="same opening")

    other, _, _ = make_observer(index)
    stream_fn, _ = scripted_stream([response])
    await run(other.wrap(stream_fn), question="same opening")

    (first,) = observer.observations
    (second,) = other.observations
    assert second.chain == first.chain and second.match_depth == 1
    assert second.logical_shared_tokens == first.estimated_input_tokens
    assert len(index) == 2


async def test_records_stay_on_their_node():
    response = AssistantMessage(content="done", stop_reason="stop")
    stream_fn, _ = scripted_stream([response])
    observer, index, _ = make_observer()
    await run(observer.wrap(stream_fn))

    other, _, _ = make_observer(index, node_id="gpu-1")
    stream_fn, _ = scripted_stream([response])
    await run(other.wrap(stream_fn))

    (observation,) = other.observations
    assert observation.match_depth == -1 and observation.logical_shared_tokens == 0


async def test_observation_leaves_requests_and_results_unchanged():
    client, plain_provider = make_client(TOOL_SCRIPTS)
    plain_result, plain_events = await run(client.bind(CHAT))

    client, observed_provider = make_client(TOOL_SCRIPTS)
    observer, _, _ = make_observer()
    observed_result, observed_events = await run(observer.wrap(client.bind(CHAT)))

    # Reported durations are wall-clock and differ between runs.
    def stable(value: Any) -> Any:
        if isinstance(value, Usage):
            return replace(value, duration_ms=0.0)
        if isinstance(value, dict):
            return {key: stable(item) for key, item in value.items()}
        if isinstance(value, list):
            return [stable(item) for item in value]
        if isinstance(value, tuple):
            return tuple(stable(item) for item in value)
        if hasattr(value, "__dataclass_fields__"):
            fields = {
                name: stable(getattr(value, name))
                for name in value.__dataclass_fields__
            }
            return replace(value, **fields)
        return value

    assert stable(observed_result.new_messages) == stable(plain_result.new_messages)
    assert observed_result.stop_reason is plain_result.stop_reason
    assert observed_events == plain_events
    assert stable(observed_provider.calls) == stable(plain_provider.calls)


def test_observation_dict_omits_the_candidate_chain():
    observation = TurnObservation(
        sequence=3,
        chain=("h0", "h1", "h2"),
        match_depth=1,
        match_source=USAGE_SOURCE,
        estimated_input_tokens=40,
        logical_shared_tokens=30,
        cache_read_tokens=None,
    )
    payload = observation.to_dict()
    assert payload["node_hash"] == "h2"
    assert payload["match_hash"] == "h1"
    assert payload["chain_depth"] == 2
    assert payload["match_source"] == USAGE_SOURCE
    assert "chain" not in payload
    assert TurnObservation(sequence=0).to_dict()["chain_depth"] == -1


async def test_truncated_stream_does_not_register_even_the_root():
    async def truncated(context, options):
        yield StreamStart("attempt")

    observer, index, emitted = make_observer()
    result, _ = await run(observer.wrap(truncated))
    assert isinstance(result.error, ProtocolError)
    assert len(index) == 0
    assert len(emitted) == 1 and not emitted[0].recorded


async def test_exhausted_error_stream_does_not_register():
    error = StreamError("attempt", ProtocolError("broken"))

    async def failed(context, options):
        yield error

    observer, index, emitted = make_observer()
    stream = observer.wrap(failed)(
        Context(messages=[UserMessage("q")]), RequestOptions()
    )
    assert [event async for event in stream] == [error]
    assert not emitted[0].recorded and len(index) == 0


async def test_close_failure_after_done_does_not_register():
    async def broken_close(context, options):
        try:
            yield StreamDone(
                "attempt", AssistantMessage(content="ok", stop_reason="stop")
            )
        finally:
            raise OSError("close")

    observer, index, emitted = make_observer()
    result, _ = await run(observer.wrap(broken_close))
    assert isinstance(result.error, OSError)
    assert not emitted[0].recorded and len(index) == 0


def broken_sink(observation: TurnObservation) -> None:
    raise OSError("sink")


async def test_sink_failure_does_not_replace_result_error_or_cancellation():
    observer, index, _ = make_observer(sink=broken_sink)
    stream_fn, _ = scripted_stream([AssistantMessage(content="ok", stop_reason="stop")])
    result, _ = await run(observer.wrap(stream_fn))
    assert result.stop_reason is RunStopReason.COMPLETED
    assert observer.observations[0].recorded

    async def cancelled(context, options):
        yield StreamStart("attempt")
        raise asyncio.CancelledError("cancelled")

    with pytest.raises(asyncio.CancelledError, match="cancelled"):
        await run(observer.wrap(cancelled), question="different")

    def failed(context, options):
        raise RuntimeError("original")

    with pytest.raises(RuntimeError, match="original"):
        observer.wrap(failed)(Context(), RequestOptions())
    assert [o.recorded for o in observer.observations] == [True, False, False]
    assert len(index) == 2


async def test_fork_and_compaction_fall_back_to_refreshed_static_estimate():
    index, clock = make_index(ttl_seconds=10)
    observer = TurnHashObserver(
        index=index,
        node_id="gpu-0",
        isolation="ns",
        config=ChatModelConfig(model="m", api="openai-completions"),
        provider_id="local",
    )
    stream_fn, _ = scripted_stream(
        [
            AssistantMessage(
                content="ok",
                stop_reason="stop",
                usage=Usage(input_tokens=900, output_tokens=1),
            )
        ]
    )
    stream = observer.wrap(stream_fn)
    static = Context(system="sys", tools=[read_tool().definition])
    for now, opening in [(0, "first"), (8, "second"), (16, "SUMMARY\nnew history")]:
        clock.now = now
        context = replace(static, messages=[UserMessage(opening)])
        async for _ in stream(context, RequestOptions()):
            pass
    first, fork, compacted = observer.observations
    assert first.match_depth == -1
    for observation in (fork, compacted):
        assert observation.match_depth == 0
        assert observation.match_source == ESTIMATE_SOURCE
        assert (
            observation.logical_shared_tokens
            == HeuristicTokenEstimator().estimate_context(static)
        )
    assert index.query("gpu-0", first.chain[1:]) is None


async def test_effective_template_includes_model_reasoning_and_finalized_defaults():
    config = ChatModelConfig(
        model="m",
        api="vllm-completions",
        profile="qwen-thinking-toggle",
        reasoning=ReasoningConfig(supported=["on", "off"], default="on"),
        extra_body={"chat_template_kwargs": {"style": "a"}},
    )
    index = NodePrefixIndex()
    observer = TurnHashObserver(
        index=index, node_id="gpu-0", isolation="ns", config=config, provider_id="local"
    )
    stream_fn, _ = scripted_stream([AssistantMessage(content="ok", stop_reason="stop")])
    stream = observer.wrap(stream_fn)
    context = Context(messages=[UserMessage("same")])
    for options in (
        RequestOptions(),
        RequestOptions(reasoning="off"),
        RequestOptions(
            extra_body={"chat_template_kwargs": {"preserve_thinking": False}}
        ),
        RequestOptions(
            reasoning="on",
            temperature=0,
            request_id="other",
            extra_body={
                "chat_template_kwargs": {"preserve_thinking": True, "style": "a"}
            },
        ),
        RequestOptions(extra_body={"chat_template_kwargs": {"enable_thinking": False}}),
    ):
        async for _ in stream(context, options):
            pass
    first, off, hidden, same, conflict = observer.observations
    assert len({o.chain[0] for o in (first, off, hidden)}) == 3
    assert off.match_depth == hidden.match_depth == -1
    assert same.match_depth == 1 and same.chain == first.chain
    assert conflict.skipped and not conflict.recorded and not conflict.chain
    assert config.extra_body == {"chat_template_kwargs": {"style": "a"}}


@pytest.mark.parametrize("replay", [True, False])
async def test_history_hash_and_estimate_follow_same_model_wire_replay(replay):
    config = ChatModelConfig(
        model="m",
        api="openai-completions",
        profile="gpt-oss-reasoning-effort",
        replay_thinking=replay,
    )
    observer = TurnHashObserver(
        index=NodePrefixIndex(),
        node_id="gpu-0",
        isolation="ns",
        config=config,
        provider_id="local",
    )
    stream_fn, _ = scripted_stream([AssistantMessage(content="ok", stop_reason="stop")])
    stream = observer.wrap(stream_fn)
    initial = Context(system="sys", messages=[UserMessage("q")])
    async for _ in stream(initial, RequestOptions()):
        pass
    for provider, api, model in [
        ("local", config.api, "m"),
        ("other", config.api, "m"),
        ("local", "vllm-completions", "m"),
        ("local", config.api, "other"),
    ]:
        reply = AssistantMessage(
            content="answer",
            thinking="long plan" * 30,
            stop_reason="stop",
            provider_data={
                "reasoning_provider": provider,
                "reasoning_api": api,
                "reasoning_model": model,
                "reasoning_field": "reasoning_text",
            },
        )
        context = Context(
            system="sys", messages=[UserMessage("q"), reply, UserMessage("next")]
        )
        options = RequestOptions()
        body = build_request_body(config, context, options, provider_id="local")
        async for _ in stream(context, options):
            pass
        observation = observer.observations[-1]
        assert observation.chain[-1] == compute_turn_hash(
            observation.chain[1], body["messages"][2:]
        )
        assert reply.thinking == "long plan" * 30
    same, other, api_changed, model_changed = observer.observations[1:]
    assert other.chain == api_changed.chain == model_changed.chain
    assert (same.chain != other.chain) == replay
    assert other.match_depth == (1 if replay else 2)
    assert (
        same.estimated_input_tokens is not None
        and other.estimated_input_tokens is not None
    )
    assert (same.estimated_input_tokens > other.estimated_input_tokens) == replay


async def test_single_request_template_overrides_are_isolated_or_skipped():
    config = ChatModelConfig(model="m", api="openai-completions")
    observer = TurnHashObserver(
        index=NodePrefixIndex(),
        node_id="gpu-0",
        isolation="ns",
        config=config,
        provider_id="local",
    )
    fixed, fixed_index, _ = make_observer()
    stream_fn, calls = scripted_stream(
        [AssistantMessage(content="ok", stop_reason="stop")]
    )
    context = Context(messages=[UserMessage("same")])
    for enabled in (True, False, True):
        options = RequestOptions(
            extra_body={"chat_template_kwargs": {"enable_thinking": enabled}}
        )
        for target in (observer, fixed):
            async for _ in target.wrap(stream_fn)(context, options):
                pass
    assert len(calls) == 6
    assert [o.match_depth for o in observer.observations] == [-1, -1, 1]
    assert all(o.skipped == "template" for o in fixed.observations)
    assert len(fixed_index) == 0

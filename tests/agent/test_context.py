"""Context estimation, compaction, checkpoints and loop recovery."""

from __future__ import annotations

import asyncio
import copy
from typing import Any

import pytest

from agent_core.agent import (
    AgentPhase,
    ContextCompacted,
    ContextPrepared,
    ContinueReason,
    PhaseChanged,
    RunEnd,
    RunStopReason,
    agent_loop,
)
from agent_core.agent.context import (
    SUMMARY_END,
    SUMMARY_START,
    CompactionError,
    ContextBudget,
    ContextBudgetError,
    ContextManager,
    HeuristicTokenEstimator,
    PreparedContext,
)
from agent_core.agent.context.compaction import (
    SUMMARY_TOOL_RESULT_LIMIT,
    serialize_for_summary,
)
from agent_core.ai import (
    AIClient,
    AssistantMessage,
    Context,
    ModelCatalog,
    ModelRef,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agent_core.ai.compat import get_compat
from agent_core.ai.errors import ContextOverflowError
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider
from agent_core.ai.types import Message
from agent_core.ai.utils.serialize import validate_history

CATALOG = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {"chat": {"model": "faux-chat-1", "api": "faux-chat"}},
        }
    }
}
CHAT = ModelRef("faux", "chat")


async def _no_sleep(_seconds: float) -> None:
    pass


def make_client(scripts: dict[str, Any]):
    provider = FauxProvider(scripts=scripts, sleep=_no_sleep)
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    return client, provider


def make_manager(
    bound: Any,
    *,
    window: int = 800,
    output: int = 100,
    keep: int = 300,
    summary: int = 100,
    replay_thinking: bool = False,
) -> ContextManager:
    budget = ContextBudget(
        context_window=window,
        reserved_output_tokens=output,
        keep_recent_tokens=keep,
        summary_max_tokens=summary,
    )
    return ContextManager(
        budget=budget,
        stream_fn=bound,
        summarize_template="SUMMARIZE TEMPLATE",
        update_summary_template="UPDATE TEMPLATE",
        replay_thinking=replay_thinking,
    )


def record_response(prepared: PreparedContext, message: Any) -> None:
    assert prepared.feedback is not None
    prepared.feedback.record_response(message)


def tool_call_message(*ids: str) -> AssistantMessage:
    return AssistantMessage(
        content="",
        tool_calls=[
            ToolCall(
                id=call_id,
                name="lookup",
                raw_arguments='{"key": "room"}',
                arguments={"key": "room"},
            )
            for call_id in ids
        ],
    )


def long_history() -> list[Any]:
    return [
        UserMessage("U0 " + "a" * 500),
        AssistantMessage(content="A1 " + "b" * 500),
        UserMessage("U2 " + "c" * 500),
        tool_call_message("call-1"),
        ToolResultMessage(
            tool_call_id="call-1", tool_name="lookup", content="T1 " + "d" * 500
        ),
        UserMessage("current question"),
    ]


# ---------------------------------------------------------------------------
# Estimation and budget
# ---------------------------------------------------------------------------


def test_heuristic_estimator_uses_bytes_and_replay_thinking():
    from agent_core.agent.context.estimation import estimate_text_tokens

    assert estimate_text_tokens("") == 0
    assert estimate_text_tokens("abc") == 1
    assert estimate_text_tokens("你") == 1
    assert estimate_text_tokens("abcd") == 2

    estimator = HeuristicTokenEstimator()
    message = AssistantMessage(content="answer", thinking="secret reasoning")
    without_thinking = estimator.estimate_message(message, replay_thinking=False)
    with_thinking = estimator.estimate_message(message, replay_thinking=True)
    assert with_thinking > without_thinking
    context = Context(system="sys", messages=[message], tools=[])
    assert estimator.estimate_context(
        context, replay_thinking=True
    ) > estimator.estimate_context(context, replay_thinking=False)


def test_estimator_tracks_messages_tools_and_dict_order():
    estimator = HeuristicTokenEstimator()
    first = ToolDefinition(
        name="lookup",
        description="Look up.",
        parameters={"type": "object", "properties": {"a": {"type": "string"}}},
    )
    reordered = ToolDefinition(
        name="lookup",
        description="Look up.",
        parameters={"properties": {"a": {"type": "string"}}, "type": "object"},
    )
    base = estimator.estimate_context(Context(messages=[UserMessage("hi")]))
    assert (
        estimator.estimate_context(Context(messages=[UserMessage("hi")], tools=[first]))
        > base
    )
    assert estimator.estimate_context(
        Context(messages=[UserMessage("hi")], tools=[reordered])
    ) == estimator.estimate_context(
        Context(messages=[UserMessage("hi")], tools=[first])
    )
    assert estimator.estimate_context(
        Context(
            messages=[
                UserMessage("hi"),
                AssistantMessage(content="hello", thinking="hidden reasoning"),
                UserMessage("again"),
            ]
        ),
        replay_thinking=True,
    ) > estimator.estimate_context(
        Context(messages=[UserMessage("hi"), UserMessage("again")]),
        replay_thinking=False,
    )


def test_budget_defaults_and_validation():
    budget = ContextBudget.create(context_window=100000)
    assert budget.reserved_output_tokens == 16384
    assert budget.keep_recent_tokens == 20000
    assert budget.summary_max_tokens == 8192

    small = ContextBudget.create(context_window=40000)
    assert small.reserved_output_tokens == 10000
    assert small.keep_recent_tokens == 15000
    assert small.summary_max_tokens == 8192

    capped = ContextBudget.create(
        context_window=100000, max_output_tokens=1000, model_output_limit=512
    )
    assert capped.reserved_output_tokens == 1000
    assert capped.keep_recent_tokens == 20000
    assert capped.summary_max_tokens == 512

    with pytest.raises(ValueError):
        ContextBudget.create(context_window=100, max_output_tokens=100)
    with pytest.raises(ValueError):
        ContextBudget.create(context_window=0)


def test_zero_usage_is_valid_anchor_but_missing_usage_falls_back():
    client, provider = make_client({"chat": FauxChatScript(text="unused")})
    bound = client.bind(CHAT)
    manager = make_manager(bound, window=100000, output=100, keep=50000, summary=100)
    history: list[Message] = [UserMessage("hello")]
    context = Context(messages=copy.deepcopy(history), system="sys")
    prepared = asyncio.run(
        manager.prepare(context, turn=1, continue_reason=ContinueReason.INITIAL)
    )
    full = prepared.estimated_input_tokens
    assert full is not None and full > 0
    record_response(
        prepared, AssistantMessage(content="done", usage=Usage(input_tokens=0))
    )
    history.extend([AssistantMessage(content="done"), UserMessage("next")])
    second = asyncio.run(
        manager.prepare(
            Context(messages=copy.deepcopy(history), system="sys"),
            turn=2,
            continue_reason=ContinueReason.TOOL_RESULTS,
        )
    )
    estimator = HeuristicTokenEstimator()
    assert second.estimated_input_tokens == (
        0
        + estimator.estimate_message(history[1])
        + estimator.estimate_message(history[2])
    )
    # Missing usage drops the anchor and re-estimates the whole projection.
    record_response(second, AssistantMessage(content="x", usage=Usage()))
    history.extend([AssistantMessage(content="x"), UserMessage("third")])
    third = asyncio.run(
        manager.prepare(
            Context(messages=copy.deepcopy(history), system="sys"),
            turn=3,
            continue_reason=ContinueReason.TOOL_RESULTS,
        )
    )
    expected = estimator.estimate_context(
        Context(messages=copy.deepcopy(history), system="sys")
    )
    assert third.estimated_input_tokens == expected != second.estimated_input_tokens


def test_usage_anchor_with_and_without_thinking_replay():
    client, _ = make_client({"chat": FauxChatScript(text="unused")})
    bound = client.bind(CHAT)
    estimator = HeuristicTokenEstimator()
    for replay in (False, True):
        manager = make_manager(
            bound,
            window=100000,
            output=100,
            keep=50000,
            summary=100,
            replay_thinking=replay,
        )
        messages: list[Message] = [UserMessage("question")]
        prepared = asyncio.run(
            manager.prepare(
                Context(messages=copy.deepcopy(messages), system="sys"),
                turn=1,
                continue_reason=ContinueReason.INITIAL,
            )
        )
        record_response(
            prepared, AssistantMessage(content="answer", usage=Usage(input_tokens=50))
        )
        assistant = AssistantMessage(
            content="answer", thinking="reasoning text", usage=Usage(input_tokens=50)
        )
        messages.extend([assistant, UserMessage("follow-up")])
        second = asyncio.run(
            manager.prepare(
                Context(messages=copy.deepcopy(messages), system="sys"),
                turn=2,
                continue_reason=ContinueReason.TOOL_RESULTS,
            )
        )
        expected = (
            50
            + estimator.estimate_message(assistant, replay_thinking=replay)
            + estimator.estimate_message(
                UserMessage("follow-up"), replay_thinking=replay
            )
        )
        assert second.estimated_input_tokens == expected
        without_replay = (
            50
            + estimator.estimate_message(
                AssistantMessage(content="answer"), replay_thinking=False
            )
            + estimator.estimate_message(UserMessage("follow-up"))
        )
        assert (expected > without_replay) is replay


async def test_gpt_oss_keeps_replayed_prefix_and_usage_anchor_across_final():
    client, _ = make_client({"chat": FauxChatScript(text="unused")})
    manager = ContextManager(
        budget=ContextBudget.create(context_window=32768),
        stream_fn=client.bind(CHAT),
        profile=get_compat("gpt-oss-reasoning-effort"),
        summarize_template="summarize",
        update_summary_template="update",
    )
    plan = AssistantMessage(
        thinking="plan A" * 100, tool_calls=[ToolCall("a", "read", "{}")]
    )
    context = Context(
        messages=[UserMessage("Z"), plan, ToolResultMessage("a", "read", "result A")]
    )
    first = await manager.prepare(
        context, turn=1, continue_reason=ContinueReason.TOOL_RESULTS
    )
    estimator = HeuristicTokenEstimator()
    assert first.estimated_input_tokens == estimator.estimate_context(context)
    final = AssistantMessage(
        content="answer", thinking="plan B", usage=Usage(input_tokens=5000)
    )
    record_response(first, final)
    context.messages.extend([final, UserMessage("Y")])
    second = await manager.prepare(
        context, turn=2, continue_reason=ContinueReason.INITIAL
    )
    assert second.estimated_input_tokens == 5000 + estimator.estimate_messages(
        [final, UserMessage("Y")]
    )
    assert plan.thinking == "plan A" * 100
    assert final.thinking == "plan B"


def test_budget_boundary_allows_equal_and_rejects_over():
    class FixedEstimator:
        def __init__(self, value: int) -> None:
            self.value = value

        def estimate_context(self, context: Context, *, replay_thinking=False) -> int:
            return self.value

        def estimate_message(self, message: Any, *, replay_thinking=False) -> int:
            return 0

    client, _ = make_client({"chat": FauxChatScript(text="unused")})
    bound = client.bind(CHAT)
    for value in (90, 91):
        budget = ContextBudget(
            context_window=100,
            reserved_output_tokens=10,
            keep_recent_tokens=45,
            summary_max_tokens=25,
        )
        manager = ContextManager(
            budget=budget,
            stream_fn=bound,
            summarize_template="S",
            update_summary_template="U",
            estimator=FixedEstimator(value),
        )
        context = Context(messages=[UserMessage("q")], system="sys")
        try:
            prepared = asyncio.run(
                manager.prepare(context, turn=1, continue_reason=ContinueReason.INITIAL)
            )
        except (ContextBudgetError, CompactionError) as exc:
            assert value == 91 and "Context budget" in str(exc)
        else:
            assert value == 90
            assert prepared.estimated_input_tokens == 90


# ---------------------------------------------------------------------------
# Compaction and checkpoints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("window", "expected_cut"), [(1000, 1), (400, 2)])
async def test_recent_target_keeps_crossing_unit_when_main_budget_allows(
    window, expected_cut
):
    client, provider = make_client({"chat": [FauxChatScript(text="short")]})
    history = [
        UserMessage("a" * 150),
        AssistantMessage(content="b" * 675),
        UserMessage("q"),
    ]
    async with client:
        manager = make_manager(
            client.bind(CHAT), window=window, output=100, keep=100, summary=75
        )
        prepared = await manager.prepare(
            Context(messages=history),
            turn=1,
            continue_reason=ContinueReason.CONTEXT_RECOVERY,
        )
    assert prepared.checkpoint is not None
    assert prepared.checkpoint.covered_until == expected_cut
    assert prepared.messages[1:] == history[expected_cut:]
    assert len(provider.calls) == 1


async def test_boundary_planning_visits_messages_linearly():
    class CountingEstimator(HeuristicTokenEstimator):
        visits = 0

        def estimate_message(self, message, *, replay_thinking=False):
            self.visits += 1
            return super().estimate_message(message, replay_thinking=replay_thinking)

    estimator = CountingEstimator()
    history: list[Message] = [UserMessage("old") for _ in range(500)]
    history.append(UserMessage("q"))
    client, provider = make_client({"chat": [FauxChatScript(text="short")]})
    async with client:
        manager = make_manager(client.bind(CHAT), window=100000, keep=500)
        manager.estimator = estimator
        prepared = await manager.prepare(
            Context(messages=history),
            turn=1,
            continue_reason=ContinueReason.CONTEXT_RECOVERY,
        )
    assert prepared.messages[1:] == history[-100:]
    assert estimator.visits < 8 * len(history)
    assert len(provider.calls) == 1


def _rolling_history() -> list[Message]:
    return [
        UserMessage("old fact " + "a" * 660),
        AssistantMessage(content="middle fact " + "b" * 660),
        UserMessage("q"),
    ]


async def test_rolling_summary_merges_in_order_and_accounts_once():
    first = Usage(input_tokens=230, output_tokens=8, cache_read_tokens=0, duration_ms=2)
    second = Usage(
        input_tokens=260, output_tokens=9, cache_read_tokens=7, duration_ms=3
    )
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(text="intermediate", usage=first),
                FauxChatScript(text="final summary", usage=second),
                FauxChatScript(text="answer"),
            ]
        }
    )
    history = _rolling_history()
    events = []
    async with client:
        bound = client.bind(CHAT)
        manager = make_manager(bound, window=400, output=50, keep=5, summary=100)
        result = await agent_loop(
            history,
            stream_fn=bound,
            transform_context=manager.prepare,
            on_event=events.append,
            max_turns=1,
        )
    assert result.stop_reason == RunStopReason.COMPLETED
    assert result.turns == 1
    assert history == _rolling_history()
    one, two, main = [call["context"] for call in provider.calls]
    for ctx in [one, two]:
        assert ctx.tools == []
        assert manager.estimator.estimate_context(ctx) + 100 <= 400
    assert one.system == "SUMMARIZE TEMPLATE" and two.system == "UPDATE TEMPLATE"
    assert "old fact" in one.messages[0].content
    assert "middle fact" not in one.messages[0].content
    assert "intermediate" in two.messages[0].content
    assert "middle fact" in two.messages[0].content
    assert "old fact" not in two.messages[0].content
    assert main.messages[1:] == [history[-1]]
    assert "final summary" in main.messages[0].content
    assert "intermediate" not in str(events)
    checkpoint = manager.checkpoint
    assert checkpoint is not None
    assert checkpoint.version == 1 and checkpoint.covered_until == 2
    assert checkpoint.usage == Usage(
        input_tokens=490, output_tokens=17, cache_read_tokens=7, duration_ms=5
    )
    compacted = [event for event in events if isinstance(event, ContextCompacted)]
    assert len(compacted) == 1 and compacted[0].summary_usage == checkpoint.usage


async def test_rolling_summary_refits_each_stage_to_the_actual_previous_summary():
    scripts = [
        FauxChatScript(
            text="s" * 160, usage=Usage(input_tokens=10, cache_read_tokens=7)
        ),
        FauxChatScript(text="t" * 160, usage=Usage(input_tokens=20)),
        FauxChatScript(text="done", usage=Usage(input_tokens=30, cache_read_tokens=0)),
    ]
    client, provider = make_client({"chat": scripts})
    blocks = [f"part-{index} " + "x" * 230 for index in range(7)]
    history: list[Message] = [UserMessage(text) for text in blocks]
    history.append(UserMessage("q"))
    async with client:
        manager = make_manager(client.bind(CHAT), window=400, output=50, keep=5)
        prepared = await manager.prepare(
            Context(messages=history), turn=1, continue_reason=ContinueReason.INITIAL
        )
    payloads = [call["context"].messages[0].content for call in provider.calls]
    assert [[part for part in blocks if part in text] for text in payloads] == [
        blocks[:3],
        blocks[3:5],
        blocks[5:],
    ]
    assert "s" * 160 in payloads[1] and "s" * 160 not in payloads[2]
    assert "t" * 160 in payloads[2]
    assert prepared.checkpoint is not None
    assert prepared.checkpoint.usage == Usage(input_tokens=60)


@pytest.mark.parametrize("cancel", [False, True])
async def test_rolling_update_failure_keeps_existing_checkpoint(cancel):
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(text="committed"),
                FauxChatScript(text="temporary"),
                FauxChatScript(
                    text="broken",
                    stop_reason="length",
                    hang_after=0 if cancel else None,
                ),
            ]
        }
    )
    started = asyncio.Event()
    async with client:
        bound = client.bind(CHAT)

        async def stream(context, options):
            if "temporary" in context.messages[0].content:
                started.set()
            async for event in bound(context, options):
                yield event

        manager = make_manager(stream, window=400, output=50, keep=5, summary=100)
        old: list[Message] = [UserMessage("z" * 240), UserMessage("q")]
        await manager.prepare(
            Context(messages=old),
            turn=1,
            continue_reason=ContinueReason.CONTEXT_RECOVERY,
        )
        prior = manager.checkpoint
        assert prior is not None
        history = old + _rolling_history()
        task = asyncio.create_task(
            manager.prepare(
                Context(messages=history),
                turn=2,
                continue_reason=ContinueReason.INITIAL,
            )
        )
        if cancel:
            await asyncio.wait_for(started.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            with pytest.raises(CompactionError, match="truncated"):
                await task
    assert manager.checkpoint is prior
    assert history == old + _rolling_history()
    assert len(provider.calls) == 3
    assert "committed" in provider.calls[1]["context"].messages[0].content
    assert "temporary" in provider.calls[2]["context"].messages[0].content


async def test_rolling_summary_keeps_parallel_batch_in_one_chunk():
    client, provider = make_client(
        {"chat": [FauxChatScript(text="old fact"), FauxChatScript(text="both results")]}
    )
    history = [
        UserMessage("old " + "x" * 600),
        tool_call_message("a", "b"),
        ToolResultMessage("a", "lookup", "1" * 210),
        ToolResultMessage("b", "lookup", "2" * 210),
        UserMessage("q"),
    ]
    async with client:
        manager = make_manager(client.bind(CHAT), window=400, output=100, keep=5)
        prepared = await manager.prepare(
            Context(messages=history), turn=1, continue_reason=ContinueReason.INITIAL
        )
    assert prepared.messages[1:] == history[-1:]
    first, second = [call["context"].messages[0].content for call in provider.calls]
    assert "tool_call" not in first
    for key in ("a", "b"):
        assert f"tool_call id={key}" in second
        assert f"tool_result id={key}" in second


async def test_single_oversized_batch_cannot_be_split_to_fit_summary():
    client, provider = make_client({"chat": [FauxChatScript(text="never")]})
    history = [
        tool_call_message("a", "b"),
        ToolResultMessage("a", "lookup", "1" * 500),
        ToolResultMessage("b", "lookup", "2" * 500),
        UserMessage("q"),
    ]
    async with client:
        manager = make_manager(client.bind(CHAT), window=400, output=100, keep=5)
        with pytest.raises(CompactionError, match="one complete message unit"):
            await manager.prepare(
                Context(messages=history),
                turn=1,
                continue_reason=ContinueReason.INITIAL,
            )
    assert provider.calls == [] and manager.checkpoint is None


async def test_rolling_recovery_handles_server_rejection_within_one_turn():
    reject = ContextOverflowError("too long")
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(fail_before_output=reject),
                FauxChatScript(fail_before_output=reject),
                FauxChatScript(text="intermediate"),
                FauxChatScript(text="merged"),
                FauxChatScript(
                    fail_before_output=ContextOverflowError("still too long")
                ),
            ]
        }
    )
    async with client:
        bound = client.bind(CHAT)
        manager = make_manager(bound, window=4096, keep=5)
        result = await agent_loop(
            _rolling_history(),
            stream_fn=bound,
            transform_context=manager.prepare,
            max_turns=1,
        )
    assert result.turns == 1 and str(result.error) == "still too long"
    first, rejected, smaller, update, retry = [c["context"] for c in provider.calls]
    assert first.messages == _rolling_history()
    assert "middle fact" in rejected.messages[0].content
    assert "middle fact" not in smaller.messages[0].content
    assert "intermediate" in update.messages[0].content
    assert "merged" in retry.messages[0].content
    assert manager.checkpoint is not None
    assert manager.checkpoint.version == 1


async def test_partial_summary_overflow_never_replays():
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    text="partial", fail_after_output=ContextOverflowError("too long")
                ),
            ]
        }
    )
    async with client:
        manager = make_manager(client.bind(CHAT), window=4096, keep=5)
        with pytest.raises(CompactionError, match="too long"):
            await manager.prepare(
                Context(messages=_rolling_history()),
                turn=1,
                continue_reason=ContinueReason.CONTEXT_RECOVERY,
            )
    assert len(provider.calls) == 1 and manager.checkpoint is None


def test_first_compaction_preserves_history_and_tool_pairs():
    async def run():
        client, provider = make_client(
            {"chat": [FauxChatScript(text="Goal: keep the room number")]}
        )
        bound = client.bind(CHAT)
        manager = make_manager(bound)
        history = long_history()
        original = copy.deepcopy(history)
        context = Context(messages=copy.deepcopy(history), system="sys")
        prepared = await manager.prepare(
            context, turn=1, continue_reason=ContinueReason.INITIAL
        )
        assert history == original
        assert context.messages == original
        assert prepared.compaction is not None
        assert prepared.checkpoint is not None
        assert prepared.checkpoint.version == 1
        assert prepared.checkpoint.covered_until > 0
        assert prepared.checkpoint.tokens_after < prepared.checkpoint.tokens_before
        assert prepared.checkpoint.usage.input_tokens == 10
        assert prepared.checkpoint.usage.output_tokens == 7
        assert prepared.checkpoint.usage.duration_ms is not None
        summary = prepared.messages[0]
        assert isinstance(summary, UserMessage)
        assert isinstance(summary.content, str)
        assert summary.content.startswith(SUMMARY_START)
        assert summary.content.endswith(SUMMARY_END)
        validate_history(list(prepared.messages))
        assert "Goal: keep the room number" in summary.content
        current_users = [
            message
            for message in prepared.messages
            if isinstance(message, UserMessage)
            and message.content == "current question"
        ]
        assert len(current_users) == 1
        # A retained tool call is never separated from all its results.
        assistant_calls = [
            message
            for message in prepared.messages
            if isinstance(message, AssistantMessage) and message.tool_calls
        ]
        if assistant_calls:
            results = [
                message
                for message in prepared.messages
                if isinstance(message, ToolResultMessage)
            ]
            assert [result.tool_call_id for result in results] == [
                call.id for call in assistant_calls[0].tool_calls
            ]
        summary_call = provider.calls[0]["context"]
        assert summary_call.tools == []
        assert summary_call.system == "SUMMARIZE TEMPLATE"
        assert len(summary_call.messages) == 1
        summary_input = summary_call.messages[0]
        assert isinstance(summary_input, UserMessage)
        assert isinstance(summary_input.content, str)
        assert "U0" in summary_input.content
        assert "hello" not in "".join(
            message.content
            for message in summary_call.messages
            if isinstance(message, UserMessage) and isinstance(message.content, str)
        )
        # A second prepare with the unchanged history reuses the checkpoint.
        again = await manager.prepare(
            Context(messages=copy.deepcopy(history), system="sys"),
            turn=2,
            continue_reason=ContinueReason.CONTEXT_RECOVERY,
        )
        assert again.compaction is not None
        assert again.compaction.version == 2
        assert provider.calls[1]["context"].system == "UPDATE TEMPLATE"
        assert (
            "Goal: keep the room number"
            in provider.calls[1]["context"].messages[0].content
        )
        assert manager.checkpoint is again.checkpoint

    asyncio.run(run())


def test_two_incremental_updates_use_update_template_and_increase_coverage():
    async def run():
        client, provider = make_client(
            {
                "chat": [
                    FauxChatScript(text="summary one"),
                    FauxChatScript(text="summary two"),
                ]
            }
        )
        bound = client.bind(CHAT)
        manager = make_manager(bound)
        history = long_history()
        first = await manager.prepare(
            Context(messages=copy.deepcopy(history), system="sys"),
            turn=1,
            continue_reason=ContinueReason.INITIAL,
        )
        assert first.checkpoint is not None
        covered_first = first.checkpoint.covered_until
        history.extend(
            [
                AssistantMessage(content="answer one"),
                UserMessage("second " + "z" * 700),
            ]
        )
        second = await manager.prepare(
            Context(messages=copy.deepcopy(history), system="sys"),
            turn=2,
            continue_reason=ContinueReason.CONTEXT_RECOVERY,
        )
        assert second.checkpoint is not None
        assert second.checkpoint.version == 2
        assert second.checkpoint.covered_until > covered_first
        assert second.checkpoint.tokens_after < second.checkpoint.tokens_before
        update_context = provider.calls[1]["context"]
        assert update_context.system == "UPDATE TEMPLATE"
        payload = update_context.messages[0].content
        assert "summary one" in payload
        assert "U2" in payload and "call-1" not in payload
        # The tool batch crosses the soft target but still fits in full.
        assert second.checkpoint.covered_until == 3
        assert second.messages[1:] == history[3:]
        validate_history(list(second.messages))
        assert len(provider.calls) == 2
        assert len(history) == 8

    asyncio.run(run())


def test_cross_run_append_reuses_checkpoint_and_anchor_invalidation():
    async def run():
        client, provider = make_client(
            {
                "chat": [
                    FauxChatScript(text="summary one"),
                    FauxChatScript(text="final answer"),
                ]
            }
        )
        bound = client.bind(CHAT)
        manager = make_manager(bound)
        history = long_history()
        prepared = await manager.prepare(
            Context(messages=copy.deepcopy(history), system="sys"),
            turn=1,
            continue_reason=ContinueReason.INITIAL,
        )
        assert prepared.checkpoint is not None
        record_response(
            prepared,
            AssistantMessage(content="final answer", usage=Usage(input_tokens=55)),
        )
        # A run appends only committed messages; the checkpoint and anchor
        # remain valid for the matching projection prefix.
        final = AssistantMessage(content="final answer", usage=Usage(input_tokens=55))
        history.append(final)
        history.append(UserMessage("next question"))
        nxt = await manager.prepare(
            Context(messages=copy.deepcopy(history), system="sys"),
            turn=2,
            continue_reason=ContinueReason.TOOL_RESULTS,
        )
        assert nxt.checkpoint == prepared.checkpoint
        assert nxt.compaction is None
        assert nxt.estimated_input_tokens == (
            55
            + HeuristicTokenEstimator().estimate_message(final)
            + HeuristicTokenEstimator().estimate_message(UserMessage("next question"))
        )
        # Replacing history discards the checkpoint and falls back to a full
        # estimate rather than reusing a stale summary.
        rewritten: list[Message] = [UserMessage("rewritten " + "q" * 400)]
        result = await manager.prepare(
            Context(messages=rewritten, system="sys"),
            turn=1,
            continue_reason=ContinueReason.INITIAL,
        )
        assert manager.checkpoint is None
        assert result.checkpoint is None
        assert result.context_version == 0
        assert result.compaction is None

    asyncio.run(run())


def test_latest_oversized_tool_batch_is_compacted_without_orphan_results():
    async def run():
        client, provider = make_client(
            {"chat": [FauxChatScript(text="summary of the huge batch")]}
        )
        bound = client.bind(CHAT)
        manager = make_manager(bound, window=800, output=100, keep=100, summary=30)
        history = [
            UserMessage("question"),
            tool_call_message("huge-1", "huge-2"),
            ToolResultMessage(
                tool_call_id="huge-1", tool_name="lookup", content="x" * 1000
            ),
            ToolResultMessage(
                tool_call_id="huge-2", tool_name="lookup", content="y" * 1000
            ),
        ]
        original = copy.deepcopy(history)
        prepared = await manager.prepare(
            Context(messages=copy.deepcopy(history), system="sys"),
            turn=1,
            continue_reason=ContinueReason.INITIAL,
        )
        assert history == original
        validate_history(list(prepared.messages))
        assert prepared.compaction is not None
        assert prepared.checkpoint is not None
        assert "huge-1" not in serialize_for_summary(prepared.messages)
        assert [type(message).__name__ for message in prepared.messages] == [
            "UserMessage",
            "UserMessage",
        ]
        assert prepared.messages[1].content == "question"
        summary_payload = provider.calls[0]["context"].messages[0].content
        assert "huge-1" in summary_payload
        assert "huge-2" in summary_payload

    asyncio.run(run())


def test_summary_input_truncates_only_tool_results_and_omits_thinking():
    big = "content " + "x" * 3000
    messages = [
        UserMessage("user question " + "u" * 1500),
        AssistantMessage(
            content="assistant answer",
            thinking="hidden chain of thought",
            tool_calls=[],
        ),
        ToolResultMessage(
            tool_call_id="c1", tool_name="read", content=big, is_error=False
        ),
        ToolResultMessage(
            tool_call_id="c2", tool_name="read", content="tiny", is_error=True
        ),
    ]
    text = serialize_for_summary(messages)
    assert "hidden chain of thought" not in text
    assert "user question " + "u" * 1500 in text
    truncated = text.split("[tool_result id=c1 name=read status=ok]\n", 1)[1].split(
        "\n\n", 1
    )[0]
    assert len(truncated.split("\n[truncated:", 1)[0]) == SUMMARY_TOOL_RESULT_LIMIT
    assert "[truncated:" in truncated
    assert "status=error" in text
    assert "[assistant]" in text and "assistant answer" in text


def test_summary_failure_keeps_old_checkpoint_and_history():
    async def run():
        client, _ = make_client(
            {
                "chat": [
                    FauxChatScript(text="first summary"),
                    FauxChatScript(text="second summary", stop_reason="length"),
                    FauxChatScript(
                        text="third summary",
                        tool_calls=[{"id": "c", "name": "read", "arguments": {}}],
                    ),
                    FauxChatScript(text="   "),
                    FauxChatScript(text="never"),
                ]
            }
        )
        bound = client.bind(CHAT)
        manager = make_manager(bound)
        history = long_history()
        first = await manager.prepare(
            Context(messages=copy.deepcopy(history), system="sys"),
            turn=1,
            continue_reason=ContinueReason.INITIAL,
        )
        old_checkpoint = manager.checkpoint
        assert old_checkpoint is first.checkpoint
        history.extend(
            [AssistantMessage(content="answer"), UserMessage("more " + "m" * 700)]
        )
        snapshot = copy.deepcopy(history)
        for _ in range(3):
            with pytest.raises(CompactionError):
                await manager.prepare(
                    Context(messages=copy.deepcopy(history), system="sys"),
                    turn=2,
                    continue_reason=ContinueReason.CONTEXT_RECOVERY,
                )
            assert manager.checkpoint == old_checkpoint
            assert history == snapshot

    asyncio.run(run())


def test_summary_cancellation_propagates_and_keeps_checkpoint():
    async def run():
        provider = FauxProvider(
            scripts={"chat": [FauxChatScript(text="never", hang_after=0)]},
            sleep=_no_sleep,
        )
        client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
        bound = client.bind(CHAT)
        manager = make_manager(bound)
        history = long_history()
        task = asyncio.create_task(
            manager.prepare(
                Context(messages=copy.deepcopy(history), system="sys"),
                turn=1,
                continue_reason=ContinueReason.INITIAL,
            )
        )
        await asyncio.sleep(0)
        for _ in range(100):
            if provider.calls:
                break
            await asyncio.sleep(0.01)
        assert provider.calls
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert manager.checkpoint is None
        assert history == long_history()
        await client.close()

    asyncio.run(run())


def test_summary_request_preflight_failure_keeps_checkpoint():
    async def run():
        client, provider = make_client({"chat": [FauxChatScript(text="never")]})
        bound = client.bind(CHAT)
        budget = ContextBudget(
            context_window=200,
            reserved_output_tokens=50,
            keep_recent_tokens=75,
            summary_max_tokens=50,
        )
        manager = ContextManager(
            budget=budget,
            stream_fn=bound,
            summarize_template="S" * 1500,
            update_summary_template="U",
        )
        history: list[Message] = [UserMessage("old " + "z" * 500), UserMessage("q")]
        with pytest.raises(CompactionError, match="Summary request"):
            await manager.prepare(
                Context(messages=history, system="sys"),
                turn=1,
                continue_reason=ContinueReason.CONTEXT_RECOVERY,
            )
        assert provider.calls == []
        assert manager.checkpoint is None

    asyncio.run(run())


def test_prefix_or_template_change_drops_checkpoint():
    async def run():
        client, provider = make_client(
            {
                "chat": [
                    FauxChatScript(text="summary"),
                    FauxChatScript(text="other"),
                    FauxChatScript(text="third"),
                ]
            }
        )
        bound = client.bind(CHAT)
        manager = make_manager(bound)
        history = long_history()
        first = await manager.prepare(
            Context(messages=copy.deepcopy(history), system="sys"),
            turn=1,
            continue_reason=ContinueReason.CONTEXT_RECOVERY,
        )
        assert first.checkpoint is not None
        changed = await manager.prepare(
            Context(messages=copy.deepcopy(history), system="different system"),
            turn=1,
            continue_reason=ContinueReason.CONTEXT_RECOVERY,
        )
        assert changed.checkpoint is not None
        assert changed.checkpoint.version == 1
        assert changed.checkpoint.prefix_hash != first.checkpoint.prefix_hash
        assert provider.calls[1]["context"].system == "SUMMARIZE TEMPLATE"

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Loop integration and overflow recovery
# ---------------------------------------------------------------------------


async def test_loop_compaction_keeps_history_and_executes_tools_once():
    provider = FauxProvider(
        scripts={
            "chat": [
                FauxChatScript(text="summary keeps the room fact"),
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "lookup",
                            "arguments": {"key": "room"},
                        }
                    ]
                ),
                FauxChatScript(text="done"),
            ]
        },
        sleep=_no_sleep,
    )
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    bound = client.bind(CHAT)
    executions: list[dict[str, Any]] = []

    async def run(arguments: dict[str, Any]) -> str:
        executions.append(dict(arguments))
        return "B-17"

    from agent_core.agent import AgentTool

    agent_tool = AgentTool(
        definition=ToolDefinition(
            name="lookup",
            description="Lookup.",
            parameters={
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        ),
        execute=run,
    )
    manager = make_manager(bound)
    history = long_history()
    original = copy.deepcopy(history)
    events: list[Any] = []
    result = await agent_loop(
        history,
        stream_fn=bound,
        tools=[agent_tool],
        system="sys",
        transform_context=manager.prepare,
        on_event=events.append,
        max_turns=4,
    )
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 2
    assert result.error is None
    assert executions == [{"key": "room"}]
    assert history == original
    assert all(
        not isinstance(message, UserMessage) or message.content != SUMMARY_START
        for message in result.new_messages
    )
    assert [type(message).__name__ for message in result.new_messages] == [
        "AssistantMessage",
        "ToolResultMessage",
        "AssistantMessage",
    ]
    validate_history(list(result.new_messages))
    assert len(provider.calls) == 3
    summary_call, first_main, second_main = provider.calls
    assert summary_call["context"].tools == []
    assert summary_call["options"].max_output_tokens == 100
    assert [t.name for t in first_main["context"].tools] == ["lookup"]
    assert second_main["context"].system == "sys"
    assert any(isinstance(event, ContextCompacted) for event in events)
    assert [type(e).__name__ for e in events].count("ContextPrepared") == 2
    prepared_events = [e for e in events if isinstance(e, ContextPrepared)]
    assert prepared_events[0].turn == 1 and prepared_events[0].context_version == 1
    compacted = next(e for e in events if isinstance(e, ContextCompacted))
    assert compacted.turn == 1
    assert compacted.summary_duration_ms is not None
    assert compacted.summary_usage is not None
    assert compacted.summary_usage.input_tokens == 10
    assert compacted.summary_usage.output_tokens == 7
    assert compacted.summary_usage.duration_ms is not None
    assert "summary keeps the room fact" not in str(
        [e for e in events if isinstance(e, ContextCompacted)]
    )
    assert len([e for e in events if isinstance(e, RunEnd)]) == 1
    # First main request already contains only the summary projection.
    assert first_main["context"].messages[0].content.startswith(SUMMARY_START)


async def test_overflow_with_zero_output_recovers_once_on_same_turn():
    provider = FauxProvider(
        scripts={
            "chat": [
                FauxChatScript(
                    text="not delivered",
                    fail_before_output=ContextOverflowError("prompt is too long"),
                ),
                FauxChatScript(text="summary"),
                FauxChatScript(text="final"),
            ]
        },
        sleep=_no_sleep,
    )
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    bound = client.bind(CHAT)
    manager = make_manager(bound, window=100000, output=100, keep=50000, summary=100)
    events: list[Any] = []
    history = long_history()
    result = await agent_loop(
        history,
        stream_fn=bound,
        system="sys",
        transform_context=manager.prepare,
        on_event=events.append,
        max_turns=2,
    )
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 1
    assert result.error is None
    assert result.final_message is not None and result.final_message.content == "final"
    assert len(provider.calls) == 3
    assert provider.calls[0]["context"].messages[0].content != SUMMARY_START
    assert provider.calls[1]["context"].system == "SUMMARIZE TEMPLATE"
    assert provider.calls[2]["context"].messages[0].content.startswith(SUMMARY_START)
    phases = [e for e in events if isinstance(e, PhaseChanged)]
    preparing = [e for e in phases if e.phase is AgentPhase.PREPARING_CONTEXT]
    assert [e.continue_reason for e in preparing] == [
        ContinueReason.INITIAL,
        ContinueReason.CONTEXT_RECOVERY,
    ]
    assert [type(e).__name__ for e in events].count("ContextCompacted") == 1
    prepared = [e for e in events if isinstance(e, ContextPrepared)]
    assert [e.continue_reason for e in prepared] == [
        ContinueReason.INITIAL,
        ContinueReason.CONTEXT_RECOVERY,
    ]
    assert prepared[0].turn == prepared[1].turn == 1
    assert events.index(
        next(e for e in events if isinstance(e, ContextCompacted))
    ) < events.index(prepared[1])
    assert len([e for e in events if isinstance(e, RunEnd)]) == 1
    assert history == long_history()


async def test_overflow_compacts_only_tool_batch_even_below_recent_target():
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(fail_before_output=ContextOverflowError("too long")),
                FauxChatScript(text="Room B-17"),
                FauxChatScript(text="B-17"),
            ]
        }
    )
    question = UserMessage("Which room?")
    history = [
        question,
        tool_call_message("a", "b"),
        ToolResultMessage("a", "lookup", "Room B-17 " + "x" * 300),
        ToolResultMessage("b", "lookup", "verified"),
    ]
    async with client:
        bound = client.bind(CHAT)
        manager = make_manager(bound, window=4096, keep=1792)
        result = await agent_loop(
            history,
            stream_fn=bound,
            transform_context=manager.prepare,
            max_turns=1,
        )
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 1
    first, summary, retry = [call["context"] for call in provider.calls]
    assert first.messages == history
    payload = summary.messages[0].content
    assert "Room B-17" in payload and "verified" in payload
    for call_id in ("a", "b"):
        assert f"tool_call id={call_id}" in payload
        assert f"tool_result id={call_id}" in payload
    assert retry.messages[0].content.startswith(SUMMARY_START)
    assert retry.messages[1:] == [question]
    assert manager.checkpoint is not None
    assert manager.checkpoint.covered_until == len(history)


async def test_overflow_with_only_current_question_skips_summary():
    client, provider = make_client({"chat": [FauxChatScript(text="unused")]})
    async with client:
        manager = make_manager(client.bind(CHAT))
        with pytest.raises(CompactionError, match="No complete message unit"):
            await manager.prepare(
                Context(messages=[UserMessage("only question")]),
                turn=1,
                continue_reason=ContinueReason.CONTEXT_RECOVERY,
            )
    assert not provider.calls
    assert manager.checkpoint is None


async def test_overflow_after_effective_output_is_not_replayed():
    provider = FauxProvider(
        scripts={
            "chat": [
                FauxChatScript(
                    text="partial answer",
                    fail_after_output=ContextOverflowError("stream overflow"),
                ),
                FauxChatScript(text="never"),
            ]
        },
        sleep=_no_sleep,
    )
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    bound = client.bind(CHAT)
    manager = make_manager(bound, window=100000, output=100, keep=50000, summary=100)
    result = await agent_loop(
        long_history(),
        stream_fn=bound,
        system="sys",
        transform_context=manager.prepare,
        max_turns=2,
    )
    assert result.stop_reason is RunStopReason.ERROR
    assert isinstance(result.error, ContextOverflowError)
    assert result.turns == 1
    assert result.final_message is not None
    assert result.final_message.content == "partial answer"
    assert len(provider.calls) == 1
    assert manager.checkpoint is None


async def test_second_overflow_on_same_turn_stops_without_third_request():
    provider = FauxProvider(
        scripts={
            "chat": [
                FauxChatScript(
                    fail_before_output=ContextOverflowError("prompt is too long")
                ),
                FauxChatScript(text="summary"),
                FauxChatScript(
                    fail_before_output=ContextOverflowError("still too long")
                ),
                FauxChatScript(text="never"),
            ]
        },
        sleep=_no_sleep,
    )
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    bound = client.bind(CHAT)
    manager = make_manager(bound, window=100000, output=100, keep=50000, summary=100)
    result = await agent_loop(
        long_history(),
        stream_fn=bound,
        system="sys",
        transform_context=manager.prepare,
        max_turns=2,
    )
    assert result.stop_reason is RunStopReason.ERROR
    assert isinstance(result.error, ContextOverflowError)
    assert result.turns == 1
    assert len(provider.calls) == 3
    assert str(result.error) == "still too long"


async def test_overflow_with_identity_transform_stops_without_replaying():
    original = ContextOverflowError("too long")
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(fail_before_output=original),
                FauxChatScript(text="unused"),
            ]
        }
    )

    async def unchanged(context, **kwargs):
        return PreparedContext(messages=context.messages)

    async with client:
        result = await agent_loop(
            [UserMessage("hello")],
            stream_fn=client.bind(CHAT),
            transform_context=unchanged,
            max_turns=1,
        )
    assert result.stop_reason == RunStopReason.ERROR
    assert result.error is original
    assert result.turns == 1 and len(provider.calls) == 1


async def test_overflow_without_transform_keeps_previous_behaviour():
    provider = FauxProvider(
        scripts={
            "chat": [
                FauxChatScript(
                    fail_before_output=ContextOverflowError("prompt is too long")
                ),
                FauxChatScript(text="never"),
            ]
        },
        sleep=_no_sleep,
    )
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    result = await agent_loop(
        [UserMessage("hi")],
        stream_fn=client.bind(CHAT),
        system="sys",
        max_turns=2,
    )
    assert result.stop_reason is RunStopReason.ERROR
    assert result.turns == 1
    assert len(provider.calls) == 1


async def test_transform_context_sees_isolated_snapshot_and_loop_revalidates():
    provider = FauxProvider(
        scripts={"chat": [FauxChatScript(text="answer"), FauxChatScript(text="next")]},
        sleep=_no_sleep,
    )
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    bound = client.bind(CHAT)
    original = [UserMessage("hi")]
    seen: list[Context] = []

    async def transform(context: Context, *, turn: int, continue_reason: Any):
        seen.append(copy.deepcopy(context))
        context.system = "MUTATED"
        context.tools.clear()
        context.messages.append(UserMessage("injected"))
        return PreparedContext(
            messages=[UserMessage("hi")],
            estimated_input_tokens=5,
            reserved_output_tokens=3,
            prefix_hash="abc",
        )

    result = await agent_loop(
        original,
        stream_fn=bound,
        system="ORIGINAL",
        transform_context=transform,
        max_turns=2,
    )
    assert result.stop_reason is RunStopReason.COMPLETED
    assert original == [UserMessage("hi")]
    assert seen and seen[0].messages == [UserMessage("hi")]
    request = provider.calls[0]["context"]
    assert request.system == "ORIGINAL"
    assert request.messages == [UserMessage("hi")]

    async def invalid(context: Context, *, turn: int, continue_reason: Any):
        result_message = ToolResultMessage(
            tool_call_id="missing", tool_name="x", content="orphan"
        )
        return PreparedContext(messages=[result_message])

    result = await agent_loop(
        original,
        stream_fn=bound,
        system="ORIGINAL",
        transform_context=invalid,
        max_turns=2,
    )
    assert result.stop_reason is RunStopReason.ERROR
    assert result.turns == 0
    assert isinstance(result.error, Exception)
    assert "no matching tool call" in str(result.error)


async def test_prepare_failure_does_not_count_a_turn_and_keeps_events():
    provider = FauxProvider(
        scripts={"chat": [FauxChatScript(text="never")]}, sleep=_no_sleep
    )
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    events: list[Any] = []

    async def failing(context: Context, *, turn: int, continue_reason: Any):
        raise ContextBudgetError("does not fit")

    result = await agent_loop(
        [UserMessage("hi")],
        stream_fn=client.bind(CHAT),
        system="sys",
        transform_context=failing,
        on_event=events.append,
        max_turns=3,
    )
    assert result.stop_reason is RunStopReason.ERROR
    assert result.turns == 0
    assert isinstance(result.error, ContextBudgetError)
    assert provider.calls == []
    assert len([e for e in events if isinstance(e, RunEnd)]) == 1
    assert [e for e in events if isinstance(e, RunEnd)][0] == RunEnd(
        RunStopReason.ERROR, 0
    )

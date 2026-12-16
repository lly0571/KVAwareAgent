"""Context estimation, compaction, checkpoints and loop recovery."""

from __future__ import annotations

import asyncio
import copy
from typing import Any

import pytest

from agent_core.agent import (
    ContinueReason,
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


def test_usage_anchor_and_replay_thinking_for_qwen_and_deepseek():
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
        assert prepared.messages[0].content.startswith(SUMMARY_START)
        assert prepared.messages[0].content.endswith(SUMMARY_END)
        validate_history(list(prepared.messages))
        assert "Goal: keep the room number" in prepared.messages[0].content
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
        assert "U0" in summary_call.messages[0].content
        assert "hello" not in "".join(
            message.content
            for message in summary_call.messages
            if isinstance(message, UserMessage)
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

"""Real local-model acceptance for compaction and context recovery.

The test uses the local Chat service from ``examples/models.yaml`` and a
small explicit budget. It skips when the service is unreachable; a run that
answers without reading the file or without compacting is a failure, not a
pass, because neither proves the context path works.
"""

from __future__ import annotations

import copy
import secrets

import pytest

from agent_core.agent import (
    AgentTool,
    ContextCompacted,
    ContextPrepared,
    ContinueReason,
    RunEnd,
    RunStopReason,
    TextDelta,
    ToolEnd,
    ToolStart,
    agent_loop,
)
from agent_core.agent.context import (
    SUMMARY_START,
    ContextBudget,
    ContextManager,
)
from agent_core.ai import (
    AssistantMessage,
    Context,
    InputContent,
    ModelRef,
    RequestOptions,
    ToolResultMessage,
    UserMessage,
    extract_text,
)
from agent_core.ai.utils.serialize import validate_history
from kvagent.prompts import build_prompt, load_template
from kvagent.tools.coding.read import create_read_tool

pytestmark = pytest.mark.integration

FAST = ModelRef("local-chat", "fast")


def recording_stream(client, ref: ModelRef):
    """Wrap a bound model so every request context is copied and recorded."""
    bound = client.bind(ref)
    requests: list[tuple[Context, RequestOptions]] = []

    def stream_fn(context: Context, options: RequestOptions):  # type: ignore[no-untyped-def]
        requests.append((copy.deepcopy(context), options))
        return bound(context, options)

    return stream_fn, requests


async def test_local_model_reads_compacts_and_answers_with_random_fact(
    client, require, tmp_path
):
    require("chat")
    fact = "ROOM-" + secrets.token_hex(4).upper()
    lines = [f"Secret room code: {fact}", "Everything after this line is filler."]
    lines.extend(
        f"filler line {index}: the archive has no other code here"
        for index in range(1, 3001)
    )
    (tmp_path / "facts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    real_read = create_read_tool(tmp_path)
    read_calls = 0

    async def read_once(arguments: dict[str, object]) -> InputContent:
        nonlocal read_calls
        read_calls += 1
        if read_calls > 1:
            raise RuntimeError(
                "read has already been called once for this task; use the "
                "conversation summary instead of reading the file again"
            )
        return await real_read.execute(arguments)

    tools = [
        AgentTool(
            definition=real_read.definition,
            execute=read_once,
            concurrency_safe=True,
        )
    ]
    config = client.resolve(FAST).config
    protocol = getattr(config, "api", "openai-completions")
    prompt = build_prompt(
        preset="readonly",
        tools=tools,
        workspace=tmp_path,
        model_name="Qwen4-35B-A3B-NVFP4",
        provider_id="local-chat",
        model_id="fast",
        protocol=protocol,
        profile="qwen4-reasoning-effort",
        reasoning="off",
        include_project_instructions=False,
    )
    summary_template = load_template("summarize.md")
    update_template = load_template("update_summary.md")
    budget = ContextBudget(
        context_window=4096,
        reserved_output_tokens=512,
        keep_recent_tokens=1024,
        summary_max_tokens=1024,
    )
    stream_fn, requests = recording_stream(client, FAST)
    manager = ContextManager(
        budget=budget,
        stream_fn=stream_fn,
        summarize_template=summary_template,
        update_summary_template=update_template,
        replay_thinking=False,
        namespace=prompt.namespace,
        prefix_hash=prompt.prefix_hash,
    )
    events = []

    result = await agent_loop(
        [
            UserMessage(
                "Use the read tool to read facts.txt in the workspace, then tell "
                "me the room code printed on its first line. Answer with the code only."
            )
        ],
        stream_fn=stream_fn,
        tools=tools,
        system=prompt.system_text,
        max_turns=8,
        on_event=events.append,
        transform_context=manager.prepare,
    )

    starts = [event for event in events if isinstance(event, ToolStart)]
    ends = [event for event in events if isinstance(event, ToolEnd)]
    assert any(event.call.name == "read" for event in starts), (
        "the local model did not call read; this is not an acceptance pass"
    )
    assert read_calls >= 1
    assert (
        sum(
            1
            for event in ends
            if event.call.name == "read"
            and not event.result.is_error
            and fact in event.result.content
        )
        == 1
    )
    compacted = [event for event in events if isinstance(event, ContextCompacted)]
    assert compacted, (
        "the budget did not trigger compaction; acceptance was not exercised"
    )
    assert compacted[0].tokens_after < compacted[0].tokens_before
    assert compacted[0].context_version == 1
    assert compacted[0].summary_usage is not None
    assert compacted[0].summary_usage.input_tokens is not None
    assert compacted[0].summary_usage.input_tokens > 0
    assert compacted[0].summary_duration_ms is not None
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.error is None
    assert result.final_message is not None
    assert fact in result.final_message.content

    # The summary request saw the fact in the truncated tool result input and
    # used no tools. The final main request contains the synthetic summary
    # and the original question, but no raw tool result containing the fact.
    summary_calls = [
        (context, options)
        for context, options in requests
        if context.system == summary_template
    ]
    assert summary_calls
    summary_context, summary_options = summary_calls[0]
    assert summary_context.tools == []
    assert any(fact in message.content for message in summary_context.messages)
    assert summary_options.max_output_tokens == budget.summary_max_tokens

    main_calls = [(context, options) for context, options in requests if context.tools]
    assert main_calls
    final_context, _ = main_calls[-1]
    validate_history(final_context.messages)
    assert final_context.system == prompt.system_text
    assert final_context.tools == [tool.definition for tool in tools]
    assert isinstance(final_context.messages[0], UserMessage)
    summary_text = extract_text(final_context.messages[0].content)
    assert summary_text.startswith(SUMMARY_START)
    assert fact in summary_text
    assert any(
        isinstance(message, UserMessage)
        and "facts.txt" in extract_text(message.content)
        for message in final_context.messages
    )
    assert not any(
        isinstance(message, ToolResultMessage) and fact in extract_text(message.content)
        for message in final_context.messages
    )
    assert not any(
        isinstance(message, AssistantMessage) and fact in message.content
        for message in final_context.messages
    )
    assert (
        len(
            [
                event
                for event in events
                if isinstance(event, ContextPrepared)
                and event.continue_reason is ContinueReason.CONTEXT_RECOVERY
            ]
        )
        == 0
    )
    assert [event for event in events if isinstance(event, RunEnd)] == [
        RunEnd(RunStopReason.COMPLETED, result.turns)
    ]
    visible = "".join(event.text for event in events if isinstance(event, TextDelta))
    assert fact in visible


async def test_local_model_rolls_two_facts_into_one_checkpoint(client, require):
    require("chat")
    room = "ROOM-" + secrets.token_hex(4).upper()
    shelf = "SHELF-" + secrets.token_hex(4).upper()
    filler = " The remaining entries in this archive are blank." * 105
    question = UserMessage("Return the exact room and shelf codes, with no other text.")
    stream, requests = recording_stream(client, FAST)
    initial = load_template("summarize.md")
    update = load_template("update_summary.md")
    manager = ContextManager(
        budget=ContextBudget(
            context_window=4096,
            reserved_output_tokens=1024,
            keep_recent_tokens=16,
            summary_max_tokens=1024,
        ),
        stream_fn=stream,
        summarize_template=initial,
        update_summary_template=update,
    )
    result = await agent_loop(
        [
            UserMessage(f"Remember the room code {room} for checkout." + filler),
            AssistantMessage(content=f"I verified the shelf code {shelf}." + filler),
            question,
        ],
        stream_fn=stream,
        transform_context=manager.prepare,
        max_turns=1,
    )
    assert result.stop_reason == RunStopReason.COMPLETED, result.error
    assert result.turns == 1
    first, second, final = [ctx for ctx, _ in requests]
    assert first.system == initial and second.system == update
    first_text = extract_text(first.messages[0].content)
    second_text = extract_text(second.messages[0].content)
    final_text = extract_text(final.messages[0].content)
    assert room in first_text and shelf not in first_text
    assert room in second_text and shelf in second_text
    assert second_text.count(filler) == 1
    assert final.messages[1:] == [question]
    assert final_text.startswith(SUMMARY_START)
    assert manager.checkpoint is not None and manager.checkpoint.version == 1
    assert result.final_message is not None
    for code in (room, shelf):
        assert code in final_text
        assert code in result.final_message.content

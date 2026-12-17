"""Offline multimodal tests for Agent Core, estimation and compaction."""

from __future__ import annotations

import asyncio
import copy
import io
from typing import Any

import pytest

pytest.importorskip("PIL")

from PIL import Image

from agent_core.agent import (
    AgentTool,
    ContinueReason,
    RunStopReason,
    ToolEnd,
    ToolStart,
    agent_loop,
)
from agent_core.agent.context import (
    SUMMARY_START,
    CompactionError,
    ContextBudget,
    ContextManager,
)
from agent_core.agent.context.estimation import (
    HeuristicTokenEstimator,
    estimate_image_tokens,
)
from agent_core.ai import (
    AIClient,
    AssistantMessage,
    Context,
    ImageContent,
    Message,
    ModelCatalog,
    ModelRef,
    TextContent,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    Usage,
    UserMessage,
    extract_text,
)
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider
from agent_core.ai.utils.multimodal import (
    images_over_request_limit,
    iter_message_images,
)
from agent_core.ai.utils.serialize import validate_history

CATALOG = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {
                "chat": {
                    "model": "faux-chat",
                    "api": "faux-chat",
                    "supports_images": True,
                }
            },
        }
    }
}
CHAT = ModelRef("faux", "chat")


async def _no_sleep(_seconds: float) -> None:
    pass


def make_image(
    color: tuple[int, int, int] = (200, 20, 20), size=(24, 16)
) -> ImageContent:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "PNG")
    return ImageContent.from_bytes(buffer.getvalue())


def make_client(scripts: dict[str, Any]):
    provider = FauxProvider(scripts=scripts, sleep=_no_sleep)
    return (
        AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider}),
        provider,
    )


def make_manager(
    bound: Any,
    *,
    protocol: str = "openai-completions",
    window: int = 400,
    output: int = 50,
    keep: int = 10,
    summary: int = 80,
) -> ContextManager:
    return ContextManager(
        budget=ContextBudget(
            context_window=window,
            reserved_output_tokens=output,
            keep_recent_tokens=keep,
            summary_max_tokens=summary,
        ),
        stream_fn=bound,
        summarize_template="SUM",
        update_summary_template="UPD",
        protocol=protocol,
    )


def call_tool(name: str) -> dict[str, Any]:
    return {"id": "call-1", "name": name, "arguments": {}}


# ---------------------------------------------------------------------------
# Loop tool results and parallel ordering
# ---------------------------------------------------------------------------


async def test_tool_result_content_blocks_are_committed_and_replayed():
    image = make_image((240, 10, 10))
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(tool_calls=[call_tool("picture")]),
                FauxChatScript(text="I saw red."),
            ]
        }
    )

    async def execute(arguments: dict[str, Any]):
        return (TextContent("Read image file [image/png]"), image)

    tool = AgentTool(
        definition=ToolDefinition(name="picture"),
        execute=execute,
    )
    result = await agent_loop(
        [UserMessage("What color?")],
        stream_fn=client.bind(CHAT),
        tools=[tool],
    )
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 2
    assert isinstance(result.new_messages[1], ToolResultMessage)
    committed = result.new_messages[1]
    assert committed.content == (TextContent("Read image file [image/png]"), image)
    replay = [
        message
        for message in provider.calls[1]["context"].messages
        if isinstance(message, ToolResultMessage)
    ]
    assert replay[0].tool_call_id == "call-1"
    assert replay[0].content[1] == image


@pytest.mark.parametrize(
    "bad_output",
    [123, {"text": "x"}, None, [], [object()], ("not a block",)],
)
async def test_invalid_tool_output_is_backfilled_without_stringifying(
    bad_output: Any,
):
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(tool_calls=[call_tool("bad")]),
                FauxChatScript(text="Recovered."),
            ]
        }
    )

    async def execute(arguments: dict[str, Any]):
        return bad_output

    tool = AgentTool(definition=ToolDefinition(name="bad"), execute=execute)
    result = await agent_loop(
        [UserMessage("go")], stream_fn=client.bind(CHAT), tools=[tool]
    )
    assert result.stop_reason is RunStopReason.COMPLETED
    tool_error = result.new_messages[1]
    assert isinstance(tool_error, ToolResultMessage)
    assert tool_error.tool_call_id == "call-1"
    assert tool_error.is_error is True
    assert isinstance(tool_error.content, str)
    assert "returned invalid content" in tool_error.content
    assert "object object" not in tool_error.content
    # The next request still sees a valid paired tool error.
    replay = [
        message
        for message in provider.calls[1]["context"].messages
        if isinstance(message, ToolResultMessage)
    ]
    assert [message.tool_call_id for message in replay] == ["call-1"]
    assert replay[0].is_error is True


async def test_parallel_tools_complete_out_of_order_but_keep_image_ownership():
    image_a = make_image((250, 0, 0))
    image_b = make_image((0, 0, 250))
    finished: list[str] = []
    release_a = asyncio.Event()
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {"id": "call_a", "name": "read_a", "arguments": {}},
                        {"id": "call_b", "name": "read_b", "arguments": {}},
                    ]
                ),
                FauxChatScript(text="a is red and b is blue"),
            ]
        }
    )

    async def execute_a(arguments: dict[str, Any]):
        await release_a.wait()
        finished.append("a")
        return (TextContent("A"), image_a)

    async def execute_b(arguments: dict[str, Any]):
        finished.append("b")
        release_a.set()
        return (TextContent("B"), image_b)

    tools = [
        AgentTool(
            definition=ToolDefinition(name="read_a"),
            execute=execute_a,
            concurrency_safe=True,
        ),
        AgentTool(
            definition=ToolDefinition(name="read_b"),
            execute=execute_b,
            concurrency_safe=True,
        ),
    ]
    events: list[Any] = []
    result = await agent_loop(
        [UserMessage("compare")],
        stream_fn=client.bind(CHAT),
        tools=tools,
        on_event=events.append,
    )
    assert result.stop_reason is RunStopReason.COMPLETED
    assert finished == ["b", "a"]
    results = [
        message
        for message in result.new_messages
        if isinstance(message, ToolResultMessage)
    ]
    assert [result.tool_call_id for result in results] == ["call_a", "call_b"]
    assert results[0].content[1] == image_a
    assert results[1].content[1] == image_b
    ends = [event for event in events if isinstance(event, ToolEnd)]
    assert [event.call.id for event in ends] == ["call_b", "call_a"]
    assert [event.result.tool_call_id for event in ends] == ["call_b", "call_a"]
    replay = [
        message
        for message in provider.calls[1]["context"].messages
        if isinstance(message, ToolResultMessage)
    ]
    assert [(m.tool_call_id, m.content[1]) for m in replay] == [
        ("call_a", image_a),
        ("call_b", image_b),
    ]
    starts = [event for event in events if isinstance(event, ToolStart)]
    assert [event.call.id for event in starts] == ["call_a", "call_b"]


# ---------------------------------------------------------------------------
# Estimation and usage anchors
# ---------------------------------------------------------------------------


def test_image_estimation_uses_dimensions_not_base64_and_protocol_overhead():
    red = make_image((255, 0, 0))
    # Same dimensions, different bytes/content.
    noise = Image.new("RGB", (24, 16))
    for x in range(24):
        for y in range(16):
            noise.putpixel((x, y), (x * 10 % 256, y * 15 % 256, 17))
    buffer = io.BytesIO()
    noise.save(buffer, "PNG")
    noisy = ImageContent.from_bytes(buffer.getvalue())
    assert red.data != noisy.data
    assert estimate_image_tokens(red) == estimate_image_tokens(noisy)
    assert estimate_image_tokens(red) == max(64, 1 * 1) + 2

    messages = [
        UserMessage(content=(TextContent("look"), red)),
        AssistantMessage(content="", tool_calls=[ToolCall("c1", "read")]),
        ToolResultMessage("c1", "read", (TextContent("A"), noisy)),
    ]
    inline = HeuristicTokenEstimator(api="vllm-completions")
    batch = HeuristicTokenEstimator(api="openai-completions")
    inline_context = inline.estimate_context(Context(messages=messages))
    batch_context = batch.estimate_context(Context(messages=messages))
    assert batch_context > inline_context
    assert inline.estimate_messages(messages) == inline_context - 2
    assert batch.estimate_messages(messages) == batch_context - 2
    # A fixed conservative budget replaces the dimension policy.
    fixed = HeuristicTokenEstimator(image_tokens_per_image=700)
    assert fixed.estimate_message(UserMessage(content=(red,))) == 704


async def test_usage_anchor_does_not_double_count_images():
    image = make_image((10, 200, 10))
    for protocol in ("vllm-completions", "openai-completions"):
        client, _ = make_client({"chat": FauxChatScript(text="unused")})
        bound = client.bind(CHAT)
        manager = make_manager(bound, protocol=protocol, window=100000)
        history = [
            UserMessage(content=(TextContent("look"), image)),
            AssistantMessage(content="", tool_calls=[ToolCall("c1", "read")]),
            ToolResultMessage("c1", "read", (TextContent("pic"), image)),
        ]
        prepared = await manager.prepare(
            Context(messages=history),
            turn=1,
            continue_reason=ContinueReason.INITIAL,
        )
        assert prepared.feedback is not None
        prepared.feedback.record_response(
            AssistantMessage(content="done", usage=Usage(input_tokens=500))
        )
        history.extend([AssistantMessage(content="done"), UserMessage("follow-up")])
        nxt = await manager.prepare(
            Context(messages=copy.deepcopy(history)),
            turn=2,
            continue_reason=ContinueReason.TOOL_RESULTS,
        )
        estimator = manager.estimator
        assert isinstance(estimator, HeuristicTokenEstimator)
        assert nxt.estimated_input_tokens == 500 + estimator.estimate_messages(
            history[-2:]
        )
        assert manager.anchor is not None
        assert manager.anchor.input_tokens == 500


# ---------------------------------------------------------------------------
# Multimodal compaction
# ---------------------------------------------------------------------------


async def test_compaction_drops_summarized_images_from_projection():
    current = make_image((0, 255, 0))
    tool_image = make_image((0, 0, 255))
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(text="the earlier image was blue"),
                FauxChatScript(text="answer"),
            ]
        }
    )
    manager = make_manager(client.bind(CHAT), window=310, output=70, keep=5, summary=40)
    history = [
        UserMessage(content=(TextContent("current question"), current)),
        AssistantMessage(content="", tool_calls=[ToolCall("c1", "read")]),
        ToolResultMessage("c1", "read", (TextContent("tool picture"), tool_image)),
    ]
    await manager.prepare(
        Context(messages=history),
        turn=1,
        continue_reason=ContinueReason.CONTEXT_RECOVERY,
    )
    result = await agent_loop(
        history,
        stream_fn=client.bind(CHAT),
        tools=[],
        transform_context=manager.prepare,
        max_turns=1,
    )
    assert result.stop_reason is RunStopReason.COMPLETED, result.error
    assert manager.checkpoint is not None
    assert manager.checkpoint.version == 1
    assert "the earlier image was blue" in manager.checkpoint.summary

    summary_request = provider.calls[0]["context"]
    summary_message = summary_request.messages[0]
    assert isinstance(summary_message, UserMessage)
    assert not isinstance(summary_message.content, str)
    summary_images = [
        block for block in summary_message.content if isinstance(block, ImageContent)
    ]
    assert summary_images == [current, tool_image]
    summary_text = extract_text(summary_message.content)
    assert "current question" in summary_text
    assert "tool_result id=c1 name=read status=ok" in summary_text
    assert tool_image.mime_type in summary_text

    final_request = provider.calls[-1]["context"]
    validate_history(list(final_request.messages))
    assert final_request.messages[0].content.startswith(SUMMARY_START)
    assert "the earlier image was blue" in final_request.messages[0].content
    assert final_request.messages[1] == UserMessage("current question")
    assert list(iter_message_images(final_request.messages)) == []
    assert list(iter_message_images(history)) == [current, tool_image]
    follow_up = await manager.prepare(
        Context(messages=[*history, *result.new_messages, UserMessage("What color?")]),
        turn=2,
        continue_reason=ContinueReason.TOOL_RESULTS,
    )
    assert list(iter_message_images(follow_up.messages)) == []
    assert follow_up.messages[0] == final_request.messages[0]


@pytest.mark.parametrize(("count", "payload_bytes"), [(9, 0), (5, 3 * 1024 * 1024)])
async def test_image_pressure_compacts_even_when_tokens_fit(
    count: int, payload_bytes: int
):
    image = make_image()
    if payload_bytes:
        image = ImageContent(
            data=image.data.ljust(payload_bytes, b"\0"),
            mime_type=image.mime_type,
            width=image.width,
            height=image.height,
        )
    # The summary may cost more tokens than the compacted small image.
    client, provider = make_client({"chat": FauxChatScript(text="details " * 50)})
    manager = make_manager(
        client.bind(CHAT), window=4096, output=100, keep=2000, summary=256
    )
    history: list[Message] = [
        UserMessage((TextContent(f"image {i}"), image)) for i in range(count)
    ]
    context = Context(messages=history)
    assert manager.estimator.estimate_context(context) + 100 < 4096
    assert images_over_request_limit(history)
    at_limit = await manager.prepare(
        Context(messages=history[:-1]),
        turn=1,
        continue_reason=ContinueReason.INITIAL,
    )
    assert at_limit.compaction is None

    prepared = await manager.prepare(
        context, turn=2, continue_reason=ContinueReason.TOOL_RESULTS
    )
    assert prepared.compaction is not None
    assert prepared.compaction.trigger_reason == "image_pressure"
    assert prepared.compaction.tokens_after >= prepared.compaction.tokens_before
    assert list(iter_message_images(prepared.messages)) == [image] * (count - 1)
    assert list(iter_message_images(provider.calls[0]["context"].messages)) == [image]
    assert context.messages == history


async def test_compaction_truncates_tool_text_but_keeps_its_image():
    image = make_image((120, 60, 20))
    client, provider = make_client(
        {"chat": [FauxChatScript(text="summary"), FauxChatScript(text="answer")]}
    )
    manager = make_manager(client.bind(CHAT), window=900, output=50, keep=5, summary=50)
    text = "x" * 2500
    history = [
        UserMessage("old question"),
        AssistantMessage(content="", tool_calls=[ToolCall("c1", "read")]),
        ToolResultMessage(
            "c1", "read", (TextContent(text), image, TextContent("tail"))
        ),
        UserMessage("final"),
    ]
    result = await agent_loop(
        history,
        stream_fn=client.bind(CHAT),
        tools=[],
        transform_context=manager.prepare,
        max_turns=1,
    )
    assert result.stop_reason is RunStopReason.COMPLETED, result.error
    summary_message = provider.calls[0]["context"].messages[0]
    assert isinstance(summary_message, UserMessage)
    assert not isinstance(summary_message.content, str)
    images = [b for b in summary_message.content if isinstance(b, ImageContent)]
    assert images == [image]
    summary_text = extract_text(summary_message.content)
    assert "x" * 2001 not in summary_text
    assert "504 of 2504 characters omitted" in summary_text
    assert "tool_result id=c1 name=read status=ok" in summary_text


async def test_rolling_summary_splits_image_batches_at_request_limits():
    images = [make_image((index * 20 % 256, 0, 0)) for index in range(10)]
    client, provider = make_client(
        {
            "chat": [
                *(FauxChatScript(text=f"summary {i}") for i in range(6)),
                FauxChatScript(text="final answer"),
            ]
        }
    )
    manager = make_manager(
        client.bind(CHAT), window=700, output=100, keep=10, summary=150
    )
    history = [
        UserMessage(content=(TextContent(f"m{i}"), image))
        for i, image in enumerate(images)
    ] + [UserMessage("final question")]
    result = await agent_loop(
        history,
        stream_fn=client.bind(CHAT),
        tools=[],
        transform_context=manager.prepare,
        max_turns=1,
    )
    assert result.stop_reason is RunStopReason.COMPLETED, result.error
    assert manager.checkpoint is not None
    assert manager.checkpoint.version == 1
    summary_calls = provider.calls[:-1]
    assert len(summary_calls) >= 2
    total_summarized_images = 0
    for call in summary_calls:
        context = call["context"]
        images_in_call = 0
        for message in context.messages:
            if isinstance(message, UserMessage) and not isinstance(
                message.content, str
            ):
                images_in_call += sum(
                    1 for block in message.content if isinstance(block, ImageContent)
                )
        assert images_in_call <= 8
        total_summarized_images += images_in_call
    assert total_summarized_images >= 8
    final_context = provider.calls[-1]["context"]
    validate_history(list(final_context.messages))
    assert final_context.messages[-1] == UserMessage("final question")
    assert final_context.messages[0].content.startswith(SUMMARY_START)


async def test_single_unit_over_image_limit_fails_without_network_or_checkpoint():
    images = [make_image((index * 20 % 256, 100, 0)) for index in range(9)]
    client, provider = make_client({"chat": FauxChatScript(text="unused")})
    manager = make_manager(
        client.bind(CHAT), window=4000, output=50, keep=10, summary=100
    )
    history: list[Message] = [
        UserMessage(content=tuple(images)),
        UserMessage("final question"),
    ]
    with pytest.raises(CompactionError, match="one complete message unit"):
        await manager.prepare(
            Context(messages=history),
            turn=1,
            continue_reason=ContinueReason.CONTEXT_RECOVERY,
        )
    assert provider.requests == 0
    assert manager.checkpoint is None

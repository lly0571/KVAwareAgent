"""Real-service acceptance for the OpenAI-compatible chat adapter.

Target: ``Qwen4-35B-A3B-NVFP4`` on vLLM at ``http://localhost:18001/v1``.
"""

from __future__ import annotations

import asyncio

import pytest

from agent_core.ai import (
    Context,
    ModelRef,
    RequestOptions,
    StreamDone,
    TextDelta,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
)

pytestmark = pytest.mark.integration

THINKER = ModelRef("local-chat", "thinker")
FAST = ModelRef("local-chat", "fast")


@pytest.mark.asyncio
async def test_stream_text_with_reasoning_and_tail_usage(client, require):
    require("chat")
    events = []
    async for event in client.stream(
        THINKER, Context(messages=[UserMessage(content="用一句话介绍北京。")])
    ):
        events.append(event)
    types = [type(e).__name__ for e in events]
    assert types[0] == "StreamStart"
    assert types[-1] == "StreamDone"
    assert types.count("StreamDone") == 1 and "StreamError" not in types
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.message.content.strip(), done.message
    # Qwen4 may answer simple questions directly even at high effort.
    if done.message.thinking:
        assert (
            types.index("ThinkingStart")
            < types.index("ThinkingDelta")
            < types.index("ThinkingEnd")
            < types.index("TextStart")
        )
    else:
        assert not any(name.startswith("Thinking") for name in types)
    assert done.message.stop_reason == "stop"
    usage = done.message.usage
    assert usage is not None
    assert usage.input_tokens and usage.input_tokens > 0
    assert usage.output_tokens and usage.output_tokens > 0
    assert usage.reasoning_tokens is not None
    if done.message.thinking:
        assert usage.reasoning_tokens > 0
    else:
        assert usage.reasoning_tokens == 0
    # reasoning tokens are a subset of output tokens and never added on top
    assert usage.reasoning_tokens < usage.output_tokens
    assert usage.cache_read_tokens is not None and usage.cache_write_tokens is not None
    assert usage.duration_ms and usage.duration_ms > 0


@pytest.mark.asyncio
async def test_reasoning_off_yields_no_thinking(client, require):
    require("chat")
    events = []
    async for event in client.stream(
        FAST,
        Context(messages=[UserMessage(content="只回答数字：9.11 和 9.9 哪个大？")]),
    ):
        events.append(event)
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.message.thinking is None
    assert done.message.usage is not None
    assert not any(
        isinstance(e, TextDelta) is False and type(e).__name__.startswith("Thinking")
        for e in events
    )
    assert done.message.usage.reasoning_tokens == 0


@pytest.mark.asyncio
async def test_tool_call_backfill_and_final_answer(client, require):
    require("chat")
    weather = ToolDefinition(
        name="get_weather",
        description="获取指定城市的当前天气",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string", "description": "城市名"}},
            "required": ["city"],
        },
    )
    context = Context(
        system="你是助手。需要实时信息时调用工具，拿到结果后用中文简要回答。",
        tools=[weather],
        messages=[UserMessage(content="北京现在天气怎么样？")],
    )
    first = await client.complete(FAST, context)
    assert first.tool_calls, first
    assert first.stop_reason == "tool_calls"
    call = first.tool_calls[0]
    assert call.name == "get_weather"
    assert call.parse_error is None
    assert "北京" in call.arguments.get("city", "")
    context.messages.append(first)
    context.messages.append(
        ToolResultMessage(
            tool_call_id=call.id,
            tool_name="get_weather",
            content='{"weather": "晴", "temp_c": 8}',
        )
    )
    final = await client.complete(FAST, context)
    assert final.tool_calls == []
    assert final.stop_reason == "stop"
    assert "晴" in final.content or "8" in final.content


@pytest.mark.asyncio
async def test_stream_events_for_tool_call(client, require):
    require("chat")
    tools = [
        ToolDefinition(
            name="get_weather",
            description="获取指定城市的当前天气",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string", "description": "城市名"}},
                "required": ["city"],
            },
        )
    ]
    events = []
    async for event in client.stream(
        FAST,
        Context(
            system="你必须通过调用提供的工具来获取天气信息，不要直接猜测或拒绝。",
            tools=tools,
            messages=[UserMessage(content="查一下上海现在天气怎么样。")],
        ),
    ):
        events.append(event)
    names = [type(e).__name__ for e in events]
    assert (
        "ToolCallStart" in names and "ToolCallDelta" in names and "ToolCallEnd" in names
    )
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.message.tool_calls[0].name == "get_weather"
    assert "上海" in done.message.tool_calls[0].arguments.get("city", "")


@pytest.mark.asyncio
async def test_cancel_closes_stream(client, require):
    require("chat")
    received: list[str] = []

    async def consume() -> None:
        async for event in client.stream(
            THINKER,
            Context(messages=[UserMessage(content="写一篇 300 字的短文介绍长城。")]),
        ):
            if isinstance(event, TextDelta):
                received.append(event.text)
                if len(received) >= 3:
                    raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await consume()
    assert len(received) >= 3


@pytest.mark.asyncio
async def test_per_call_override_does_not_pollute_config(client, require):
    require("chat")
    config = client.resolve(THINKER).config
    before = config.model_dump()
    message = await client.complete(
        THINKER,
        Context(messages=[UserMessage(content="说'好'")]),
        options=RequestOptions(reasoning="off", max_output_tokens=8, temperature=0),
    )
    assert message.usage.reasoning_tokens == 0
    assert client.resolve(THINKER).config.model_dump() == before

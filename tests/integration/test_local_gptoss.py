"""Real-service acceptance for the GPT-OSS harmony chat adapter.

Target: ``gpt-oss-20b`` on vLLM at ``http://localhost:18002/v1``.

The deployment must serve the model with ``--enable-auto-tool-choice``
and ``--tool-call-parser openai`` (the registered name for the gpt-oss
harmony parser). Without ``--enable-auto-tool-choice`` the tool parser
is never wired into ``HarmonyParser``, the harmony ``<|call|>`` token
is part of the model's EOS list, generation stops at the call marker
and no ``tool_calls`` are returned; the tool-call test below skips
itself in that case.
"""

from __future__ import annotations

import pytest

from agent_core.ai import (
    Context,
    ModelRef,
    RequestOptions,
    StreamDone,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
)

pytestmark = pytest.mark.integration

GPT_OSS = ModelRef("local-gptoss", "thinker")


@pytest.mark.asyncio
async def test_stream_text_with_reasoning_and_tail_usage(client, require):
    require("gptoss")
    events = []
    async for event in client.stream(
        GPT_OSS, Context(messages=[UserMessage(content="用一句话介绍北京。")])
    ):
        events.append(event)
    types = [type(e).__name__ for e in events]
    assert types[0] == "StreamStart"
    assert types[-1] == "StreamDone"
    assert types.count("StreamDone") == 1 and "StreamError" not in types
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.message.content.strip(), done.message
    # gpt-oss always reasons, but the analysis channel may be short; keep
    # the ordering check conditional like the Qwen acceptance test.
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
    # vLLM reports reasoning tokens in completion_tokens_details.
    assert usage.reasoning_tokens is not None
    if done.message.thinking:
        assert usage.reasoning_tokens > 0
    assert usage.reasoning_tokens < usage.output_tokens
    assert usage.duration_ms and usage.duration_ms > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("level", ["low", "high"])
async def test_reasoning_levels_are_accepted(client, require, level):
    require("gptoss")
    message = await client.complete(
        GPT_OSS,
        Context(messages=[UserMessage(content="只回答数字：9.11 和 9.9 哪个大？")]),
        options=RequestOptions(reasoning=level, max_output_tokens=2048),
    )
    assert message.content.strip()
    assert message.stop_reason == "stop"
    assert message.usage is not None and message.usage.output_tokens > 0


@pytest.mark.asyncio
async def test_per_call_override_does_not_pollute_config(client, require):
    require("gptoss")
    config = client.resolve(GPT_OSS).config
    before = config.model_dump()
    message = await client.complete(
        GPT_OSS,
        Context(messages=[UserMessage(content="说'好'")]),
        options=RequestOptions(reasoning="low", max_output_tokens=64, temperature=0),
    )
    assert message.content.strip()
    assert client.resolve(GPT_OSS).config.model_dump() == before


@pytest.mark.asyncio
async def test_tool_call_backfill_and_final_answer(client, require):
    require("gptoss")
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
    first = await client.complete(GPT_OSS, context)
    if not first.tool_calls and first.stop_reason == "stop":
        pytest.skip(
            "deployment does not parse harmony tool calls; serve the model "
            "with --enable-auto-tool-choice --tool-call-parser openai"
        )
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
    final = await client.complete(GPT_OSS, context)
    assert final.tool_calls == []
    assert final.stop_reason == "stop"
    assert "晴" in final.content or "8" in final.content

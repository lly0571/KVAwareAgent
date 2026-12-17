"""Offline tests for the OpenAI-compatible chat adapter."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

import httpx
import pytest

from agent_core.ai.api.openai_completions import (
    OpenAICompletionsAdapter,
    build_request_body,
    wire_projection,
)
from agent_core.ai.compat import resolve_profile
from agent_core.ai.errors import (
    APIStatusError,
    APITimeoutError,
    ConfigError,
    ProtocolError,
    RateLimitError,
    ServiceRefusalError,
    StreamInterruptedError,
)
from agent_core.ai.events import (
    StreamDone,
    StreamError,
    StreamEvent,
    TextDelta,
    ThinkingDelta,
    ThinkingEnd,
    ThinkingStart,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
)
from agent_core.ai.models import (
    ChatModelConfig,
    ModelCatalog,
    ModelEntry,
    ModelRef,
    OpenAICompatibleProviderConfig,
    ReasoningConfig,
)
from agent_core.ai.providers.openai_compatible import OpenAICompatibleProvider
from agent_core.ai.types import (
    AssistantMessage,
    Context,
    RequestOptions,
    RetryPolicy,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
)
from tests.ai.conftest import (
    RecordingSleep,
    RequestRecorder,
    delta_chunk,
    full_usage,
    make_entry,
    make_provider,
    sse,
    sse_response,
    usage_chunk,
)

ADAPTER = OpenAICompletionsAdapter()
FAST_RETRY = RetryPolicy(max_retries=2, base_delay=0.1, jitter=0.0)
OK_BODY = sse(delta_chunk(content="ok"), delta_chunk(finish_reason="stop"))


def ok_handler(body: bytes):
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response(body)

    return handler


async def collect(
    adapter: OpenAICompletionsAdapter,
    provider: OpenAICompatibleProvider,
    entry: ModelEntry,
    context: Context,
    options: RequestOptions,
) -> list[StreamEvent]:
    return [event async for event in adapter.stream(provider, entry, context, options)]


# ---------------------------------------------------------------------------
# 1. Message conversion and request snapshot
# ---------------------------------------------------------------------------


def test_request_snapshot_messages_tools_and_max_tokens() -> None:
    context = Context(
        system="sys prompt",
        messages=[
            UserMessage("hello", name="alice"),
            AssistantMessage(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="get_weather",
                        raw_arguments='{"city": "SF"}',
                    )
                ],
            ),
            ToolResultMessage(
                tool_call_id="call_1",
                tool_name="get_weather",
                content="sunny",
                is_error=True,
            ),
        ],
        tools=[
            ToolDefinition(
                name="zeta",
                description="second",
                parameters={"z": {"y": 1}, "a": 2},
            ),
            ToolDefinition(name="alpha", description="first"),
        ],
    )
    config = make_entry(stream_usage=False, max_output_tokens=100).config
    assert isinstance(config, ChatModelConfig)
    body = build_request_body(config, context, RequestOptions(max_output_tokens=50))

    assert body["messages"] == [
        {"role": "system", "content": "sys prompt"},
        {"role": "user", "content": "hello", "name": "alice"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "SF"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ]
    assert "is_error" not in body["messages"][3]
    assert "stream_options" not in body
    assert body["max_tokens"] == 50
    assert [tool["function"]["name"] for tool in body["tools"]] == ["alpha", "zeta"]
    assert body["tools"][1]["function"]["parameters"] == {"a": 2, "z": {"y": 1}}
    assert body["stream"] is True
    assert "tool_choice" not in body


# ---------------------------------------------------------------------------
# 2. Interleaved tool calls
# ---------------------------------------------------------------------------


async def test_interleaved_tool_calls() -> None:
    body = sse(
        delta_chunk(
            tool_calls=[
                {
                    "index": 0,
                    "id": "call_a",
                    "function": {"name": "alpha", "arguments": ""},
                }
            ]
        ),
        delta_chunk(
            tool_calls=[
                {
                    "index": 1,
                    "id": "call_b",
                    "function": {"name": "beta", "arguments": ""},
                }
            ]
        ),
        delta_chunk(tool_calls=[{"index": 0, "function": {"arguments": '{"x":'}}]),
        delta_chunk(tool_calls=[{"index": 1, "function": {"arguments": '{"y":'}}]),
        delta_chunk(tool_calls=[{"index": 0, "function": {"arguments": '"1"}'}}]),
        delta_chunk(tool_calls=[{"index": 1, "function": {"arguments": '"2"}'}}]),
        delta_chunk(finish_reason="tool_calls"),
    )
    recorder = RequestRecorder()
    provider = make_provider(recorder.handler_for([ok_handler(body)]))
    events = await collect(
        ADAPTER,
        provider,
        make_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )

    starts = [e for e in events if isinstance(e, ToolCallStart)]
    assert [(e.index, e.id, e.name) for e in starts] == [
        (0, "call_a", "alpha"),
        (1, "call_b", "beta"),
    ]
    deltas = [e for e in events if isinstance(e, ToolCallDelta)]
    assert [(e.index, e.arguments_delta) for e in deltas] == [
        (0, '{"x":'),
        (1, '{"y":'),
        (0, '"1"}'),
        (1, '"2"}'),
    ]
    ends = [e for e in events if isinstance(e, ToolCallEnd)]
    assert [e.index for e in ends] == [0, 1]
    assert ends[0].tool_call.arguments == {"x": "1"}
    assert ends[1].tool_call.arguments == {"y": "2"}
    assert ends[0].tool_call.parse_error is None

    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.message.stop_reason == "tool_calls"
    assert done.attempts == 1
    assert [c.id for c in done.message.tool_calls] == ["call_a", "call_b"]
    await provider.close()


# ---------------------------------------------------------------------------
# 3. Truncated tool call
# ---------------------------------------------------------------------------


async def test_truncated_tool_call_reports_parse_error() -> None:
    body = sse(
        delta_chunk(
            tool_calls=[
                {
                    "index": 0,
                    "id": "call_x",
                    "function": {"name": "alpha", "arguments": ""},
                }
            ]
        ),
        delta_chunk(tool_calls=[{"index": 0, "function": {"arguments": '{"x": '}}]),
        delta_chunk(finish_reason="length"),
    )
    provider = make_provider(ok_handler(body))
    events = await collect(
        ADAPTER,
        provider,
        make_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )

    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.message.stop_reason == "length"
    call = done.message.tool_calls[0]
    assert call.arguments == {}
    assert call.parse_error is not None
    assert call.raw_arguments == '{"x": '
    await provider.close()


# ---------------------------------------------------------------------------
# 4. Stream termination and tail-only usage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("done", [False, True])
async def test_missing_finish_reason_keeps_partial_message(done: bool) -> None:
    body = sse(
        delta_chunk(reasoning="thinking"),
        delta_chunk(content="partial"),
        usage_chunk(full_usage(prompt_tokens=7)),
        done=done,
    )
    recorder = RequestRecorder()
    provider = make_provider(recorder.handler_for([ok_handler(body)]))
    events = await collect(ADAPTER, provider, make_entry(), Context(), RequestOptions())
    await provider.close()

    assert len(recorder.bodies) == 1
    assert not any(isinstance(e, StreamDone) for e in events)
    error = events[-1]
    assert isinstance(error, StreamError)
    assert isinstance(error.error, StreamInterruptedError)
    partial = error.error.partial_message
    assert partial is not None and partial.stop_reason is None
    assert partial.thinking == "thinking" and partial.content == "partial"
    assert partial.usage is not None and partial.usage.input_tokens == 7


@pytest.mark.parametrize("reason", [None, "error"])
async def test_abnormal_finish_never_finalizes_tool(reason: str | None) -> None:
    call = {
        "index": 0,
        "id": "call_a",
        "function": {"name": "alpha", "arguments": "{}"},
    }
    body = sse(delta_chunk(tool_calls=[call], finish_reason=reason), done=False)
    provider = make_provider(ok_handler(body))
    events = await collect(ADAPTER, provider, make_entry(), Context(), RequestOptions())
    await provider.close()

    assert not any(isinstance(e, (ToolCallEnd, StreamDone)) for e in events)
    error = events[-1]
    assert isinstance(error, StreamError)
    assert isinstance(
        error.error, StreamInterruptedError if reason is None else ProtocolError
    )
    partial = error.error.partial_message
    assert partial is not None and partial.stop_reason is None
    assert partial.tool_calls[0].raw_arguments == "{}"


async def test_tail_only_usage_merges_and_reasoning_not_added() -> None:
    body = sse(
        delta_chunk(content="hello"),
        usage_chunk({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}),
        delta_chunk(finish_reason="stop"),
        usage_chunk(
            full_usage(
                prompt_tokens=10,
                completion_tokens=20,
                cached_tokens=8,
                created_cache_tokens=3,
                reasoning_tokens=5,
            )
        ),
    )
    provider = make_provider(ok_handler(body))
    events = await collect(
        ADAPTER,
        provider,
        make_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )

    done = events[-1]
    assert isinstance(done, StreamDone)
    usage = done.message.usage
    assert usage is not None
    assert usage.input_tokens == 10
    assert usage.output_tokens == 20
    assert usage.cache_read_tokens == 8
    assert usage.cache_write_tokens == 3
    assert usage.reasoning_tokens == 5
    assert usage.duration_ms is not None and usage.duration_ms >= 0
    await provider.close()


async def test_usage_only_in_final_chunk() -> None:
    body = sse(
        delta_chunk(content="hi"),
        delta_chunk(finish_reason="stop"),
        usage_chunk(full_usage(prompt_tokens=4, completion_tokens=7, cached_tokens=2)),
    )
    provider = make_provider(ok_handler(body))
    events = await collect(
        ADAPTER,
        provider,
        make_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.message.usage is not None
    assert done.message.usage.input_tokens == 4
    assert done.message.usage.output_tokens == 7
    assert done.message.usage.cache_read_tokens == 2
    await provider.close()


# ---------------------------------------------------------------------------
# 5. Reasoning
# ---------------------------------------------------------------------------


def qwen_entry(default: str = "on"):
    return make_entry(
        profile="qwen-thinking-toggle",
        reasoning=ReasoningConfig(supported=["on", "off"], default=default),
    )


@pytest.mark.parametrize(
    ("name", "level", "sampling"),
    [("thinker", "high", (1.0, 0.95, 20)), ("fast", "off", (0.0, 1.0, 1))],
)
def test_example_qwen4_presets(name, level, sampling):
    catalog = ModelCatalog.from_yaml(Path(__file__).parents[2] / "examples/models.yaml")
    config = catalog.resolve(ModelRef("local-chat", name)).config
    assert isinstance(config, ChatModelConfig)
    body = build_request_body(
        config, Context(messages=[UserMessage("go")]), RequestOptions()
    )
    assert body["chat_template_kwargs"] == {
        "reasoning_effort": level,
        "preserve_thinking": True,
    }
    assert "reasoning_effort" not in body
    assert (body["temperature"], body["top_p"], body["top_k"]) == sampling


async def test_qwen4_effort_wire_format_and_sampling():
    catalog = ModelCatalog.from_yaml(Path(__file__).parents[2] / "examples/models.yaml")
    entry = catalog.resolve(ModelRef("local-chat", "thinker"))
    recorder = RequestRecorder()
    provider = make_provider(recorder.handler_for([ok_handler(OK_BODY)]))
    try:
        for level in ("low", "xhigh", "off", None):
            events = await collect(
                ADAPTER,
                provider,
                entry,
                Context(messages=[UserMessage("go")]),
                RequestOptions(reasoning=level),
            )
            assert isinstance(events[-1], StreamDone)
            body = recorder.bodies[-1]
            assert body["chat_template_kwargs"] == {
                "reasoning_effort": level or "high",
                "preserve_thinking": True,
            }
            assert "reasoning_effort" not in body
            assert body["temperature"] == (0.7 if level == "off" else 1.0)
            assert body["top_p"] == (0.8 if level == "off" else 0.95)
            assert body["top_k"] == 20
            assert body["min_p"] == 0
            assert body["presence_penalty"] == (1.5 if level == "off" else 0)
            assert body["repetition_penalty"] == 1
    finally:
        await provider.close()


@pytest.mark.parametrize(
    "options",
    [
        RequestOptions(reasoning="medium"),
        RequestOptions(extra_body={"reasoning_effort": "high"}),
        RequestOptions(extra_body={"chat_template_kwargs": {"enable_thinking": False}}),
        RequestOptions(
            extra_body={"chat_template_kwargs": {"reasoning_effort": "off"}}
        ),
    ],
)
def test_qwen4_rejects_invalid_and_conflicting_controls(options):
    config = ChatModelConfig(
        model="m",
        api="openai-completions",
        profile="qwen4-reasoning-effort",
        reasoning=ReasoningConfig(supported=["high"], default="high"),
    )
    with pytest.raises(ConfigError, match="reasoning"):
        build_request_body(config, Context(messages=[UserMessage("go")]), options)


def test_qwen4_keeps_explicit_sampling_and_other_template_options():
    config = ChatModelConfig(
        model="m",
        api="openai-completions",
        profile="qwen4-reasoning-effort",
        reasoning=ReasoningConfig(supported=["off"], default="off"),
        extra_body={"chat_template_kwargs": {"preserve_thinking": False}},
    )
    body = build_request_body(
        config,
        Context(messages=[UserMessage("go")]),
        RequestOptions(temperature=0, extra_body={"presence_penalty": 0}),
    )
    assert body["chat_template_kwargs"] == {
        "preserve_thinking": False,
        "reasoning_effort": "off",
    }
    assert body["temperature"] == body["presence_penalty"] == 0


@pytest.mark.parametrize(
    "level", ["none", "minimal", "low", "medium", "high", "xhigh", "max", "off"]
)
def test_openai_effort_levels(level):
    config = ChatModelConfig(
        model="m",
        api="openai-completions",
        profile="openai-reasoning-effort",
        reasoning=ReasoningConfig(supported=[level], default=level),
    )
    body = build_request_body(
        config, Context(messages=[UserMessage("go")]), RequestOptions()
    )
    assert body["reasoning_effort"] == ("none" if level == "off" else level)
    assert "chat_template_kwargs" not in body
    assert "temperature" not in body


async def test_openai_effort_yaml_and_per_call_override(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        """providers:
  local:
    type: openai-compatible
    base_url: http://test/v1
    models:
      thinker:
        model: m
        api: openai-completions
        profile: openai-reasoning-effort
        reasoning:
          supported: ["low", "medium", "high"]
          default: "medium"
""",
        encoding="utf-8",
    )
    entry = ModelCatalog.from_yaml(path).resolve(ModelRef("local", "thinker"))
    context = Context(messages=[UserMessage("go")])
    recorder = RequestRecorder()
    provider = make_provider(recorder.handler_for([ok_handler(OK_BODY)]))
    try:
        for level in (None, "high", None):
            events = await collect(
                ADAPTER, provider, entry, context, RequestOptions(reasoning=level)
            )
            assert isinstance(events[-1], StreamDone)
        with pytest.raises(ConfigError, match="Unsupported reasoning level"):
            await collect(
                ADAPTER, provider, entry, context, RequestOptions(reasoning="max")
            )
        with pytest.raises(ConfigError, match="reasoning_effort"):
            await collect(
                ADAPTER,
                provider,
                entry,
                context,
                RequestOptions(extra_body={"reasoning_effort": "low"}),
            )
    finally:
        await provider.close()
    assert [b["reasoning_effort"] for b in recorder.bodies] == [
        "medium",
        "high",
        "medium",
    ]


def test_openai_effort_unconfigured_leaves_server_default():
    config = ChatModelConfig(
        model="m", api="openai-completions", profile="openai-reasoning-effort"
    )
    body = build_request_body(
        config, Context(messages=[UserMessage("go")]), RequestOptions()
    )
    assert "reasoning_effort" not in body


_DEEPSEEK_LEVELS = ["off", "low", "high", "max"]


def deepseek_config(default: str = "high") -> ChatModelConfig:
    return ChatModelConfig(
        model="m",
        api="openai-completions",
        profile="deepseek-reasoning-effort",
        reasoning=ReasoningConfig(supported=list(_DEEPSEEK_LEVELS), default=default),
    )


def deepseek_entry(default: str = "high") -> ModelEntry:
    return make_entry(
        profile="deepseek-reasoning-effort",
        reasoning=ReasoningConfig(supported=list(_DEEPSEEK_LEVELS), default=default),
    )


def test_example_deepseek_preset():
    catalog = ModelCatalog.from_yaml(Path(__file__).parents[2] / "examples/models.yaml")
    provider = catalog.provider_config("deepseek")
    assert isinstance(provider, OpenAICompatibleProviderConfig)
    assert provider.base_url == "https://api.deepseek.com"
    assert provider.api_key_env == "DEEPSEEK_API_KEY"
    config = catalog.resolve(ModelRef("deepseek", "flash")).config
    assert isinstance(config, ChatModelConfig)
    assert config.model == "deepseek-flash"
    assert config.profile == "deepseek-reasoning-effort"
    assert config.context_window == 1_000_000
    assert config.max_output_tokens == 393_216
    assert config.reasoning is not None
    assert config.reasoning.supported == _DEEPSEEK_LEVELS
    assert config.reasoning.default == "high"
    body = build_request_body(
        config, Context(messages=[UserMessage("go")]), RequestOptions()
    )
    assert body["reasoning_effort"] == "high"
    assert body["max_tokens"] == 393_216
    assert body["stream_options"] == {"include_usage": True}
    assert "top_k" not in body
    assert "chat_template_kwargs" not in body


@pytest.mark.parametrize(
    ("level", "effort"),
    [
        ("off", "none"),
        ("low", "low"),
        ("high", "high"),
        ("max", "max"),
        (None, "high"),
    ],
)
def test_deepseek_reasoning_effort_wire_levels(level, effort):
    body = build_request_body(
        deepseek_config(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(reasoning=level),
    )
    assert body["reasoning_effort"] == effort
    assert "thinking" not in body


def test_deepseek_profile_without_reasoning_leaves_server_default():
    config = ChatModelConfig(
        model="m", api="openai-completions", profile="deepseek-reasoning-effort"
    )
    body = build_request_body(
        config, Context(messages=[UserMessage("go")]), RequestOptions()
    )
    assert "reasoning_effort" not in body


def test_deepseek_replays_reasoning_content_in_tool_history():
    context = Context(
        messages=[
            UserMessage("go"),
            AssistantMessage(
                content="",
                thinking="Need weather first.",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="get_weather",
                        raw_arguments='{"city": "SF"}',
                    )
                ],
            ),
            ToolResultMessage(
                tool_call_id="call_1", tool_name="get_weather", content="sunny"
            ),
            AssistantMessage(content="It is sunny.", thinking="The tool says sunny."),
            UserMessage("Thanks"),
        ],
        tools=[ToolDefinition(name="get_weather", description="weather")],
    )
    body = build_request_body(deepseek_config(), context, RequestOptions())
    assert body["messages"][1] == {
        "role": "assistant",
        "content": "",
        "reasoning_content": "Need weather first.",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"city": "SF"}',
                },
            }
        ],
    }
    assert body["messages"][3] == {
        "role": "assistant",
        "content": "It is sunny.",
        "reasoning_content": "The tool says sunny.",
    }


@pytest.mark.parametrize(
    "profile",
    [None, "qwen-thinking-toggle", "qwen4-reasoning-effort", "openai-reasoning-effort"],
)
def test_default_replay_and_deployment_opt_out(profile):
    config = ChatModelConfig(model="m", api="openai-completions", profile=profile)
    context = Context(
        messages=[
            UserMessage("Z"),
            AssistantMessage(
                thinking="plan A", tool_calls=[ToolCall("a", "lookup", "{}")]
            ),
            ToolResultMessage("a", "lookup", "result A"),
            AssistantMessage(content="answer B", thinking="plan B"),
            UserMessage("Y"),
        ]
    )
    disabled = config.model_copy(update={"replay_thinking": False})
    for model, expected in [
        (config, ["plan A", "plan B"]),
        (disabled, []),
        (config, ["plan A", "plan B"]),
    ]:
        messages = build_request_body(model, context, RequestOptions())["messages"]
        assert [
            m["reasoning_content"] for m in messages if "reasoning_content" in m
        ] == expected
        assert messages == wire_projection(
            context, profile=resolve_profile(model), inline_tool_images=False
        )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (RequestOptions(top_k=1), "top_k"),
        (RequestOptions(extra_body={"reasoning_effort": "turbo"}), "reasoning_effort"),
        (RequestOptions(extra_body={"thinking": "disabled"}), "thinking"),
        (RequestOptions(extra_body={"thinking": {"type": "auto"}}), "thinking"),
        (
            RequestOptions(extra_body={"thinking": {"type": "disabled"}}),
            "conflicts",
        ),
        (
            RequestOptions(
                reasoning="off", extra_body={"thinking": {"type": "enabled"}}
            ),
            "conflicts",
        ),
    ],
)
def test_deepseek_rejects_invalid_or_conflicting_controls(options, message):
    with pytest.raises(ConfigError, match=message):
        build_request_body(
            deepseek_config(),
            Context(messages=[UserMessage("go")]),
            options,
        )


def test_deepseek_accepts_consistent_thinking_toggle():
    body = build_request_body(
        deepseek_config(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(reasoning="off", extra_body={"thinking": {"type": "disabled"}}),
    )
    assert body["reasoning_effort"] == "none"
    assert body["thinking"] == {"type": "disabled"}


async def test_deepseek_streams_thinking_and_replays_it_next_turn():
    tools = [ToolDefinition(name="get_weather", description="weather")]
    first_body = sse(
        delta_chunk(reasoning_content="Need weather first."),
        delta_chunk(
            tool_calls=[
                {
                    "index": 0,
                    "id": "call_1",
                    "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                }
            ],
            finish_reason="tool_calls",
        ),
    )
    recorder = RequestRecorder()
    provider = make_provider(
        recorder.handler_for([ok_handler(first_body), ok_handler(OK_BODY)])
    )
    try:
        events = await collect(
            ADAPTER,
            provider,
            deepseek_entry(),
            Context(messages=[UserMessage("go")], tools=tools),
            RequestOptions(),
        )
        done = events[-1]
        assert isinstance(done, StreamDone)
        assert done.message.thinking == "Need weather first."
        assert [call.id for call in done.message.tool_calls] == ["call_1"]
        assert recorder.bodies[0]["reasoning_effort"] == "high"

        second_events = await collect(
            ADAPTER,
            provider,
            deepseek_entry(),
            Context(
                messages=[
                    UserMessage("go"),
                    done.message,
                    ToolResultMessage(
                        tool_call_id="call_1", tool_name="get_weather", content="sunny"
                    ),
                ],
                tools=tools,
            ),
            RequestOptions(),
        )
        assert isinstance(second_events[-1], StreamDone)
        assert (
            recorder.bodies[1]["messages"][1]["reasoning_content"]
            == "Need weather first."
        )
    finally:
        await provider.close()


# ---------------------------------------------------------------------------
# 5b. GPT-OSS harmony effort
# ---------------------------------------------------------------------------

_GPT_OSS_LEVELS = ["low", "medium", "high"]


def gpt_oss_config(default: str = "medium") -> ChatModelConfig:
    return ChatModelConfig(
        model="m",
        api="openai-completions",
        profile="gpt-oss-reasoning-effort",
        reasoning=ReasoningConfig(supported=list(_GPT_OSS_LEVELS), default=default),
    )


def test_example_gptoss_preset():
    catalog = ModelCatalog.from_yaml(Path(__file__).parents[2] / "examples/models.yaml")
    provider = catalog.provider_config("local-gptoss")
    assert isinstance(provider, OpenAICompatibleProviderConfig)
    assert provider.base_url == "http://localhost:18002/v1"
    config = catalog.resolve(ModelRef("local-gptoss", "thinker")).config
    assert isinstance(config, ChatModelConfig)
    assert config.model == "gpt-oss-20b"
    assert config.profile == "gpt-oss-reasoning-effort"
    assert config.context_window == 131_072
    assert config.max_output_tokens == 32_768
    assert config.reasoning is not None
    assert config.reasoning.supported == _GPT_OSS_LEVELS
    assert config.reasoning.default == "medium"
    body = build_request_body(
        config, Context(messages=[UserMessage("go")]), RequestOptions()
    )
    assert body["reasoning_effort"] == "medium"
    assert body["max_tokens"] == 32_768
    assert body["stream_options"] == {"include_usage": True}
    assert "chat_template_kwargs" not in body
    # The profile sets no sampling defaults; the model card prescribes none.
    assert "temperature" not in body
    assert "top_p" not in body
    assert "top_k" not in body


@pytest.mark.parametrize("level", ["low", "medium", "high", None])
def test_gpt_oss_reasoning_effort_wire_levels(level):
    body = build_request_body(
        gpt_oss_config(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(reasoning=level),
    )
    assert body["reasoning_effort"] == (level or "medium")
    assert "chat_template_kwargs" not in body


def test_gpt_oss_rejects_off_level_in_catalog():
    # Harmony rejects reasoning_effort="none", so the profile maps no "off".
    with pytest.raises(ConfigError, match="not mapped by profile"):
        ModelCatalog.from_dict(
            {
                "providers": {
                    "p": {
                        "type": "openai-compatible",
                        "base_url": "http://test/v1",
                        "models": {
                            "m": {
                                "model": "gpt-oss-20b",
                                "api": "openai-completions",
                                "profile": "gpt-oss-reasoning-effort",
                                "reasoning": {
                                    "supported": ["off", "low"],
                                    "default": "low",
                                },
                            }
                        },
                    }
                }
            }
        )


@pytest.mark.parametrize("effort", ["none", "minimal", "turbo"])
def test_gpt_oss_finalize_rejects_backend_rejected_effort(effort):
    # Without a reasoning section the effort can only arrive via extra_body.
    config = ChatModelConfig(
        model="m",
        api="openai-completions",
        profile="gpt-oss-reasoning-effort",
        extra_body={"reasoning_effort": effort},
    )
    with pytest.raises(ConfigError, match="Unsupported gpt-oss reasoning_effort"):
        build_request_body(
            config, Context(messages=[UserMessage("go")]), RequestOptions()
        )


def test_gpt_oss_extra_body_conflicting_reasoning_raises():
    with pytest.raises(ConfigError, match="reasoning overrides managed field"):
        build_request_body(
            gpt_oss_config(),
            Context(messages=[UserMessage("go")]),
            RequestOptions(extra_body={"reasoning_effort": "high"}),
        )


def test_gpt_oss_replays_across_final_and_leaves_harmony_rendering_to_server():
    context = Context(
        messages=[
            UserMessage("go"),
            AssistantMessage(
                content="",
                thinking="Need weather first.",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="get_weather",
                        raw_arguments='{"city": "SF"}',
                    )
                ],
            ),
            ToolResultMessage(
                tool_call_id="call_1", tool_name="get_weather", content="sunny"
            ),
        ],
        tools=[ToolDefinition(name="get_weather", description="weather")],
    )
    config = gpt_oss_config()

    def replayed():
        messages = build_request_body(config, context, RequestOptions())["messages"]
        assert messages == wire_projection(
            context, profile=resolve_profile(config), inline_tool_images=False
        )
        assert all("reasoning_content" not in m for m in messages)
        return [m["reasoning"] for m in messages if "reasoning" in m]

    assert replayed() == ["Need weather first."]
    context.messages.extend(
        [
            AssistantMessage(
                content="Checking again.",
                thinking="plan B",
                tool_calls=[ToolCall("b", "get_weather", "{}")],
            ),
            ToolResultMessage("b", "get_weather", "sunny"),
        ]
    )
    assert replayed() == ["Need weather first.", "plan B"]
    context.messages.extend(
        [
            AssistantMessage(content="It is sunny.", thinking="The tool says sunny."),
            UserMessage("And tomorrow?"),
        ]
    )
    previous = ["Need weather first.", "plan B", "The tool says sunny."]
    assert replayed() == previous
    context.messages.extend(
        [
            AssistantMessage(
                thinking="plan C", tool_calls=[ToolCall("c", "get_weather", "{}")]
            ),
            ToolResultMessage("c", "get_weather", "rainy"),
        ]
    )
    assert replayed() == [*previous, "plan C"]
    assert isinstance(context.messages[1], AssistantMessage)
    assert context.messages[1].thinking == "Need weather first."


@pytest.mark.parametrize(
    ("profile", "field"),
    [
        ("gpt-oss-reasoning-effort", "reasoning"),
        ("gpt-oss-reasoning-effort", "reasoning_content"),
        ("qwen4-reasoning-effort", "reasoning"),
        ("qwen-thinking-toggle", "reasoning_content"),
        ("openai-reasoning-effort", "reasoning_text"),
        (None, "reasoning"),
    ],
)
async def test_replay_uses_stream_field_and_isolates_the_source(profile, field):
    chunk = delta_chunk(content="answer", finish_reason="stop")
    chunk["choices"][0]["delta"][field] = "plan"
    entry = make_entry(profile=profile)
    recorder = RequestRecorder()
    provider = make_provider(recorder.handler_for([ok_handler(sse(chunk))]))
    try:
        history = Context(messages=[UserMessage("Z")])
        first = await collect(ADAPTER, provider, entry, history, RequestOptions())
        done = first[-1]
        assert isinstance(done, StreamDone)
        assert done.message.thinking == "plan"
        history.messages.extend([done.message, UserMessage("Y")])
        for target in [
            entry,
            replace(entry, ref=ModelRef("elsewhere", "m")),
            replace(entry, config=entry.config.model_copy(update={"model": "other"})),
            replace(
                entry,
                config=entry.config.model_copy(update={"api": "vllm-completions"}),
            ),
            entry,
        ]:
            await collect(ADAPTER, provider, target, history, RequestOptions())
            wire = recorder.bodies[-1]["messages"]
            expected = {"role": "assistant", "content": "answer"}
            if target is entry:
                expected[field] = "plan"
            assert wire[1] == expected
            assert wire == wire_projection(
                history,
                profile=resolve_profile(target.config, provider_id=target.provider_id),
                inline_tool_images=target.config.api == "vllm-completions",
            )
        assert done.message.thinking == "plan"
    finally:
        await provider.close()


def test_deepseek_missing_thinking_and_untrusted_replay_field():
    context = Context(
        messages=[
            UserMessage("Z"),
            AssistantMessage(content="ok", tool_calls=[ToolCall("a", "read", "{}")]),
            ToolResultMessage("a", "read", "result"),
            AssistantMessage(
                content="visible",
                thinking="plan",
                provider_data={"reasoning_field": "content"},
            ),
        ]
    )
    messages = build_request_body(deepseek_config(), context, RequestOptions())[
        "messages"
    ]
    assert messages[1]["reasoning_content"] == ""
    assert messages[3]["reasoning_content"] == "plan"
    assert messages[3]["content"] == "visible"


async def test_gpt_oss_streams_reasoning_from_reasoning_field():
    body = sse(
        delta_chunk(reasoning="Need to think."),
        delta_chunk(content="ok", finish_reason="stop"),
    )
    recorder = RequestRecorder()
    provider = make_provider(recorder.handler_for([ok_handler(body)]))
    try:
        events = await collect(
            ADAPTER,
            provider,
            make_entry(
                profile="gpt-oss-reasoning-effort",
                reasoning=ReasoningConfig(
                    supported=list(_GPT_OSS_LEVELS), default="medium"
                ),
            ),
            Context(messages=[UserMessage("go")]),
            RequestOptions(),
        )
        names = [type(event).__name__ for event in events]
        assert names.index("ThinkingStart") < names.index("ThinkingDelta")
        assert names.index("ThinkingDelta") < names.index("ThinkingEnd")
        assert names.index("ThinkingEnd") < names.index("TextStart")
        done = events[-1]
        assert isinstance(done, StreamDone)
        assert done.message.thinking == "Need to think."
        assert done.message.content == "ok"
        assert recorder.bodies[-1]["reasoning_effort"] == "medium"
    finally:
        await provider.close()


async def test_reasoning_default_on_uses_qwen_sampling() -> None:
    recorder = RequestRecorder()
    provider = make_provider(
        recorder.handler_for([ok_handler(OK_BODY)]),
    )
    await collect(
        ADAPTER,
        provider,
        qwen_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )
    body = recorder.bodies[0]
    assert body["chat_template_kwargs"]["enable_thinking"] is True
    assert body["chat_template_kwargs"]["preserve_thinking"] is True
    assert body["temperature"] == 0.6
    assert body["top_p"] == 0.95
    assert body["top_k"] == 20
    await provider.close()


async def test_reasoning_per_call_off() -> None:
    recorder = RequestRecorder()
    provider = make_provider(
        recorder.handler_for([ok_handler(OK_BODY)]),
    )
    await collect(
        ADAPTER,
        provider,
        qwen_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(reasoning="off"),
    )
    body = recorder.bodies[0]
    assert body["chat_template_kwargs"]["enable_thinking"] is False
    assert body["temperature"] == 0.7
    assert body["top_p"] == 0.8
    assert body["top_k"] == 20
    await provider.close()


async def test_reasoning_per_call_zero_temperature_preserved() -> None:
    recorder = RequestRecorder()
    provider = make_provider(
        recorder.handler_for([ok_handler(OK_BODY)]),
    )
    await collect(
        ADAPTER,
        provider,
        qwen_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(temperature=0),
    )
    assert recorder.bodies[0]["temperature"] == 0.0
    await provider.close()


async def test_unsupported_reasoning_level_raises_before_request() -> None:
    recorder = RequestRecorder()
    provider = make_provider(recorder.handler_for([ok_handler(sse())]))
    with pytest.raises(ConfigError):
        ADAPTER.stream(
            provider,
            qwen_entry(),
            Context(messages=[UserMessage("go")]),
            RequestOptions(reasoning="high"),
        )
    assert recorder.bodies == []
    await provider.close()


async def test_reasoning_option_without_reasoning_config_raises() -> None:
    recorder = RequestRecorder()
    provider = make_provider(recorder.handler_for([ok_handler(sse())]))
    with pytest.raises(ConfigError):
        ADAPTER.stream(
            provider,
            make_entry(),
            Context(messages=[UserMessage("go")]),
            RequestOptions(reasoning="on"),
        )
    assert recorder.bodies == []
    await provider.close()


async def test_reasoning_deltas_in_reasoning_field() -> None:
    body = sse(
        delta_chunk(reasoning="let me think"),
        delta_chunk(content="answer"),
        delta_chunk(finish_reason="stop"),
    )
    provider = make_provider(ok_handler(body))
    events = await collect(
        ADAPTER,
        provider,
        qwen_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )
    kinds = [type(e).__name__ for e in events]
    assert "ThinkingStart" in kinds
    assert "ThinkingDelta" in kinds
    assert "ThinkingEnd" in kinds
    thinking = [e for e in events if isinstance(e, ThinkingDelta)]
    assert thinking[0].text == "let me think"
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.message.thinking == "let me think"
    assert done.message.content == "answer"
    await provider.close()


async def test_reasoning_deltas_in_reasoning_content_field() -> None:
    body = sse(
        delta_chunk(reasoning_content="deep thoughts"),
        delta_chunk(finish_reason="stop"),
    )
    provider = make_provider(ok_handler(body))
    events = await collect(
        ADAPTER,
        provider,
        make_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )
    assert any(isinstance(e, ThinkingStart) for e in events)
    assert any(isinstance(e, ThinkingEnd) for e in events)
    done = events[-1]
    assert isinstance(done, StreamDone)
    assert done.message.thinking == "deep thoughts"
    await provider.close()


# ---------------------------------------------------------------------------
# 6. extra_body conflicts
# ---------------------------------------------------------------------------


async def test_model_extra_body_merged() -> None:
    recorder = RequestRecorder()
    provider = make_provider(
        recorder.handler_for([ok_handler(OK_BODY)]),
    )
    await collect(
        ADAPTER,
        provider,
        make_entry(extra_body={"repetition_penalty": 1.05}),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )
    assert recorder.bodies[0]["repetition_penalty"] == 1.05
    await provider.close()


async def test_extra_body_conflicting_managed_field_raises() -> None:
    recorder = RequestRecorder()
    provider = make_provider(recorder.handler_for([ok_handler(sse())]))
    with pytest.raises(ConfigError, match="temperature"):
        ADAPTER.stream(
            provider,
            make_entry(temperature=0.7),
            Context(messages=[UserMessage("go")]),
            RequestOptions(extra_body={"temperature": 0.3}),
        )
    assert recorder.bodies == []
    await provider.close()


async def test_extra_body_equal_managed_value_passes() -> None:
    recorder = RequestRecorder()
    provider = make_provider(
        recorder.handler_for([ok_handler(OK_BODY)]),
    )
    await collect(
        ADAPTER,
        provider,
        make_entry(temperature=0.7),
        Context(messages=[UserMessage("go")]),
        RequestOptions(extra_body={"temperature": 0.7}),
    )
    assert recorder.bodies[0]["temperature"] == 0.7
    await provider.close()


async def test_extra_body_conflicting_reasoning_fragment_raises() -> None:
    recorder = RequestRecorder()
    provider = make_provider(recorder.handler_for([ok_handler(sse())]))
    with pytest.raises(ConfigError, match="enable_thinking"):
        ADAPTER.stream(
            provider,
            qwen_entry(default="off"),
            Context(messages=[UserMessage("go")]),
            RequestOptions(
                extra_body={"chat_template_kwargs": {"enable_thinking": True}}
            ),
        )
    assert recorder.bodies == []
    await provider.close()


# ---------------------------------------------------------------------------
# 7. Retry behaviour
# ---------------------------------------------------------------------------


def status_handler(status: int, *, headers: dict[str, str] | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            headers=headers or {},
            json={"error": {"message": f"status {status}"}},
        )

    return handler


def connect_error_handler(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused")


async def test_retry_after_429_then_success() -> None:
    sleep = RecordingSleep()
    recorder = RequestRecorder()
    provider = make_provider(
        recorder.handler_for(
            [
                status_handler(429, headers={"retry-after": "1"}),
                ok_handler(OK_BODY),
            ]
        ),
        retry=FAST_RETRY,
        sleep=sleep,
    )
    events = await collect(
        ADAPTER,
        provider,
        make_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )
    assert isinstance(events[-1], StreamDone)
    assert events[-1].attempts == 2
    assert sleep.calls and sleep.calls[0] >= 1.0
    await provider.close()


async def test_retry_503_then_success() -> None:
    sleep = RecordingSleep()
    recorder = RequestRecorder()
    provider = make_provider(
        recorder.handler_for([status_handler(503), ok_handler(OK_BODY)]),
        retry=FAST_RETRY,
        sleep=sleep,
    )
    events = await collect(
        ADAPTER,
        provider,
        make_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )
    assert isinstance(events[-1], StreamDone)
    assert events[-1].attempts == 2
    assert sleep.calls == pytest.approx([0.1], abs=1e-6)
    await provider.close()


async def test_retry_connection_error_then_success() -> None:
    sleep = RecordingSleep()
    recorder = RequestRecorder()
    provider = make_provider(
        recorder.handler_for([connect_error_handler, ok_handler(OK_BODY)]),
        retry=FAST_RETRY,
        sleep=sleep,
    )
    events = await collect(
        ADAPTER,
        provider,
        make_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )
    assert isinstance(events[-1], StreamDone)
    assert events[-1].attempts == 2
    await provider.close()


async def test_400_not_retried() -> None:
    sleep = RecordingSleep()
    provider = make_provider(status_handler(400), retry=FAST_RETRY, sleep=sleep)
    events = await collect(
        ADAPTER,
        provider,
        make_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )
    error_event = events[-1]
    assert isinstance(error_event, StreamError)
    assert isinstance(error_event.error, APIStatusError)
    assert error_event.error.retryable is False
    assert error_event.attempts == 1
    assert sleep.calls == []
    await provider.close()


async def test_three_503s_exhaust_budget() -> None:
    sleep = RecordingSleep()
    provider = make_provider(status_handler(503), retry=FAST_RETRY, sleep=sleep)
    events = await collect(
        ADAPTER,
        provider,
        make_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )
    error_event = events[-1]
    assert isinstance(error_event, StreamError)
    assert error_event.attempts == 3
    assert len(sleep.calls) == 2
    await provider.close()


async def test_no_replay_after_text_delta() -> None:
    closed = False

    async def broken_body():
        nonlocal closed
        try:
            yield sse(delta_chunk(content="partial answer"), done=False)
            raise httpx.ConnectError("dropped")
        finally:
            closed = True

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=broken_body()
        )

    sleep = RecordingSleep()
    provider = make_provider(handler, retry=FAST_RETRY, sleep=sleep)
    events = await collect(
        ADAPTER,
        provider,
        make_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(),
    )
    error_event = events[-1]
    assert isinstance(error_event, StreamError)
    assert error_event.attempts == 1
    assert sleep.calls == []
    assert error_event.error.partial_message is not None
    assert error_event.error.partial_message.content == "partial answer"
    assert error_event.error.partial_message.stop_reason is None
    await provider.close()


@pytest.mark.parametrize(
    "invalid",
    [
        b"data: {broken\n\n",
        b"data: \xff\n\n",
        sse({"choices": [{"index": 0, "delta": None}]}),
        sse({"choices": [None]}),
        sse({"choices": "bad"}),
        sse(delta_chunk(tool_calls=[{"index": 0, "function": {"arguments": {}}}])),
    ],
)
async def test_malformed_sse_preserves_partial_message(invalid: bytes) -> None:
    async def body():
        yield sse(delta_chunk(content="partial"), done=False)
        yield invalid

    response = httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=body()
    )
    assert not response.is_closed
    provider = make_provider(lambda _: response)
    events = await collect(ADAPTER, provider, make_entry(), Context(), RequestOptions())
    assert response.is_closed
    await provider.close()
    assert [type(e) for e in events if isinstance(e, (StreamDone, StreamError))] == [
        StreamError
    ]
    last = events[-1]
    assert isinstance(last, StreamError) and last.attempts == 1
    assert isinstance(last.error, ProtocolError) and not last.error.retryable
    assert last.error.partial_message is not None
    assert last.error.partial_message.content == "partial"


@pytest.mark.parametrize(
    "detail, expected, status",
    [
        ({"code": 400}, APIStatusError, 400),
        ({"code": "400"}, APIStatusError, 400),
        ({"type": "invalid_request_error"}, APIStatusError, 400),
        ({"code": "unsupported_option"}, ServiceRefusalError, None),
    ],
)
async def test_sse_refusal_is_not_retried(detail, expected, status) -> None:
    sleep = RecordingSleep()
    recorder = RequestRecorder()
    body = sse({"error": {"message": "bad request", **detail}})
    provider = make_provider(recorder.handler_for([ok_handler(body)]), sleep=sleep)
    events = await collect(ADAPTER, provider, make_entry(), Context(), RequestOptions())
    await provider.close()
    last = events[-1]
    assert isinstance(last, StreamError) and isinstance(last.error, expected)
    assert last.error.status_code == status and not last.error.retryable
    assert "bad request" in last.error.message
    assert len(recorder.bodies) == 1 and not sleep.calls


@pytest.mark.parametrize("detail", [{"status_code": 429}, {"type": "rate_limit_error"}])
async def test_sse_transient_status_obeys_replay_boundary(detail) -> None:
    error = {"error": {"message": "busy", **detail}}
    recorder = RequestRecorder()
    sleep = RecordingSleep()
    provider = make_provider(
        recorder.handler_for(
            [
                ok_handler(sse(error)),
                ok_handler(sse(delta_chunk(content="partial"), error)),
            ]
        ),
        sleep=sleep,
    )
    events = await collect(ADAPTER, provider, make_entry(), Context(), RequestOptions())
    await provider.close()
    last = events[-1]
    assert isinstance(last, StreamError) and last.attempts == 2
    assert isinstance(last.error, RateLimitError)
    assert last.error.partial_message is not None
    assert last.error.partial_message.content == "partial"
    assert len(sleep.calls) == 1 and len(recorder.bodies) == 2


async def test_deadline_respected_on_retry_after() -> None:
    sleep = RecordingSleep()
    provider = make_provider(
        status_handler(429, headers={"retry-after": "3600"}),
        retry=FAST_RETRY,
        sleep=sleep,
    )
    events = await collect(
        ADAPTER,
        provider,
        make_entry(),
        Context(messages=[UserMessage("go")]),
        RequestOptions(timeout=0.05),
    )
    error_event = events[-1]
    assert isinstance(error_event, StreamError)
    assert error_event.attempts == 1
    assert sleep.calls == []
    await provider.close()


# ---------------------------------------------------------------------------
# 8. Deadline and cancellation
# ---------------------------------------------------------------------------


async def test_deadline_during_request_creation() -> None:
    async def slow_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.5)
        return sse_response(OK_BODY)

    provider = make_provider(slow_handler)
    events = await collect(
        ADAPTER, provider, make_entry(), Context(), RequestOptions(timeout=0.1)
    )
    await provider.close()
    assert len(events) == 1
    error = events[0]
    assert isinstance(error, StreamError) and error.attempts == 1
    assert isinstance(error.error, APITimeoutError)


async def test_deadline_during_continuous_output_closes_response() -> None:
    async def slow_body():
        for _ in range(12):
            yield sse(delta_chunk(content="a"), done=False)
            await asyncio.sleep(0.05)
        yield sse(delta_chunk(finish_reason="stop"))

    response = httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=slow_body()
    )
    recorder = RequestRecorder()
    provider = make_provider(
        recorder.handler_for([lambda request: response]), timeout=0.3
    )
    events = await collect(ADAPTER, provider, make_entry(), Context(), RequestOptions())
    assert response.is_closed
    await provider.close()
    assert len(recorder.bodies) == 1
    error = events[-1]
    assert isinstance(error, StreamError) and error.attempts == 1
    assert isinstance(error.error, APITimeoutError)
    partial = error.error.partial_message
    assert partial is not None and partial.stop_reason is None
    assert partial.content and partial.content == "".join(
        e.text for e in events if isinstance(e, TextDelta)
    )


async def test_deadline_does_not_cancel_consumer_between_reads() -> None:
    provider = make_provider(ok_handler(OK_BODY))
    events = []
    async for event in ADAPTER.stream(
        provider, make_entry(), Context(), RequestOptions(timeout=0.3)
    ):
        events.append(event)
        if isinstance(event, TextDelta):
            await asyncio.sleep(0.35)

    await provider.close()
    error = events[-1]
    assert isinstance(error, StreamError)
    assert isinstance(error.error, APITimeoutError)
    assert error.error.partial_message is not None
    assert error.error.partial_message.content == "ok"


async def test_deadline_interrupts_retry_wait() -> None:
    waits = []

    async def slow_sleep(delay: float) -> None:
        waits.append(delay)
        await asyncio.sleep(0.5)
        pytest.fail("Retry wait outlived the request deadline")

    recorder = RequestRecorder()
    provider = make_provider(
        recorder.handler_for([status_handler(503), ok_handler(OK_BODY)]),
        retry=FAST_RETRY,
        sleep=slow_sleep,
    )
    events = await collect(
        ADAPTER, provider, make_entry(), Context(), RequestOptions(timeout=0.3)
    )
    await provider.close()
    assert waits == [FAST_RETRY.base_delay] and len(recorder.bodies) == 1
    error = events[-1]
    assert isinstance(error, StreamError) and error.attempts == 1
    assert isinstance(error.error, APITimeoutError)


async def test_cancellation_propagates_and_closes_stream() -> None:
    closed = False
    started = asyncio.Event()
    got_delta = asyncio.Event()

    async def hanging_body():
        nonlocal closed
        try:
            yield sse(delta_chunk(content="first"), done=False)
            started.set()
            await asyncio.Event().wait()
        finally:
            closed = True

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=hanging_body()
        )

    provider = make_provider(handler)
    stream = ADAPTER.stream(
        provider, make_entry(), Context(messages=[UserMessage("go")]), RequestOptions()
    )

    async def consume():
        async for event in stream:
            if isinstance(event, TextDelta):
                got_delta.set()

    task = asyncio.create_task(consume())
    await started.wait()
    await got_delta.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed
    await provider.close()


# ---------------------------------------------------------------------------
# 9. Capability and config errors before network
# ---------------------------------------------------------------------------


async def test_tools_without_support_raises_before_request() -> None:
    recorder = RequestRecorder()
    provider = make_provider(recorder.handler_for([ok_handler(sse())]))
    context = Context(
        messages=[UserMessage("go")],
        tools=[ToolDefinition(name="alpha", description="d")],
    )
    with pytest.raises(ConfigError):
        ADAPTER.stream(
            provider, make_entry(supports_tools=False), context, RequestOptions()
        )
    assert recorder.bodies == []
    await provider.close()


@pytest.mark.parametrize(
    "call_ids, result_ids",
    [
        (["a", "a"], ["a"]),
        (["a", "b"], ["b", "a"]),
        (["a", "b"], ["a", "a"]),
        (["a", "b"], ["a"]),
    ],
)
async def test_invalid_tool_batch_rejected_before_request(call_ids, result_ids):
    recorder = RequestRecorder()
    provider = make_provider(recorder.handler_for([ok_handler(OK_BODY)]))
    context = Context(
        messages=[
            AssistantMessage(
                tool_calls=[ToolCall(id=key, name="tool") for key in call_ids]
            ),
            *[
                ToolResultMessage(tool_call_id=key, tool_name="tool", content="ok")
                for key in result_ids
            ],
        ]
    )
    with pytest.raises(ConfigError):
        ADAPTER.stream(provider, make_entry(), context, RequestOptions())
    assert not recorder.bodies
    await provider.close()


def test_tool_results_follow_batch_order_across_turns() -> None:
    context = Context()
    for ids in (["b", "a"], ["a"]):
        context.messages.append(
            AssistantMessage(tool_calls=[ToolCall(id=key, name="tool") for key in ids])
        )
        context.messages.extend(
            ToolResultMessage(tool_call_id=key, tool_name="tool", content="ok")
            for key in ids
        )
    config = make_entry().config
    assert isinstance(config, ChatModelConfig)
    body = build_request_body(config, context, RequestOptions())
    assert [m["tool_call_id"] for m in body["messages"] if m["role"] == "tool"] == [
        "b",
        "a",
        "a",
    ]


async def test_orphan_tool_result_raises() -> None:
    recorder = RequestRecorder()
    provider = make_provider(recorder.handler_for([ok_handler(sse())]))
    context = Context(
        messages=[
            ToolResultMessage(tool_call_id="call_x", tool_name="alpha", content="r")
        ]
    )
    with pytest.raises(ConfigError):
        ADAPTER.stream(provider, make_entry(), context, RequestOptions())
    assert recorder.bodies == []
    await provider.close()


# ---------------------------------------------------------------------------
# 10. Concurrency
# ---------------------------------------------------------------------------


async def test_concurrent_requests_keep_own_settings() -> None:
    recorder = RequestRecorder()
    provider = make_provider(
        recorder.handler_for([ok_handler(OK_BODY)]),
    )
    entry_a = make_entry(temperature=0.1)
    entry_b = make_entry(temperature=0.9)

    async def run(entry):
        events = await collect(
            ADAPTER,
            provider,
            entry,
            Context(messages=[UserMessage("go")]),
            RequestOptions(),
        )
        assert isinstance(events[-1], StreamDone)

    await asyncio.gather(run(entry_a), run(entry_b))
    temps = sorted(body["temperature"] for body in recorder.bodies)
    assert temps == [0.1, 0.9]
    assert isinstance(entry_a.config, ChatModelConfig)
    assert isinstance(entry_b.config, ChatModelConfig)
    assert entry_a.config.temperature == 0.1
    assert entry_b.config.temperature == 0.9
    await provider.close()

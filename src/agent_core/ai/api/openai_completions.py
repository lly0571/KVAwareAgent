"""OpenAI-compatible chat completions adapter.

Translates a :class:`~agent_core.ai.types.Context` into the OpenAI
``/chat/completions`` streaming protocol and back into
:class:`~agent_core.ai.events.StreamEvent` values. All configuration
validation happens in :func:`build_request_body` before any network call;
:func:`OpenAICompletionsAdapter.stream` is a regular method so those errors
raise at call time rather than at first iteration.

The adapter never replays a stream that already delivered output: once a
text, thinking or tool-call delta was emitted, a failure is reported with
the partial message instead of retrying.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, cast

import httpx
import openai

from agent_core.ai.api.openai_common import map_openai_error, usage_from_openai
from agent_core.ai.compat import (
    CompatProfile,
    get_compat,
    resolve_reasoning,
    resolve_sampling,
)
from agent_core.ai.errors import (
    AIError,
    APITimeoutError,
    ConfigError,
    ProtocolError,
)
from agent_core.ai.events import (
    StreamDone,
    StreamError,
    StreamEvent,
    StreamStart,
    TextDelta,
    TextEnd,
    TextStart,
    ThinkingDelta,
    ThinkingEnd,
    ThinkingStart,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
)
from agent_core.ai.models import ChatModelConfig, ModelEntry
from agent_core.ai.providers.openai_compatible import OpenAICompatibleProvider
from agent_core.ai.registry import API_REGISTRY, APISpec, Provider
from agent_core.ai.transport.http import error_for_exception
from agent_core.ai.transport.retry import RetryExecutor
from agent_core.ai.types import (
    AssistantMessage,
    Context,
    RequestOptions,
    StopReason,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agent_core.ai.utils.serialize import validate_history
from agent_core.ai.utils.usage import merge_usage, usage_from_details

__all__ = ["OpenAICompletionsAdapter", "build_request_body"]

_DEFAULT_REASONING_FIELDS: tuple[str, ...] = ("reasoning_content", "reasoning")
"""Reasoning delta fields checked when no compat profile is configured."""

_FINISH_REASONS: Mapping[str, StopReason] = {
    "stop": "stop",
    "length": "length",
    "tool_calls": "tool_calls",
    "content_filter": "content_filter",
}
"""Mapping of OpenAI ``finish_reason`` values onto unified stop reasons."""

_TYPED_PARAMS = frozenset(
    {
        "model",
        "messages",
        "stream",
        "stream_options",
        "max_tokens",
        "temperature",
        "top_p",
        "tools",
    }
)
"""Body keys passed to the SDK as typed parameters; the rest go via extra_body."""


# ---------------------------------------------------------------------------
# Request building
# ---------------------------------------------------------------------------


def _sorted_schema(schema: Any) -> Any:
    """Return ``schema`` with object keys sorted recursively.

    Array order carries meaning in JSON Schema and is preserved.
    """
    if isinstance(schema, dict):
        return {key: _sorted_schema(value) for key, value in sorted(schema.items())}
    if isinstance(schema, list):
        return [_sorted_schema(item) for item in schema]
    return schema


def _tool_payload(tool: ToolDefinition) -> dict[str, Any]:
    """Serialize one tool definition into the OpenAI wire shape."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": _sorted_schema(tool.parameters),
        },
    }


def _convert_message(message: Any, profile: CompatProfile | None) -> dict[str, Any]:
    """Convert one unified message into its OpenAI wire shape.

    Args:
        message: A :class:`~agent_core.ai.types.Message`.
        profile: The compat profile, or ``None`` for plain OpenAI behaviour.

    Returns:
        A JSON-ready mapping. Tool results always carry string content;
        ``is_error`` is not sent as a field.

    Raises:
        ConfigError: If the message type is unknown.
    """
    if isinstance(message, UserMessage):
        payload: dict[str, Any] = {"role": "user", "content": message.content}
        if message.name:
            payload["name"] = message.name
        return payload
    if isinstance(message, AssistantMessage):
        payload = {"role": "assistant", "content": message.content}
        if profile is not None and profile.replay_thinking and message.thinking:
            payload[profile.replay_field] = message.thinking
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.raw_arguments,
                    },
                }
                for call in message.tool_calls
            ]
        return payload
    if isinstance(message, ToolResultMessage):
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "content": message.content,
        }
    raise ConfigError(f"Unsupported message type {type(message).__qualname__}")


def merge_extra_body(
    body: dict[str, Any], extra: Mapping[str, Any], *, source: str
) -> None:
    """Deep-merge ``extra`` into ``body`` by path, rejecting managed conflicts.

    Missing keys are added and dict values merge recursively. When the base
    already holds a non-dict value at a path and the extra value differs,
    the field is managed by the adapter and the override is rejected. Equal
    values are always fine.

    Args:
        body: The request body being built; modified in place.
        extra: Extra fields from configuration or call options.
        source: Human-readable origin used in conflict messages.

    Raises:
        ConfigError: If a path would change a managed field to a different
            value.
    """

    def walk(target: dict[str, Any], mapping: Mapping[str, Any], prefix: str) -> None:
        for key, value in mapping.items():
            path = f"{prefix}{key}"
            if key not in target:
                target[key] = copy.deepcopy(value)
                continue
            base = target[key]
            if isinstance(base, dict) and isinstance(value, dict):
                walk(base, value, f"{path}.")
            elif base != value:
                raise ConfigError(f"{source} overrides managed field '{path}'")

    walk(body, extra, "")


def build_request_body(
    config: ChatModelConfig, context: Context, options: RequestOptions
) -> dict[str, Any]:
    """Build the OpenAI chat-completions request body for one call.

    All validation happens here, before any network call: history pairing,
    tool support, the compat profile, the reasoning level and sampling
    precedence are resolved, and extra-body conflicts are rejected.

    Args:
        config: The validated chat model configuration.
        context: System text, tools and message history.
        options: Per-call overrides; explicit zeros are preserved.

    Returns:
        The request body, ready to send with ``stream=True``.

    Raises:
        ConfigError: If the configuration cannot serve this request.
    """
    validate_history(context.messages)
    if context.tools and not config.supports_tools:
        raise ConfigError(
            f"Model '{config.model}' does not support tools (supports_tools is false)"
        )
    profile = get_compat(config.profile) if config.profile is not None else None
    resolved = resolve_reasoning(config, options)
    sampling = resolve_sampling(config, options, resolved.level)

    messages: list[dict[str, Any]] = []
    if context.system:
        messages.append({"role": "system", "content": context.system})
    for message in context.messages:
        messages.append(_convert_message(message, profile))

    body: dict[str, Any] = {
        "model": config.model,
        "messages": messages,
        "stream": True,
    }
    if config.stream_usage:
        body["stream_options"] = {"include_usage": True}
    max_tokens = options.max_output_tokens or config.max_output_tokens
    if max_tokens:
        body["max_tokens"] = max_tokens
    if sampling.temperature is not None:
        body["temperature"] = sampling.temperature
    if sampling.top_p is not None:
        body["top_p"] = sampling.top_p
    if sampling.top_k is not None:
        body["top_k"] = sampling.top_k
    if context.tools:
        body["tools"] = [
            _tool_payload(tool)
            for tool in sorted(context.tools, key=lambda tool: tool.name)
        ]

    if config.extra_body:
        merge_extra_body(body, config.extra_body, source="model extra_body")
    if options.extra_body:
        merge_extra_body(body, options.extra_body, source="extra_body")
    if resolved.body:
        merge_extra_body(body, dict(resolved.body), source="reasoning")
    return body


# ---------------------------------------------------------------------------
# Stream accumulation state
# ---------------------------------------------------------------------------


@dataclass
class _ToolCallState:
    """Accumulated fragments of one tool call within one attempt."""

    id: str | None = None
    name: str | None = None
    raw: list[str] = field(default_factory=list)
    started: bool = False


@dataclass
class _AttemptState:
    """Everything received from one attempt, used for events and partials."""

    saw_chunk: bool = False
    content: list[str] = field(default_factory=list)
    thinking: list[str] = field(default_factory=list)
    text_started: bool = False
    text_ended: bool = False
    thinking_started: bool = False
    thinking_ended: bool = False
    calls: dict[int, _ToolCallState] = field(default_factory=dict)
    usage: Usage | None = None
    response_id: str | None = None
    stop_reason: StopReason | None = None


def _parse_arguments(raw: str) -> tuple[dict[str, Any], str | None]:
    """Parse accumulated raw arguments into ``(arguments, parse_error)``."""
    if not raw.strip():
        return {}, "empty arguments"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, f"invalid JSON arguments: {exc}"
    if isinstance(parsed, dict):
        return parsed, None
    return {}, "arguments are not a JSON object"


def _tool_calls_from(state: _AttemptState) -> list[ToolCall]:
    """Build complete :class:`ToolCall` values from accumulated fragments."""
    calls: list[ToolCall] = []
    for index in sorted(state.calls):
        call = state.calls[index]
        raw = "".join(call.raw)
        arguments, parse_error = _parse_arguments(raw)
        calls.append(
            ToolCall(
                id=call.id or "",
                name=call.name or "",
                raw_arguments=raw,
                arguments=arguments,
                parse_error=parse_error,
            )
        )
    return calls


def _partial_message(state: _AttemptState, duration_ms: float) -> AssistantMessage:
    """Build the partial assistant message reported with a failed stream."""
    tool_calls = _tool_calls_from(state)
    usage = state.usage or Usage()
    return AssistantMessage(
        content="".join(state.content),
        tool_calls=tool_calls,
        thinking="".join(state.thinking) or None,
        stop_reason=None,
        usage=replace(usage, duration_ms=duration_ms),
        response_id=state.response_id,
    )


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class OpenAICompletionsAdapter:
    """Chat adapter for the ``openai-completions`` protocol."""

    def stream(
        self,
        provider: Provider,
        entry: ModelEntry,
        context: Context,
        options: RequestOptions,
    ) -> AsyncIterator[StreamEvent]:
        """Validate the request, then return the event stream.

        Configuration errors raise here, before any network call.

        Args:
            provider: An :class:`OpenAICompatibleProvider` instance.
            entry: The resolved chat model entry.
            context: System text, tools and message history.
            options: Per-call overrides.

        Returns:
            An async iterator of stream events ending with exactly one
            terminal event.

        Raises:
            ConfigError: If the request cannot be built.
        """
        config = cast(ChatModelConfig, entry.config)
        body = build_request_body(config, context, options)
        return self._run(
            cast(OpenAICompatibleProvider, provider), config, body, options
        )

    async def _run(
        self,
        provider: OpenAICompatibleProvider,
        config: ChatModelConfig,
        body: dict[str, Any],
        options: RequestOptions,
    ) -> AsyncIterator[StreamEvent]:
        """Run the request with retries and yield stream events."""
        total = options.timeout or provider.timeout
        deadline = time.monotonic() + total
        policy = options.retry or provider.retry
        executor = RetryExecutor(policy, sleep=provider.sleep or asyncio.sleep)
        sleep = provider.sleep or asyncio.sleep
        reasoning_fields = _reasoning_fields(config)
        started = time.monotonic()

        typed = {key: value for key, value in body.items() if key in _TYPED_PARAMS}
        extra = {key: value for key, value in body.items() if key not in _TYPED_PARAMS}

        attempt = 0
        has_output = False
        while True:
            attempt_id = uuid.uuid4().hex
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                error = APITimeoutError(
                    f"Request deadline exceeded before attempt {attempt + 1}"
                )
                yield StreamError(attempt_id, error, attempts=attempt + 1)
                return
            try:
                stream = await provider.client.chat.completions.create(
                    **typed,
                    extra_body=extra or None,
                    timeout=max(remaining, 0.001),
                )
            except (openai.APIError, httpx.HTTPError) as exc:
                error = self._map_error(exc)
                decision = executor.decide(attempt, error, deadline=deadline)
                if decision.delay is not None and not has_output:
                    await sleep(decision.delay)
                    attempt = decision.next_attempt
                    continue
                error.partial_message = _partial_message(
                    _AttemptState(), (time.monotonic() - started) * 1000
                )
                yield StreamError(attempt_id, error, attempts=attempt + 1)
                return

            yield StreamStart(attempt_id, None, config.model)
            state = _AttemptState()
            try:
                async for chunk in stream:
                    state.saw_chunk = True
                    if chunk.id:
                        state.response_id = chunk.id
                    if chunk.usage is not None:
                        state.usage = merge_usage(
                            state.usage,
                            usage_from_details(**usage_from_openai(chunk.usage)),
                        )
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    delta = choice.delta
                    if choice.finish_reason:
                        state.stop_reason = _FINISH_REASONS.get(
                            choice.finish_reason, "stop"
                        )
                    for name in reasoning_fields:
                        text = getattr(delta, name, None)
                        if isinstance(text, str) and text:
                            if not state.thinking_started:
                                state.thinking_started = True
                                yield ThinkingStart(attempt_id)
                            state.thinking.append(text)
                            has_output = True
                            yield ThinkingDelta(attempt_id, text)
                            break
                    content = delta.content
                    if isinstance(content, str) and content:
                        if state.thinking_started and not state.thinking_ended:
                            state.thinking_ended = True
                            yield ThinkingEnd(attempt_id)
                        if not state.text_started:
                            state.text_started = True
                            yield TextStart(attempt_id)
                        state.content.append(content)
                        has_output = True
                        yield TextDelta(attempt_id, content)
                    for tool_call in delta.tool_calls or ():
                        if state.thinking_started and not state.thinking_ended:
                            state.thinking_ended = True
                            yield ThinkingEnd(attempt_id)
                        if state.text_started and not state.text_ended:
                            state.text_ended = True
                            yield TextEnd(attempt_id)
                        index = tool_call.index or 0
                        call = state.calls.setdefault(index, _ToolCallState())
                        if tool_call.id and not call.id:
                            call.id = tool_call.id
                        function = getattr(tool_call, "function", None)
                        if function is not None:
                            name = getattr(function, "name", None)
                            if name and not call.name:
                                call.name = name
                        if not call.started and call.id and call.name:
                            call.started = True
                            yield ToolCallStart(attempt_id, index, call.id, call.name)
                            has_output = True
                        if function is not None:
                            fragment = getattr(function, "arguments", None)
                            if fragment:
                                call.raw.append(fragment)
                                has_output = True
                                yield ToolCallDelta(attempt_id, index, fragment)
            except (openai.APIError, httpx.HTTPError) as exc:
                error = self._map_error(exc)
                decision = executor.decide(attempt, error, deadline=deadline)
                if decision.delay is not None and not has_output:
                    await sleep(decision.delay)
                    attempt = decision.next_attempt
                    continue
                error.partial_message = _partial_message(
                    state, (time.monotonic() - started) * 1000
                )
                yield StreamError(attempt_id, error, attempts=attempt + 1)
                return
            finally:
                await stream.close()

            if not state.saw_chunk:
                error = ProtocolError("Stream ended without any chunk")
                error.partial_message = _partial_message(
                    state, (time.monotonic() - started) * 1000
                )
                yield StreamError(attempt_id, error, attempts=attempt + 1)
                return
            if state.thinking_started and not state.thinking_ended:
                state.thinking_ended = True
                yield ThinkingEnd(attempt_id)
            if state.text_started and not state.text_ended:
                state.text_ended = True
                yield TextEnd(attempt_id)
            for index in sorted(state.calls):
                call = state.calls[index]
                if not call.id or not call.name:
                    error = ProtocolError(
                        f"Tool call {index} is missing its id or name"
                    )
                    error.partial_message = _partial_message(
                        state, (time.monotonic() - started) * 1000
                    )
                    yield StreamError(attempt_id, error, attempts=attempt + 1)
                    return
                raw = "".join(call.raw)
                arguments, parse_error = _parse_arguments(raw)
                yield ToolCallEnd(
                    attempt_id,
                    index,
                    ToolCall(
                        id=call.id,
                        name=call.name,
                        raw_arguments=raw,
                        arguments=arguments,
                        parse_error=parse_error,
                    ),
                )
            usage = replace(
                state.usage or Usage(),
                duration_ms=(time.monotonic() - started) * 1000,
            )
            message = AssistantMessage(
                content="".join(state.content),
                tool_calls=_tool_calls_from(state),
                thinking="".join(state.thinking) or None,
                stop_reason=state.stop_reason or "stop",
                usage=usage,
                response_id=state.response_id,
            )
            yield StreamDone(attempt_id, message, attempts=attempt + 1)
            return

    @staticmethod
    def _map_error(exc: openai.APIError | httpx.HTTPError) -> AIError:
        """Map an SDK or transport exception onto the AI Layer hierarchy."""
        if isinstance(exc, openai.APIError):
            return map_openai_error(exc)
        return error_for_exception(exc)


def _reasoning_fields(config: ChatModelConfig) -> tuple[str, ...]:
    """Return the reasoning delta fields to check for ``config``.

    Args:
        config: The chat model configuration.

    Returns:
        The profile's field order, or the default order without a profile.
    """
    if config.profile is not None:
        return get_compat(config.profile).reasoning_fields
    return _DEFAULT_REASONING_FIELDS


API_REGISTRY.register(
    APISpec(
        id="openai-completions",
        capability="chat",
        config_cls=ChatModelConfig,
        adapter=OpenAICompletionsAdapter(),
    )
)

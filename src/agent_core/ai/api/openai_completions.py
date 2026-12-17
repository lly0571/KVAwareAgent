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
import uuid
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, cast

import httpx
import openai
from openai.types.chat.chat_completion_chunk import (
    ChatCompletionChunk,
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)

from agent_core.ai.api.openai_common import map_openai_error, usage_from_openai
from agent_core.ai.compat import (
    DEFAULT_PROFILE,
    CompatProfile,
    resolve_profile,
    resolve_reasoning,
    resolve_sampling,
)
from agent_core.ai.errors import (
    AIError,
    APITimeoutError,
    ConfigError,
    ProtocolError,
    StreamInterruptedError,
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
from agent_core.ai.images import data_url
from agent_core.ai.models import ChatModelConfig, ModelEntry
from agent_core.ai.providers.openai_compatible import OpenAICompatibleProvider
from agent_core.ai.registry import API_REGISTRY, APISpec, Provider
from agent_core.ai.transport.http import error_for_exception
from agent_core.ai.transport.retry import RetryExecutor
from agent_core.ai.types import (
    AssistantMessage,
    Context,
    ImageContent,
    InputContent,
    RequestOptions,
    StopReason,
    TextContent,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    Usage,
    UserMessage,
    extract_text,
    iter_content_blocks,
    iter_content_images,
)
from agent_core.ai.utils.multimodal import (
    AttachmentRef,
    attachment_label,
    tool_result_attachment_text,
    validate_chat_request,
)
from agent_core.ai.utils.usage import merge_usage, usage_from_details

__all__ = ["OpenAICompletionsAdapter", "build_request_body", "wire_projection"]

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
        "reasoning_effort",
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


def _image_url_block(image: ImageContent) -> dict[str, Any]:
    """Build one OpenAI ``image_url`` content part from an image block."""
    return {
        "type": "image_url",
        "image_url": {"url": data_url(image.mime_type, image.data)},
    }


def _convert_blocks(content: InputContent) -> str | list[dict[str, Any]]:
    """Convert user or inline tool blocks into OpenAI content parts.

    Plain strings stay strings. Block tuples keep their original order and
    generate data URLs only here at request construction time.
    """
    if isinstance(content, str):
        return content
    parts: list[dict[str, Any]] = []
    for block in iter_content_blocks(content):
        if isinstance(block, TextContent):
            parts.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageContent):
            parts.append(_image_url_block(block))
    return parts


def _convert_assistant(
    message: AssistantMessage, profile: CompatProfile
) -> dict[str, Any]:
    """Convert one assistant message into its OpenAI wire shape."""
    payload: dict[str, Any] = {"role": "assistant", "content": message.content}
    if message.thinking:
        source = (message.provider_data or {}).get("reasoning_field")
        # Only a supported reasoning field may become a wire key.
        key = source if source in profile.reasoning_fields else profile.replay_field
        payload[key] = message.thinking
    if profile.replay_thinking and profile.require_reasoning_content:
        payload.setdefault("reasoning_content", "")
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


def _convert_user(message: UserMessage) -> dict[str, Any]:
    """Convert one user message, preserving ordered text and image blocks."""
    payload: dict[str, Any] = {
        "role": "user",
        "content": _convert_blocks(message.content),
    }
    if message.name:
        payload["name"] = message.name
    return payload


def _convert_tool_result(
    message: ToolResultMessage,
    *,
    inline_images: bool,
    attachment_start: int,
) -> tuple[dict[str, Any], tuple[AttachmentRef, ...], int]:
    """Convert one tool result according to the selected protocol."""
    payload: dict[str, Any] = {
        "role": "tool",
        "tool_call_id": message.tool_call_id,
    }
    if isinstance(message.content, str):
        payload["content"] = message.content
        return payload, (), attachment_start
    images = list(iter_content_images(message.content))
    if not images:
        payload["content"] = extract_text(message.content)
        return payload, (), attachment_start
    if inline_images:
        payload["content"] = _convert_blocks(message.content)
        return payload, (), attachment_start
    text, attachments, next_index = tool_result_attachment_text(
        message.content, attachment_start
    )
    payload["content"] = text
    return payload, attachments, next_index


def _convert_messages(
    messages: list[Any], profile: CompatProfile | None, *, inline_tool_images: bool
) -> list[dict[str, Any]]:
    """Convert validated unified history into OpenAI wire messages.

    In batch-attachment mode, images returned by one assistant tool batch are
    moved into exactly one synthetic user message appended after that batch.
    Synthetic messages never enter unified history, summaries or new_messages.
    """
    converted: list[dict[str, Any]] = []
    profile = profile or DEFAULT_PROFILE
    messages = profile.project_thinking(messages)
    index = 0
    while index < len(messages):
        message = messages[index]
        if isinstance(message, UserMessage):
            converted.append(_convert_user(message))
            index += 1
            continue
        if isinstance(message, AssistantMessage):
            converted.append(_convert_assistant(message, profile))
            index += 1
            if not message.tool_calls:
                continue
            call_count = len(message.tool_calls)
            batch = messages[index : index + call_count]
            if len(batch) != call_count or not all(
                isinstance(item, ToolResultMessage) for item in batch
            ):
                raise ConfigError("Tool result batch is incomplete")
            attachment_start = 1
            batch_attachments: list[tuple[int, ToolResultMessage, AttachmentRef]] = []
            for result_index, result in enumerate(batch, start=1):
                assert isinstance(result, ToolResultMessage)
                tool_payload, attachments, next_index = _convert_tool_result(
                    result,
                    inline_images=inline_tool_images,
                    attachment_start=attachment_start,
                )
                converted.append(tool_payload)
                attachment_start = next_index
                for attachment in attachments:
                    batch_attachments.append((result_index, result, attachment))
            index += call_count
            if batch_attachments and not inline_tool_images:
                user_parts: list[dict[str, Any]] = []
                for result_index, result, attachment in batch_attachments:
                    user_parts.append(
                        {
                            "type": "text",
                            "text": attachment_label(
                                result_index=result_index,
                                attachment_index=attachment.attachment_index,
                                tool_name=result.tool_name,
                                tool_call_id=result.tool_call_id,
                                image=attachment.image,
                            ),
                        }
                    )
                    user_parts.append(_image_url_block(attachment.image))
                converted.append({"role": "user", "content": user_parts})
            continue
        if isinstance(message, ToolResultMessage):
            raise ConfigError(
                "Tool result message has no preceding assistant tool call"
            )
        raise ConfigError(f"Unsupported message type {type(message).__qualname__}")
    return converted


def wire_projection(
    context: Context, *, profile: CompatProfile | None, inline_tool_images: bool
) -> list[dict[str, Any]] | None:
    """Project the message history into its exact OpenAI wire shape.

    This is the same conversion :func:`build_request_body` applies, exposed
    so callers such as prefix-cache hashing can reason about the bytes the
    backend receives. Images carry data URLs whose rendering depends on the
    protocol mode and on synthetic batch-attachment messages, so a history
    containing any image has no stable projection and yields ``None``.

    Args:
        context: Message history to project. System text and tools are
            ignored; they belong to the static prefix.
        profile: Compat profile deciding whether reasoning is replayed.
        inline_tool_images: Whether tool images stay inside tool messages.

    Returns:
        The wire messages, or ``None`` when the history contains an image.

    Raises:
        ConfigError: If the history is not a valid alternating sequence.
    """
    for message in context.messages:
        content: InputContent | None = None
        if isinstance(message, (UserMessage, ToolResultMessage)):
            content = message.content
        if content is not None and not isinstance(content, str):
            if any(True for _ in iter_content_images(content)):
                return None
    return _convert_messages(
        list(context.messages), profile, inline_tool_images=inline_tool_images
    )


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
    config: ChatModelConfig,
    context: Context,
    options: RequestOptions,
    *,
    provider_id: str | None = None,
) -> dict[str, Any]:
    """Build the OpenAI chat-completions request body for one call.

    All validation happens here, before any network call: history pairing,
    tool support, the compat profile, the reasoning level and sampling
    precedence are resolved, and extra-body conflicts are rejected.

    Args:
        config: The validated chat model configuration.
        context: System text, tools and message history.
        options: Per-call overrides; explicit zeros are preserved.
        provider_id: Provider instance used to isolate replayed reasoning.

    Returns:
        The request body, ready to send with ``stream=True``.

    Raises:
        ConfigError: If the configuration cannot serve this request.
    """
    validate_chat_request(config, context.messages, has_tools=bool(context.tools))
    profile = resolve_profile(config, provider_id=provider_id)
    resolved = resolve_reasoning(config, options)
    sampling = resolve_sampling(config, options, resolved.level)

    messages: list[dict[str, Any]] = []
    if context.system:
        messages.append({"role": "system", "content": context.system})
    messages.extend(
        _convert_messages(
            list(context.messages),
            profile,
            inline_tool_images=config.api == "vllm-completions",
        )
    )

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
    if profile.finalize_body is not None:
        profile.finalize_body(body)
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

    content: list[str] = field(default_factory=list)
    thinking: list[str] = field(default_factory=list)
    reasoning_field: str | None = None
    text_started: bool = False
    text_ended: bool = False
    thinking_started: bool = False
    thinking_ended: bool = False
    calls: dict[int, _ToolCallState] = field(default_factory=dict)
    usage: Usage | None = None
    response_id: str | None = None
    stop_reason: StopReason | None = None


async def _next_chunk(
    chunks: AsyncIterator[ChatCompletionChunk], reasoning_fields: tuple[str, ...]
) -> ChatCompletionChunk | None:
    """Decode one SSE event and validate fields before mutating stream state."""
    try:
        chunk = await anext(chunks)
    except StopAsyncIteration:
        return None
    except (ValueError, httpx.DecodingError) as exc:
        raise ProtocolError("Invalid SSE payload", cause=exc) from exc

    # SDK models are constructed permissively, even for required fields.
    if not isinstance(getattr(chunk, "choices", None), list):
        raise ProtocolError("Chat chunk must contain a choices list")
    if not chunk.choices:
        return chunk
    choice = chunk.choices[0]
    delta = getattr(choice, "delta", None)
    if not isinstance(delta, ChoiceDelta):
        raise ProtocolError("Chat choice must contain a delta object")
    if choice.finish_reason is not None and not isinstance(choice.finish_reason, str):
        raise ProtocolError("Invalid finish_reason")
    for field_name in ("content", *reasoning_fields):
        value = getattr(delta, field_name, None)
        if value is not None and not isinstance(value, str):
            raise ProtocolError(f"Invalid delta.{field_name}")
    if delta.tool_calls is not None and not isinstance(delta.tool_calls, list):
        raise ProtocolError("Invalid delta.tool_calls")
    for call in delta.tool_calls or ():
        if not isinstance(call, ChoiceDeltaToolCall):
            raise ProtocolError("Invalid tool call delta")
        index = getattr(call, "index", None)
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ProtocolError("Invalid tool call index")
        if call.id is not None and not isinstance(call.id, str):
            raise ProtocolError("Invalid tool call ID")
        if call.function is not None:
            if not isinstance(call.function, ChoiceDeltaToolCallFunction):
                raise ProtocolError("Invalid tool call function")
            for value in (call.function.name, call.function.arguments):
                if value is not None and not isinstance(value, str):
                    raise ProtocolError("Invalid tool call name or arguments")
    return chunk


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
        body = build_request_body(
            config, context, options, provider_id=entry.provider_id
        )
        return self._run(
            cast(OpenAICompatibleProvider, provider),
            config,
            body,
            options,
            entry.provider_id,
        )

    async def _run(
        self,
        provider: OpenAICompatibleProvider,
        config: ChatModelConfig,
        body: dict[str, Any],
        options: RequestOptions,
        provider_id: str,
    ) -> AsyncIterator[StreamEvent]:
        """Run the request with retries and yield stream events."""
        now = asyncio.get_running_loop().time
        started = now()
        total = provider.timeout if options.timeout is None else options.timeout
        deadline = started + total
        policy = options.retry or provider.retry
        sleep = provider.sleep or asyncio.sleep
        executor = RetryExecutor(policy, sleep=sleep, now=now)
        reasoning_fields = resolve_profile(config).reasoning_fields

        typed = {key: value for key, value in body.items() if key in _TYPED_PARAMS}
        extra = {key: value for key, value in body.items() if key not in _TYPED_PARAMS}

        attempt = 0
        has_output = False
        while True:
            attempt_id = uuid.uuid4().hex
            state = _AttemptState()
            stream = None
            error: AIError | None = None
            try:
                remaining = deadline - now()
                if remaining <= 0:
                    raise TimeoutError
                async with asyncio.timeout_at(deadline):
                    stream = await provider.client.chat.completions.create(
                        **typed,
                        extra_body=extra or None,
                        timeout=remaining,
                    )
                if now() >= deadline:
                    raise TimeoutError
                yield StreamStart(attempt_id, None, config.model)
                chunks = aiter(stream)
                while True:
                    # A timeout spanning yield would cancel the consumer's work.
                    # Buffered reads may also finish without yielding to the loop.
                    if now() >= deadline:
                        raise TimeoutError
                    async with asyncio.timeout_at(deadline):
                        chunk = await _next_chunk(chunks, reasoning_fields)
                    if now() >= deadline:
                        raise TimeoutError
                    if chunk is None:
                        break
                    if getattr(chunk, "id", None):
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
                    for name in reasoning_fields:
                        text = getattr(delta, name, None)
                        if isinstance(text, str) and text:
                            if not state.thinking_started:
                                state.thinking_started = True
                                state.reasoning_field = name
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
                    if choice.finish_reason is not None:
                        state.stop_reason = _FINISH_REASONS.get(choice.finish_reason)
                        if state.stop_reason is None:
                            error = ProtocolError(
                                f"Unknown finish_reason: {choice.finish_reason!r}"
                            )
                            break
            except TimeoutError as exc:
                error = APITimeoutError("Chat request deadline exceeded", cause=exc)
            except ProtocolError as exc:
                error = exc
            except (openai.APIError, httpx.HTTPError) as exc:
                error = self._map_error(exc)
            finally:
                if stream is not None:
                    await stream.close()

            if error is None and state.stop_reason is None:
                error = StreamInterruptedError("Stream ended without finish_reason")
            if error is not None:
                decision = executor.decide(attempt, error, deadline=deadline)
                if decision.delay is not None and not has_output:
                    try:
                        async with asyncio.timeout_at(deadline):
                            await sleep(decision.delay)
                    except TimeoutError as exc:
                        error = APITimeoutError(
                            "Chat retry deadline exceeded", cause=exc
                        )
                    else:
                        attempt = decision.next_attempt
                        continue
                error.partial_message = _partial_message(
                    state, (now() - started) * 1000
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
                        state, (now() - started) * 1000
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
                duration_ms=(now() - started) * 1000,
            )
            message = AssistantMessage(
                content="".join(state.content),
                tool_calls=_tool_calls_from(state),
                thinking="".join(state.thinking) or None,
                stop_reason=state.stop_reason,
                usage=usage,
                response_id=state.response_id,
                provider_data={
                    "reasoning_field": state.reasoning_field,
                    "reasoning_provider": provider_id,
                    "reasoning_api": config.api,
                    "reasoning_model": config.model,
                }
                if state.reasoning_field
                else None,
            )
            yield StreamDone(attempt_id, message, attempts=attempt + 1)
            return

    @staticmethod
    def _map_error(exc: openai.APIError | httpx.HTTPError) -> AIError:
        """Map an SDK or transport exception onto the AI Layer hierarchy."""
        if isinstance(exc, openai.APIError):
            return map_openai_error(exc)
        return error_for_exception(exc)


_CHAT_ADAPTER = OpenAICompletionsAdapter()
API_REGISTRY.register(
    APISpec(
        id="openai-completions",
        capability="chat",
        config_cls=ChatModelConfig,
        adapter=_CHAT_ADAPTER,
    )
)
API_REGISTRY.register(
    APISpec(
        id="vllm-completions",
        capability="chat",
        config_cls=ChatModelConfig,
        adapter=_CHAT_ADAPTER,
    )
)

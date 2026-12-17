"""Deterministic serialization of a request context.

KVAwareAgent hashes the serialized context to recognize a reusable KV
prefix, so the output must not depend on dict insertion order, tool
declaration order, wall-clock time or random ids. Request ids, usage and
timing are never part of the serialization.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from typing import Any

from agent_core.ai.errors import ConfigError
from agent_core.ai.types import (
    AssistantMessage,
    Context,
    ImageContent,
    InputContent,
    TextContent,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
    iter_content_blocks,
)

__all__ = ["canonical_json", "context_digest", "serialize_context"]


def canonical_json(value: Any) -> str:
    """Serialize ``value`` as compact JSON with recursively sorted keys.

    Dict keys are sorted at every level while list order is preserved, so
    the output is stable for equal data.

    Args:
        value: JSON-serializable value.

    Returns:
        A canonical JSON string.
    """
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str
    )


def _sorted_schema(schema: Any) -> Any:
    """Return ``schema`` with object keys sorted recursively.

    Array order carries meaning in JSON Schema (``required``, ``enum``) and
    is kept as is.
    """
    if isinstance(schema, dict):
        return {key: _sorted_schema(value) for key, value in sorted(schema.items())}
    if isinstance(schema, list):
        return [_sorted_schema(item) for item in schema]
    return schema


def _serialize_tool(tool: ToolDefinition) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": _sorted_schema(tool.parameters),
        },
    }


def _serialize_tool_call(call: Any) -> dict[str, Any]:
    return {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.raw_arguments},
    }


def serialize_content(content: InputContent) -> str | list[dict[str, Any]]:
    """Serialize message content without embedding raw image bytes.

    Plain strings stay strings so pure-text request digests are unchanged.
    Block sequences become ordered wire-like mappings; images carry only
    MIME, dimensions, byte length and SHA-256 digest, never data URLs or raw
    bytes.
    """
    if isinstance(content, str):
        return content
    serialized: list[dict[str, Any]] = []
    for block in iter_content_blocks(content):
        if isinstance(block, TextContent):
            serialized.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageContent):
            serialized.append(
                {
                    "type": "image",
                    "mime_type": block.mime_type,
                    "width": block.width,
                    "height": block.height,
                    "bytes": len(block.data),
                    "sha256": hashlib.sha256(block.data).hexdigest(),
                }
            )
    return serialized


def serialize_message(message: Any) -> dict[str, Any]:
    """Serialize one message into its protocol-neutral wire shape.

    Assistant messages carry tool calls and, when present, reasoning text.
    Stop reason, usage, response id and timing are dropped.

    Args:
        message: A :class:`~agent_core.ai.types.Message`.

    Returns:
        A JSON-ready mapping.

    Raises:
        ConfigError: If the message type is unknown.
    """
    if isinstance(message, UserMessage):
        payload: dict[str, Any] = {
            "role": "user",
            "content": serialize_content(message.content),
        }
        if message.name:
            payload["name"] = message.name
        return payload
    if isinstance(message, AssistantMessage):
        payload = {"role": "assistant", "content": message.content}
        if message.tool_calls:
            payload["tool_calls"] = [
                _serialize_tool_call(c) for c in message.tool_calls
            ]
        if message.thinking:
            payload["reasoning"] = message.thinking
        if message.provider_data:
            payload["provider_data"] = dict(message.provider_data)
        return payload
    if isinstance(message, ToolResultMessage):
        return {
            "role": "tool",
            "tool_call_id": message.tool_call_id,
            "name": message.tool_name,
            "content": serialize_content(message.content),
            "is_error": message.is_error,
        }
    raise ConfigError(f"Unsupported message type {type(message).__qualname__}")


def validate_history(messages: list[Any]) -> None:
    """Check that each tool batch has unique IDs and results in call order.

    Args:
        messages: Conversation history.

    Raises:
        ConfigError: If calls have duplicate IDs within a batch or results
            are missing, unexpected or out of order.
    """
    pending: deque[str] = deque()
    for index, message in enumerate(messages):
        if isinstance(message, (UserMessage, ToolResultMessage)):
            try:
                list(iter_content_blocks(message.content))
            except (TypeError, ValueError) as exc:
                raise ConfigError(
                    f"Message {index}: invalid content blocks: {exc}"
                ) from exc
        if isinstance(message, ToolResultMessage):
            if not pending:
                raise ConfigError(
                    f"Message {index}: tool result {message.tool_call_id!r} "
                    "has no matching tool call"
                )
            expected = pending.popleft()
            if message.tool_call_id != expected:
                raise ConfigError(
                    f"Message {index}: expected tool result {expected!r}, "
                    f"got {message.tool_call_id!r}"
                )
        elif pending:
            raise ConfigError(
                f"Message {index}: tool results {list(pending)!r} are still missing"
            )
        elif isinstance(message, AssistantMessage):
            seen: set[str] = set()
            for call in message.tool_calls:
                if call.id in seen:
                    raise ConfigError(
                        f"Message {index}: duplicate tool call ID {call.id!r}"
                    )
                seen.add(call.id)
                pending.append(call.id)
    if pending:
        raise ConfigError(f"Tool results {list(pending)!r} are still missing")


def serialize_context(
    context: Context, *, namespace: str | None = None
) -> dict[str, Any]:
    """Serialize a context into a canonical, protocol-neutral structure.

    Tools are sorted by name, schema keys are sorted recursively and the
    system text comes first. Message order is preserved. The result is JSON
    ready and suitable for hashing.

    Args:
        context: The request context.
        namespace: Optional string identifying the protocol, compat profile
            and backend model, mixed into digests so different backends never
            share a prefix digest.

    Returns:
        A mapping with ``namespace``, ``system``, ``tools`` and ``messages``.
    """
    validate_history(context.messages)
    tools = sorted(context.tools, key=lambda tool: tool.name)
    return {
        "namespace": namespace,
        "system": context.system,
        "tools": [_serialize_tool(tool) for tool in tools],
        "messages": [serialize_message(message) for message in context.messages],
    }


def context_digest(context: Context, *, namespace: str | None = None) -> str:
    """Return the SHA-256 hex digest of :func:`serialize_context`.

    Args:
        context: The request context.
        namespace: See :func:`serialize_context`.

    Returns:
        A 64 character hexadecimal string.
    """
    payload = canonical_json(serialize_context(context, namespace=namespace))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

"""Deterministic serialization of a request context.

KVAwareAgent hashes the serialized context to recognize a reusable KV
prefix, so the output must not depend on dict insertion order, tool
declaration order, wall-clock time or random ids. Request ids, usage and
timing are never part of the serialization.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from agent_core.ai.errors import ConfigError
from agent_core.ai.types import (
    AssistantMessage,
    Context,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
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
        payload: dict[str, Any] = {"role": "user", "content": message.content}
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
            "content": message.content,
            "is_error": message.is_error,
        }
    raise ConfigError(f"Unsupported message type {type(message).__qualname__}")


def validate_history(messages: list[Any]) -> None:
    """Check that every tool result directly follows its tool call.

    Args:
        messages: Conversation history.

    Raises:
        ConfigError: If a tool result has no matching pending call or a
            pending call is left without a result before the next turn.
    """
    pending: dict[str, str] = {}
    for index, message in enumerate(messages):
        if isinstance(message, AssistantMessage):
            if pending:
                raise ConfigError(
                    f"Message {index}: assistant message arrives while tool "
                    f"results {sorted(pending)!r} are still missing"
                )
            pending = {call.id: call.name for call in message.tool_calls}
        elif isinstance(message, ToolResultMessage):
            if message.tool_call_id not in pending:
                raise ConfigError(
                    f"Message {index}: tool result {message.tool_call_id!r} "
                    "has no matching tool call"
                )
            del pending[message.tool_call_id]
        else:
            if pending:
                raise ConfigError(
                    f"Message {index}: tool results {sorted(pending)!r} are "
                    "still missing"
                )
    if pending:
        raise ConfigError(f"Tool results {sorted(pending)!r} are still missing")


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

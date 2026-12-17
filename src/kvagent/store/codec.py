"""Versioned, lossless message and snapshot codecs for session storage.

The request-hash serializer omits response ids, usage and image bytes. The
storage codec keeps the complete AI Layer message semantics while storing
normalized image bytes once in the ``blobs`` table and referencing them by
SHA-256. Decoding validates digests, MIME types and dimensions again.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from agent_core.agent.context.types import ContextBudget, ContextCheckpoint
from agent_core.ai.types import (
    AssistantMessage,
    ImageContent,
    InputContent,
    Message,
    TextContent,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agent_core.ai.utils.serialize import canonical_json
from kvagent.prompts.prefix import PromptSection, PromptSnapshot
from kvagent.prompts.project import ProjectInstructions
from kvagent.store.errors import CorruptHistoryError, SessionStoreError
from kvagent.store.snapshot import (
    SNAPSHOT_FORMAT_VERSION,
    ModelSnapshot,
    RunConfig,
    SessionSnapshot,
    SkillSnapshot,
    ToolSnapshot,
)

__all__ = [
    "BlobRecord",
    "decode_checkpoint",
    "decode_message",
    "decode_snapshot",
    "decode_usage",
    "encode_checkpoint",
    "encode_message",
    "encode_snapshot",
    "encode_snapshot_json",
    "encode_usage",
    "snapshot_digest",
]

MESSAGE_FORMAT_VERSION = 1

_USAGE_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "duration_ms",
)


class BlobRecord:
    """One normalized image to persist by content digest."""

    __slots__ = ("image",)

    def __init__(self, image: ImageContent) -> None:
        self.image = image

    @property
    def sha256(self) -> str:
        """Hex SHA-256 digest of the normalized image bytes."""
        return hashlib.sha256(self.image.data).hexdigest()


def encode_usage(usage: Usage | None) -> dict[str, Any] | None:
    """Encode usage preserving unreported ``None`` and explicit zero values."""
    if usage is None:
        return None
    payload: dict[str, Any] = {}
    for name in _USAGE_FIELDS:
        value = getattr(usage, name)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            raise SessionStoreError(f"Usage.{name} must be numeric or None")
        payload[name] = value
    return payload


def decode_usage(payload: Any) -> Usage | None:
    """Decode usage from stored JSON."""
    if payload is None:
        return None
    if not isinstance(payload, Mapping):
        raise CorruptHistoryError("Stored usage must be an object or null")
    unknown = set(payload) - set(_USAGE_FIELDS)
    if unknown:
        raise CorruptHistoryError(
            f"Stored usage has unknown fields {sorted(unknown)!r}"
        )
    values: dict[str, Any] = {}
    for name in _USAGE_FIELDS:
        value = payload.get(name)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            raise CorruptHistoryError(f"Stored Usage.{name} must be numeric or null")
        values[name] = value
    return Usage(**values)


def _encode_image(image: ImageContent, blobs: list[BlobRecord]) -> dict[str, Any]:
    record = BlobRecord(image)
    blobs.append(record)
    return {
        "type": "image",
        "sha256": record.sha256,
        "mime_type": image.mime_type,
        "width": image.width,
        "height": image.height,
    }


def _encode_content(content: InputContent, blobs: list[BlobRecord]) -> dict[str, Any]:
    if isinstance(content, str):
        return {"kind": "string", "value": content}
    blocks: list[dict[str, Any]] = []
    for block in content:
        if isinstance(block, TextContent):
            blocks.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageContent):
            blocks.append(_encode_image(block, blobs))
        else:
            raise SessionStoreError(
                f"Unsupported content block {type(block).__qualname__}"
            )
    return {"kind": "blocks", "blocks": blocks}


def _decode_content(payload: Any, blobs: Mapping[str, ImageContent]) -> InputContent:
    if not isinstance(payload, Mapping):
        raise CorruptHistoryError("Stored message content must be an object")
    kind = payload.get("kind")
    if kind == "string":
        value = payload.get("value")
        if not isinstance(value, str):
            raise CorruptHistoryError("Stored string content must be text")
        return value
    if kind != "blocks":
        raise CorruptHistoryError(f"Unknown stored content kind {kind!r}")
    raw_blocks = payload.get("blocks")
    if not isinstance(raw_blocks, list) or not raw_blocks:
        raise CorruptHistoryError("Stored block content must be a non-empty list")
    blocks: list[TextContent | ImageContent] = []
    for raw in raw_blocks:
        if not isinstance(raw, Mapping):
            raise CorruptHistoryError("Stored content block must be an object")
        block_type = raw.get("type")
        if block_type == "text":
            text = raw.get("text")
            if not isinstance(text, str):
                raise CorruptHistoryError("Stored text block must contain text")
            blocks.append(TextContent(text))
        elif block_type == "image":
            digest = raw.get("sha256")
            if not isinstance(digest, str):
                raise CorruptHistoryError("Stored image block is missing a digest")
            image = blobs.get(digest)
            if image is None:
                raise CorruptHistoryError(
                    f"Image blob {digest[:12]} referenced by message is missing"
                )
            mime_type = raw.get("mime_type")
            width = raw.get("width")
            height = raw.get("height")
            if (
                image.mime_type != mime_type
                or image.width != width
                or image.height != height
            ):
                raise CorruptHistoryError(
                    f"Image metadata for blob {digest[:12]} does not match"
                )
            blocks.append(image)
        else:
            raise CorruptHistoryError(f"Unknown stored block type {block_type!r}")
    return tuple(blocks)


def _encode_tool_call(call: ToolCall) -> dict[str, Any]:
    return {
        "id": call.id,
        "name": call.name,
        "raw_arguments": call.raw_arguments,
        "arguments": call.arguments,
        "parse_error": call.parse_error,
    }


def _decode_tool_call(raw: Any) -> ToolCall:
    if not isinstance(raw, Mapping):
        raise CorruptHistoryError("Stored tool call must be an object")
    call_id = raw.get("id")
    name = raw.get("name")
    raw_arguments = raw.get("raw_arguments", "")
    arguments = raw.get("arguments", {})
    parse_error = raw.get("parse_error")
    if not isinstance(call_id, str) or not isinstance(name, str):
        raise CorruptHistoryError("Stored tool call id and name must be strings")
    if not isinstance(raw_arguments, str):
        raise CorruptHistoryError("Stored tool call raw_arguments must be text")
    if not isinstance(arguments, dict):
        raise CorruptHistoryError("Stored tool call arguments must be an object")
    if parse_error is not None and not isinstance(parse_error, str):
        raise CorruptHistoryError("Stored tool call parse_error must be text or null")
    return ToolCall(
        id=call_id,
        name=name,
        raw_arguments=raw_arguments,
        arguments=arguments,
        parse_error=parse_error,
    )


def encode_message(message: Message) -> tuple[dict[str, Any], list[BlobRecord]]:
    """Encode one complete message and collect its normalized images.

    Args:
        message: User, assistant or tool result message.

    Returns:
        ``(payload, blobs)`` where payload is JSON-ready and blobs are the
        image records to persist in the same transaction.

    Raises:
        SessionStoreError: If the message type is unsupported or a field has
            an invalid type.
    """
    blobs: list[BlobRecord] = []
    payload: dict[str, Any] = {"v": MESSAGE_FORMAT_VERSION}
    if isinstance(message, UserMessage):
        payload.update(
            {
                "role": "user",
                "name": message.name,
                "content": _encode_content(message.content, blobs),
            }
        )
        return payload, blobs
    if isinstance(message, AssistantMessage):
        if message.thinking is not None and not isinstance(message.thinking, str):
            raise SessionStoreError("AssistantMessage.thinking must be text or null")
        if message.provider_data is not None and not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in message.provider_data.items()
        ):
            raise SessionStoreError("AssistantMessage.provider_data must map text")
        payload.update(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [_encode_tool_call(call) for call in message.tool_calls],
                "thinking": message.thinking,
                "stop_reason": message.stop_reason,
                "usage": encode_usage(message.usage),
                "response_id": message.response_id,
                "provider_data": (
                    dict(message.provider_data)
                    if message.provider_data is not None
                    else None
                ),
            }
        )
        return payload, blobs
    if isinstance(message, ToolResultMessage):
        payload.update(
            {
                "role": "tool",
                "tool_call_id": message.tool_call_id,
                "tool_name": message.tool_name,
                "content": _encode_content(message.content, blobs),
                "is_error": bool(message.is_error),
            }
        )
        return payload, blobs
    raise SessionStoreError(f"Unsupported message type {type(message).__qualname__}")


def decode_message(payload: Any, blobs: Mapping[str, ImageContent]) -> Message:
    """Decode one stored message, validating its format and images."""
    if not isinstance(payload, Mapping):
        raise CorruptHistoryError("Stored message must be an object")
    if payload.get("v") != MESSAGE_FORMAT_VERSION:
        raise CorruptHistoryError(
            f"Unsupported stored message version {payload.get('v')!r}"
        )
    role = payload.get("role")
    if role == "user":
        name = payload.get("name")
        if name is not None and not isinstance(name, str):
            raise CorruptHistoryError("Stored user name must be text or null")
        content = _decode_content(payload.get("content"), blobs)
        return UserMessage(content=content, name=name)
    if role == "assistant":
        content = payload.get("content")
        if not isinstance(content, str):
            raise CorruptHistoryError("Stored assistant content must be text")
        raw_calls = payload.get("tool_calls", [])
        if not isinstance(raw_calls, list):
            raise CorruptHistoryError("Stored tool_calls must be a list")
        thinking = payload.get("thinking")
        if thinking is not None and not isinstance(thinking, str):
            raise CorruptHistoryError("Stored thinking must be text or null")
        stop_reason = payload.get("stop_reason")
        if stop_reason is not None and not isinstance(stop_reason, str):
            raise CorruptHistoryError("Stored stop_reason must be text or null")
        response_id = payload.get("response_id")
        if response_id is not None and not isinstance(response_id, str):
            raise CorruptHistoryError("Stored response_id must be text or null")
        provider_data = payload.get("provider_data")
        if provider_data is not None and (
            not isinstance(provider_data, Mapping)
            or not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in provider_data.items()
            )
        ):
            raise CorruptHistoryError(
                "Stored provider_data must be a mapping of strings or null"
            )
        return AssistantMessage(
            content=content,
            tool_calls=[_decode_tool_call(raw) for raw in raw_calls],
            thinking=thinking,
            stop_reason=stop_reason,  # type: ignore[arg-type]
            usage=decode_usage(payload.get("usage")),
            response_id=response_id,
            provider_data=dict(provider_data) if provider_data is not None else None,
        )
    if role == "tool":
        tool_call_id = payload.get("tool_call_id")
        tool_name = payload.get("tool_name")
        if not isinstance(tool_call_id, str) or not isinstance(tool_name, str):
            raise CorruptHistoryError("Stored tool result ids must be strings")
        is_error = payload.get("is_error", False)
        if not isinstance(is_error, bool):
            raise CorruptHistoryError("Stored tool result is_error must be boolean")
        content = _decode_content(payload.get("content"), blobs)
        return ToolResultMessage(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            content=content,
            is_error=is_error,
        )
    raise CorruptHistoryError(f"Unknown stored message role {role!r}")


def encode_checkpoint(checkpoint: ContextCheckpoint) -> dict[str, Any]:
    """Encode a context checkpoint including its covered-history digest."""
    return {
        "version": checkpoint.version,
        "summary": checkpoint.summary,
        "covered_until": checkpoint.covered_until,
        "prefix_hash": checkpoint.prefix_hash,
        "covered_digest": checkpoint.covered_digest,
        "tokens_before": checkpoint.tokens_before,
        "tokens_after": checkpoint.tokens_after,
        "usage": encode_usage(checkpoint.usage),
    }


def decode_checkpoint(payload: Any) -> ContextCheckpoint:
    """Decode one stored checkpoint."""
    if not isinstance(payload, Mapping):
        raise CorruptHistoryError("Stored checkpoint must be an object")
    try:
        version = payload["version"]
        summary = payload["summary"]
        covered_until = payload["covered_until"]
        prefix_hash = payload["prefix_hash"]
        covered_digest = payload["covered_digest"]
        tokens_before = payload["tokens_before"]
        tokens_after = payload["tokens_after"]
    except KeyError as exc:
        raise CorruptHistoryError(f"Stored checkpoint is missing {exc}") from exc
    if not isinstance(version, int) or isinstance(version, bool):
        raise CorruptHistoryError("Stored checkpoint version must be an integer")
    if not isinstance(summary, str):
        raise CorruptHistoryError("Stored checkpoint summary must be text")
    if not isinstance(covered_until, int) or isinstance(covered_until, bool):
        raise CorruptHistoryError("Stored checkpoint coverage must be an integer")
    if not isinstance(prefix_hash, str) or not isinstance(covered_digest, str):
        raise CorruptHistoryError("Stored checkpoint hashes must be text")
    for value in (tokens_before, tokens_after):
        if not isinstance(value, int) or isinstance(value, bool):
            raise CorruptHistoryError("Stored checkpoint estimates must be integers")
    usage = decode_usage(payload.get("usage"))
    if usage is None:
        raise CorruptHistoryError("Stored checkpoint usage must be an object")
    return ContextCheckpoint(
        version=version,
        summary=summary,
        covered_until=covered_until,
        prefix_hash=prefix_hash,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        usage=usage,
        covered_digest=covered_digest,
    )


def _encode_definition(definition: ToolDefinition) -> dict[str, Any]:
    return {
        "name": definition.name,
        "description": definition.description,
        "parameters": definition.parameters,
    }


def _decode_definition(raw: Any) -> ToolDefinition:
    if not isinstance(raw, Mapping):
        raise SessionStoreError("Stored tool definition must be an object")
    name = raw.get("name")
    description = raw.get("description", "")
    parameters = raw.get("parameters", {})
    if not isinstance(name, str) or not isinstance(description, str):
        raise SessionStoreError("Stored tool definition text fields are invalid")
    if not isinstance(parameters, dict):
        raise SessionStoreError("Stored tool parameters must be an object")
    return ToolDefinition(name=name, description=description, parameters=parameters)


def _encode_budget(budget: ContextBudget | None) -> dict[str, Any] | None:
    if budget is None:
        return None
    return asdict(budget)


def _decode_budget(raw: Any) -> ContextBudget | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise SessionStoreError("Stored context budget must be an object")
    try:
        return ContextBudget(**raw)
    except TypeError as exc:
        raise SessionStoreError(f"Invalid stored context budget: {exc}") from exc


def encode_snapshot(snapshot: SessionSnapshot) -> dict[str, Any]:
    """Encode a complete session snapshot into its canonical payload."""
    prompt = snapshot.prompt
    project = prompt.project_instructions
    return {
        "format_version": snapshot.format_version,
        "config": asdict(snapshot.config),
        "model": {
            **asdict(snapshot.model),
        },
        "prompt": {
            "system_text": prompt.system_text,
            "sections": [
                {"name": section.name, "content": section.content}
                for section in prompt.sections
            ],
            "tools": [_encode_definition(tool) for tool in prompt.tools],
            "project_instructions": (
                {
                    "path": project.path,
                    "content": project.content,
                    "digest": project.digest,
                }
                if project is not None
                else None
            ),
            "prefix_hash": prompt.prefix_hash,
            "namespace": prompt.namespace,
        },
        "tools": [
            {
                "name": tool.name,
                "source": tool.source,
                "definition": _encode_definition(tool.definition),
            }
            for tool in snapshot.tools
        ],
        "skills": [asdict(skill) for skill in snapshot.skills],
        "budget": _encode_budget(snapshot.budget),
        "namespace": snapshot.namespace,
        "prefix_hash": snapshot.prefix_hash,
    }


def encode_snapshot_json(snapshot: SessionSnapshot) -> str:
    """Return the canonical JSON text stored for a snapshot."""
    return canonical_json(encode_snapshot(snapshot))


def snapshot_digest(snapshot: SessionSnapshot) -> str:
    """Return the content-addressed digest of a session snapshot."""
    return hashlib.sha256(encode_snapshot_json(snapshot).encode("utf-8")).hexdigest()


def decode_snapshot(payload: Any) -> SessionSnapshot:
    """Decode a stored snapshot payload into immutable objects."""
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise SessionStoreError(
                f"Stored snapshot is not valid JSON: {exc}"
            ) from exc
    if not isinstance(payload, Mapping):
        raise SessionStoreError("Stored snapshot must be an object")
    if payload.get("format_version") != SNAPSHOT_FORMAT_VERSION:
        raise SessionStoreError(
            f"Unsupported snapshot format {payload.get('format_version')!r}"
        )
    try:
        config = RunConfig(**payload["config"])
        model_raw = dict(payload["model"])
        model = ModelSnapshot(**model_raw)
        prompt_raw = payload["prompt"]
        project_raw = prompt_raw.get("project_instructions")
        project = (
            ProjectInstructions(**project_raw) if project_raw is not None else None
        )
        prompt = PromptSnapshot(
            system_text=prompt_raw["system_text"],
            sections=tuple(
                PromptSection(name=item["name"], content=item["content"])
                for item in prompt_raw["sections"]
            ),
            tools=tuple(_decode_definition(item) for item in prompt_raw["tools"]),
            project_instructions=project,
            prefix_hash=prompt_raw["prefix_hash"],
            namespace=prompt_raw["namespace"],
        )
        tools = tuple(
            ToolSnapshot(
                name=item["name"],
                source=item["source"],
                definition=_decode_definition(item["definition"]),
            )
            for item in payload.get("tools", [])
        )
        skills = tuple(SkillSnapshot(**item) for item in payload.get("skills", []))
        budget = _decode_budget(payload.get("budget"))
        snapshot = SessionSnapshot(
            config=config,
            model=model,
            prompt=prompt,
            tools=tools,
            skills=skills,
            budget=budget,
            namespace=payload["namespace"],
            prefix_hash=payload["prefix_hash"],
            format_version=payload["format_version"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise SessionStoreError(f"Invalid stored snapshot: {exc}") from exc
    return snapshot

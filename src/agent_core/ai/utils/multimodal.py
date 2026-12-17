"""Shared multimodal request checks and batch attachment labels.

Both Chat Completions API variants, the Faux adapter, compaction and the
heuristic estimator use these helpers so image counts, payload limits and
attachment labels stay identical across the AI Layer and Agent Core.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from agent_core.ai.errors import CapabilityError, ConfigError
from agent_core.ai.images import (
    MAX_IMAGES_PER_REQUEST,
    MAX_REQUEST_BASE64_BYTES,
    image_base64_size,
)
from agent_core.ai.types import (
    ImageContent,
    InputContent,
    Message,
    ToolResultMessage,
    UserMessage,
    iter_content_blocks,
)

if TYPE_CHECKING:
    from agent_core.ai.models import ChatModelConfig


@dataclass(frozen=True)
class AttachmentRef:
    """One image moved out of a tool result in batch-attachment mode."""

    attachment_index: int
    image: ImageContent


def message_images(message: Message) -> tuple[ImageContent, ...]:
    """Return the image blocks of one user or tool-result message in order."""
    if not isinstance(message, (UserMessage, ToolResultMessage)):
        return ()
    return tuple(
        block
        for block in iter_content_blocks(message.content)
        if isinstance(block, ImageContent)
    )


def iter_message_images(messages: Iterable[Message]) -> Iterator[ImageContent]:
    """Yield every image block in message order."""
    for message in messages:
        yield from message_images(message)


def image_request_totals(messages: Sequence[Message]) -> tuple[int, int]:
    """Return ``(image_count, total_base64_bytes)`` for a message history."""
    images = list(iter_message_images(messages))
    return len(images), sum(image_base64_size(image.data) for image in images)


def images_over_request_limit(messages: Sequence[Message]) -> bool:
    """Return whether the message images exceed either request limit."""
    count, total = image_request_totals(messages)
    return count > MAX_IMAGES_PER_REQUEST or total > MAX_REQUEST_BASE64_BYTES


def validate_image_limits(messages: Sequence[Message]) -> tuple[int, int]:
    """Validate count and total base64 payload limits for one request.

    Args:
        messages: Model-visible message projection or summary input.

    Returns:
        The validated ``(image_count, total_base64_bytes)`` pair.

    Raises:
        ConfigError: If more than eight images or more than 16 MiB of base64
            payload would be sent in one request.
    """
    count, total = image_request_totals(messages)
    if count > MAX_IMAGES_PER_REQUEST:
        raise ConfigError(
            f"Chat request contains {count} images; at most "
            f"{MAX_IMAGES_PER_REQUEST} images may be sent in one request"
        )
    if total > MAX_REQUEST_BASE64_BYTES:
        raise ConfigError(
            f"Chat request image base64 payload is {total} bytes; at most "
            f"{MAX_REQUEST_BASE64_BYTES} bytes may be sent in one request"
        )
    return count, total


def validate_chat_request(
    config: ChatModelConfig, messages: Sequence[Message], *, has_tools: bool = False
) -> None:
    """Validate shared history, declared capabilities and image budgets.

    This runs before any network request, retry decision or Faux script is
    consumed by both Chat API registrations and the Faux provider.

    Args:
        config: Resolved chat model configuration.
        messages: Message history to send.
        has_tools: Whether tool definitions are attached to the request.

    Raises:
        ConfigError: If history pairing, content blocks, tool capability or
            per-request image limits are invalid.
        CapabilityError: If images are present but ``supports_images`` is false.
    """
    from agent_core.ai.utils.serialize import validate_history

    history = list(messages)
    validate_history(history)
    if has_tools and not config.supports_tools:
        raise ConfigError(
            f"Model '{config.model}' does not support tools (supports_tools is false)"
        )
    images = list(iter_message_images(history))
    if images and not config.supports_images:
        raise CapabilityError(
            f"Model '{config.model}' does not support images (supports_images is false)"
        )
    validate_image_limits(history)


def attachment_placeholder(index: int) -> str:
    """Return the text placeholder written in a tool result for one image."""
    if index < 1:
        raise ValueError("attachment index must be positive")
    return f"[attachment {index}]"


def attachment_label(
    *,
    result_index: int,
    attachment_index: int,
    tool_name: str,
    tool_call_id: str,
    image: ImageContent,
) -> str:
    """Return the source label placed before an attached tool image.

    The label deliberately contains only identifiers, ordinal positions and
    image metadata, never the tool's free text or image bytes.
    """
    return (
        f"Image from tool result {result_index} "
        f"(tool {tool_name!r}, call_id {tool_call_id!r}), "
        f"attachment {attachment_index} "
        f"({image.mime_type}, {image.width}x{image.height}):"
    )


def tool_result_attachment_text(
    content: InputContent, start_index: int = 1
) -> tuple[str, tuple[AttachmentRef, ...], int]:
    """Render a tool result as text with placeholders for images.

    Args:
        content: Original tool result content.
        start_index: Attachment number to assign to the first image.

    Returns:
        ``(text, attachments, next_index)`` where ``attachments`` records the
        collected images in their original positions and ``next_index`` is the
        next unused attachment number.
    """
    pieces: list[str] = []
    attachments: list[AttachmentRef] = []
    next_index = start_index
    previous_was_image = False
    for block in iter_content_blocks(content):
        if isinstance(block, ImageContent):
            if pieces and pieces[-1] and not pieces[-1][-1].isspace():
                pieces.append(" ")
            pieces.append(attachment_placeholder(next_index))
            attachments.append(AttachmentRef(next_index, block))
            next_index += 1
            previous_was_image = True
        else:
            if previous_was_image and block.text and not block.text[0].isspace():
                pieces.append(" ")
            pieces.append(block.text)
            if block.text:
                previous_was_image = False
    return "".join(pieces), tuple(attachments), next_index

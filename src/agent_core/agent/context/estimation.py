"""Replaceable token estimation with a byte-based first implementation.

The default estimator uses roughly one token per three UTF-8 bytes plus
fixed structural overhead for text. Images are estimated from their pixel
dimensions (or an explicit conservative budget/callable), never from base64
length. Batch-attachment requests additionally account for tool-result
placeholders, synthetic attachment labels and the synthetic user message.
Applications may replace the whole estimator or the image policy.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from typing import Protocol

from agent_core.ai.types import (
    AssistantMessage,
    Context,
    ImageContent,
    InputContent,
    Message,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
    extract_text,
    iter_content_images,
)
from agent_core.ai.utils.multimodal import attachment_label, tool_result_attachment_text

__all__ = [
    "DEFAULT_BYTES_PER_TOKEN",
    "HeuristicTokenEstimator",
    "TokenEstimator",
    "estimate_image_tokens",
    "estimate_text_tokens",
]

DEFAULT_BYTES_PER_TOKEN = 3
"""UTF-8 bytes treated as one token by the default estimator."""

_MESSAGE_OVERHEAD = 4
"""Per-message structural tokens (role, separators, protocol framing)."""

_TOOL_OVERHEAD = 4
"""Per-tool structural tokens beyond its serialized definition."""

_REQUEST_OVERHEAD = 2
"""Top-level request framing tokens."""


def estimate_text_tokens(
    text: str, *, bytes_per_token: int = DEFAULT_BYTES_PER_TOKEN
) -> int:
    """Estimate tokens for ``text`` from its UTF-8 byte length.

    Args:
        text: Text to estimate.
        bytes_per_token: Bytes assumed per token.

    Returns:
        Ceiling of the UTF-8 byte length divided by ``bytes_per_token``.
    """
    if not text:
        return 0
    size = len(text.encode("utf-8", errors="replace"))
    return max(1, math.ceil(size / bytes_per_token))


def estimate_image_tokens(image: ImageContent) -> int:
    """Estimate one image from its pixel dimensions.

    The formula ``max(64, ceil(width / 32) * ceil(height / 32)) + 2`` follows
    the observed Qwen4 deployment measurements and is a generic replaceable
    dimension policy, not a model-name lookup. Callers can supply a fixed
    conservative budget instead through
    :class:`HeuristicTokenEstimator`.
    """
    cells = math.ceil(image.width / 32) * math.ceil(image.height / 32)
    return max(64, cells) + 2


class TokenEstimator(Protocol):
    """Estimates model input tokens for a context or one message."""

    def estimate_context(
        self, context: Context, *, replay_thinking: bool = False
    ) -> int:
        """Estimate the complete input tokens of ``context``."""
        ...

    def estimate_message(
        self, message: Message, *, replay_thinking: bool = False
    ) -> int:
        """Estimate the incremental input tokens of one appended message."""
        ...


class HeuristicTokenEstimator:
    """Default byte-based text and dimension-based image estimator.

    Args:
        bytes_per_token: UTF-8 bytes assumed per token.
        api: Chat API id controlling tool-image wire overhead. Only
            ``vllm-completions`` keeps images inline in tool results; the
            default batch-attachment mode adds placeholders, labels and one
            synthetic user message per batch with images.
        image_tokens_per_image: Optional fixed conservative token budget per
            image, overriding the dimension formula.
        image_token_estimator: Optional callable estimating one image from
            its dimensions and metadata.
    """

    def __init__(
        self,
        *,
        bytes_per_token: int = DEFAULT_BYTES_PER_TOKEN,
        api: str = "openai-completions",
        protocol: str | None = None,
        image_tokens_per_image: int | None = None,
        image_token_estimator: Callable[[ImageContent], int] | None = None,
    ) -> None:
        if bytes_per_token < 1:
            raise ValueError("bytes_per_token must be positive")
        if image_tokens_per_image is not None and image_tokens_per_image < 1:
            raise ValueError("image_tokens_per_image must be positive")
        self.bytes_per_token = bytes_per_token
        selected_api = protocol if protocol is not None else api
        self.api = selected_api
        self.inline_tool_images = selected_api == "vllm-completions"
        self.image_tokens_per_image = image_tokens_per_image
        self._image_token_estimator = image_token_estimator

    def _text_tokens(self, text: str) -> int:
        return estimate_text_tokens(text, bytes_per_token=self.bytes_per_token)

    def _image_tokens(self, image: ImageContent) -> int:
        if self._image_token_estimator is not None:
            return max(1, self._image_token_estimator(image))
        if self.image_tokens_per_image is not None:
            return self.image_tokens_per_image
        return estimate_image_tokens(image)

    def _content_text_tokens(self, content: InputContent) -> int:
        if isinstance(content, str):
            return self._text_tokens(content)
        return self._text_tokens(extract_text(content))

    def _content_image_tokens(self, content: InputContent) -> int:
        if isinstance(content, str):
            return 0
        return sum(self._image_tokens(image) for image in iter_content_images(content))

    def _tool_tokens(self, tool: ToolDefinition) -> int:
        payload = {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        }
        return (
            self._text_tokens(
                json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
            )
            + _TOOL_OVERHEAD
        )

    def _estimate_user(self, message: UserMessage) -> int:
        total = _MESSAGE_OVERHEAD + self._content_text_tokens(message.content)
        total += self._content_image_tokens(message.content)
        if message.name:
            total += self._text_tokens(message.name)
        return total

    def _estimate_assistant(
        self, message: AssistantMessage, *, replay_thinking: bool
    ) -> int:
        total = _MESSAGE_OVERHEAD + self._text_tokens(message.content)
        if replay_thinking and message.thinking:
            total += self._text_tokens(message.thinking)
        for call in message.tool_calls:
            total += self._text_tokens(call.id)
            total += self._text_tokens(call.name)
            total += self._text_tokens(call.raw_arguments)
        return total

    def _estimate_tool_text(self, message: ToolResultMessage, text: str) -> int:
        total = _MESSAGE_OVERHEAD
        total += self._text_tokens(message.tool_call_id)
        total += self._text_tokens(message.tool_name)
        total += self._text_tokens(text)
        total += 1 if message.is_error else 0
        return total

    def _attachment_user_overhead(
        self,
        entries: Sequence[
            tuple[int, ToolResultMessage, Sequence[tuple[int, ImageContent]]]
        ],
    ) -> int:
        """Estimate one synthetic user attachment message."""
        total = _MESSAGE_OVERHEAD
        for result_index, result, attachments in entries:
            for attachment_index, image in attachments:
                total += self._text_tokens(
                    attachment_label(
                        result_index=result_index,
                        attachment_index=attachment_index,
                        tool_name=result.tool_name,
                        tool_call_id=result.tool_call_id,
                        image=image,
                    )
                )
                total += self._image_tokens(image)
        return total

    def _estimate_tool_standalone(self, message: ToolResultMessage) -> int:
        content = message.content
        if isinstance(content, str):
            return self._estimate_tool_text(message, content)
        images = list(iter_content_images(content))
        if not images:
            return self._estimate_tool_text(message, extract_text(content))
        if self.inline_tool_images:
            total = self._estimate_tool_text(message, extract_text(content))
            total += sum(self._image_tokens(image) for image in images)
            return total
        text, attachments, _ = tool_result_attachment_text(content, 1)
        total = self._estimate_tool_text(message, text)
        total += self._attachment_user_overhead(
            [
                (
                    1,
                    message,
                    tuple((ref.attachment_index, ref.image) for ref in attachments),
                )
            ]
        )
        return total

    def estimate_message(
        self, message: Message, *, replay_thinking: bool = False
    ) -> int:
        """Estimate one message using the wire content it replays.

        For batch-attachment tool results with images, a standalone message
        estimate assumes a single-result batch. Use :meth:`estimate_messages`
        for a complete appended batch to attribute one synthetic user message
        accurately.
        """
        if isinstance(message, UserMessage):
            return self._estimate_user(message)
        if isinstance(message, AssistantMessage):
            return self._estimate_assistant(message, replay_thinking=replay_thinking)
        if isinstance(message, ToolResultMessage):
            return self._estimate_tool_standalone(message)
        raise TypeError(f"Unsupported message type {type(message).__qualname__}")

    def _estimate_sequence(
        self, messages: Sequence[Message], *, replay_thinking: bool
    ) -> int:
        """Estimate a message sequence, grouping attachment tool batches."""
        total = 0
        index = 0
        while index < len(messages):
            message = messages[index]
            if isinstance(message, AssistantMessage):
                total += self._estimate_assistant(
                    message, replay_thinking=replay_thinking
                )
                index += 1
                if not message.tool_calls or self.inline_tool_images:
                    continue
                call_count = len(message.tool_calls)
                batch: list[ToolResultMessage] = []
                while len(batch) < call_count and index < len(messages):
                    item = messages[index]
                    if not isinstance(item, ToolResultMessage):
                        break
                    batch.append(item)
                    index += 1
                attachment_entries: list[
                    tuple[
                        int,
                        ToolResultMessage,
                        Sequence[tuple[int, ImageContent]],
                    ]
                ] = []
                next_attachment_index = 1
                for result_index, result in enumerate(batch, start=1):
                    content = result.content
                    if isinstance(content, str):
                        total += self._estimate_tool_text(result, content)
                        continue
                    images = list(iter_content_images(content))
                    if not images:
                        total += self._estimate_tool_text(result, extract_text(content))
                        continue
                    placeholder_text, attachments, next_attachment_index = (
                        tool_result_attachment_text(content, next_attachment_index)
                    )
                    total += self._estimate_tool_text(result, placeholder_text)
                    attachment_entries.append(
                        (
                            result_index,
                            result,
                            tuple(
                                (ref.attachment_index, ref.image) for ref in attachments
                            ),
                        )
                    )
                if attachment_entries:
                    total += self._attachment_user_overhead(attachment_entries)
                continue
            if isinstance(message, UserMessage):
                total += self._estimate_user(message)
            elif isinstance(message, ToolResultMessage):
                total += self._estimate_tool_standalone(message)
            else:
                raise TypeError(
                    f"Unsupported message type {type(message).__qualname__}"
                )
            index += 1
        return total

    def estimate_messages(
        self, messages: Sequence[Message], *, replay_thinking: bool = False
    ) -> int:
        """Estimate an appended message sequence, including batch overhead.

        This is the incremental counterpart of :meth:`estimate_context` used
        when reusing a matching input-usage anchor.
        """
        return self._estimate_sequence(messages, replay_thinking=replay_thinking)

    def estimate_context(
        self, context: Context, *, replay_thinking: bool = False
    ) -> int:
        """Estimate system prompt, tool schemas, messages and framing."""
        total = _REQUEST_OVERHEAD
        if context.system:
            total += self._text_tokens(context.system) + 1
        for tool in sorted(context.tools, key=lambda item: item.name):
            total += self._tool_tokens(tool)
        total += self._estimate_sequence(
            context.messages, replay_thinking=replay_thinking
        )
        return total

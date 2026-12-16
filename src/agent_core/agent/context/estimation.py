"""Replaceable token estimation with a byte-based first implementation.

The default estimator uses roughly one token per three UTF-8 bytes plus
fixed per-item structural overhead. It is intentionally cheap and does not
pull in a tokenizer. Applications may pass any object satisfying
:class:`TokenEstimator` to the context manager.
"""

from __future__ import annotations

import json
import math
from typing import Protocol

from agent_core.ai.types import (
    AssistantMessage,
    Context,
    Message,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
)

__all__ = [
    "DEFAULT_BYTES_PER_TOKEN",
    "HeuristicTokenEstimator",
    "TokenEstimator",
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
    """Default byte-based token estimator.

    Args:
        bytes_per_token: UTF-8 bytes assumed per token.
    """

    def __init__(self, *, bytes_per_token: int = DEFAULT_BYTES_PER_TOKEN) -> None:
        if bytes_per_token < 1:
            raise ValueError("bytes_per_token must be positive")
        self.bytes_per_token = bytes_per_token

    def _text_tokens(self, text: str) -> int:
        return estimate_text_tokens(text, bytes_per_token=self.bytes_per_token)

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

    def estimate_message(
        self, message: Message, *, replay_thinking: bool = False
    ) -> int:
        """Estimate one message using the wire content it replays."""
        total = _MESSAGE_OVERHEAD
        if isinstance(message, UserMessage):
            total += self._text_tokens(message.content)
            if message.name:
                total += self._text_tokens(message.name)
            return total
        if isinstance(message, AssistantMessage):
            total += self._text_tokens(message.content)
            if replay_thinking and message.thinking:
                total += self._text_tokens(message.thinking)
            for call in message.tool_calls:
                total += self._text_tokens(call.id)
                total += self._text_tokens(call.name)
                total += self._text_tokens(call.raw_arguments)
            return total
        if isinstance(message, ToolResultMessage):
            total += self._text_tokens(message.tool_call_id)
            total += self._text_tokens(message.tool_name)
            total += self._text_tokens(message.content)
            total += 1 if message.is_error else 0
            return total
        raise TypeError(f"Unsupported message type {type(message).__qualname__}")

    def estimate_context(
        self, context: Context, *, replay_thinking: bool = False
    ) -> int:
        """Estimate system prompt, tool schemas, messages and framing."""
        total = _REQUEST_OVERHEAD
        if context.system:
            total += self._text_tokens(context.system) + 1
        for tool in sorted(context.tools, key=lambda item: item.name):
            total += self._tool_tokens(tool)
        for message in context.messages:
            total += self.estimate_message(message, replay_thinking=replay_thinking)
        return total

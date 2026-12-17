"""Unified, provider-agnostic data types for the AI Layer.

These types cross the public boundary. API adapters translate vendor SDK or
HTTP objects into them; applications consume only these types. Vendor SDK
types never leave the adapter modules.

Module contents:
    * Message types (:class:`UserMessage`, :class:`AssistantMessage`,
      :class:`ToolResultMessage`) and :class:`Context`.
    * Request options (:class:`RequestOptions`) and :class:`RetryPolicy`.
    * Result types for Embedding, Rerank and Decision calls.
    * :class:`Usage` for token accounting.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_core.ai.images import (
    MAX_IMAGE_BASE64_BYTES,
    MAX_SOURCE_BYTES,
    SUPPORTED_MIME_TYPES,
    ImageFormatError,
    image_base64_size,
    prepare_image,
    sniff_image,
)

Role = Literal["system", "user", "assistant", "tool"]
"""Role of a message in the conversation."""

StopReason = Literal[
    "stop",
    "length",
    "tool_calls",
    "content_filter",
    "aborted",
    "error",
]
"""Why a model response ended.

``stop`` and ``tool_calls`` are normal terminations. ``length`` means the
output limit truncated the response and any tool calls in it must not be
executed. ``content_filter`` is a server-side filter. ``aborted`` and
``error`` are set by the caller when a stream is cancelled or fails.
"""

Capability = Literal["chat", "embedding", "rerank", "decision"]
"""Calling capability provided by one registered API adapter."""

EmbeddingPurpose = Literal["query", "document"]
"""Which side of a retrieval an embedding input represents."""


# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Usage:
    """Token accounting for one model request.

    Every field is optional: ``None`` means the backend did not report the
    value, while an explicit ``0`` means the backend reported zero.
    ``input_tokens`` includes cache hits, and ``reasoning_tokens`` is already
    counted inside ``output_tokens``; never add it again.

    Attributes:
        input_tokens: Prompt tokens, including cached ones.
        output_tokens: Generated tokens, including reasoning tokens.
        cache_read_tokens: Prompt tokens served from a prefix cache.
        cache_write_tokens: Prompt tokens newly written to a prefix cache.
        reasoning_tokens: Generated tokens spent on hidden reasoning.
        duration_ms: Wall-clock time of the request, including retries.
    """

    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None
    duration_ms: float | None = None


# ---------------------------------------------------------------------------
# Messages and context
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextContent:
    """One ordered text block inside a user or tool-result message.

    Attributes:
        text: Text at this position in the block sequence.
    """

    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("TextContent.text must be a string")


@dataclass(frozen=True)
class ImageContent:
    """One normalized image block with content-derived metadata.

    Construction validates the declared MIME type and dimensions against the
    actual image header. The raw bytes are excluded from ``repr`` and must
    never be stringified into logs, history or tool results.

    Attributes:
        data: Normalized PNG or JPEG bytes.
        mime_type: MIME type derived from the image bytes.
        width: Pixel width of the normalized image.
        height: Pixel height of the normalized image.
    """

    data: bytes = field(repr=False)
    mime_type: str
    width: int
    height: int

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes):
            raise TypeError("ImageContent.data must be bytes")
        if not self.data:
            raise ImageFormatError("Image data is empty")
        if len(self.data) > MAX_SOURCE_BYTES:
            raise ImageFormatError("Image data exceeds the 16 MiB limit")
        if image_base64_size(self.data) > MAX_IMAGE_BASE64_BYTES:
            raise ImageFormatError(
                "Image base64 payload exceeds the 4.5 MiB single-image limit"
            )
        if not isinstance(self.mime_type, str):
            raise TypeError("ImageContent.mime_type must be a string")
        if self.mime_type not in SUPPORTED_MIME_TYPES:
            raise ImageFormatError(f"Unsupported image MIME type {self.mime_type!r}")
        for name, value in (("width", self.width), ("height", self.height)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"ImageContent.{name} must be a positive integer")
        detected = sniff_image(self.data)
        if (
            detected.mime_type != self.mime_type
            or detected.width != self.width
            or detected.height != self.height
        ):
            raise ImageFormatError(
                "Image metadata does not match the actual image bytes: "
                f"declared {self.mime_type} {self.width}x{self.height}, "
                f"detected {detected.mime_type} "
                f"{detected.width}x{detected.height}"
            )

    @property
    def bytes(self) -> bytes:
        """Alias of :attr:`data` for callers that name the raw field bytes."""
        return self.data

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        *,
        mime_type: str | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> ImageContent:
        """Decode and normalize caller-provided image bytes once.

        Pillow is imported only when this method is called. The source bytes
        are validated and normalized to PNG/JPEG, with EXIF orientation
        applied, metadata removed, the long edge bounded and the base64
        payload capped.

        Args:
            data: Complete source image bytes. Paths and URLs are rejected.
            mime_type: Optional declared source MIME type to verify.
            width: Optional declared source pixel width to verify.
            height: Optional declared source pixel height to verify.

        Returns:
            A normalized immutable image block.

        Raises:
            TypeError: If ``data`` is not bytes or a declared field has the
                wrong type.
            ImageFormatError: If the image is unsupported, corrupt, animated,
                over a size or pixel limit, or metadata conflicts.
            ImageDependencyError: If Pillow is not installed.
        """
        if not isinstance(data, bytes):
            raise TypeError("ImageContent.from_bytes expects bytes")
        prepared = prepare_image(data)
        if mime_type is not None and mime_type != prepared.source_mime_type:
            raise ImageFormatError(
                f"Declared MIME type {mime_type!r} does not match "
                f"the image bytes ({prepared.source_mime_type})"
            )
        if width is not None and (
            isinstance(width, bool) or not isinstance(width, int)
        ):
            raise TypeError("width must be an integer")
        if height is not None and (
            isinstance(height, bool) or not isinstance(height, int)
        ):
            raise TypeError("height must be an integer")
        if width is not None and width != prepared.source_width:
            raise ValueError(
                f"Declared width {width} does not match the image bytes "
                f"({prepared.source_width})"
            )
        if height is not None and height != prepared.source_height:
            raise ValueError(
                f"Declared height {height} does not match the image bytes "
                f"({prepared.source_height})"
            )
        return cls(
            data=prepared.data,
            mime_type=prepared.mime_type,
            width=prepared.width,
            height=prepared.height,
        )


type ContentBlock = TextContent | ImageContent
type InputContent = str | tuple[ContentBlock, ...]
"""Message or tool-result content: plain text or ordered content blocks."""


def normalize_input_content(content: object) -> InputContent:
    """Validate content and freeze block sequences into tuples.

    Args:
        content: Plain text or a non-empty list/tuple of text and image blocks.

    Returns:
        The unchanged string or a tuple of validated blocks.

    Raises:
        TypeError: If ``content`` is not a string or block sequence, or a
            block has an unknown type.
        ValueError: If the block sequence is empty.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        if not content:
            raise ValueError("Content block sequence must not be empty")
        blocks: list[ContentBlock] = []
        for block in content:
            if not isinstance(block, (TextContent, ImageContent)):
                raise TypeError(
                    "Content blocks must be TextContent or ImageContent, "
                    f"got {type(block).__qualname__}"
                )
            blocks.append(block)
        return tuple(blocks)
    raise TypeError(
        "Message content must be a string or a sequence of content blocks, "
        f"got {type(content).__qualname__}"
    )


def iter_content_blocks(content: InputContent) -> Iterator[ContentBlock]:
    """Yield the text or image blocks of ``content`` in order.

    Args:
        content: Plain text or a validated tuple of content blocks.

    Yields:
        :class:`TextContent` or :class:`ImageContent` values. A plain string
        is yielded as one text block.

    Raises:
        TypeError: If an unknown block or unnormalized type is encountered.
    """
    if isinstance(content, str):
        yield TextContent(content)
        return
    if not isinstance(content, tuple) or not content:
        raise TypeError("content must be a string or non-empty block tuple")
    for block in content:
        if not isinstance(block, (TextContent, ImageContent)):
            raise TypeError(f"Unsupported content block {type(block).__qualname__}")
        yield block


def extract_text(content: InputContent) -> str:
    """Return only the text blocks of ``content`` joined by newlines.

    Image blocks are ignored; distinct text blocks stay separated the same
    way Pi extracts text content for logs and tool messages.
    """
    return "\n".join(
        block.text
        for block in iter_content_blocks(content)
        if isinstance(block, TextContent)
    )


def iter_content_images(content: InputContent) -> Iterator[ImageContent]:
    """Yield image blocks in order, ignoring text blocks."""
    for block in iter_content_blocks(content):
        if isinstance(block, ImageContent):
            yield block


@dataclass(frozen=True)
class ToolDefinition:
    """A tool the model may call.

    Attributes:
        name: Unique tool name the model uses to request a call.
        description: What the tool does, shown to the model.
        parameters: JSON Schema describing the arguments object.
    """

    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCall:
    """A tool call requested by the model.

    Attributes:
        id: Provider-assigned call id used to pair results.
        name: Tool name.
        raw_arguments: Arguments exactly as received, usually JSON text.
        arguments: Parsed arguments, or an empty dict when parsing failed.
        parse_error: Why ``raw_arguments`` could not be parsed, if it failed.
            The caller must not execute the tool when this is set.
    """

    id: str
    name: str
    raw_arguments: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    parse_error: str | None = None


@dataclass
class UserMessage:
    """A message from the user.

    Attributes:
        content: Plain text or an ordered tuple of text and image blocks.
        name: Optional participant name.
    """

    content: InputContent
    name: str | None = None

    def __post_init__(self) -> None:
        self.content = normalize_input_content(self.content)


@dataclass
class AssistantMessage:
    """A complete model response.

    Attributes:
        content: Visible answer text.
        tool_calls: Tool calls requested in this response.
        thinking: Hidden reasoning text, if the backend returned any.
        stop_reason: Why the response ended; ``None`` while still streaming.
        usage: Token usage reported for this response.
        response_id: Provider response id, if any.
        provider_data: Adapter metadata such as the original reasoning field
            and its provider, API and backend model. Preserve it with history
            so the adapter can isolate reasoning when the model changes.
    """

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    thinking: str | None = None
    stop_reason: StopReason | None = None
    usage: Usage | None = None
    response_id: str | None = None
    provider_data: dict[str, str] | None = None


@dataclass
class ToolResultMessage:
    """The outcome of one tool call, paired by ``tool_call_id``.

    Attributes:
        tool_call_id: The :attr:`ToolCall.id` this result answers.
        tool_name: Name of the tool that produced the result.
        content: Result text or ordered text and image blocks shown to the model.
        is_error: Whether the tool failed; the content then describes why.
    """

    tool_call_id: str
    tool_name: str
    content: InputContent
    is_error: bool = False

    def __post_init__(self) -> None:
        self.content = normalize_input_content(self.content)


Message = UserMessage | AssistantMessage | ToolResultMessage
"""Any message that may appear in a :class:`Context`."""


@dataclass
class Context:
    """Everything sent to the model for one request.

    Attributes:
        messages: Ordered conversation history. A
            :class:`ToolResultMessage` must directly follow the
            :class:`AssistantMessage` that requested it.
        system: System prompt text, placed before the history.
        tools: Tools the model may call, in any order. Serialization sorts
            them by name so the prefix stays deterministic.
    """

    messages: list[Message] = field(default_factory=list)
    system: str | None = None
    tools: list[ToolDefinition] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Request options
# ---------------------------------------------------------------------------


class RetryPolicy(BaseModel):
    """Bounded exponential backoff applied to retryable request failures.

    Attributes:
        max_retries: Extra attempts after the first one. ``0`` disables retry.
        base_delay: Seconds before the first retry.
        max_delay: Upper bound for one backoff wait.
        jitter: Fraction of the delay added uniformly at random, in ``[0, 1]``.
        retryable_status: HTTP statuses that may be retried.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_retries: int = Field(default=2, ge=0, le=10)
    base_delay: float = Field(default=0.5, gt=0)
    max_delay: float = Field(default=30.0, gt=0)
    jitter: float = Field(default=0.25, ge=0, le=1)
    retryable_status: frozenset[int] = Field(
        default=frozenset({408, 429, 500, 502, 503, 504})
    )


@dataclass
class RequestOptions:
    """Per-call overrides on top of the model configuration.

    Every ``None`` means "use the model default". Explicit zero values are
    kept and never replaced by defaults. Overrides never mutate the catalog.

    Attributes:
        max_output_tokens: Output token limit for this request.
        temperature: Sampling temperature override.
        top_p: Nucleus sampling override.
        top_k: Top-k sampling override.
        reasoning: Reasoning level such as ``"on"`` or ``"off"``; must be one
            of the model's ``reasoning.supported`` levels.
        extra_body: Extra request fields merged by path. A path that changes
            a field managed by the adapter is rejected before sending.
        timeout: Total seconds allowed for this call, including retries.
        request_id: Client request id echoed back when the backend supports it.
        retry: Retry policy for this call; ``None`` uses the provider default.
    """

    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    reasoning: str | None = None
    extra_body: dict[str, Any] | None = None
    timeout: float | None = None
    request_id: str | None = None
    retry: RetryPolicy | None = None


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbeddingResult:
    """Vectors for a batch of inputs, in input order.

    Attributes:
        embeddings: One vector per input text, same order as the inputs.
        dimensions: Length of every vector.
        usage: Token usage of the request.
        model: Backend model name that produced the vectors.
        request_id: Backend request id, if any.
    """

    embeddings: list[list[float]]
    dimensions: int
    usage: Usage
    model: str | None = None
    request_id: str | None = None


# ---------------------------------------------------------------------------
# Rerank
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RerankItem:
    """One ranked document.

    Attributes:
        index: Zero-based position of the document in the input list.
        score: Relevance score; higher is more relevant. The scale depends
            on the backend and is not normalized.
        document: Document text echoed by the backend, if any.
    """

    index: int
    score: float
    document: str | None = None


@dataclass(frozen=True)
class RerankResult:
    """Documents ranked by relevance to a query.

    Attributes:
        results: Items sorted by descending score. Each ``index`` refers to
            the original input list and appears at most once.
        usage: Token usage of the request.
        model: Backend model name that produced the ranking.
        request_id: Backend request id, if any.
    """

    results: list[RerankItem]
    usage: Usage
    model: str | None = None
    request_id: str | None = None


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------

ChoiceValue = str | bool
"""A selectable option key in a :class:`ChoiceQuestion`."""


@dataclass(frozen=True)
class ChoiceQuestion:
    """A question answered by picking one of several options.

    Attributes:
        instructions: What to decide, in natural language.
        criteria: Ordered mapping from option key to its description. The
            model picks a key; the order is preserved when sent.
    """

    instructions: str
    criteria: Mapping[str, str]

    def __post_init__(self) -> None:
        if len(self.criteria) < 2:
            raise ValueError("ChoiceQuestion needs at least two options")
        if any(not key for key in self.criteria):
            raise ValueError("ChoiceQuestion option keys must be non-empty")

    @property
    def type(self) -> str:
        """Public question type identifier."""
        return "choice"


@dataclass(frozen=True)
class BoolQuestion:
    """A yes-or-no question.

    Attributes:
        instructions: What to decide, in natural language.
        criteria: Optional descriptions keyed by exactly ``"true"`` and
            ``"false"`` explaining what each answer means.
    """

    instructions: str
    criteria: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        unknown = set(self.criteria) - {"true", "false"}
        if unknown:
            raise ValueError(
                f"BoolQuestion criteria keys must be 'true' or 'false', "
                f"got {sorted(unknown)!r}"
            )

    @property
    def type(self) -> str:
        """Public question type identifier."""
        return "bool"


@dataclass(frozen=True)
class ScoreQuestion:
    """A question answered with a position on an ordered scale.

    Attributes:
        instructions: What to rate, in natural language.
        criteria: Ordered level descriptions from lowest to highest. The
            answer is an expected level index in ``[0, len(criteria) - 1]``.
    """

    instructions: str
    criteria: Sequence[str]

    def __post_init__(self) -> None:
        if len(self.criteria) < 2:
            raise ValueError("ScoreQuestion needs at least two levels")

    @property
    def type(self) -> str:
        """Public question type identifier."""
        return "score"


Question = ChoiceQuestion | BoolQuestion | ScoreQuestion
"""Any question that may be sent in one :meth:`AIClient.decide` call."""


@dataclass(frozen=True)
class ChoiceAnswer:
    """The chosen option and the full option distribution.

    Attributes:
        choice: The option key with the highest probability.
        probabilities: Probability per option key, summing to about ``1``.
        confidence: Backend confidence in the choice, in ``[0, 1]``.
    """

    choice: ChoiceValue
    probabilities: Mapping[ChoiceValue, float]
    confidence: float


@dataclass(frozen=True)
class BoolAnswer:
    """The probability that a statement holds.

    Attributes:
        probability: Probability that the answer is true, in ``[0, 1]``.
        confidence: Backend confidence, in ``[0, 1]``.
    """

    probability: float
    confidence: float


@dataclass(frozen=True)
class ScoreAnswer:
    """A position on an ordered scale.

    Attributes:
        score: Expected level index, in ``[0, len(levels) - 1]``.
        probabilities: Probability per level index, summing to about ``1``.
        legend: Level index to the label sent in the question.
        confidence: Backend confidence, in ``[0, 1]``.
    """

    score: float
    probabilities: Mapping[int, float]
    legend: Mapping[int, str]
    confidence: float

    @property
    def argmax(self) -> int:
        """Level index with the highest probability."""
        return max(self.probabilities, key=lambda i: self.probabilities[i])


Answer = ChoiceAnswer | BoolAnswer | ScoreAnswer
"""Typed answer to one :class:`Question`."""


@dataclass(frozen=True)
class DecisionResult:
    """Answers to every question asked about one state.

    Attributes:
        answers: Exactly one answer per question id that was asked.
        usage: Token usage of the request.
        model: Backend model name that produced the answers.
        request_id: Backend request id, if any.
        diagnostics: Optional per-question diagnostics reported by the
            backend, such as label mass. Opaque and backend specific.
    """

    answers: Mapping[str, Answer]
    usage: Usage
    model: str | None = None
    request_id: str | None = None
    diagnostics: Mapping[str, Any] | None = None

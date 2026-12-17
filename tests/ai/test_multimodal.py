"""Offline acceptance tests for multimodal messages, images and Chat APIs."""

from __future__ import annotations

import asyncio
import base64
import copy
import io
from typing import Any

import httpx
import pytest

from agent_core.ai import (
    AIClient,
    AssistantMessage,
    Context,
    ImageContent,
    ModelCatalog,
    ModelRef,
    RequestOptions,
    TextContent,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
    extract_text,
    iter_content_blocks,
)
from agent_core.ai.api.openai_completions import OpenAICompletionsAdapter
from agent_core.ai.errors import CapabilityError, ConfigError
from agent_core.ai.images import (
    MAX_IMAGE_DIMENSION,
    MAX_SOURCE_BYTES,
    ImageFormatError,
)
from agent_core.ai.models import ChatModelConfig, ModelEntry
from agent_core.ai.providers.faux import (
    FauxChatScript,
    FauxProvider,
)
from agent_core.ai.registry import API_REGISTRY
from agent_core.ai.types import RetryPolicy
from tests.ai.conftest import make_provider, sse, sse_response

pytest.importorskip("PIL")

from PIL import Image


def image_bytes(
    color: tuple[int, ...] = (220, 30, 30),
    size: tuple[int, int] = (32, 24),
    fmt: str = "PNG",
    **save_kwargs: Any,
) -> bytes:
    mode = "RGBA" if len(color) == 4 else "RGB"
    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, format=fmt, **save_kwargs)
    return buffer.getvalue()


def make_image(color: tuple[int, ...] = (220, 30, 30), size=(32, 24)) -> ImageContent:
    return ImageContent.from_bytes(image_bytes(color, size))


def image_part_bytes(part: dict[str, Any]) -> bytes:
    assert part["type"] == "image_url"
    url = part["image_url"]["url"]
    header, encoded = url.split(",", 1)
    assert header.startswith("data:image/")
    return base64.b64decode(encoded)


def body_for(
    config: ChatModelConfig,
    messages: list[Any],
    *,
    tools: list[ToolDefinition] | None = None,
) -> dict[str, Any]:
    from agent_core.ai.api.openai_completions import build_request_body

    return build_request_body(
        config, Context(messages=messages, tools=tools or []), RequestOptions()
    )


# ---------------------------------------------------------------------------
# Public content types and validation
# ---------------------------------------------------------------------------


def test_content_types_normalize_and_reject_invalid_input() -> None:
    text = TextContent("hello")
    message = UserMessage(content=[text])  # type: ignore[arg-type]
    assert message.content == (text,)
    assert isinstance(message.content, tuple)
    assert extract_text(message.content) == "hello"
    assert list(iter_content_blocks("plain")) == [TextContent("plain")]

    with pytest.raises(ValueError, match="empty"):
        UserMessage(content=[])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="blocks"):
        UserMessage(content=[object()])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="content"):
        UserMessage(content=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="string"):
        TextContent(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        ToolResultMessage("c", "t", ())
    with pytest.raises(TypeError, match="blocks"):
        ToolResultMessage("c", "t", ["not a block"])  # type: ignore[list-item]


def test_image_normalization_metadata_repr_and_source_formats() -> None:
    png = make_image((10, 20, 30, 128))
    assert png.mime_type == "image/png"
    assert png.width == 32 and png.height == 24
    assert png.bytes == png.data
    assert "10, 20, 30" not in repr(png)
    assert "iVBOR" not in repr(png)
    # Alpha is preserved and metadata is absent from the normalized bytes.
    decoded = Image.open(io.BytesIO(png.data))
    assert decoded.mode == "RGBA"
    assert decoded.getpixel((0, 0)) == (10, 20, 30, 128)

    jpeg = ImageContent.from_bytes(image_bytes(fmt="JPEG"))
    assert jpeg.mime_type == "image/jpeg"

    for fmt in ("WEBP", "GIF", "BMP"):
        normalized = ImageContent.from_bytes(image_bytes(fmt=fmt))
        assert normalized.mime_type in {"image/png", "image/jpeg"}
        assert (normalized.width, normalized.height) == (32, 24)

    # Metadata must match the actual bytes, not caller claims.
    with pytest.raises(ImageFormatError, match="MIME"):
        ImageContent.from_bytes(image_bytes(), mime_type="image/jpeg")
    with pytest.raises(ValueError, match="width"):
        ImageContent.from_bytes(image_bytes(), width=99)
    with pytest.raises(ImageFormatError, match="metadata does not match"):
        ImageContent(
            data=png.data, mime_type=png.mime_type, width=999, height=png.height
        )
    with pytest.raises(TypeError, match="bytes"):
        ImageContent.from_bytes("not bytes")  # type: ignore[arg-type]


def test_image_orientation_resize_limits_and_errors() -> None:
    # EXIF orientation 6 swaps a 2x1 image into a 1x2 output with no tag.
    source = Image.new("RGB", (2, 1), (255, 0, 0))
    source.putpixel((1, 0), (0, 0, 255))
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    source.save(buffer, "JPEG", exif=exif)
    oriented = ImageContent.from_bytes(buffer.getvalue())
    assert (oriented.width, oriented.height) == (1, 2)
    assert Image.open(io.BytesIO(oriented.data)).getexif().get(0x0112) is None

    # Long edge is capped and the payload remains a PNG/JPEG under the cap.
    long_image = ImageContent.from_bytes(image_bytes(size=(2500, 40), fmt="PNG"))
    assert max(long_image.width, long_image.height) <= MAX_IMAGE_DIMENSION
    assert long_image.mime_type == "image/png"

    with pytest.raises(ImageFormatError, match="Invalid or corrupted"):
        ImageContent.from_bytes(b"\x89PNG\r\n\x1a\n" + b"broken")
    with pytest.raises(ImageFormatError, match="Unsupported"):
        ImageContent.from_bytes(b"not an image")

    frames = [Image.new("RGB", (8, 8), color) for color in ("red", "blue")]
    buffer = io.BytesIO()
    frames[0].save(
        buffer,
        "GIF",
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
    )
    with pytest.raises(ImageFormatError, match="Animated"):
        ImageContent.from_bytes(buffer.getvalue())

    # Dimensions are checked before pixel decoding: a huge, tiny-compressed
    # solid PNG is rejected by header even though decoding would be cheap.
    huge = io.BytesIO()
    Image.new("RGB", (5000, 5000), (0, 0, 0)).save(huge, "PNG")
    with pytest.raises(ImageFormatError, match="24,000,000-pixel"):
        ImageContent.from_bytes(huge.getvalue())

    oversized = b"\x89PNG\r\n\x1a\n" + b"\0" * (MAX_SOURCE_BYTES + 1)
    with pytest.raises(ImageFormatError, match="16 MiB"):
        ImageContent.from_bytes(oversized)


def test_shared_capability_and_image_limits_fail_before_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = make_image()
    text_only = ChatModelConfig(model="m", api="openai-completions")
    with pytest.raises(CapabilityError, match="supports_images"):
        body_for(text_only, [UserMessage(content=(image,))])

    # Faux performs the same checks before consuming a script or recording a
    # request; the queued script remains available for the valid call.
    catalog = ModelCatalog.from_dict(
        {
            "providers": {
                "faux": {
                    "type": "faux",
                    "models": {
                        "chat": {"model": "faux", "api": "faux-chat"},
                    },
                }
            }
        }
    )
    provider = FauxProvider(
        scripts={"chat": [FauxChatScript(text="first"), FauxChatScript(text="second")]}
    )
    client = AIClient(catalog, providers={"faux": provider})
    ref = ModelRef("faux", "chat")
    with pytest.raises(CapabilityError):
        client.stream(ref, Context(messages=[UserMessage(content=(image,))]))
    assert provider.requests == 0 and provider.calls == []
    finished = asyncio.run(
        _consume_text(client.stream(ref, Context(messages=[UserMessage("text")])))
    )
    assert finished == "first"
    assert provider.requests == 1 and len(provider.calls) == 1

    # Nine images and payload over the total cap are rejected before network.
    nine = UserMessage(content=tuple(make_image() for _ in range(9)))
    with pytest.raises(ConfigError, match="at most 8 images"):
        body_for(
            ChatModelConfig(model="m", api="vllm-completions", supports_images=True),
            [nine],
        )
    monkeypatch.setattr("agent_core.ai.utils.multimodal.MAX_REQUEST_BASE64_BYTES", 50)
    with pytest.raises(ConfigError, match="base64 payload"):
        body_for(
            ChatModelConfig(model="m", api="openai-completions", supports_images=True),
            [UserMessage(content=(image, image))],
        )


async def _consume_text(stream: Any) -> str:
    from agent_core.ai.events import StreamDone, StreamError

    async for event in stream:
        if isinstance(event, StreamDone):
            return event.message.content
        if isinstance(event, StreamError):
            raise event.error
    raise AssertionError("stream ended without terminal event")


# ---------------------------------------------------------------------------
# Request snapshots for both Chat API registrations
# ---------------------------------------------------------------------------


def test_request_snapshots_preserve_user_order_and_bytes() -> None:
    first = make_image((240, 10, 10))
    second = make_image((10, 240, 10), size=(20, 30))
    messages = [
        UserMessage(
            content=(
                TextContent("before"),
                first,
                TextContent("between"),
                second,
            ),
            name="alice",
        ),
        UserMessage(content=(second,)),
        UserMessage("plain text"),
    ]
    for api in ("openai-completions", "vllm-completions"):
        config = ChatModelConfig(model="m", api=api, supports_images=True)
        body = body_for(config, messages)
        content = body["messages"][0]["content"]
        assert [part["type"] for part in content] == [
            "text",
            "image_url",
            "text",
            "image_url",
        ]
        assert content[0]["text"] == "before"
        assert content[2]["text"] == "between"
        assert image_part_bytes(content[1]) == first.data
        assert image_part_bytes(content[3]) == second.data
        assert any(part["type"] == "image_url" for part in content)
        assert body["messages"][1]["content"] == [
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(second.data).decode("ascii")
                },
            }
        ]
        assert body["messages"][2]["content"] == "plain text"


def test_tool_image_protocol_snapshots_and_original_history_unchanged() -> None:
    image_a = make_image((200, 10, 10))
    image_b = make_image((10, 10, 200))
    image_c = make_image((10, 200, 10))
    history = [
        UserMessage("compare"),
        AssistantMessage(
            content="",
            thinking="hidden",
            tool_calls=[
                ToolCall("call_a", "read", '{"path":"a.png"}'),
                ToolCall("call_b", "read", '{"path":"b.png"}'),
                ToolCall("call_c", "read", '{"path":"c.txt"}'),
            ],
        ),
        ToolResultMessage("call_a", "read", (TextContent("caption A"), image_a)),
        ToolResultMessage(
            "call_b", "read", (TextContent("caption B"), image_b, image_c)
        ),
        ToolResultMessage("call_c", "read", "text only C"),
    ]
    original = copy.deepcopy(history)

    inline = ChatModelConfig(model="m", api="vllm-completions", supports_images=True)
    inline_body = body_for(inline, copy.deepcopy(history))
    inline_messages = inline_body["messages"]
    assert [m["role"] for m in inline_messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "tool",
    ]
    assert [m.get("tool_call_id") for m in inline_messages[2:]] == [
        "call_a",
        "call_b",
        "call_c",
    ]
    a_payload = inline_messages[2]["content"]
    assert [p["type"] for p in a_payload] == ["text", "image_url"]
    assert a_payload[0]["text"] == "caption A"
    assert image_part_bytes(a_payload[1]) == image_a.data
    b_payload = inline_messages[3]["content"]
    assert [p["type"] for p in b_payload] == ["text", "image_url", "image_url"]
    assert [image_part_bytes(p) for p in b_payload[1:]] == [image_b.data, image_c.data]
    assert inline_messages[4]["content"] == "text only C"

    batch = ChatModelConfig(model="m", api="openai-completions", supports_images=True)
    batch_body = body_for(batch, copy.deepcopy(history))
    batch_messages = batch_body["messages"]
    assert [m["role"] for m in batch_messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "tool",
        "user",
    ]
    assert batch_messages[2]["content"] == "caption A [attachment 1]"
    assert batch_messages[3]["content"] == "caption B [attachment 2] [attachment 3]"
    assert batch_messages[4]["content"] == "text only C"
    assert all(
        isinstance(m["content"], str) for m in batch_messages if m["role"] == "tool"
    )
    assert "data:image" not in "".join(
        m["content"] for m in batch_messages if m["role"] == "tool"
    )
    synthetic = batch_messages[5]
    assert synthetic["role"] == "user"
    parts = synthetic["content"]
    assert [p["type"] for p in parts] == [
        "text",
        "image_url",
        "text",
        "image_url",
        "text",
        "image_url",
    ]
    labels = [parts[i]["text"] for i in (0, 2, 4)]
    assert "result 1" in labels[0] and "attachment 1" in labels[0]
    assert "tool 'read'" in labels[0] and "call_a" in labels[0]
    assert "result 2" in labels[1] and "attachment 2" in labels[1]
    assert "result 2" in labels[2] and "attachment 3" in labels[2]
    # Free tool text is never copied into the synthetic user instructions.
    assert all("caption" not in label for label in labels)
    assert "text only C" not in "".join(labels)
    assert [image_part_bytes(parts[i]) for i in (1, 3, 5)] == [
        image_a.data,
        image_b.data,
        image_c.data,
    ]
    assert history == original


def test_consecutive_batches_number_attachments_independently_and_replay_reasoning() -> (
    None
):
    first = make_image((200, 0, 0))
    second = make_image((0, 200, 0))
    config = ChatModelConfig(
        model="m",
        api="openai-completions",
        supports_images=True,
        profile="deepseek-reasoning-effort",
    )
    messages = [
        UserMessage("go"),
        AssistantMessage(
            content="first thought",
            thinking="reasoning one",
            tool_calls=[ToolCall("c1", "read")],
        ),
        ToolResultMessage("c1", "read", (first,)),
        AssistantMessage(
            content="second thought",
            thinking="reasoning two",
            tool_calls=[ToolCall("c2", "read")],
        ),
        ToolResultMessage("c2", "read", (TextContent("B"), second)),
        AssistantMessage(content="text-only turn", tool_calls=[ToolCall("c3", "read")]),
        ToolResultMessage("c3", "read", "plain"),
        UserMessage("follow-up"),
    ]
    body = body_for(config, messages)
    roles = [m["role"] for m in body["messages"]]
    assert roles == [
        "user",
        "assistant",
        "tool",
        "user",
        "assistant",
        "tool",
        "user",
        "assistant",
        "tool",
        "user",
    ]
    # Reasoning replay remains on assistant tool-call turns.
    assert body["messages"][1]["reasoning_content"] == "reasoning one"
    assert body["messages"][4]["reasoning_content"] == "reasoning two"
    # Second batch starts attachment numbering again at 1.
    assert body["messages"][5]["content"] == "B [attachment 1]"
    synthetic_two = body["messages"][6]
    assert [p["type"] for p in synthetic_two["content"]] == ["text", "image_url"]
    assert "result 1" in synthetic_two["content"][0]["text"]
    assert "attachment 1" in synthetic_two["content"][0]["text"]
    assert image_part_bytes(synthetic_two["content"][1]) == second.data
    # Third batch has no image, so no synthetic user message is added.
    assert body["messages"][8]["content"] == "plain"
    assert body["messages"][9]["role"] == "user"
    assert body["messages"][9]["content"] == "follow-up"
    # First batch number starts at 1 too and its synthetic user precedes batch 2.
    synthetic_one = body["messages"][3]
    assert [p["type"] for p in synthetic_one["content"]] == ["text", "image_url"]
    assert image_part_bytes(synthetic_one["content"][1]) == first.data


def test_text_only_request_body_is_identical_across_chat_apis() -> None:
    messages = [
        UserMessage("question"),
        AssistantMessage(
            content="",
            tool_calls=[ToolCall("c1", "read", '{"path":"a.txt"}')],
        ),
        ToolResultMessage("c1", "read", "contents"),
        UserMessage("next"),
    ]
    openai = ChatModelConfig(model="m", api="openai-completions")
    vllm = ChatModelConfig(model="m", api="vllm-completions")
    assert body_for(openai, messages) == body_for(vllm, messages)


async def test_http_mock_receives_decoded_images_for_both_apis() -> None:
    image_a = make_image((180, 20, 20))
    image_b = make_image((20, 20, 180))
    messages = [
        UserMessage(content=(TextContent("compare"), image_a)),
        AssistantMessage(
            content="",
            tool_calls=[ToolCall("call_a", "read")],
        ),
        ToolResultMessage("call_a", "read", (TextContent("A"), image_b)),
    ]
    from tests.ai.conftest import RequestRecorder, delta_chunk, full_usage, usage_chunk

    body_bytes = sse(
        delta_chunk(content="ok"),
        delta_chunk(finish_reason="stop"),
        usage_chunk(full_usage()),
    )
    for api in ("openai-completions", "vllm-completions"):
        recorder = RequestRecorder()
        provider = make_provider(
            recorder.handler_for([lambda request: sse_response(body_bytes)])
        )
        entry = ModelEntry(
            ref=ModelRef("p", "m"),
            provider_type="openai-compatible",
            config=ChatModelConfig(
                model="m", api=api, supports_images=True, stream_usage=False
            ),
            capability="chat",
        )
        events = [
            event
            async for event in OpenAICompletionsAdapter().stream(
                provider, entry, Context(messages=messages), RequestOptions()
            )
        ]
        from agent_core.ai.events import StreamDone

        assert isinstance(events[-1], StreamDone), events[-1]
        body = recorder.bodies[-1]
        assert image_part_bytes(body["messages"][0]["content"][1]) == image_a.data
        if api == "vllm-completions":
            assert image_part_bytes(body["messages"][2]["content"][1]) == image_b.data
            assert [m["role"] for m in body["messages"]] == [
                "user",
                "assistant",
                "tool",
            ]
        else:
            assert isinstance(body["messages"][2]["content"], str)
            assert image_part_bytes(body["messages"][3]["content"][1]) == image_b.data
            assert [m["role"] for m in body["messages"]] == [
                "user",
                "assistant",
                "tool",
                "user",
            ]
        await provider.close()


def test_registry_exposes_both_chat_apis_and_rejects_invalid_pairs() -> None:
    openai_spec = API_REGISTRY.get("openai-completions")
    vllm_spec = API_REGISTRY.get("vllm-completions")
    assert openai_spec.capability == "chat"
    assert vllm_spec.capability == "chat"
    assert openai_spec.config_cls is ChatModelConfig
    assert vllm_spec.config_cls is ChatModelConfig
    assert isinstance(vllm_spec.adapter, OpenAICompletionsAdapter)

    image = make_image()
    with pytest.raises(ConfigError, match="missing"):
        body_for(
            ChatModelConfig(model="m", api="openai-completions", supports_images=True),
            [
                UserMessage("q"),
                AssistantMessage(content="", tool_calls=[ToolCall("c1", "read")]),
            ],
        )
    with pytest.raises(ConfigError, match="no matching"):
        body_for(
            ChatModelConfig(model="m", api="openai-completions", supports_images=True),
            [ToolResultMessage("c1", "read", (image,))],
        )
    with pytest.raises(ConfigError, match="supports_tools"):
        body_for(
            ChatModelConfig(
                model="m",
                api="openai-completions",
                supports_tools=False,
                supports_images=True,
            ),
            [UserMessage(content=(image,))],
            tools=[ToolDefinition(name="t")],
        )


async def test_service_rejection_does_not_switch_protocol_or_retry() -> None:
    image = make_image()
    requests: list[dict[str, Any]] = []

    def reject(request: Any) -> Any:
        import json

        requests.append(json.loads(request.content))
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "tool content list not supported",
                    "type": "invalid_request_error",
                }
            },
        )

    provider = make_provider(reject)
    entry = ModelEntry(
        ref=ModelRef("p", "m"),
        provider_type="openai-compatible",
        config=ChatModelConfig(
            model="m",
            api="vllm-completions",
            supports_images=True,
            stream_usage=False,
        ),
        capability="chat",
    )
    events = [
        event
        async for event in OpenAICompletionsAdapter().stream(
            provider,
            entry,
            Context(
                messages=[
                    UserMessage(content=(image,)),
                    AssistantMessage(content="", tool_calls=[ToolCall("c1", "read")]),
                    ToolResultMessage("c1", "read", (image,)),
                ]
            ),
            RequestOptions(retry=RetryPolicy(max_retries=2)),
        )
    ]
    from agent_core.ai.events import StreamError

    assert isinstance(events[-1], StreamError)
    assert len(requests) == 1
    # The selected protocol sends the tool image inline; no fallback to the
    # batch-attachment shape is attempted after rejection.
    assert events[-1].attempts == 1
    await provider.close()

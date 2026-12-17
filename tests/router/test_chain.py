"""Turn level hash chain: encoding, segmentation and wire projection."""

from __future__ import annotations

import struct
import zlib
from typing import Any

import pytest

from agent_core.ai.api.openai_completions import build_request_body, wire_projection
from agent_core.ai.compat import get_compat, resolve_profile
from agent_core.ai.models import ChatModelConfig
from agent_core.ai.types import (
    AssistantMessage,
    Context,
    ImageContent,
    RequestOptions,
    TextContent,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    UserMessage,
)
from kvagent.router.chain import (
    build_chain,
    compute_root_hash,
    compute_turn_hash,
    split_turn_segments,
)

PROFILE = None
INLINE = False


def png_bytes() -> bytes:
    """Encode a 1x1 opaque PNG without the optional Pillow dependency."""

    def chunk(kind: bytes, payload: bytes) -> bytes:
        body = kind + payload
        return (
            struct.pack(">I", len(payload)) + body + struct.pack(">I", zlib.crc32(body))
        )

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
        + chunk(b"IEND", b"")
    )


def user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def assistant(*ids: str, text: str = "") -> dict[str, Any]:
    payload: dict[str, Any] = {"role": "assistant", "content": text}
    if ids:
        payload["tool_calls"] = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "read", "arguments": "{}"},
            }
            for call_id in ids
        ]
    return payload


def result(call_id: str, text: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def call(call_id: str, name: str, arguments: str) -> ToolCall:
    return ToolCall(id=call_id, name=name, raw_arguments=arguments, arguments={})


def history() -> list[Any]:
    """A two-turn tool run with one parallel batch."""
    return [
        UserMessage("find the room"),
        AssistantMessage(
            content="",
            tool_calls=[
                call("a", "read", '{"path":"notes.txt"}'),
                call("b", "grep", '{"pattern":"room"}'),
            ],
            stop_reason="tool_calls",
        ),
        ToolResultMessage(tool_call_id="a", tool_name="read", content="room A"),
        ToolResultMessage(tool_call_id="b", tool_name="grep", content="1: room A"),
        AssistantMessage(content="Room A", stop_reason="stop"),
        UserMessage("and the owner?"),
    ]


def project(messages: list[Any], *, profile: Any = PROFILE, inline: bool = INLINE):
    return wire_projection(
        Context(messages=messages), profile=profile, inline_tool_images=inline
    )


def chain_of(messages: list[Any], root: str, **kwargs: Any) -> list[str]:
    wire = project(messages, **kwargs)
    assert wire is not None
    return build_chain(root, split_turn_segments(wire))


def test_segments_follow_turn_boundaries():
    wire = project(history())
    assert wire is not None
    segments = split_turn_segments(wire)
    assert [segment[0]["role"] for segment in segments] == [
        "user",
        "assistant",
        "assistant",
    ]
    # The parallel batch stays with its call, results in call order.
    assert [message.get("tool_call_id") for message in segments[1][1:]] == ["a", "b"]
    # A plain continuation keeps the follow-up question with the answer.
    assert [message["role"] for message in segments[2]] == ["assistant", "user"]


def test_segments_of_empty_and_assistant_less_history():
    assert split_turn_segments([]) == []
    assert len(split_turn_segments([user("summary"), user("question")])) == 1


def test_incremental_matches_full_rebuild():
    root = compute_root_hash(prefix_hash="p" * 64, namespace="ns")
    full = chain_of(history(), root)
    assert full[0] == root and len(full) == 4
    growing: list[str] = []
    # Cut only at turn boundaries; every tool batch stays complete.
    for end in (1, 4, 6):
        growing = chain_of(history()[:end], root)
        # Appending a turn never changes earlier digests.
        assert growing == full[: len(growing)]
    assert growing == full


def test_turn_hash_is_stable_and_versioned():
    first = compute_turn_hash("a" * 64, [user("x")])
    assert first == compute_turn_hash("a" * 64, [user("x")])
    assert first != compute_turn_hash("b" * 64, [user("x")])
    assert first != compute_turn_hash("a" * 64, [user("y")])


def test_fork_stops_at_last_common_boundary():
    root = compute_root_hash(prefix_hash="p" * 64, namespace="ns")
    base = history()[:4]
    left = chain_of([*base, UserMessage("left")], root)
    right = chain_of([*base, UserMessage("right")], root)
    assert left[:2] == right[:2]
    assert left[2] != right[2]


def test_same_suffix_under_different_parents_differs():
    root = compute_root_hash(prefix_hash="p" * 64, namespace="ns")
    first = chain_of([UserMessage("one")], root)
    second = chain_of([UserMessage("two")], root)
    assert first[1] != second[1]
    turn = [assistant(), result("a", "same")]
    assert compute_turn_hash(first[1], turn) != compute_turn_hash(second[1], turn)


def test_compacted_projection_only_shares_the_root():
    root = compute_root_hash(prefix_hash="p" * 64, namespace="ns")
    full = chain_of(history(), root)
    compacted = chain_of(
        [UserMessage("SUMMARY\n<summary>older turns</summary>"), *history()[4:]], root
    )
    assert compacted[0] == full[0]
    assert compacted[1] not in full


@pytest.mark.parametrize("field", ["prefix_hash", "namespace", "template"])
def test_root_covers_isolation_scope(field: str):
    kwargs = {"prefix_hash": "a" * 64, "namespace": "ns", "template": None}
    before = compute_root_hash(**kwargs)
    kwargs[field] = "changed"
    assert compute_root_hash(**kwargs) != before


def test_compaction_summary_precedes_a_new_turn():
    wire = [
        user("SUMMARY\n<summary>older turns</summary>"),
        user("next question"),
        assistant(text="answer"),
        user("thanks"),
    ]
    assert [len(segment) for segment in split_turn_segments(wire)] == [2, 2]


@pytest.mark.parametrize(
    "profile_id", ["deepseek-reasoning-effort", "qwen-thinking-toggle"]
)
def test_wire_projection_matches_request_body(profile_id: str):
    config = ChatModelConfig(model="m", api="openai-completions", profile=profile_id)
    profile = get_compat(profile_id)
    context = Context(messages=history(), system="sys", tools=[])
    body = build_request_body(config, context, RequestOptions())
    wire = project(history(), profile=profile)
    assert wire is not None
    assert wire == body["messages"][1:]


def test_wire_projection_matches_vllm_inline_mode():
    config = ChatModelConfig(model="m", api="vllm-completions")
    context = Context(messages=history(), system="sys")
    body = build_request_body(config, context, RequestOptions())
    wire = project(history(), inline=True)
    assert wire is not None
    assert wire == body["messages"][1:]


def test_reasoning_replay_follows_the_profile():
    replay = get_compat("deepseek-reasoning-effort")
    assert replay.replay_thinking
    hidden = resolve_profile(
        ChatModelConfig(
            model="m",
            api="openai-completions",
            profile="qwen-thinking-toggle",
            replay_thinking=False,
        )
    )
    assert not hidden.replay_thinking

    def messages(thinking: str) -> list[Any]:
        return [
            UserMessage("q"),
            AssistantMessage(content="", thinking=thinking, stop_reason="stop"),
            UserMessage("next"),
        ]

    for profile in (replay, hidden):
        first = chain_of(messages("plan A"), "r" * 64, profile=profile)
        second = chain_of(messages("plan B"), "r" * 64, profile=profile)
        assert (first == second) is (not profile.replay_thinking)


def test_gpt_oss_hash_tracks_replayed_reasoning_across_final():
    profile = get_compat("gpt-oss-reasoning-effort")
    messages = history()
    messages[1].thinking = "first"
    root = "r" * 64
    pending = chain_of(messages[:4], root, profile=profile)
    complete = chain_of(messages, root, profile=profile)
    messages[1].thinking = "second"
    assert chain_of(messages[:4], root, profile=profile) != pending
    assert chain_of(messages, root, profile=profile) != complete


def test_wire_projection_skips_histories_with_images():
    image = ImageContent(data=png_bytes(), mime_type="image/png", width=1, height=1)
    for messages in (
        [UserMessage((TextContent(text="look"), image))],
        [
            AssistantMessage(
                tool_calls=[call("a", "read", "{}")], stop_reason="tool_calls"
            ),
            ToolResultMessage(
                tool_call_id="a",
                tool_name="read",
                content=(TextContent(text=""), image),
            ),
        ],
    ):
        assert project(messages) is None
        assert project(messages, inline=True) is None


def test_unreplayed_fields_do_not_affect_the_chain():
    root = compute_root_hash(prefix_hash="p" * 64, namespace="ns")
    base = [UserMessage("q")]

    def reply(**extra: Any) -> AssistantMessage:
        fields: dict[str, Any] = {"content": "ok", "stop_reason": "stop"}
        fields.update(extra)
        return AssistantMessage(**fields)

    plain = chain_of([*base, reply(), UserMessage("next")], root)
    noisy = chain_of(
        [
            *base,
            reply(
                response_id="resp-1",
                provider_data={"signature": "sig"},
                usage=None,
            ),
            UserMessage("next"),
        ],
        root,
    )
    assert plain == noisy


def test_tool_arguments_use_the_raw_string():
    root = compute_root_hash(prefix_hash="p" * 64, namespace="ns")
    spaced = chain_of(
        [
            UserMessage("q"),
            AssistantMessage(
                tool_calls=[call("a", "read", '{"path": "x"}')],
                stop_reason="tool_calls",
            ),
            ToolResultMessage("a", "read", "y"),
        ],
        root,
    )
    compact = chain_of(
        [
            UserMessage("q"),
            AssistantMessage(
                tool_calls=[call("a", "read", '{"path":"x"}')], stop_reason="tool_calls"
            ),
            ToolResultMessage("a", "read", "y"),
        ],
        root,
    )
    assert spaced[2] != compact[2]


def test_tool_definitions_belong_to_the_root_not_the_chain():
    tools = [ToolDefinition(name="read", description="d", parameters={})]
    assert wire_projection(
        Context(messages=history(), tools=tools), profile=None, inline_tool_images=False
    ) == project(history())

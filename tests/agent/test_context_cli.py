"""CLI flags, context notices and prompt wiring for context management."""

from __future__ import annotations

import io
from typing import Any

import pytest

from agent_core.ai import AIClient, ModelCatalog, ModelRef
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider
from examples.minimal_agent import build_parser, run_question

BASE_CATALOG = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {"chat": {"model": "faux-chat-1", "api": "faux-chat"}},
        }
    }
}
CHAT = ModelRef("faux", "chat")


async def _no_sleep(_seconds: float) -> None:
    pass


def make_client(scripts: dict[str, Any], catalog: dict[str, Any] | None = None):
    provider = FauxProvider(scripts=scripts, sleep=_no_sleep)
    client = AIClient(
        ModelCatalog.from_dict(catalog or BASE_CATALOG),
        providers={"faux": provider},
    )
    return client, provider


def test_parser_exposes_context_management_flags():
    args = build_parser().parse_args(
        [
            "question",
            "--context-window",
            "8000",
            "--max-output-tokens",
            "512",
            "--no-compact",
            "--no-project-instructions",
            "--show-context",
        ]
    )
    assert args.context_window == 8000
    assert args.max_output_tokens == 512
    assert args.no_compact is True
    assert args.no_project_instructions is True
    assert args.show_context is True
    defaults = build_parser().parse_args(["question"])
    assert defaults.context_window is None
    assert defaults.max_output_tokens is None
    assert defaults.no_compact is False
    assert defaults.no_project_instructions is False
    assert defaults.show_context is False


async def test_cli_compacts_long_tool_result_and_keeps_answer_on_stdout(tmp_path):
    fact = "ROOM-" + "9F2A7C"
    (tmp_path / "large.txt").write_text(
        "filler line\n" * 1200 + f"Final room: {fact}\n", encoding="utf-8"
    )
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "read-1",
                            "name": "read",
                            "arguments": {"path": "large.txt"},
                        }
                    ]
                ),
                FauxChatScript(text="Goal: find the room. Sources: large.txt"),
                FauxChatScript(text=f"The room is {fact}."),
            ]
        }
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = await run_question(
        "Read large.txt and find the room fact.",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
        enable_skills=False,
        context_window=2000,
        max_output_tokens=100,
    )
    assert code == 0
    assert stdout.getvalue() == f"The room is {fact}.\n"
    assert fact not in stderr.getvalue()
    assert "Goal: find the room" not in stderr.getvalue()
    assert "[context] compacted v1:" in stderr.getvalue()
    assert "[context] turn=1" not in stderr.getvalue()
    # The summary request uses the same bound model without tools and receives
    # the truncated tool result; the next main request has the summary only.
    assert len(provider.calls) == 3
    first_main, summary_call, final_call = provider.calls
    assert summary_call["context"].tools == []
    assert summary_call["options"].max_output_tokens is not None
    assert "large.txt" in summary_call["context"].messages[0].content
    assert len(final_call["context"].messages) == 2
    assert final_call["context"].messages[0].content.startswith("[Context summary")
    assert final_call["context"].messages[-1].content == (
        "Read large.txt and find the room fact."
    )
    assert final_call["context"].system == provider.calls[0]["context"].system
    assert final_call["context"].tools == provider.calls[0]["context"].tools
    assert [type(message).__name__ for message in final_call["context"].messages] == [
        "UserMessage",
        "UserMessage",
    ]
    # The original tool call/result is never committed to the next main
    # request after compaction; only the summary projection is sent.
    assert "Final room:" not in stdout.getvalue()
    assert len(first_main["context"].messages) == 1


async def test_show_context_prints_prefix_estimate_without_prompt_text(tmp_path):
    secret_instruction = "SECRET-PROJECT-INSTRUCTION"
    (tmp_path / "AGENTS.md").write_text(secret_instruction, encoding="utf-8")
    client, provider = make_client({"chat": [FauxChatScript(text="answer")]})
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = await run_question(
        "question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
        enable_skills=False,
        context_window=10000,
        max_output_tokens=100,
        show_context=True,
    )
    assert code == 0
    text = stderr.getvalue()
    assert "[context] turn=1 reason=initial version=0 prefix=" in text
    assert "input~" in text and "reserved=100" in text
    assert secret_instruction not in text
    assert secret_instruction in provider.calls[0]["context"].system
    # Prefix hash printed in the notice is the snapshot's prefix hash, not a
    # digest of the full request with messages.
    from kvagent.prompts import build_prompt

    snapshot = build_prompt(
        preset="readonly",
        tools=[t for t in [provider.calls[0]["context"].tools[0]]],
        workspace=tmp_path,
        model_name="faux-chat-1",
        provider_id="faux",
        model_id="chat",
        protocol="faux-chat",
    )
    assert f"prefix={snapshot.prefix_hash[:12]}" in text


async def test_no_compact_disables_summary_and_recovery(tmp_path):
    (tmp_path / "large.txt").write_text("x" * 4000, encoding="utf-8")
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "read-1",
                            "name": "read",
                            "arguments": {"path": "large.txt"},
                        }
                    ]
                ),
                FauxChatScript(text="answer"),
            ]
        }
    )
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = await run_question(
        "Read large.txt.",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
        enable_skills=False,
        context_window=1000,
        max_output_tokens=100,
        no_compact=True,
        show_context=True,
    )
    assert code == 0
    assert stdout.getvalue() == "answer\n"
    assert len(provider.calls) == 2
    assert "[context] compacted" not in stderr.getvalue()
    assert "context-management=disabled" in stderr.getvalue()


async def test_context_window_conflicts_are_reported(tmp_path):
    catalog = {
        "providers": {
            "faux": {
                "type": "faux",
                "models": {
                    "chat": {
                        "model": "faux-chat-1",
                        "api": "faux-chat",
                        "context_window": 1000,
                        "max_output_tokens": 200,
                    }
                },
            }
        }
    }
    client, provider = make_client(
        {"chat": [FauxChatScript(text="answer")]}, catalog=catalog
    )
    with pytest.raises(ValueError, match="cannot exceed"):
        await run_question(
            "question",
            client=client,
            ref=CHAT,
            workspace=tmp_path,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            find_rg=lambda: None,
            enable_skills=False,
            context_window=2000,
        )
    with pytest.raises(ValueError, match="invalid context configuration"):
        await run_question(
            "question",
            client=client,
            ref=CHAT,
            workspace=tmp_path,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            find_rg=lambda: None,
            enable_skills=False,
            context_window=100,
        )
    assert provider.calls == []
    # Without a window or explicit budget the old path is unchanged, but an
    # explicit output override still applies to the main request.
    client, provider = make_client({"chat": [FauxChatScript(text="answer")]})
    code = await run_question(
        "question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        find_rg=lambda: None,
        enable_skills=False,
        max_output_tokens=321,
    )
    assert code == 0
    assert provider.calls[0]["options"].max_output_tokens == 321


async def test_project_instructions_toggle_and_unreadable_notice(tmp_path):
    marker = "PROJECT-ROLE-MARKER"
    (tmp_path / "AGENTS.md").write_text(marker, encoding="utf-8")
    client, provider = make_client(
        {"chat": [FauxChatScript(text="one"), FauxChatScript(text="two")]}
    )
    await run_question(
        "question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        find_rg=lambda: None,
        enable_skills=False,
    )
    assert marker in provider.calls[0]["context"].system
    await run_question(
        "question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        find_rg=lambda: None,
        enable_skills=False,
        no_project_instructions=True,
    )
    assert marker not in provider.calls[1]["context"].system

    outside = tmp_path / "outside.txt"
    outside.write_text("OUTSIDE-" + marker, encoding="utf-8")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "AGENTS.md").symlink_to(outside)
    client, provider = make_client({"chat": [FauxChatScript(text="ok")]})
    err = io.StringIO()
    code = await run_question(
        "question",
        client=client,
        ref=CHAT,
        workspace=workspace,
        stdout=io.StringIO(),
        stderr=err,
        find_rg=lambda: None,
        enable_skills=False,
    )
    assert code == 0
    assert "Project instructions skipped" in err.getvalue()
    assert "outside the workspace" in err.getvalue()
    assert "OUTSIDE-" not in provider.calls[0]["context"].system


async def test_context_window_can_supply_missing_window(tmp_path):
    client, provider = make_client({"chat": [FauxChatScript(text="answer")]})
    err = io.StringIO()
    code = await run_question(
        "question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=io.StringIO(),
        stderr=err,
        find_rg=lambda: None,
        enable_skills=False,
        context_window=5000,
        show_context=True,
    )
    assert code == 0
    assert "[context] turn=1 reason=initial version=0 prefix=" in err.getvalue()
    assert "reserved=1250" in err.getvalue()
    assert len(provider.calls) == 1

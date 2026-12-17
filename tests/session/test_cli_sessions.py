"""End-to-end CLI session behavior with Faux and temporary databases."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

from agent_core.ai import (
    AIClient,
    ModelCatalog,
    UserMessage,
)
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider
from examples.minimal_agent import main, run_question
from tests.session.helpers import CHAT

SESSION_RE = re.compile(r"\[session\] id=([A-Za-z0-9_-]+)")


def _session_id(text: str) -> str:
    match = SESSION_RE.search(text)
    assert match is not None
    return match.group(1)


def cli_catalog(supports_images: bool = False) -> dict[str, Any]:
    return {
        "providers": {
            "faux": {
                "type": "faux",
                "models": {
                    "chat": {
                        "model": "faux-chat-1",
                        "api": "faux-chat",
                        "supports_images": supports_images,
                    }
                },
            }
        }
    }


def catalog_client(scripts: dict[str, Any], *, supports_images: bool = False):
    provider = FauxProvider(scripts=scripts, sleep=_no_sleep)
    client = AIClient(
        ModelCatalog.from_dict(cli_catalog(supports_images=supports_images)),
        providers={"faux": provider},
    )
    return client, provider


async def _no_sleep(_seconds: float) -> None:
    pass


def _write_notes(workspace: Path) -> str:
    room = "Amber-7F3A"
    (workspace / "notes.txt").write_text(
        f"Meeting room: {room}\nTime: 9:30\n", encoding="utf-8"
    )
    return room


def test_default_persistent_session_can_be_listed_shown_resumed_and_closed(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    room = _write_notes(workspace)
    db = tmp_path / "sessions.sqlite3"
    client, provider = catalog_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {"id": "c1", "name": "read", "arguments": {"path": "notes.txt"}}
                    ]
                ),
                FauxChatScript(text=f"The room is {room}."),
            ]
        }
    )
    stdout, stderr = io.StringIO(), io.StringIO()
    code = main(
        [
            "--session-db",
            str(db),
            "--workspace",
            str(workspace),
            "--provider",
            "faux",
            "--model",
            "chat",
            "--no-skills",
            "--no-project-instructions",
            "Which room?",
        ],
        client=client,
        stdout=stdout,
        stderr=stderr,
    )
    assert code == 0
    assert stdout.getvalue() == f"The room is {room}.\n"
    match = SESSION_RE.search(stderr.getvalue())
    assert match is not None
    session_id = match.group(1)
    assert "[run] id=" in stderr.getvalue()
    assert db.exists()
    assert not db.with_name(db.name + ".locks").exists()
    assert len(provider.calls) == 2

    # Listing works without a model client.
    out = io.StringIO()
    err = io.StringIO()
    assert (
        main(["--session-db", str(db), "--list-sessions"], stdout=out, stderr=err) == 0
    )
    assert session_id in out.getvalue()
    assert "open" in out.getvalue() and "completed" in out.getvalue()
    assert err.getvalue() == ""

    # Showing history hides reasoning, image bytes and full tool output by
    # default, but still describes the call and result.
    out = io.StringIO()
    assert (
        main(
            ["--session-db", str(db), "--show-session", session_id],
            stdout=out,
            stderr=io.StringIO(),
        )
        == 0
    )
    shown = out.getvalue()
    assert "call id=c1 name=read" in shown
    assert "tool_result name=read id=c1 status=ok" in shown
    assert "full output hidden" in shown
    assert f"The room is {room}." in shown

    # Delete the source file: resumed session still sees the stored result
    # and does not replay the historical tool.
    (workspace / "notes.txt").unlink()
    client2, provider2 = catalog_client(
        {"chat": [FauxChatScript(text="It starts at 9:30.")]}
    )
    stdout2, stderr2 = io.StringIO(), io.StringIO()
    code2 = main(
        [
            "--session-db",
            str(db),
            "--resume",
            session_id,
            "--provider",
            "faux",
            "--model",
            "chat",
            "--no-skills",
            "When does it start?",
        ],
        client=client2,
        stdout=stdout2,
        stderr=stderr2,
    )
    assert code2 == 0
    assert stdout2.getvalue() == "It starts at 9:30.\n"
    assert len(provider2.calls) == 1
    request = provider2.calls[0]["context"]
    assert request.system == provider.calls[0]["context"].system
    assert request.tools == provider.calls[0]["context"].tools
    assert [tool.name for tool in request.tools] == [
        tool.name for tool in provider.calls[0]["context"].tools
    ]
    assert "read" in [tool.name for tool in request.tools]
    messages = request.messages
    assert messages[0] == UserMessage("Which room?")
    tool_results = [m for m in messages if type(m).__name__ == "ToolResultMessage"]
    assert len(tool_results) == 1
    assert room in tool_results[0].content
    assert messages[-1] == UserMessage("When does it start?")
    # Only the new user message was accepted by the second run.
    assert len([m for m in messages if isinstance(m, UserMessage)]) == 2

    # Close is idempotent and refuses further runs while history stays visible.
    out = io.StringIO()
    assert (
        main(
            ["--session-db", str(db), "--close-session", session_id],
            stdout=out,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert "Closed session" in out.getvalue()
    assert (
        main(
            ["--session-db", str(db), "--close-session", session_id],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )
    out = io.StringIO()
    assert (
        main(
            ["--session-db", str(db), "--show-session", session_id],
            stdout=out,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert "Closed: 20" in out.getvalue()
    err3 = io.StringIO()
    code3 = main(
        ["--session-db", str(db), "--resume", session_id, "again"],
        client=client2,
        stdout=io.StringIO(),
        stderr=err3,
    )
    assert code3 == 1
    assert "closed" in err3.getvalue().lower()
    assert len(provider2.calls) == 1


def test_ephemeral_never_creates_or_accesses_session_database(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _write_notes(workspace)
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("file", encoding="utf-8")
    db = blocker / "sessions.sqlite3"
    client, provider = catalog_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {"id": "c1", "name": "read", "arguments": {"path": "notes.txt"}}
                    ]
                ),
                FauxChatScript(text="done"),
            ]
        }
    )
    stdout, stderr = io.StringIO(), io.StringIO()
    code = main(
        [
            "--ephemeral",
            "--session-db",
            str(db),
            "--workspace",
            str(workspace),
            "--provider",
            "faux",
            "--model",
            "chat",
            "--no-skills",
            "--no-project-instructions",
            "Question?",
        ],
        client=client,
        stdout=stdout,
        stderr=stderr,
    )
    assert code == 0
    assert stdout.getvalue() == "done\n"
    assert "[session]" not in stderr.getvalue()
    assert "[run]" not in stderr.getvalue()
    assert not db.exists()
    assert len(provider.calls) == 2


def test_resume_rejects_conflicting_explicit_overrides_without_appending(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _write_notes(workspace)
    db = tmp_path / "sessions.sqlite3"
    client, _ = catalog_client({"chat": [FauxChatScript(text="ok")]})
    out, err = io.StringIO(), io.StringIO()
    assert (
        main(
            [
                "--session-db",
                str(db),
                "--workspace",
                str(workspace),
                "--provider",
                "faux",
                "--model",
                "chat",
                "--max-turns",
                "3",
                "--no-skills",
                "--no-project-instructions",
                "First?",
            ],
            client=client,
            stdout=out,
            stderr=err,
        )
        == 0
    )
    session_id = _session_id(err.getvalue())
    other_ws = tmp_path / "other"
    other_ws.mkdir()
    err2 = io.StringIO()
    code = main(
        [
            "--session-db",
            str(db),
            "--resume",
            session_id,
            "--workspace",
            str(other_ws),
            "--preset",
            "coding",
            "--max-turns",
            "9",
            "--no-compact",
            "Second?",
        ],
        client=client,
        stdout=io.StringIO(),
        stderr=err2,
    )
    assert code == 1
    text = err2.getvalue()
    assert "cannot override saved session configuration" in text
    for flag in ("--workspace", "--preset", "--max-turns", "--no-compact"):
        assert flag in text
    # Explicit overrides equal to saved values are accepted.
    client2, provider2 = catalog_client({"chat": [FauxChatScript(text="second")]})
    out3, err3 = io.StringIO(), io.StringIO()
    assert (
        main(
            [
                "--session-db",
                str(db),
                "--resume",
                session_id,
                "--workspace",
                str(workspace),
                "--provider",
                "faux",
                "--model",
                "chat",
                "--max-turns",
                "3",
                "--no-skills",
                "--no-project-instructions",
                "Second?",
            ],
            client=client2,
            stdout=out3,
            stderr=err3,
        )
        == 0
    )
    assert out3.getvalue() == "second\n"
    assert provider2.calls[0]["context"].messages[0] == UserMessage("First?")


async def test_resume_keeps_saved_prompt_and_declares_but_disables_missing_tool(
    tmp_path,
):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _write_notes(workspace)
    (workspace / "AGENTS.md").write_text("Original instruction.\n", encoding="utf-8")
    db = tmp_path / "sessions.sqlite3"
    client, provider = catalog_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {"id": "c1", "name": "read", "arguments": {"path": "notes.txt"}}
                    ]
                ),
                FauxChatScript(text="first done"),
            ]
        }
    )
    err = io.StringIO()
    code = await run_question(
        "First?",
        client=client,
        ref=CHAT,
        workspace=workspace,
        stdout=io.StringIO(),
        stderr=err,
        find_rg=lambda: "/usr/bin/rg",
        no_project_instructions=False,
        enable_skills=False,
        session_db=db,
    )
    assert code == 0
    session_id = _session_id(err.getvalue())
    assert [tool.name for tool in provider.calls[0]["context"].tools] == [
        "read",
        "grep",
    ]

    # Change instructions and remove ripgrep for the resumed run.
    (workspace / "AGENTS.md").write_text("Changed instruction.\n", encoding="utf-8")
    client2, provider2 = catalog_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "g1",
                            "name": "grep",
                            "arguments": {"pattern": "Meeting"},
                        }
                    ]
                ),
                FauxChatScript(text="second done"),
            ]
        }
    )
    err2 = io.StringIO()
    code2 = await run_question(
        "Second?",
        client=client2,
        ref=CHAT,
        workspace=workspace,
        stdout=io.StringIO(),
        stderr=err2,
        find_rg=lambda: None,
        no_project_instructions=False,
        enable_skills=False,
        session_db=db,
        resume_session_id=session_id,
    )
    assert code2 == 0
    first_request = provider2.calls[0]["context"]
    assert first_request.system == provider.calls[0]["context"].system
    assert "Original instruction." in first_request.system
    assert "Changed instruction." not in first_request.system
    assert first_request.tools == provider.calls[0]["context"].tools
    assert [tool.name for tool in first_request.tools] == ["read", "grep"]
    second_request = provider2.calls[1]["context"]
    grep_results = [
        message
        for message in second_request.messages
        if type(message).__name__ == "ToolResultMessage"
        and message.tool_call_id == "g1"
    ]
    assert len(grep_results) == 1
    assert grep_results[0].is_error is True
    assert "not available" in grep_results[0].content


async def test_resume_drops_changed_tool_schema_and_new_tools_via_binding(
    monkeypatch, tmp_path
):
    import examples.minimal_agent as cli_module
    from agent_core.agent import AgentTool
    from agent_core.ai import ToolDefinition

    workspace = tmp_path / "ws"
    workspace.mkdir()
    _write_notes(workspace)
    db = tmp_path / "sessions.sqlite3"
    client, provider = catalog_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {"id": "c1", "name": "lookup", "arguments": {"key": "room"}}
                    ]
                ),
                FauxChatScript(text="first"),
            ]
        }
    )
    executed: list[dict[str, Any]] = []

    def snapshot_tools(preset, root, **kwargs):
        async def execute(arguments: dict[str, Any]) -> str:
            executed.append(dict(arguments))
            return "orig"

        return [
            AgentTool(
                definition=ToolDefinition(
                    name="lookup",
                    description="Look up.",
                    parameters={
                        "type": "object",
                        "properties": {"key": {"type": "string"}},
                        "required": ["key"],
                    },
                ),
                execute=execute,
            )
        ], []

    monkeypatch.setattr(cli_module, "build_preset_tools", snapshot_tools)
    err = io.StringIO()
    code = await run_question(
        "First?",
        client=client,
        ref=CHAT,
        workspace=workspace,
        stdout=io.StringIO(),
        stderr=err,
        find_rg=lambda: None,
        enable_skills=False,
        no_project_instructions=True,
        session_db=db,
    )
    assert code == 0
    session_id = _session_id(err.getvalue())
    assert executed == [{"key": "room"}]

    # Current lookup schema changed, and a brand new tool was added. Both
    # must stay non-executable; the old declaration remains visible.
    second_executed: list[dict[str, Any]] = []

    def changed_tools(preset, root, **kwargs):
        async def execute(arguments: dict[str, Any]) -> str:
            second_executed.append(dict(arguments))
            return "new"

        return [
            AgentTool(
                definition=ToolDefinition(
                    name="lookup",
                    description="Changed.",
                    parameters={
                        "type": "object",
                        "properties": {"key": {"type": "string"}},
                        "required": ["key", "extra"],
                    },
                ),
                execute=execute,
            ),
            AgentTool(
                definition=ToolDefinition(
                    name="added",
                    description="New.",
                    parameters={"type": "object"},
                ),
                execute=execute,
            ),
        ], []

    monkeypatch.setattr(cli_module, "build_preset_tools", changed_tools)
    client2, provider2 = catalog_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {"id": "l1", "name": "lookup", "arguments": {"key": "room"}},
                        {"id": "a1", "name": "added", "arguments": {}},
                    ]
                ),
                FauxChatScript(text="second"),
            ]
        }
    )
    code2 = await run_question(
        "Second?",
        client=client2,
        ref=CHAT,
        workspace=workspace,
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        find_rg=lambda: None,
        enable_skills=False,
        no_project_instructions=True,
        session_db=db,
        resume_session_id=session_id,
    )
    assert code2 == 0
    assert second_executed == []
    request = provider2.calls[0]["context"]
    assert [tool.name for tool in request.tools] == ["lookup"]
    assert request.tools[0].description == "Look up."
    results = [
        m
        for m in provider2.calls[1]["context"].messages
        if type(m).__name__ == "ToolResultMessage"
    ]
    assert [r.tool_call_id for r in results[-2:]] == ["l1", "a1"]
    assert all(r.is_error for r in results[-2:])
    assert "not available" in results[-2].content
    assert "Unknown tool 'added'" in results[-1].content


def test_cloud_model_requires_policy_and_per_session_grant(tmp_path):
    catalog = {
        "providers": {
            "faux": {
                "type": "faux",
                "models": {
                    "chat": {"model": "faux-chat-1", "api": "faux-chat"},
                    "cloud": {
                        "model": "faux-chat-1",
                        "api": "faux-chat",
                        "session_access": "allow_cloud",
                    },
                    "disabled": {
                        "model": "faux-chat-1",
                        "api": "faux-chat",
                        "session_access": "disabled",
                    },
                },
            }
        }
    }
    provider = FauxProvider(
        scripts={
            "cloud": [FauxChatScript(text="cloud answer")],
            "disabled": [FauxChatScript(text="never")],
            "chat": [FauxChatScript(text="local answer")],
        },
        sleep=_no_sleep,
    )
    client = AIClient(ModelCatalog.from_dict(catalog), providers={"faux": provider})
    workspace = tmp_path / "ws"
    workspace.mkdir()
    _write_notes(workspace)
    db = tmp_path / "sessions.sqlite3"
    # Cloud model without --allow-cloud: zero model requests, no session.
    err = io.StringIO()
    code = main(
        [
            "--session-db",
            str(db),
            "--workspace",
            str(workspace),
            "--provider",
            "faux",
            "--model",
            "cloud",
            "--no-skills",
            "--no-project-instructions",
            "Question",
        ],
        client=client,
        stdout=io.StringIO(),
        stderr=err,
    )
    assert code == 1
    assert provider.calls == []
    import sqlite3

    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0

    # Explicit grant allows cloud requests.
    out, err = io.StringIO(), io.StringIO()
    code = main(
        [
            "--session-db",
            str(db),
            "--workspace",
            str(workspace),
            "--provider",
            "faux",
            "--model",
            "cloud",
            "--allow-cloud",
            "--no-skills",
            "--no-project-instructions",
            "Question",
        ],
        client=client,
        stdout=out,
        stderr=err,
    )
    assert code == 0
    assert out.getvalue() == "cloud answer\n"
    assert len(provider.calls) == 1
    session_id = _session_id(err.getvalue())

    # Disabled policy refuses even with the flag; local works without flag.
    err = io.StringIO()
    code = main(
        [
            "--session-db",
            str(db),
            "--workspace",
            str(workspace),
            "--provider",
            "faux",
            "--model",
            "disabled",
            "--allow-cloud",
            "--no-skills",
            "--no-project-instructions",
            "Question",
        ],
        client=client,
        stdout=io.StringIO(),
        stderr=err,
    )
    assert code == 1
    assert len(provider.calls) == 1
    out = io.StringIO()
    assert (
        main(
            [
                "--session-db",
                str(db),
                "--workspace",
                str(workspace),
                "--provider",
                "faux",
                "--model",
                "chat",
                "--no-skills",
                "--no-project-instructions",
                "Local?",
            ],
            client=client,
            stdout=out,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert out.getvalue() == "local answer\n"
    # History of the cloud session remains viewable.
    out = io.StringIO()
    assert (
        main(
            ["--session-db", str(db), "--show-session", session_id],
            stdout=out,
            stderr=io.StringIO(),
        )
        == 0
    )
    assert "cloud answer" in out.getvalue()


async def test_skill_content_change_drops_loader_on_resume(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    skill_root = workspace / ".agents" / "skills" / "paper"
    skill_root.mkdir(parents=True)
    (skill_root / "SKILL.md").write_text(
        "---\nname: paper\ndescription: Summarize papers.\n---\nOriginal body",
        encoding="utf-8",
    )
    db = tmp_path / "sessions.sqlite3"
    client, provider = catalog_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "s1",
                            "name": "read_skill",
                            "arguments": {"name": "paper"},
                        }
                    ]
                ),
                FauxChatScript(text="first"),
            ]
        }
    )
    err = io.StringIO()
    code = await run_question(
        "Use skill",
        client=client,
        ref=CHAT,
        workspace=workspace,
        stdout=io.StringIO(),
        stderr=err,
        no_project_instructions=True,
        session_db=db,
    )
    assert code == 0
    session_id = _session_id(err.getvalue())
    assert any(tool.name == "read_skill" for tool in provider.calls[0]["context"].tools)
    assert "<skills>" in provider.calls[0]["context"].system

    # Skill content changed: the loader is no longer executable, but the old
    # prompt/declarations and committed history stay intact.
    (skill_root / "SKILL.md").write_text(
        "---\nname: paper\ndescription: Summarize papers.\n---\nChanged body",
        encoding="utf-8",
    )
    client2, provider2 = catalog_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "s2",
                            "name": "read_skill",
                            "arguments": {"name": "paper"},
                        }
                    ]
                ),
                FauxChatScript(text="second"),
            ]
        }
    )
    code2 = await run_question(
        "Use again",
        client=client2,
        ref=CHAT,
        workspace=workspace,
        stdout=io.StringIO(),
        stderr=io.StringIO(),
        no_project_instructions=True,
        session_db=db,
        resume_session_id=session_id,
    )
    assert code2 == 0
    first = provider2.calls[0]["context"]
    assert first.system == provider.calls[0]["context"].system
    assert first.tools == provider.calls[0]["context"].tools
    results = [
        m
        for m in provider2.calls[1]["context"].messages
        if type(m).__name__ == "ToolResultMessage"
    ]
    assert results[-1].is_error is True
    assert "not available" in results[-1].content


def test_ephemeral_still_enforces_access_and_never_opens_store(tmp_path):
    catalog = cli_catalog()
    model = catalog["providers"]["faux"]["models"]["chat"]
    database = tmp_path / "private.sqlite3"
    for access, grant, expected in [
        ("allow_cloud", False, 1),
        ("allow_cloud", True, 0),
        ("disabled", True, 1),
    ]:
        model["session_access"] = access
        provider = FauxProvider(
            scripts={"chat": FauxChatScript(text="ok")}, sleep=_no_sleep
        )
        client = AIClient(ModelCatalog.from_dict(catalog), providers={"faux": provider})
        args = [
            "--ephemeral",
            "--session-db",
            str(database),
            "--workspace",
            str(tmp_path),
            "--provider",
            "faux",
            "--model",
            "chat",
        ]
        if grant:
            args.append("--allow-cloud")
        assert main([*args, "question"], client=client) == expected
        assert len(provider.calls) == (1 if expected == 0 else 0)
        assert not database.exists()


def test_resume_refuses_substituted_workspace_before_any_request(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    db = tmp_path / "db"
    err = io.StringIO()
    client, provider = catalog_client(
        {"chat": [FauxChatScript(text="first"), FauxChatScript(text="second")]}
    )
    base = ["--session-db", str(db)]
    assert (
        main(
            [
                *base,
                "--workspace",
                str(workspace),
                "--provider",
                "faux",
                "--model",
                "chat",
                "--tool-timeout",
                "450",
                "hello",
            ],
            client=client,
            stderr=err,
        )
        == 0
    )
    sid = _session_id(err.getvalue())
    err = io.StringIO()
    assert (
        main(
            [*base, "--resume", sid, "--tool-timeout", "300", "denied"],
            client=client,
            stderr=err,
        )
        == 1
    )
    assert "--tool-timeout" in err.getvalue()
    workspace.rename(tmp_path / "old")
    workspace.symlink_to(tmp_path / "old", target_is_directory=True)
    err = io.StringIO()
    assert main([*base, "--resume", sid, "denied"], client=client, stderr=err) == 1
    assert "workspace" in err.getvalue()
    assert len(provider.calls) == 1
    out = io.StringIO()
    assert main([*base, "--show-session", sid], stdout=out) == 0
    assert "denied" not in out.getvalue()


async def test_show_cancelled_run_displays_one_error_outside_history(tmp_path):
    import asyncio

    import pytest

    from kvagent.runtime import SessionManager, build_model_snapshot
    from tests.session.helpers import make_snapshot

    db = tmp_path / "test.db"
    manager = await SessionManager.open(db)
    client, _ = catalog_client({})
    model = build_model_snapshot(client, CHAT)
    sid = await manager.create_session(
        snapshot=make_snapshot(tmp_path, model=model), workspace=tmp_path / "ws"
    )

    def cancelled_stream(context, options):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await manager.run(sid, "accepted", model=model, stream_fn=cancelled_stream)
    out = io.StringIO()
    assert (
        await asyncio.to_thread(
            main, ["--session-db", str(db), "--show-session", sid], stdout=out
        )
        == 0
    )
    runs, history = out.getvalue().split("History:")
    assert runs.count("CancelledError") == 1 and "Turn 1 · CancelledError" in runs
    assert "accepted" in history and "CancelledError" not in history

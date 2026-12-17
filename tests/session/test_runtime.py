"""Session runtime: authorization, locking, cancellation, close and recovery."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Any

import pytest

from agent_core.agent import AgentTool, RunStopReason
from agent_core.agent.context import (
    SUMMARY_START,
    ContextBudget,
    ContextManager,
)
from agent_core.ai import (
    AIClient,
    AssistantMessage,
    Context,
    ModelCatalog,
    ModelRef,
    ToolDefinition,
    UserMessage,
)
from agent_core.ai.errors import ConfigError
from agent_core.ai.providers.faux import FauxChatScript
from kvagent.runtime import (
    RunNotFound,
    SessionAuthorizationError,
    SessionBusy,
    SessionClosed,
    SessionConflict,
    SessionManager,
    SessionModelChanged,
    SessionNotFound,
    authorized_skills,
    bind_tools,
    build_model_snapshot,
    check_new_session_access,
    check_session_authorization,
)
from kvagent.store import (
    ModelSnapshot,
    RunConfig,
)
from tests.session.helpers import (
    CHAT,
    LOOKUP_DEFINITION,
    lookup_tool,
    make_client,
    make_snapshot,
    session_store,
)


def _current_model(client: AIClient, ref: ModelRef = CHAT) -> ModelSnapshot:
    return build_model_snapshot(client, ref)


async def test_run_persists_and_resume_uses_saved_history_without_tool_replay(tmp_path):
    store = session_store(tmp_path)
    manager = SessionManager(store)
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {"id": "c1", "name": "lookup", "arguments": {"key": "room"}}
                    ]
                ),
                FauxChatScript(text="Room B-17"),
            ]
        }
    )
    model = _current_model(client)
    snapshot = make_snapshot(tmp_path, model=model)
    session_id = await manager.create_session(
        snapshot=snapshot, workspace=tmp_path / "ws", source="test"
    )
    executions: list[dict[str, Any]] = []
    accepted: list[str] = []
    outcome = await manager.run(
        session_id,
        "Where is the room?",
        model=model,
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
        on_run_accepted=accepted.append,
    )
    assert outcome.stop_reason is RunStopReason.COMPLETED
    assert accepted == [outcome.run_id]
    assert executions == [{"key": "room"}]
    history = await manager.load_history(session_id)
    assert [type(message).__name__ for message in history.messages] == [
        "UserMessage",
        "AssistantMessage",
        "ToolResultMessage",
        "AssistantMessage",
    ]
    assert history.messages[0].content == "Where is the room?"
    assert history.messages[-1].content == "Room B-17"
    detail = await manager.get_session(session_id)
    assert len(detail.runs) == 1 and detail.runs[0].result == "completed"
    assert detail.runs[0].stop_reason == "completed"
    assert detail.message_count == 4
    assert detail.snapshot == snapshot

    # Second run with a new client: restored history drives the request and
    # the old tool is never executed again.
    client2, provider2 = make_client({"chat": [FauxChatScript(text="It is B-17.")]})
    manager2 = SessionManager(store)
    outcome2 = await manager2.run(
        session_id,
        "Which room again?",
        model=_current_model(client2),
        stream_fn=client2.bind(CHAT),
        tools=[],
    )
    assert outcome2.stop_reason is RunStopReason.COMPLETED
    assert len(provider2.calls) == 1
    messages = provider2.calls[0]["context"].messages
    assert messages[:-1] == list(history.messages)
    assert messages[-1] == UserMessage("Which room again?")
    assert (await manager2.load_history(session_id)).messages[
        -1
    ].content == "It is B-17."


async def test_manager_rejects_same_session_and_allows_different_sessions(
    tmp_path,
):
    store = session_store(tmp_path)
    manager = SessionManager(store)
    release = asyncio.Event()
    started = asyncio.Event()
    entered = 0

    def blocking_stream(context: Context, options: Any):
        async def gen():
            nonlocal entered
            entered += 1
            started.set()
            await release.wait()
            yield __import__("agent_core.ai", fromlist=["StreamDone"]).StreamDone(
                "attempt", AssistantMessage(content="ok", stop_reason="stop")
            )

        return gen()

    client, _ = make_client({"chat": FauxChatScript(text="unused")})
    model = _current_model(client)
    snapshot = make_snapshot(tmp_path, model=model)
    await manager.create_session(snapshot=snapshot, workspace=tmp_path / "ws")
    s1 = (await manager.list_sessions())[0].session_id
    s2 = await manager.create_session(snapshot=snapshot, workspace=tmp_path / "ws")

    task1 = asyncio.create_task(
        manager.run(s1, "first", model=model, stream_fn=blocking_stream, tools=[])
    )
    await started.wait()
    # Same session from another task: immediately busy,
    # and no user message is appended.
    before = await store.message_count(s1)
    with pytest.raises(SessionBusy):
        await manager.run(
            s1, "second", model=model, stream_fn=blocking_stream, tools=[]
        )
    assert await store.message_count(s1) == before
    # Different session runs concurrently.
    started.clear()
    task2 = asyncio.create_task(
        manager.run(s2, "other", model=model, stream_fn=blocking_stream, tools=[])
    )
    await asyncio.wait_for(started.wait(), timeout=3)
    assert entered == 2
    release.set()
    result1, result2 = await asyncio.gather(task1, task2)
    assert result1.stop_reason is RunStopReason.COMPLETED
    assert result2.stop_reason is RunStopReason.COMPLETED
    # Lock is released after completion.
    client3, _ = make_client({"chat": [FauxChatScript(text="after")]})
    outcome = await manager.run(
        s1,
        "after",
        model=model,
        stream_fn=client3.bind(CHAT),
        tools=[],
    )
    assert outcome.stop_reason is RunStopReason.COMPLETED


async def test_cancel_active_run_waits_for_cleanup_and_releases_lock(tmp_path):
    store = session_store(tmp_path)
    manager = SessionManager(store)
    client, _ = make_client({"chat": FauxChatScript(text="unused")})
    model = _current_model(client)
    snapshot = make_snapshot(tmp_path, model=model)
    session_id = await manager.create_session(
        snapshot=snapshot, workspace=tmp_path / "ws"
    )
    started = asyncio.Event()
    closed = asyncio.Event()

    def blocking_stream(context: Context, options: Any):
        async def gen():
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                closed.set()
            yield __import__("agent_core.ai", fromlist=["StreamDone"]).StreamDone(
                "attempt", AssistantMessage(content="late", stop_reason="stop")
            )

        return gen()

    accepted: list[str] = []
    task = asyncio.create_task(
        manager.run(
            session_id,
            "question",
            model=model,
            stream_fn=blocking_stream,
            tools=[],
            on_run_accepted=accepted.append,
        )
    )
    await started.wait()
    run_id = accepted[0]
    # Wrong run id or unknown run is rejected without cancelling.
    with pytest.raises(SessionConflict):
        await manager.cancel(session_id, "wrong-run")
    with pytest.raises(SessionConflict):
        await manager.cancel(session_id, "missing")
    assert await manager.cancel(session_id, run_id) is True
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
    # Idempotent cancel of already terminal run returns False; unknown ids
    # are reported as missing once no local run holds the session.
    assert await manager.cancel(session_id, run_id) is False
    with pytest.raises(RunNotFound):
        await manager.cancel(session_id, "missing")
    run = await store.get_run(run_id)
    assert run is not None
    assert run.result == "cancelled" and run.stop_reason == "cancelled"
    history = await manager.load_history(session_id)
    assert [m for m in history.messages if isinstance(m, UserMessage)] == [
        UserMessage("question")
    ]
    assert len(history.messages) == 1
    # Lock was released: the session can run again.
    client2, provider2 = make_client({"chat": [FauxChatScript(text="next")]})
    outcome = await manager.run(
        session_id,
        "next",
        model=model,
        stream_fn=client2.bind(CHAT),
        tools=[],
    )
    assert outcome.stop_reason is RunStopReason.COMPLETED
    assert len(provider2.calls) == 1
    assert provider2.calls[0]["context"].messages == [
        UserMessage("question"),
        UserMessage("next"),
    ]


@pytest.mark.parametrize("fail", [False, True])
async def test_cancel_during_commit_waits_for_transaction_before_releasing(
    monkeypatch, tmp_path, fail
):
    store = session_store(tmp_path)
    manager = SessionManager(store)
    client, _ = make_client({"chat": [FauxChatScript(text="final answer")]})
    model = _current_model(client)
    snapshot = make_snapshot(tmp_path, model=model)
    session_id = await manager.create_session(
        snapshot=snapshot, workspace=tmp_path / "ws"
    )
    write_started = threading.Event()
    original = store._commit_turn_sync

    def slow_commit(**kwargs: Any) -> None:
        write_started.set()
        time.sleep(0.2)
        if fail:
            raise OSError("simulated rollback")
        original(**kwargs)

    monkeypatch.setattr(store, "_commit_turn_sync", slow_commit)
    accepted: list[str] = []
    task = asyncio.create_task(
        manager.run(
            session_id,
            "question",
            model=model,
            stream_fn=client.bind(CHAT),
            tools=[],
            on_run_accepted=accepted.append,
        )
    )
    await asyncio.to_thread(write_started.wait, 2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    run = await store.get_run(accepted[0])
    # The transaction finished before cancellation propagated; its committed
    # terminal state wins over the late cancellation.
    assert run is not None
    history = await manager.load_history(session_id)
    if fail:
        assert run.result == "cancelled" and run.error == "store_error"
        assert list(history.messages) == [UserMessage("question")]
    else:
        assert run.result == "completed"
        assert history.messages[-1].content == "final answer"
    # Remove the injected fault before resuming.
    monkeypatch.setattr(store, "_commit_turn_sync", original)
    client2, _ = make_client({"chat": [FauxChatScript(text="next")]})
    outcome = await manager.run(
        session_id,
        "next",
        model=model,
        stream_fn=client2.bind(CHAT),
        tools=[],
    )
    assert outcome.stop_reason is RunStopReason.COMPLETED


async def test_close_cancels_local_active_run_is_idempotent_and_refuses_new_runs(
    tmp_path,
):
    store = session_store(tmp_path)
    manager = SessionManager(store)
    client, _ = make_client({"chat": FauxChatScript(text="unused")})
    model = _current_model(client)
    snapshot = make_snapshot(tmp_path, model=model)
    session_id = await manager.create_session(
        snapshot=snapshot, workspace=tmp_path / "ws"
    )
    started = asyncio.Event()

    def blocking_stream(context: Context, options: Any):
        async def gen():
            started.set()
            await asyncio.sleep(60)
            yield __import__("agent_core.ai", fromlist=["StreamDone"]).StreamDone(
                "attempt", AssistantMessage(content="late", stop_reason="stop")
            )

        return gen()

    task = asyncio.create_task(
        manager.run(session_id, "q", model=model, stream_fn=blocking_stream, tools=[])
    )
    await started.wait()
    close_task = asyncio.create_task(manager.close(session_id))
    with pytest.raises(asyncio.CancelledError):
        await task
    record = await close_task
    assert record.closed
    assert (await manager.close(session_id)).closed_at == record.closed_at
    with pytest.raises(SessionClosed):
        await manager.run(
            session_id,
            "q2",
            model=model,
            stream_fn=blocking_stream,
            tools=[],
        )
    # History remains readable after close, including the cancelled run input.
    history = await manager.load_history(session_id)
    assert history.closed
    assert [m.content for m in history.messages] == ["q"]
    with pytest.raises(SessionNotFound):
        await manager.close("missing")
    with pytest.raises(SessionNotFound):
        await manager.load_history("missing")


async def test_recover_interrupted_runs_skips_active_and_marks_dead(tmp_path):
    store = session_store(tmp_path)
    manager = SessionManager(store)
    client, _ = make_client({"chat": FauxChatScript(text="unused")})
    model = _current_model(client)
    snapshot = make_snapshot(tmp_path, model=model)
    session_id = await manager.create_session(
        snapshot=snapshot, workspace=tmp_path / "ws"
    )
    now = "2026-01-01T00:00:00.000+00:00"
    await store.accept_user_input(
        run_id="dead-run",
        session_id=session_id,
        message=UserMessage("before crash"),
        now=now,
    )
    assert await manager.recover_interrupted_runs() == ["dead-run"]
    assert await manager.recover_interrupted_runs() == []
    run = await store.get_run("dead-run")
    assert run is not None
    assert run.result == "interrupted" and run.stop_reason == "interrupted"

    # While this process holds a run, recovery skips it.
    release = asyncio.Event()
    started = asyncio.Event()

    def blocking_stream(context: Context, options: Any):
        async def gen():
            started.set()
            await release.wait()
            yield __import__("agent_core.ai", fromlist=["StreamDone"]).StreamDone(
                "attempt", AssistantMessage(content="ok", stop_reason="stop")
            )

        return gen()

    accepted: list[str] = []
    task = asyncio.create_task(
        manager.run(
            session_id,
            "live",
            model=model,
            stream_fn=blocking_stream,
            tools=[],
            on_run_accepted=accepted.append,
        )
    )
    await started.wait()
    assert await manager.recover_interrupted_runs() == []
    release.set()
    await task
    finished = await store.get_run(accepted[0])
    assert finished is not None and finished.result == "completed"

    # Startup recovery precedes accepting another run.
    await store.accept_user_input(
        run_id="crashed-2",
        session_id=session_id,
        message=UserMessage("crashed input"),
        now=now,
    )
    assert await manager.recover_interrupted_runs() == ["crashed-2"]
    client2, _ = make_client({"chat": [FauxChatScript(text="resumed")]})
    outcome = await manager.run(
        session_id,
        "continue",
        model=model,
        stream_fn=client2.bind(CHAT),
        tools=[],
    )
    assert outcome.stop_reason is RunStopReason.COMPLETED
    crashed = await store.get_run("crashed-2")
    assert crashed is not None and crashed.result == "interrupted"


async def test_model_authorization_rejects_without_request_or_user_message(tmp_path):
    store = session_store(tmp_path)
    manager = SessionManager(store)
    client, provider = make_client({"chat": [FauxChatScript(text="never")]})
    model = _current_model(client)
    snapshot = make_snapshot(tmp_path, model=model)
    # Local snapshot that later becomes disabled/cloud without grant.
    session_id = await manager.create_session(
        snapshot=snapshot, workspace=tmp_path / "ws"
    )
    called = False

    def never_stream(context: Context, options: Any):
        nonlocal called
        called = True
        raise AssertionError("stream must not be called")

    changed = ModelSnapshot(**{**model.__dict__, "session_access": "disabled"})
    with pytest.raises(SessionAuthorizationError):
        await manager.run(
            session_id,
            "question",
            model=changed,
            stream_fn=never_stream,
            tools=[],
        )
    assert called is False
    assert await store.message_count(session_id) == 0
    detail = await manager.get_session(session_id)
    assert detail.runs[-1].result == "rejected"

    changed_identity = ModelSnapshot(
        **{**model.__dict__, "endpoint_digest": "different"}
    )
    with pytest.raises(SessionModelChanged):
        await manager.run(
            session_id,
            "question",
            model=changed_identity,
            stream_fn=never_stream,
            tools=[],
        )
    assert await store.message_count(session_id) == 0

    cloud_model = ModelSnapshot(**{**model.__dict__, "session_access": "allow_cloud"})
    with pytest.raises(SessionAuthorizationError):
        await manager.create_session(
            snapshot=make_snapshot(tmp_path, model=cloud_model),
            workspace=tmp_path / "ws",
        )
    cloud_session = await manager.create_session(
        snapshot=make_snapshot(tmp_path, model=cloud_model),
        workspace=tmp_path / "ws",
        allow_cloud=True,
    )
    # Session cloud grant supports allow_cloud; disabled still fails.
    with pytest.raises(SessionAuthorizationError):
        await manager.run(
            cloud_session,
            "question",
            model=changed,
            stream_fn=never_stream,
            tools=[],
        )
    assert called is False


def test_model_snapshot_policy_classification_and_credentials_excluded(tmp_path):
    catalog = ModelCatalog.from_dict(
        {
            "providers": {
                "faux": {
                    "type": "faux",
                    "models": {"chat": {"model": "f", "api": "faux-chat"}},
                },
                "loop": {
                    "type": "openai-compatible",
                    "base_url": "http://127.0.0.1:9999/v1",
                    "models": {"m": {"model": "backend", "api": "openai-completions"}},
                },
                "lan": {
                    "type": "openai-compatible",
                    "base_url": "http://198.51.100.2:8000/v1",
                    "models": {
                        "default": {"model": "b", "api": "openai-completions"},
                        "local": {
                            "model": "b",
                            "api": "openai-completions",
                            "session_access": "local",
                        },
                        "cloud": {
                            "model": "b",
                            "api": "openai-completions",
                            "session_access": "allow_cloud",
                        },
                    },
                },
                "secret": {
                    "type": "openai-compatible",
                    "base_url": "https://api.example.com/v1",
                    "api_key": "sk-top-secret-value",
                    "headers": {"Authorization": "Bearer super-secret-header"},
                    "models": {
                        "m": {
                            "model": "b",
                            "api": "openai-completions",
                            "session_access": "allow_cloud",
                        }
                    },
                },
            }
        }
    )
    client = AIClient(catalog)
    from kvagent.store import encode_snapshot_json, snapshot_digest

    assert (
        build_model_snapshot(client, ModelRef("faux", "chat")).session_access == "local"
    )
    assert build_model_snapshot(client, ModelRef("loop", "m")).session_access == "local"
    assert (
        build_model_snapshot(client, ModelRef("lan", "default")).session_access
        == "disabled"
    )
    assert (
        build_model_snapshot(client, ModelRef("lan", "local")).session_access == "local"
    )
    assert (
        build_model_snapshot(client, ModelRef("lan", "cloud")).session_access
        == "allow_cloud"
    )
    assert (
        build_model_snapshot(client, ModelRef("secret", "m")).session_access
        == "allow_cloud"
    )
    secret_model = build_model_snapshot(client, ModelRef("secret", "m"))
    snapshot = make_snapshot(tmp_path, model=secret_model)
    text = encode_snapshot_json(snapshot)
    assert "sk-top-secret-value" not in text
    assert "super-secret-header" not in text
    assert "api.example.com" not in text
    assert snapshot_digest(snapshot) == snapshot_digest(
        make_snapshot(tmp_path, model=secret_model)
    )
    # Endpoint digest changes with base URL or provider type.
    other = build_model_snapshot(
        AIClient(
            ModelCatalog.from_dict(
                {
                    "providers": {
                        "secret": {
                            "type": "openai-compatible",
                            "base_url": "https://api.example.com/v1/",
                            "models": {
                                "m": {
                                    "model": "b",
                                    "api": "openai-completions",
                                    "session_access": "allow_cloud",
                                }
                            },
                        }
                    }
                }
            )
        ),
        ModelRef("secret", "m"),
    )
    assert other.endpoint_digest == secret_model.endpoint_digest
    check_new_session_access(secret_model, allow_cloud=True)
    with pytest.raises(SessionAuthorizationError):
        check_new_session_access(secret_model, allow_cloud=False)
    with pytest.raises(SessionAuthorizationError):
        check_new_session_access(
            build_model_snapshot(client, ModelRef("lan", "default")), allow_cloud=True
        )
    check_session_authorization(secret_model, secret_model, allow_cloud=True)
    with pytest.raises(SessionAuthorizationError):
        check_session_authorization(secret_model, secret_model, allow_cloud=False)


def test_bind_tools_matches_source_and_definition_and_drops_changes(tmp_path):
    snapshot = make_snapshot(tmp_path)
    same = lookup_tool()
    changed = AgentTool(
        definition=ToolDefinition(
            name="lookup",
            description="Changed.",
            parameters=LOOKUP_DEFINITION.parameters,
        ),
        execute=same.execute,
    )
    extra = lookup_tool()
    extra = AgentTool(
        definition=ToolDefinition(name="added", parameters={"type": "object"}),
        execute=extra.execute,
    )
    assert [t.definition.name for t in bind_tools(snapshot, [same, extra])] == [
        "lookup"
    ]
    assert bind_tools(snapshot, [changed]) == ()
    # Source mismatch is also treated as unavailable.
    assert bind_tools(snapshot, [same], sources={"lookup": "mcp:docs"}) == ()
    original = bind_tools(snapshot, [same])
    assert original[0].definition == snapshot.tools[0].definition
    with pytest.raises(ConfigError):
        bind_tools(snapshot, [same, same])


def test_authorized_skills_requires_saved_metadata_and_unchanged_file(tmp_path):
    from kvagent.store import SkillSnapshot, ToolSnapshot
    from kvagent.tools.skills import Skill, create_read_skill_tool

    ws = tmp_path / "ws"
    root = ws / ".agents" / "skills" / "paper"
    root.mkdir(parents=True)
    (root / "SKILL.md").write_text(
        "---\nname: paper\ndescription: Read papers.\n---\nbody", encoding="utf-8"
    )
    skill = Skill(name="paper", description="Read papers.", root=root)
    loader = create_read_skill_tool([skill])
    snapshot = make_snapshot(tmp_path, tools=[loader])
    # Helper snapshot marks tools custom; rebuild with skill metadata fields.
    from dataclasses import replace

    snapshot = replace(
        snapshot,
        tools=(
            ToolSnapshot(
                name="read_skill", source="skill", definition=loader.definition
            ),
        ),
        skills=(
            SkillSnapshot(
                name="paper",
                description="Read papers.",
                root=str(root.resolve()),
                loader="read_skill",
                digest=__import__("hashlib")
                .sha256((root / "SKILL.md").read_bytes())
                .hexdigest(),
            ),
        ),
    )
    assert authorized_skills(snapshot, [skill]) == (skill,)
    # Changed content drops the skill; new skills are not authorized.
    (root / "SKILL.md").write_text(
        "---\nname: paper\ndescription: Read papers.\n---\nchanged", encoding="utf-8"
    )
    assert authorized_skills(snapshot, [skill]) == ()
    other_root = ws / ".agents" / "skills" / "new"
    other_root.mkdir(parents=True)
    (other_root / "SKILL.md").write_text(
        "---\nname: new\ndescription: New.\n---\nbody", encoding="utf-8"
    )
    other = Skill(name="new", description="New.", root=other_root)
    assert authorized_skills(snapshot, [other]) == ()


async def test_checkpoint_persists_and_is_reused_without_memory_loss(
    tmp_path, monkeypatch
):
    store = session_store(tmp_path / "db")
    store.path.parent.mkdir(parents=True, exist_ok=True)
    manager = SessionManager(store)
    budget = ContextBudget(
        context_window=800,
        reserved_output_tokens=100,
        keep_recent_tokens=150,
        summary_max_tokens=120,
    )
    # First run creates enough history to compact on the next run.
    client1, _ = make_client(
        {
            "chat": [
                FauxChatScript(text="A " + "b" * 1800),
            ]
        }
    )
    model = _current_model(client1)
    snapshot = make_snapshot(tmp_path, model=model, budget=budget)
    session_id = await manager.create_session(
        snapshot=snapshot, workspace=tmp_path / "ws"
    )
    manager1 = ContextManager(
        budget=budget,
        stream_fn=client1.bind(CHAT),
        summarize_template="SUMMARIZE",
        update_summary_template="UPDATE",
        replay_thinking=False,
        namespace=snapshot.namespace,
        prefix_hash=snapshot.prefix_hash,
    )
    outcome1 = await manager.run(
        session_id,
        "first question " + "q" * 200,
        model=model,
        stream_fn=client1.bind(CHAT),
        context_manager=manager1,
        tools=[],
    )
    assert outcome1.stop_reason is RunStopReason.COMPLETED
    assert manager1.checkpoint is None

    # Second run triggers a summary request before the main request.
    client2, provider2 = make_client(
        {
            "chat": [
                FauxChatScript(text="Goal: remember the room. Part 1"),
                FauxChatScript(text="Goal: remember the room."),
                FauxChatScript(text="second answer"),
            ]
        }
    )
    # Runtime compaction already has the original history. Saving its digest
    # should not read that history again, even outside the write transaction.
    loads = []
    load = store._load_messages_sync

    def track_load(*args, **kwargs):
        loads.append(kwargs.get("limit"))
        return load(*args, **kwargs)

    monkeypatch.setattr(store, "_load_messages_sync", track_load)
    manager2 = ContextManager(
        budget=budget,
        stream_fn=client2.bind(CHAT),
        summarize_template="SUMMARIZE",
        update_summary_template="UPDATE",
        replay_thinking=False,
    )
    outcome2 = await manager.run(
        session_id,
        "second question " + "s" * 60,
        model=model,
        stream_fn=client2.bind(CHAT),
        context_manager=manager2,
        tools=[],
    )
    assert outcome2.stop_reason is RunStopReason.COMPLETED
    assert manager2.checkpoint is not None
    assert loads == [None]
    assert manager2.namespace == snapshot.namespace
    assert manager2.checkpoint.prefix_hash == snapshot.prefix_hash
    assert manager2.checkpoint.version == 1
    assert manager2.checkpoint.covered_digest
    assert (
        "Goal: remember the room." in provider2.calls[-1]["context"].messages[0].content
    )
    history = await manager.load_history(session_id)
    assert history.checkpoint is not None
    assert history.checkpoint.version == 1
    assert history.max_checkpoint_version == 1

    # A third run restores the persisted checkpoint: no summary request and
    # the model sees the synthetic summary plus retained tail.
    client3, provider3 = make_client({"chat": [FauxChatScript(text="third answer")]})
    manager3 = ContextManager(
        budget=budget,
        stream_fn=client3.bind(CHAT),
        summarize_template="SUMMARIZE",
        update_summary_template="UPDATE",
        replay_thinking=False,
    )
    outcome3 = await manager.run(
        session_id,
        "third question",
        model=model,
        stream_fn=client3.bind(CHAT),
        context_manager=manager3,
        tools=[],
    )
    assert outcome3.stop_reason is RunStopReason.COMPLETED
    assert len(provider3.calls) == 1
    first_message = provider3.calls[0]["context"].messages[0]
    assert isinstance(first_message, UserMessage)
    assert isinstance(first_message.content, str)
    assert first_message.content.startswith(SUMMARY_START)
    assert "Goal: remember the room." in first_message.content
    assert any(
        isinstance(m, AssistantMessage) and m.content == "second answer"
        for m in provider3.calls[0]["context"].messages
    )
    assert manager3.checkpoint == history.checkpoint


async def test_max_turns_commits_tool_batch_and_marks_run_failed(tmp_path):
    store = session_store(tmp_path)
    manager = SessionManager(store)
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {"id": "c1", "name": "lookup", "arguments": {"key": "room"}}
                    ]
                ),
                FauxChatScript(text="should not be requested"),
            ]
        }
    )
    model = _current_model(client)
    snapshot = make_snapshot(
        tmp_path,
        model=model,
        config=RunConfig(preset="readonly", max_turns=1),
    )
    session_id = await manager.create_session(
        snapshot=snapshot, workspace=tmp_path / "ws"
    )
    executions: list[dict[str, Any]] = []
    outcome = await manager.run(
        session_id,
        "question",
        model=model,
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool(executions)],
    )
    assert outcome.stop_reason is RunStopReason.MAX_TURNS
    assert outcome.turns == 1
    assert len(provider.calls) == 1
    assert executions == [{"key": "room"}]
    history = await manager.load_history(session_id)
    assert [type(message).__name__ for message in history.messages] == [
        "UserMessage",
        "AssistantMessage",
        "ToolResultMessage",
    ]
    detail = await manager.get_session(session_id)
    run = detail.runs[-1]
    assert run.result == "failed"
    assert run.stop_reason == "max_turns"
    assert run.turns == 1
    assert run.error == "max_turns"


async def test_cancel_discards_entire_partial_third_turn_and_keeps_input(tmp_path):
    from agent_core.agent import RunEnd

    def call(key):
        return {"name": "lookup", "id": key, "arguments": {"key": key}}

    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(tool_calls=[call("one")]),
                FauxChatScript(tool_calls=[call("two")]),
                FauxChatScript(tool_calls=[call("partial"), call("blocked")]),
            ]
        }
    )
    model = _current_model(client)
    store = session_store(tmp_path)
    manager = SessionManager(store)
    sid = await manager.create_session(
        snapshot=make_snapshot(tmp_path, model=model), workspace=tmp_path / "ws"
    )
    started = asyncio.Event()
    events = []

    async def lookup(args):
        if args["key"] == "blocked":
            started.set()
            await asyncio.Event().wait()
        return args["key"]

    task = asyncio.create_task(
        manager.run(
            sid,
            "initial question",
            model=model,
            stream_fn=client.bind(CHAT),
            tools=[AgentTool(LOOKUP_DEFINITION, lookup, concurrency_safe=True)],
            on_event=events.append,
        )
    )
    await asyncio.wait_for(started.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [e.turns for e in events if isinstance(e, RunEnd)] == [3]
    resumed = await SessionManager.open(store.path)
    (run,) = (await resumed.get_session(sid)).runs
    assert (run.result, run.turns, run.error) == ("cancelled", 3, "CancelledError")
    messages = list((await resumed.load_history(sid)).messages)
    assert len(messages) == 5
    assert messages[0] == UserMessage("initial question")
    assert [messages[i].content for i in (2, 4)] == ["one", "two"]
    next_client, provider = make_client({"chat": FauxChatScript(text="ok")})
    await resumed.run(sid, "continue", model=model, stream_fn=next_client.bind(CHAT))
    assert provider.calls[0]["context"].messages == [*messages, UserMessage("continue")]


async def test_self_cancel_and_close_fail_immediately(tmp_path):
    manager = SessionManager(session_store(tmp_path))
    client, _ = make_client(
        {
            "chat": FauxChatScript(
                tool_calls=[{"name": "lookup", "id": "x", "arguments": {"key": "x"}}]
            )
        }
    )
    model = _current_model(client)
    sid = await manager.create_session(
        snapshot=make_snapshot(
            tmp_path, model=model, config=RunConfig("readonly", max_turns=1)
        ),
        workspace=tmp_path / "ws",
    )
    accepted = []
    finished = []

    async def lookup(args):
        with pytest.raises(SessionConflict):
            await manager.cancel(sid, accepted[0])
        with pytest.raises(SessionConflict):
            await manager.close(sid)
        finished.append(True)
        return "ok"

    await asyncio.wait_for(
        manager.run(
            sid,
            "input",
            model=model,
            stream_fn=client.bind(CHAT),
            tools=[AgentTool(LOOKUP_DEFINITION, lookup)],
            on_run_accepted=accepted.append,
        ),
        3,
    )
    assert finished == [True]
    assert not (await manager.get_session(sid)).session.closed


async def test_close_marks_orphan_without_startup_scan(tmp_path):
    store = session_store(tmp_path)
    manager = SessionManager(store)
    sid = await manager.create_session(
        snapshot=make_snapshot(tmp_path), workspace=tmp_path / "ws"
    )
    await store.accept_user_input(
        run_id="lost", session_id=sid, message=UserMessage("keep")
    )
    assert (await manager.close(sid)).closed
    run = await store.get_run("lost")
    assert run is not None and run.result == "interrupted"
    assert await store.load_history(sid) == [UserMessage("keep")]


def test_model_identity_includes_effective_sampling_and_only_hashes_body(tmp_path):
    from kvagent.store.codec import encode_snapshot_json

    def snapshot(temperature, secret):
        config = {
            "api": "faux-chat",
            "model": "test",
            "extra_body": {"auth": {"api_key": secret}},
            "reasoning": {"supported": ["on"], "default": "on"},
            "sampling_by_reasoning": {"on": {"temperature": temperature}},
        }
        client = AIClient(
            ModelCatalog.from_dict(
                {"providers": {"faux": {"type": "faux", "models": {"chat": config}}}}
            )
        )
        return _current_model(client)

    original = snapshot(0.3, "sensitive-value")
    assert original.temperature == 0.3
    assert original.identity() != snapshot(0.8, "sensitive-value").identity()
    assert original.identity() != snapshot(0.3, "changed").identity()
    payload = encode_snapshot_json(make_snapshot(tmp_path, model=original))
    assert "sensitive-value" not in payload and "api_key" not in payload

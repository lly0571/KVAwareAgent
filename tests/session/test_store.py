"""SQLite schema, lossless codec, transactions and checkpoint queries."""

from __future__ import annotations

import hashlib
import json
import sqlite3

import pytest

from agent_core.agent import RunStopReason, TurnCommit
from agent_core.agent.context import ContextCheckpoint, history_digest
from agent_core.ai import (
    AssistantMessage,
    TextContent,
    ToolCall,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from kvagent.store import (
    CorruptHistoryError,
    RunTerminalError,
    SessionClosedError,
    SessionNotFoundError,
    SessionStore,
    SessionStoreError,
    SnapshotNotFoundError,
)
from tests.session.helpers import (
    make_snapshot,
    png_bytes,
    png_image,
    session_store,
)


async def test_initialize_sets_wal_foreign_keys_and_rejects_newer_schema(tmp_path):
    store = session_store(tmp_path)
    await store.initialize()
    await store.initialize()
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert (
            conn.execute("PRAGMA foreign_keys").fetchone()[0] == 0
        )  # new connection default
    # Refuse writes from a database with a newer schema version.
    newer = tmp_path / "newer.sqlite3"
    with sqlite3.connect(newer) as conn:
        conn.execute("PRAGMA user_version = 99")
    with pytest.raises(SessionStoreError):
        await SessionStore(newer).initialize()
    assert not (tmp_path / "sessions.sqlite3.locks").exists()


async def test_snapshot_content_addressing_reuses_identical_and_preserves_old_prompt(
    tmp_path,
):
    store = session_store(tmp_path)
    snapshot = make_snapshot(tmp_path)
    now = "2026-01-01T00:00:00.000+00:00"
    digest = await store.create_session(
        session_id="s1",
        snapshot=snapshot,
        workspace=str(tmp_path / "ws"),
        source="test",
        now=now,
    )
    digest2 = await store.create_session(
        session_id="s2",
        snapshot=snapshot,
        workspace=str(tmp_path / "ws"),
        source="test",
        now=now,
    )
    assert digest == digest2
    with sqlite3.connect(store.path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM session_snapshots").fetchone()[0]
        assert count == 1
        # Snapshots are immutable by convention; the API exposes no update.
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("UPDATE session_snapshots SET payload = '{}'")
    stored = await store.get_snapshot(digest)
    assert stored.prompt == snapshot.prompt
    assert stored.model == snapshot.model
    assert stored.config == snapshot.config
    assert (await store.list_sessions())[0].session_id in {"s1", "s2"}
    with pytest.raises(SnapshotNotFoundError):
        await store.get_snapshot("0" * 64)


async def test_message_roundtrip_preserves_full_semantics_and_dedupes_blobs(tmp_path):
    store = session_store(tmp_path)
    snapshot = make_snapshot(tmp_path)
    now = "2026-01-01T00:00:00.000+00:00"
    await store.create_session(
        session_id="s1",
        snapshot=snapshot,
        workspace=str(tmp_path / "ws"),
        source="test",
        now=now,
    )
    image = png_image()
    user = UserMessage(
        content=(
            TextContent("look"),
            image,
            TextContent("now"),
        ),
        name="alice",
    )
    await store.accept_user_input(run_id="r1", session_id="s1", message=user, now=now)
    assistant = AssistantMessage(
        content="answer",
        thinking="reasoned",
        tool_calls=[
            ToolCall(
                id="c1",
                name="lookup",
                raw_arguments='{"key": "room"}',
                arguments={"key": "room"},
                parse_error=None,
            ),
            ToolCall(
                id="c2",
                name="lookup",
                raw_arguments="{bad",
                arguments={},
                parse_error="Expecting property name",
            ),
        ],
        stop_reason="tool_calls",
        usage=Usage(
            input_tokens=0,
            output_tokens=7,
            cache_read_tokens=None,
            cache_write_tokens=0,
            reasoning_tokens=None,
            duration_ms=12.5,
        ),
        response_id="resp-1",
        provider_data={
            "reasoning_model": "faux-chat-1",
            "reasoning_api": "faux-chat",
        },
    )
    results = (
        ToolResultMessage(
            tool_call_id="c1",
            tool_name="lookup",
            content=(TextContent("result"), image),
            is_error=False,
        ),
        ToolResultMessage(
            tool_call_id="c2",
            tool_name="lookup",
            content="broken arguments",
            is_error=True,
        ),
    )
    commit = TurnCommit(
        turn=1,
        assistant=assistant,
        results=results,
        context_version=0,
        stop_reason=None,
    )
    await store.commit_turn(run_id="r1", session_id="s1", commit=commit, now=now)
    await store.finish_run(
        run_id="r1",
        session_id="s1",
        result="failed",
        stop_reason="error",
        turns=1,
        error="TestError",
        now=now,
    )
    messages = await store.load_history("s1")
    assert messages[0] == user
    assert messages[1] == assistant
    assert isinstance(messages[2], ToolResultMessage)
    assert messages[2].content[1] == image
    assert isinstance(messages[3], ToolResultMessage)
    assert messages[3].is_error is True
    assert isinstance(messages[1], AssistantMessage)
    assert messages[1].usage == assistant.usage
    assert messages[1].usage is not None
    # Explicit zero must survive, and unreported None must stay None.
    assert messages[1].usage.cache_read_tokens is None
    assert messages[1].usage.cache_write_tokens == 0
    with sqlite3.connect(store.path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM blobs").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 4
        seqs = [
            row[0]
            for row in conn.execute(
                "SELECT seq FROM messages WHERE session_id='s1' ORDER BY seq"
            )
        ]
        assert seqs == [0, 1, 2, 3]
        turn = conn.execute(
            "SELECT turn, stop_reason, usage_json FROM turns WHERE run_id='r1'"
        ).fetchone()
        assert turn[0] == 1 and turn[1] is None
        assert json.loads(turn[2])["input_tokens"] == 0
        assert (
            conn.execute("SELECT turn FROM messages WHERE role='user'").fetchone()[0]
            is None
        )
    run = await store.get_run("r1")
    assert run is not None and run.finished and run.result == "failed"
    assert run.turns == 1


async def test_failed_commit_writes_no_partial_turn_and_terminal_is_immutable(tmp_path):
    store = session_store(tmp_path)
    snapshot = make_snapshot(tmp_path)
    now = "2026-01-01T00:00:00.000+00:00"
    await store.create_session(
        session_id="s1",
        snapshot=snapshot,
        workspace=str(tmp_path / "ws"),
        source="test",
        now=now,
    )
    await store.accept_user_input(
        run_id="r1", session_id="s1", message=UserMessage("q"), now=now
    )
    final = AssistantMessage(content="done", stop_reason="stop")
    commit = TurnCommit(
        turn=1,
        assistant=final,
        results=(),
        context_version=0,
        stop_reason=RunStopReason.COMPLETED,
    )
    await store.commit_turn(
        run_id="r1",
        session_id="s1",
        commit=commit,
        run_result="completed",
        now=now,
    )
    with pytest.raises(RunTerminalError):
        await store.commit_turn(run_id="r1", session_id="s1", commit=commit, now=now)
    # A late finish/cancel never overrides the committed terminal state.
    changed = await store.finish_run(
        run_id="r1",
        session_id="s1",
        result="cancelled",
        stop_reason="cancelled",
        turns=1,
        now=now,
    )
    assert changed is False
    messages = await store.load_history("s1")
    assert len(messages) == 2
    run1 = await store.get_run("r1")
    assert run1 is not None and run1.result == "completed"

    # A second run's duplicate-turn error rolls back its whole batch.
    await store.accept_user_input(
        run_id="r2", session_id="s1", message=UserMessage("again"), now=now
    )
    batch = TurnCommit(
        turn=1,
        assistant=AssistantMessage(
            content="",
            tool_calls=[
                ToolCall(id="c1", name="lookup", raw_arguments="{}", arguments={})
            ],
            stop_reason="tool_calls",
        ),
        results=(
            ToolResultMessage(tool_call_id="c1", tool_name="lookup", content="x"),
        ),
        context_version=0,
        stop_reason=None,
    )
    await store.commit_turn(run_id="r2", session_id="s1", commit=batch, now=now)
    with pytest.raises(SessionStoreError, match="already committed"):
        await store.commit_turn(run_id="r2", session_id="s1", commit=batch, now=now)
    messages = await store.load_history("s1")
    # user q, final done, user again, assistant batch, tool result
    assert len(messages) == 5


async def test_closed_session_refuses_input_and_missing_session_errors(tmp_path):
    store = session_store(tmp_path)
    snapshot = make_snapshot(tmp_path)
    now = "2026-01-01T00:00:00.000+00:00"
    await store.create_session(
        session_id="s1",
        snapshot=snapshot,
        workspace=str(tmp_path / "ws"),
        source="test",
        now=now,
    )
    closed = await store.mark_session_closed("s1", now)
    assert closed.closed
    again = await store.mark_session_closed("s1", "2026-01-02T00:00:00.000+00:00")
    assert again.closed_at == closed.closed_at
    with pytest.raises(SessionClosedError):
        await store.accept_user_input(
            run_id="r1", session_id="s1", message=UserMessage("q"), now=now
        )
    with pytest.raises(SessionNotFoundError):
        await store.mark_session_closed("missing", now)
    with pytest.raises(SessionNotFoundError):
        await store.load_history("missing")
    assert await store.load_history("s1") == []


async def test_corrupt_blob_message_sequence_or_checkpoint_is_detected(tmp_path):
    store = session_store(tmp_path)
    snapshot = make_snapshot(tmp_path)
    now = "2026-01-01T00:00:00.000+00:00"
    await store.create_session(
        session_id="s1",
        snapshot=snapshot,
        workspace=str(tmp_path / "ws"),
        source="test",
        now=now,
    )
    await store.accept_user_input(
        run_id="r1",
        session_id="s1",
        message=UserMessage(content=(TextContent("img"), png_image())),
        now=now,
    )
    await store.commit_turn(
        run_id="r1",
        session_id="s1",
        commit=TurnCommit(
            turn=1,
            assistant=AssistantMessage(content="ok", stop_reason="stop"),
            results=(),
            context_version=0,
            stop_reason=RunStopReason.COMPLETED,
        ),
        run_result="completed",
        now=now,
    )
    with sqlite3.connect(store.path) as conn:
        original = conn.execute("SELECT data FROM blobs").fetchone()[0]
        conn.execute("UPDATE blobs SET data = ?", (b"corrupt",))
    with pytest.raises(CorruptHistoryError):
        await store.load_history("s1")
    with sqlite3.connect(store.path) as conn:
        conn.execute("UPDATE blobs SET data = ?", (original,))
        conn.execute("DELETE FROM messages WHERE session_id='s1' AND seq=0")
    with pytest.raises(CorruptHistoryError, match="gap"):
        await store.load_history("s1")

    # Checkpoint hashes and version progression are validated on write.
    store2 = session_store(tmp_path, "second.sqlite3")
    await store2.create_session(
        session_id="s1",
        snapshot=snapshot,
        workspace=str(tmp_path / "ws"),
        source="test",
        now=now,
    )
    await store2.accept_user_input(
        run_id="r1", session_id="s1", message=UserMessage("hello"), now=now
    )
    history = await store2.load_history("s1")
    cp = ContextCheckpoint(
        version=1,
        summary="sum",
        covered_until=1,
        prefix_hash=snapshot.prefix_hash,
        tokens_before=10,
        tokens_after=5,
        usage=Usage(input_tokens=3, output_tokens=2),
        covered_digest=history_digest(history[:1]),
    )
    await store2.save_checkpoint("s1", cp, now=now)
    state = await store2.load_checkpoint("s1")
    assert state.max_version == 1 and state.checkpoint == cp
    bad = ContextCheckpoint(
        version=2,
        summary="bad",
        covered_until=1,
        prefix_hash=snapshot.prefix_hash,
        tokens_before=10,
        tokens_after=5,
        usage=Usage(),
        covered_digest="0" * 64,
    )
    with pytest.raises(SessionStoreError, match="digest"):
        await store2.save_checkpoint("s1", bad, now=now)
    # Version must strictly follow the stored maximum.
    skipped = ContextCheckpoint(
        version=5,
        summary="skip",
        covered_until=1,
        prefix_hash=snapshot.prefix_hash,
        tokens_before=10,
        tokens_after=5,
        usage=Usage(),
        covered_digest=history_digest(history[:1]),
    )
    with pytest.raises(SessionStoreError, match="increase by exactly one"):
        await store2.save_checkpoint("s1", skipped, now=now)
    # Corrupted stored JSON falls back to None while keeping max_version.
    with sqlite3.connect(store2.path) as conn:
        conn.execute("UPDATE checkpoints SET usage_json = 'not-json'")
    state = await store2.load_checkpoint("s1")
    assert state.checkpoint is None and state.max_version == 1


async def test_image_content_rejects_metadata_mismatch_on_decode(tmp_path):
    store = session_store(tmp_path)
    snapshot = make_snapshot(tmp_path)
    now = "2026-01-01T00:00:00.000+00:00"
    await store.create_session(
        session_id="s1",
        snapshot=snapshot,
        workspace=str(tmp_path / "ws"),
        source="test",
        now=now,
    )
    await store.accept_user_input(
        run_id="r1",
        session_id="s1",
        message=UserMessage(content=(TextContent("img"), png_image())),
        now=now,
    )
    # Alter the message descriptor metadata; decoding must reject it.
    with sqlite3.connect(store.path) as conn:
        row = conn.execute("SELECT payload FROM messages WHERE seq=0").fetchone()
        payload = json.loads(row[0])
        payload["content"]["blocks"][1]["width"] = 999
        conn.execute(
            "UPDATE messages SET payload = ? WHERE seq=0",
            (json.dumps(payload),),
        )
    with pytest.raises(CorruptHistoryError, match="metadata"):
        await store.load_history("s1")
    with sqlite3.connect(store.path) as conn:
        digest = conn.execute("SELECT sha256 FROM blobs").fetchone()[0]
        assert digest == hashlib.sha256(png_bytes()).hexdigest()


async def test_database_path_version_and_wal_only_on_creation(tmp_path, monkeypatch):
    store = session_store(tmp_path)
    await store.initialize()
    alias = tmp_path / "linked.db"
    alias.symlink_to(store.path)
    reopened = SessionStore(alias)
    assert reopened.path == store.path
    statements = []
    connect = reopened._connect

    def traced():
        conn = connect()
        conn.set_trace_callback(statements.append)
        return conn

    monkeypatch.setattr(reopened, "_connect", traced)
    await reopened.initialize()
    assert not any("journal_mode =" in stmt for stmt in statements)
    for version in (0, 1):
        old = tmp_path / f"old-{version}.db"
        with sqlite3.connect(old) as conn:
            conn.execute("CREATE TABLE untouched(id INTEGER)")
            conn.execute(f"PRAGMA user_version = {version}")
        with pytest.raises(SessionStoreError, match="--session-db"):
            await SessionStore(old).initialize()
        with sqlite3.connect(old) as conn:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == version
            assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"


@pytest.mark.parametrize(
    "ids", [(), ("a",), ("a", "wrong"), ("b", "a"), ("a", "b", "c")]
)
async def test_invalid_tool_batch_rejected_before_any_write(tmp_path, ids):
    store = session_store(tmp_path)
    await store.create_session(
        session_id="s",
        snapshot=make_snapshot(tmp_path),
        workspace=str(tmp_path / "ws"),
        source="test",
    )
    await store.accept_user_input(
        run_id="r", session_id="s", message=UserMessage("input")
    )
    commit = TurnCommit(
        turn=1,
        context_version=0,
        stop_reason=None,
        assistant=AssistantMessage(
            tool_calls=[
                ToolCall(id=i, name="lookup", raw_arguments="{}", arguments={})
                for i in ("a", "b")
            ],
            stop_reason="tool_calls",
        ),
        results=tuple(
            ToolResultMessage(tool_call_id=i, tool_name="lookup", content="x")
            for i in ids
        ),
    )
    with pytest.raises(SessionStoreError, match="Invalid turn"):
        await store.commit_turn(run_id="r", session_id="s", commit=commit)
    assert await store.load_history("s") == [UserMessage("input")]
    run = await store.get_run("r")
    assert run is not None and run.turns == 0 and not run.finished


async def test_checkpoint_verification_leaves_database_writable(tmp_path, monkeypatch):
    store = session_store(tmp_path)
    snapshot = make_snapshot(tmp_path)
    await store.create_session(
        session_id="s", snapshot=snapshot, workspace=str(tmp_path / "ws"), source="test"
    )
    user = UserMessage((png_image(),))
    await store.accept_user_input(run_id="r", session_id="s", message=user)
    cp = ContextCheckpoint(
        version=1,
        summary="image",
        covered_until=1,
        prefix_hash=snapshot.prefix_hash,
        tokens_before=10,
        tokens_after=5,
        usage=Usage(),
        covered_digest=history_digest([user]),
    )
    load = store._load_messages_sync
    checked = False

    def load_with_writer(conn, *args, **kwargs):
        nonlocal checked
        with sqlite3.connect(store.path, timeout=0) as writer:
            writer.execute("BEGIN IMMEDIATE")
            messages = load(conn, *args, **kwargs)
        checked = True
        return messages

    monkeypatch.setattr(store, "_load_messages_sync", load_with_writer)
    await store.save_checkpoint("s", cp)
    assert checked
    assert (await store.load_checkpoint("s")).checkpoint == cp

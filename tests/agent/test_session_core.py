"""Core commit hooks, fixed tool declarations and checkpoint recovery."""

from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest

from agent_core.agent import (
    AgentTool,
    RunEnd,
    RunStopReason,
    TurnCommit,
    agent_loop,
)
from agent_core.agent.context import (
    ContextBudget,
    ContextCheckpoint,
    ContextManager,
    validate_checkpoint,
)
from agent_core.ai import (
    AIClient,
    AssistantMessage,
    Context,
    ModelCatalog,
    ModelRef,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agent_core.ai.errors import ConfigError
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider

CATALOG = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {"chat": {"model": "faux-chat", "api": "faux-chat"}},
        }
    }
}
CHAT = ModelRef("faux", "chat")


async def _no_sleep(_seconds: float) -> None:
    pass


def make_client(scripts: dict[str, Any]):
    provider = FauxProvider(scripts=scripts, sleep=_no_sleep)
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    return client, provider


def lookup_tool(
    executions: list[dict[str, Any]],
    *,
    schema: dict[str, Any] | None = None,
    name: str = "lookup",
) -> AgentTool:
    async def execute(arguments: dict[str, Any]) -> str:
        executions.append(dict(arguments))
        return f"value:{arguments.get('key')}"

    definition = ToolDefinition(
        name=name,
        description="Look up a key.",
        parameters=schema
        or {
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
    )
    return AgentTool(definition=definition, execute=execute)


async def test_commit_turn_receives_isolated_copies_and_success_order():
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {"id": "c1", "name": "lookup", "arguments": {"key": "room"}}
                    ]
                ),
                FauxChatScript(text="done"),
            ]
        }
    )
    bound = client.bind(CHAT)
    executions: list[dict[str, Any]] = []
    commits: list[TurnCommit] = []

    async def commit(commit: TurnCommit) -> None:
        commits.append(commit)
        # Mutating the isolated copies must not leak into loop history.
        commit.assistant.content = "mutated"
        if commit.results:
            commit.results[0].content = "mutated-result"

    result = await agent_loop(
        [UserMessage("question")],
        stream_fn=bound,
        tools=[lookup_tool(executions)],
        commit_turn=commit,
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    assert len(commits) == 2
    first, second = commits
    assert first.turn == 1 and second.turn == 2
    assert first.stop_reason is None
    assert second.stop_reason is RunStopReason.COMPLETED
    assert second.results == ()
    assert first.assistant.tool_calls[0].id == "c1"
    assert len(first.results) == 1 and not first.results[0].is_error
    assert result.new_messages[0].content == ""
    assert result.new_messages[1].content == "value:room"
    assert result.new_messages[-1].content == "done"


async def test_commit_failure_stops_before_next_turn_and_emits_single_run_end():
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
    events: list[Any] = []

    async def commit(commit: TurnCommit) -> None:
        del commit
        raise RuntimeError("disk full")

    result = await agent_loop(
        [UserMessage("question")],
        stream_fn=client.bind(CHAT),
        tools=[lookup_tool([])],
        on_event=events.append,
        commit_turn=commit,
    )

    assert result.stop_reason is RunStopReason.ERROR
    assert isinstance(result.error, RuntimeError)
    assert result.new_messages == ()
    assert len(provider.calls) == 1
    ends = [event for event in events if isinstance(event, RunEnd)]
    assert ends == [RunEnd(RunStopReason.ERROR, 1)]


async def test_fixed_tool_definitions_gate_execution_and_preserve_unknown_errors():
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {"id": "old", "name": "legacy", "arguments": {"x": 1}},
                        {"id": "ok", "name": "lookup", "arguments": {"key": "room"}},
                        {"id": "new", "name": "added", "arguments": {}},
                    ]
                ),
                FauxChatScript(text="done"),
            ]
        }
    )
    executions: list[dict[str, Any]] = []
    current = lookup_tool(
        executions,
        # Current implementation schema differs; fixed declaration must win.
        schema={
            "type": "object",
            "properties": {"key": {"type": "integer"}},
            "required": ["key", "extra"],
        },
    )
    definitions = [
        ToolDefinition(
            name="lookup",
            description="Original declaration.",
            parameters={
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        ),
        ToolDefinition(
            name="legacy", description="Old tool.", parameters={"type": "object"}
        ),
    ]

    result = await agent_loop(
        [UserMessage("question")],
        stream_fn=client.bind(CHAT),
        tools=[current, lookup_tool(executions, name="added")],
        tool_definitions=definitions,
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    assert executions == [{"key": "room"}]
    request = provider.calls[0]["context"]
    assert [tool.name for tool in request.tools] == ["lookup", "legacy"]
    assert request.tools[1].description == "Old tool."
    messages = result.new_messages
    results = [m for m in messages if isinstance(m, ToolResultMessage)]
    assert [r.tool_call_id for r in results] == ["old", "ok", "new"]
    assert results[0].is_error and "not available" in results[0].content
    assert results[1].is_error is False and results[1].content == "value:room"
    assert results[2].is_error and "Unknown tool 'added'" in results[2].content
    # The second request carries the original fixed declarations unchanged.
    assert provider.calls[1]["context"].tools == request.tools


async def test_tool_definitions_validate_schema_and_duplicates():
    async def execute(_arguments: dict[str, Any]) -> str:
        return "ok"

    tool = AgentTool(
        definition=ToolDefinition(
            name="lookup", description="x", parameters={"type": "object"}
        ),
        execute=execute,
    )
    with pytest.raises(ConfigError, match="duplicate"):
        await agent_loop(
            [UserMessage("q")],
            stream_fn=cast(Any, lambda _c, _o: None),
            tools=[tool],
            tool_definitions=[
                ToolDefinition(name="a", parameters={"type": "object"}),
                ToolDefinition(name="a", parameters={"type": "object"}),
            ],
        )


def _manager(bound: Any, *, commit: Any = None, prefix_hash: str | None = None):
    budget = ContextBudget(
        context_window=800,
        reserved_output_tokens=100,
        keep_recent_tokens=200,
        summary_max_tokens=100,
    )
    return ContextManager(
        budget=budget,
        stream_fn=bound,
        summarize_template="SUMMARIZE",
        update_summary_template="UPDATE",
        replay_thinking=False,
        prefix_hash=prefix_hash,
        commit_checkpoint=commit,
    )


def _long_history() -> list[Any]:
    return [
        UserMessage("U0 " + "a" * 500),
        AssistantMessage(content="A0 " + "b" * 500, stop_reason="stop"),
        UserMessage("U1 " + "c" * 500),
        AssistantMessage(content="A1 " + "d" * 500, stop_reason="stop"),
        UserMessage("U2 " + "e" * 500),
    ]


async def test_checkpoint_commit_precedes_activation_and_failure_keeps_old():
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(text="summary one"),
                FauxChatScript(text="summary two"),
            ]
        }
    )
    bound = client.bind(CHAT)
    committed: list[ContextCheckpoint] = []
    from agent_core.agent import ContinueReason

    async def commit(checkpoint: ContextCheckpoint) -> None:
        committed.append(checkpoint)
        assert manager.checkpoint is None

    manager = _manager(bound, commit=commit, prefix_hash="prefix")
    history = _long_history()
    prepared = await manager.prepare(
        Context(messages=history), turn=1, continue_reason=ContinueReason.INITIAL
    )
    assert prepared.compaction is not None
    assert manager.checkpoint is prepared.checkpoint
    assert len(committed) == 1
    first = manager.checkpoint
    assert first is not None and first.covered_digest != ""

    # A later compaction whose commit fails keeps the previous checkpoint.
    async def failing(checkpoint: ContextCheckpoint) -> None:
        del checkpoint
        raise RuntimeError("write failed")

    manager.set_checkpoint_commit(failing)
    longer = [
        *history,
        UserMessage("U3 " + "f" * 200),
        AssistantMessage(content="A3 done"),
    ]
    with pytest.raises(RuntimeError, match="write failed"):
        await manager.prepare(
            Context(messages=longer),
            turn=2,
            continue_reason=ContinueReason.CONTEXT_RECOVERY,
        )
    assert manager.checkpoint is first
    # Old checkpoint remains valid against the original history prefix.
    assert validate_checkpoint(first, history, prefix_hash="prefix")


async def test_restore_validates_prefix_scope_digest_and_boundary_then_bumps_version():
    client, _ = make_client({"chat": [FauxChatScript(text="summary")]})
    bound = client.bind(CHAT)
    manager = _manager(bound, prefix_hash="prefix")
    from agent_core.agent import ContinueReason

    history = _long_history()
    prepared = await manager.prepare(
        Context(messages=history), turn=1, continue_reason=ContinueReason.INITIAL
    )
    checkpoint = prepared.checkpoint
    assert checkpoint is not None

    restored = _manager(bound, prefix_hash="prefix")
    assert restored.restore_checkpoint(checkpoint, history, max_version=3) is checkpoint
    assert restored.checkpoint is checkpoint

    # Wrong prefix, out-of-range coverage, split tool batch and changed
    # covered content are all rejected; full history is used.
    wrong_prefix = _manager(client.bind(CHAT), prefix_hash="other")
    assert wrong_prefix.restore_checkpoint(checkpoint, history, max_version=5) is None
    assert wrong_prefix.checkpoint is None

    changed = [UserMessage("changed " + "z" * 500), *history[1:]]
    another = _manager(bound, prefix_hash="prefix")
    assert another.restore_checkpoint(checkpoint, changed, max_version=4) is None
    assert another.checkpoint is None

    # Split tool batch: covered_until ends on a tool result.
    tool_history = [
        UserMessage("U " + "a" * 900),
        AssistantMessage(
            tool_calls=[
                ToolCall(id="c1", name="lookup", raw_arguments="{}", arguments={})
            ],
            stop_reason="tool_calls",
        ),
        ToolResultMessage(
            tool_call_id="c1", tool_name="lookup", content="result " + "r" * 900
        ),
        UserMessage("next question " + "q" * 900),
    ]
    batch_checkpoint = ContextCheckpoint(
        version=1,
        summary="summary",
        covered_until=2,
        prefix_hash="prefix",
        tokens_before=100,
        tokens_after=50,
        usage=Usage(),
        covered_digest=__import__(
            "agent_core.agent.context.compaction", fromlist=["history_digest"]
        ).history_digest(tool_history[:2]),
    )
    assert not validate_checkpoint(batch_checkpoint, tool_history, prefix_hash="prefix")
    boundary_manager = _manager(bound, prefix_hash="prefix")
    assert (
        boundary_manager.restore_checkpoint(
            batch_checkpoint, tool_history, max_version=2
        )
        is None
    )
    assert boundary_manager.checkpoint is None
    # Next version advances after the database maximum even after rejection.
    from agent_core.agent import ContinueReason

    prepared_next = await boundary_manager.prepare(
        Context(messages=tool_history),
        turn=1,
        continue_reason=ContinueReason.CONTEXT_RECOVERY,
    )
    assert prepared_next.checkpoint is not None
    assert prepared_next.checkpoint.version == 3


async def test_checkpoint_commit_cancellation_preserves_old_checkpoint():
    client, _ = make_client({"chat": [FauxChatScript(text="summary")]})
    bound = client.bind(CHAT)
    started = asyncio.Event()
    release = asyncio.Event()

    async def blocking(checkpoint: ContextCheckpoint) -> None:
        del checkpoint
        started.set()
        await release.wait()

    manager = _manager(bound, commit=blocking, prefix_hash="prefix")
    from agent_core.agent import ContinueReason

    task = asyncio.create_task(
        manager.prepare(
            Context(messages=_long_history()),
            turn=1,
            continue_reason=ContinueReason.INITIAL,
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert manager.checkpoint is None

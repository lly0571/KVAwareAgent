"""Bounded tool loop for the Agent Core.

One call to :func:`agent_loop` owns a copy of the supplied history. Each
turn performs one logical model call, forwards visible text and reasoning
deltas as they arrive, and only executes tool calls after the complete
stream finished.
Consecutive ``concurrency_safe`` tool calls form a group whose members run
under a concurrency limit; exclusive calls run alone between groups. Tool
results are committed together with the assistant request in original call
order. The loop stops on a final answer, on an unrecoverable model or
protocol outcome, or when another turn is needed after ``max_turns`` turns.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import cast

from jsonschema import Draft202012Validator, SchemaError
from referencing.exceptions import Unresolvable

from agent_core.agent.events import (
    AgentEvent,
    EventCallback,
    PhaseChanged,
    RunEnd,
    TextDelta,
    ThinkingDelta,
    ThinkingEnd,
    ThinkingStart,
    ToolEnd,
    ToolStart,
)
from agent_core.agent.types import (
    AgentLoopResult,
    AgentPhase,
    AgentTool,
    ContinueReason,
    RunStopReason,
    StreamFn,
)
from agent_core.ai.errors import AIError, ConfigError, ProtocolError
from agent_core.ai.events import StreamDone, StreamError, StreamEvent
from agent_core.ai.events import TextDelta as AITextDelta
from agent_core.ai.events import ThinkingDelta as AIThinkingDelta
from agent_core.ai.events import ThinkingEnd as AIThinkingEnd
from agent_core.ai.events import ThinkingStart as AIThinkingStart
from agent_core.ai.types import (
    AssistantMessage,
    Context,
    Message,
    RequestOptions,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
)
from agent_core.ai.utils.serialize import validate_history

__all__ = ["agent_loop"]

_TRUNCATED_TOOL_MESSAGE = (
    "Tool call not executed: the model response was truncated by the output "
    "length limit, so the arguments may be incomplete. Retry with complete "
    "arguments."
)


@dataclass(frozen=True)
class _ToolRuntime:
    """Validated tool snapshot fixed for one run."""

    tools: dict[str, AgentTool]
    validators: dict[str, Draft202012Validator]
    definitions: tuple[ToolDefinition, ...]


def _build_tool_snapshot(tools: Sequence[AgentTool]) -> _ToolRuntime:
    """Validate declarations and copy the fixed tool snapshot.

    Args:
        tools: Tools exposed to the model for this run.

    Returns:
        Lookup tables for execution, argument validation and projection.

    Raises:
        ConfigError: If a name is empty or duplicated or a schema is invalid.
    """
    entries: dict[str, AgentTool] = {}
    validators: dict[str, Draft202012Validator] = {}
    definitions: list[ToolDefinition] = []
    for tool in tools:
        definition = tool.definition
        if not definition.name or not definition.name.strip():
            raise ConfigError("tool name must be non-empty")
        if definition.name in entries:
            raise ConfigError(f"duplicate tool name {definition.name!r}")
        schema = copy.deepcopy(definition.parameters)
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise ConfigError(
                f"invalid schema for tool {definition.name!r}: {exc.message}"
            ) from exc
        snapshot = ToolDefinition(
            name=definition.name,
            description=definition.description,
            parameters=schema,
        )
        entries[definition.name] = AgentTool(
            definition=snapshot,
            execute=tool.execute,
            concurrency_safe=tool.concurrency_safe,
        )
        validators[definition.name] = Draft202012Validator(schema)
        definitions.append(snapshot)
    return _ToolRuntime(
        tools=entries,
        validators=validators,
        definitions=tuple(definitions),
    )


async def _notify(on_event: EventCallback | None, event: AgentEvent) -> None:
    """Deliver one notification in order without letting observers fail the run."""
    if on_event is None:
        return
    try:
        # Tool notifications contain mutable arguments and result messages.
        if isinstance(event, (ToolStart, ToolEnd)):
            event = copy.deepcopy(event)
        result = on_event(event)
        if result is not None:
            await result
    except Exception:
        # Observers only receive notifications; their failures are isolated.
        return


async def _close_stream(stream: AsyncIterator[StreamEvent]) -> None:
    """Close a stream iterator when it supports asynchronous closing."""
    aclose = cast(Callable[[], Awaitable[None]] | None, getattr(stream, "aclose", None))
    if aclose is not None:
        await aclose()


async def _consume_stream(
    stream_fn: StreamFn,
    context: Context,
    *,
    turn: int,
    on_event: EventCallback | None,
) -> AssistantMessage:
    """Consume one logical model call and return its terminal message.

    Text and reasoning deltas are forwarded as they arrive, in stream order.
    A terminal message never replays reasoning that was already streamed.
    The stream is always closed before control returns or an exception
    leaves this coroutine.
    """
    stream = stream_fn(context, RequestOptions())
    try:
        message: AssistantMessage | None = None
        async for event in stream:
            if isinstance(event, AITextDelta):
                await _notify(on_event, TextDelta(turn=turn, text=event.text))
            elif isinstance(event, AIThinkingStart):
                await _notify(on_event, ThinkingStart(turn=turn))
            elif isinstance(event, AIThinkingDelta):
                await _notify(on_event, ThinkingDelta(turn=turn, text=event.text))
            elif isinstance(event, AIThinkingEnd):
                await _notify(on_event, ThinkingEnd(turn=turn))
            elif isinstance(event, StreamDone):
                message = event.message
                break
            elif isinstance(event, StreamError):
                raise event.error
        if message is None:
            raise ProtocolError("Stream ended without a terminal event")
    except BaseException as primary:
        # Keep cancellation and partial output even when cleanup also fails.
        try:
            await _close_stream(stream)
        except Exception as cleanup:
            primary.add_note(f"Stream cleanup failed: {cleanup!r}")
        raise
    await _close_stream(stream)
    return message


def _batch_id_error(calls: Sequence[ToolCall]) -> ProtocolError | None:
    """Check that every call id in a batch is non-empty and unique."""
    seen: set[str] = set()
    for index, call in enumerate(calls):
        if not call.id:
            return ProtocolError(f"Tool call {index} for {call.name!r} has an empty id")
        if call.id in seen:
            return ProtocolError(f"Duplicate tool call id {call.id!r}")
        seen.add(call.id)
    return None


def _arguments_error(validator: Draft202012Validator, call: ToolCall) -> str | None:
    """Return a model-facing validation error, or ``None`` if arguments pass."""
    if call.parse_error is not None:
        return f"Invalid arguments for tool {call.name!r}: {call.parse_error}"
    errors = sorted(
        validator.iter_errors(call.arguments),
        key=lambda error: [str(part) for part in error.absolute_path],
    )
    if not errors:
        return None
    error = errors[0]
    location = ".".join(str(part) for part in error.absolute_path)
    where = f" at {location}" if location else ""
    return f"Invalid arguments for tool {call.name!r}{where}: {error.message}"


def _error_result(call: ToolCall, content: str) -> ToolResultMessage:
    """Build an error result paired with the original call id."""
    return ToolResultMessage(
        tool_call_id=call.id,
        tool_name=call.name,
        content=content,
        is_error=True,
    )


async def _run_tool_call(call: ToolCall, runtime: _ToolRuntime) -> ToolResultMessage:
    """Validate and execute one tool call, converting failures to results."""
    entry = runtime.tools.get(call.name)
    if entry is None:
        return _error_result(call, f"Unknown tool {call.name!r}")
    try:
        validation = _arguments_error(runtime.validators[call.name], call)
    except Unresolvable:
        return _error_result(
            call, f"Unresolved schema reference for tool {call.name!r}"
        )
    if validation is not None:
        return _error_result(call, validation)
    try:
        output = await entry.execute(copy.deepcopy(call.arguments))
    except Exception as exc:
        detail = str(exc) or type(exc).__name__
        return _error_result(call, f"Tool {call.name!r} failed: {detail}")
    content = output if isinstance(output, str) else str(output)
    return ToolResultMessage(
        tool_call_id=call.id,
        tool_name=call.name,
        content=content,
        is_error=False,
    )


def _is_concurrency_safe(call: ToolCall, runtime: _ToolRuntime) -> bool:
    """Report whether a call declares a concurrency-safe tool.

    Unknown tools are treated as exclusive because no declaration exists.
    """
    entry = runtime.tools.get(call.name)
    return entry is not None and entry.concurrency_safe


def _group_tool_calls(
    calls: Sequence[ToolCall],
    runtime: _ToolRuntime,
) -> list[list[int]]:
    """Split a batch into ordered groups of original call indices.

    Consecutive concurrency-safe calls share one group; every exclusive
    call forms a group of its own. Groups run one after another so an
    exclusive call waits for preceding safe groups and blocks later ones.
    """
    groups: list[list[int]] = []
    for index in range(len(calls)):
        safe = _is_concurrency_safe(calls[index], runtime)
        if safe and groups and _is_concurrency_safe(calls[groups[-1][-1]], runtime):
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


async def _execute_tool_calls(
    calls: Sequence[ToolCall],
    runtime: _ToolRuntime,
    *,
    turn: int,
    on_event: EventCallback | None,
    max_concurrency: int,
) -> list[ToolResultMessage]:
    """Execute a complete tool batch in request order with safe grouping.

    Consecutive concurrency-safe calls run concurrently under a semaphore
    of ``max_concurrency``; exclusive calls run alone. Each call receives
    an independent copy of its arguments. Successful and failed results are
    collected in input order. Events reflect actual start and end times,
    so calls may finish out of order within a group.

    Raises:
        asyncio.CancelledError: If the run or an individual call is cancelled.
            Started child tasks are cancelled and awaited before the
            cancellation propagates.
    """
    results: list[ToolResultMessage] = []

    async def run_one(index: int) -> ToolResultMessage:
        call = calls[index]
        await _notify(on_event, ToolStart(turn=turn, call=call))
        result = await _run_tool_call(call, runtime)
        await _notify(on_event, ToolEnd(turn=turn, call=call, result=result))
        return result

    async def run_parallel(group: list[int]) -> list[ToolResultMessage]:
        semaphore = asyncio.Semaphore(max_concurrency)
        cancelled = False

        async def run_limited(index: int) -> ToolResultMessage:
            nonlocal cancelled
            async with semaphore:
                if cancelled:
                    raise asyncio.CancelledError
                try:
                    return await run_one(index)
                except asyncio.CancelledError:
                    # Stop queued calls before releasing the semaphore.
                    cancelled = True
                    raise

        async with asyncio.TaskGroup() as tg:
            tasks = [tg.create_task(run_limited(index)) for index in group]
            # TaskGroup alone ignores an individually cancelled child. Gather
            # propagates it immediately so the group cancels and joins peers.
            return await asyncio.gather(*tasks)

    for group in _group_tool_calls(calls, runtime):
        if len(group) == 1:
            results.append(await run_one(group[0]))
        else:
            results.extend(await run_parallel(group))
    return results


async def _backfill_truncated_calls(
    calls: Sequence[ToolCall],
    *,
    turn: int,
    on_event: EventCallback | None,
) -> list[ToolResultMessage]:
    """Pair a length-truncated tool batch with errors without executing it."""
    results: list[ToolResultMessage] = []
    for call in calls:
        await _notify(on_event, ToolStart(turn=turn, call=call))
        result = _error_result(call, _TRUNCATED_TOOL_MESSAGE)
        await _notify(on_event, ToolEnd(turn=turn, call=call, result=result))
        results.append(result)
    return results


async def agent_loop(
    messages: Sequence[Message],
    *,
    stream_fn: StreamFn,
    tools: Sequence[AgentTool] = (),
    system: str | None = None,
    max_turns: int = 15,
    max_tool_concurrency: int = 4,
    on_event: EventCallback | None = None,
) -> AgentLoopResult:
    """Run a bounded multi-turn agent conversation.

    The input history is copied and never modified. Each turn appends either
    a committed final assistant message or an assistant tool request together
    with its complete batch of tool results. Consecutive concurrency-safe
    tool calls run concurrently under ``max_tool_concurrency``; exclusive
    calls run alone and separate the safe groups. Results are always
    returned in the original call order.

    Args:
        messages: Conversation history including the latest user input.
        stream_fn: Synchronous factory for one Chat stream, such as
            ``client.bind(ref)``. It receives the request context and options.
        tools: Tools available to the model for this run.
        system: System prompt text placed before the history.
        max_turns: Maximum number of logical model calls. Must be positive.
        max_tool_concurrency: Maximum number of concurrency-safe calls
            running at once inside one safe group. Must be positive.
        on_event: Optional observer callback for ordered notifications.

    Returns:
        The newly committed messages, turn count, stop reason and final
        assistant message. Model stream failures are reported in the result
        with the original error, including its ``partial_message``.

    Raises:
        ValueError: If ``max_turns`` or ``max_tool_concurrency`` is not a
            positive integer.
        ConfigError: If the input history is invalid or tool declarations are
            invalid or duplicated.
        asyncio.CancelledError: If the surrounding task is cancelled. The
            active stream is closed, started tool tasks are cancelled and
            awaited, and the cancellation propagates.
    """
    if not isinstance(max_turns, int) or isinstance(max_turns, bool) or max_turns < 1:
        raise ValueError("max_turns must be a positive integer")
    if (
        not isinstance(max_tool_concurrency, int)
        or isinstance(max_tool_concurrency, bool)
        or max_tool_concurrency < 1
    ):
        raise ValueError("max_tool_concurrency must be a positive integer")
    history = list(messages)
    validate_history(history)
    runtime = _build_tool_snapshot(tools)

    new_messages: list[Message] = []
    turns = 0
    stop_reason = RunStopReason.ERROR
    final_message: AssistantMessage | None = None
    error: Exception | None = None
    continue_reason = ContinueReason.INITIAL
    current_phase = AgentPhase.IDLE

    async def enter(phase: AgentPhase, reason: ContinueReason | None = None) -> None:
        nonlocal current_phase
        current_phase = phase
        await _notify(on_event, PhaseChanged(phase, reason))

    try:
        while turns < max_turns:
            turns += 1
            await enter(AgentPhase.PREPARING_CONTEXT, continue_reason)
            context = Context(
                messages=copy.deepcopy(history),
                system=system,
                tools=copy.deepcopy(list(runtime.definitions)),
            )
            await enter(AgentPhase.GENERATING)
            try:
                message = await _consume_stream(
                    stream_fn, context, turn=turns, on_event=on_event
                )
            except AIError as exc:
                error = exc
                final_message = exc.partial_message
                stop_reason = RunStopReason.ERROR
                break
            except Exception as exc:
                error = exc
                final_message = None
                stop_reason = RunStopReason.ERROR
                break
            final_message = message
            if message.stop_reason == "stop":
                if message.tool_calls:
                    error = ProtocolError(
                        "Model stopped with reason 'stop' but requested tool calls"
                    )
                    stop_reason = RunStopReason.ERROR
                    break
                history.append(message)
                new_messages.append(message)
                stop_reason = RunStopReason.COMPLETED
                break
            if message.stop_reason == "tool_calls":
                if not message.tool_calls:
                    error = ProtocolError(
                        "Model stopped with reason 'tool_calls' without tool calls"
                    )
                    stop_reason = RunStopReason.ERROR
                    break
                id_error = _batch_id_error(message.tool_calls)
                if id_error is not None:
                    error = id_error
                    stop_reason = RunStopReason.ERROR
                    break
                await enter(AgentPhase.EXECUTING_TOOLS)
                results = await _execute_tool_calls(
                    message.tool_calls,
                    runtime,
                    turn=turns,
                    on_event=on_event,
                    max_concurrency=max_tool_concurrency,
                )
                history.append(message)
                history.extend(results)
                new_messages.append(message)
                new_messages.extend(results)
                if turns >= max_turns:
                    stop_reason = RunStopReason.MAX_TURNS
                    break
                continue_reason = ContinueReason.TOOL_RESULTS
                continue
            if message.stop_reason == "length":
                if message.tool_calls:
                    id_error = _batch_id_error(message.tool_calls)
                    if id_error is not None:
                        error = id_error
                        stop_reason = RunStopReason.ERROR
                        break
                    await enter(AgentPhase.EXECUTING_TOOLS)
                    results = await _backfill_truncated_calls(
                        message.tool_calls,
                        turn=turns,
                        on_event=on_event,
                    )
                    history.append(message)
                    history.extend(results)
                    new_messages.append(message)
                    new_messages.extend(results)
                    if turns >= max_turns:
                        stop_reason = RunStopReason.MAX_TURNS
                        break
                    continue_reason = ContinueReason.TOOL_RESULTS
                    continue
                error = AIError("Model output was truncated by the output length limit")
                stop_reason = RunStopReason.ERROR
                break
            if message.stop_reason == "content_filter":
                error = AIError("Model response was blocked by content filtering")
                stop_reason = RunStopReason.ERROR
                break
            error = ProtocolError(
                f"Model stopped with unsupported reason {message.stop_reason!r}"
            )
            stop_reason = RunStopReason.ERROR
            break
    except asyncio.CancelledError:
        stop_reason = RunStopReason.CANCELLED
        raise
    finally:
        try:
            await enter(AgentPhase.IDLE)
        except asyncio.CancelledError:
            stop_reason = RunStopReason.CANCELLED
            raise
        finally:
            await _notify(on_event, RunEnd(stop_reason, turns))

    return AgentLoopResult(
        new_messages=tuple(new_messages),
        turns=turns,
        stop_reason=stop_reason,
        final_message=final_message,
        error=error,
    )

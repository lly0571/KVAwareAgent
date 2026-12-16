"""Compaction planning, summary calls and message projection.

Compaction never rewrites the original history. It selects a boundary at a
whole tool unit, asks the same injected chat stream to summarize the
covered messages with a dedicated template, and commits a checkpoint only
after the new projection validates, is shorter and fits the window.
"""

from __future__ import annotations

import copy
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, fields
from typing import cast

from agent_core.agent.context.estimation import TokenEstimator
from agent_core.agent.context.types import (
    CompactionError,
    CompactionRecord,
    ContextBudget,
    ContextCheckpoint,
)
from agent_core.agent.types import StreamFn
from agent_core.ai.errors import ContextOverflowError
from agent_core.ai.events import (
    StreamDone,
    StreamError,
    StreamEvent,
    TextDelta,
    ThinkingDelta,
    ToolCallDelta,
    ToolCallEnd,
    ToolCallStart,
)
from agent_core.ai.types import (
    AssistantMessage,
    Context,
    Message,
    RequestOptions,
    ToolDefinition,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from agent_core.ai.utils.serialize import validate_history

__all__ = [
    "SUMMARY_END",
    "SUMMARY_START",
    "SUMMARY_TOOL_RESULT_LIMIT",
    "compact",
    "current_request_index",
    "project_messages",
    "summary_user_message",
]

SUMMARY_START = "[Context summary of earlier conversation]"
"""Marker opening the synthetic user message that carries a summary."""

SUMMARY_END = "[End of context summary]"
"""Marker closing the synthetic summary message."""

SUMMARY_TOOL_RESULT_LIMIT = 2000
"""Maximum characters kept per tool result in summary input text."""


@dataclass(frozen=True)
class _Unit:
    """One indivisible message range: a standalone message or a tool batch."""

    start: int
    end: int


def summary_user_message(summary: str) -> UserMessage:
    """Wrap summary text in the explicit synthetic user message marker."""
    return UserMessage(content=f"{SUMMARY_START}\n{summary.strip()}\n{SUMMARY_END}")


def current_request_index(messages: Sequence[Message]) -> int | None:
    """Return the index of the most recent user message, if any."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], UserMessage):
            return index
    return None


def project_messages(
    history: Sequence[Message], checkpoint: ContextCheckpoint | None
) -> list[Message]:
    """Build the model-visible projection for a committed history.

    Args:
        history: Original appended message list.
        checkpoint: Active checkpoint, or ``None`` for the full history.

    Returns:
        Deep-copied messages: an optional synthetic summary user message,
        the current user request when it lies inside the covered range, and
        the retained raw tail.
    """
    if checkpoint is None:
        return [copy.deepcopy(message) for message in history]
    projected: list[Message] = [summary_user_message(checkpoint.summary)]
    user_index = current_request_index(history)
    if user_index is not None and user_index < checkpoint.covered_until:
        user = history[user_index]
        assert isinstance(user, UserMessage)
        projected.append(copy.deepcopy(user))
    projected.extend(
        copy.deepcopy(message) for message in history[checkpoint.covered_until :]
    )
    return projected


def _build_units(messages: Sequence[Message], start: int) -> list[_Unit]:
    """Split validated history into complete assistant/tool units."""
    units: list[_Unit] = []
    index = start
    while index < len(messages):
        message = messages[index]
        if isinstance(message, AssistantMessage) and message.tool_calls:
            end = index + 1 + len(message.tool_calls)
            if end > len(messages):
                raise CompactionError("Tool result batch is incomplete")
            units.append(_Unit(index, end))
            index = end
        else:
            units.append(_Unit(index, index + 1))
            index += 1
    return units


def _truncate_tool_result(content: str) -> str:
    """Limit one tool result for summary input and mark omitted text."""
    if len(content) <= SUMMARY_TOOL_RESULT_LIMIT:
        return content
    omitted = len(content) - SUMMARY_TOOL_RESULT_LIMIT
    return (
        content[:SUMMARY_TOOL_RESULT_LIMIT]
        + f"\n[truncated: {omitted} of {len(content)} characters omitted]"
    )


def serialize_for_summary(messages: Sequence[Message]) -> str:
    """Serialize messages as role-marked text for the summary prompt.

    Hidden reasoning is omitted. Tool results keep status, names, arguments
    and at most 2,000 characters with an explicit truncation marker.
    """
    blocks: list[str] = []
    for message in messages:
        if isinstance(message, UserMessage):
            name = f" name={message.name}" if message.name else ""
            blocks.append(f"[user{name}]\n{message.content}")
        elif isinstance(message, AssistantMessage):
            if message.content:
                blocks.append(f"[assistant]\n{message.content}")
            for call in message.tool_calls:
                arguments = call.raw_arguments
                blocks.append(
                    f"[assistant tool_call id={call.id} name={call.name}]\n{arguments}"
                )
            if not message.content and not message.tool_calls:
                blocks.append("[assistant]\n")
        elif isinstance(message, ToolResultMessage):
            status = "error" if message.is_error else "ok"
            blocks.append(
                f"[tool_result id={message.tool_call_id} name={message.tool_name} "
                f"status={status}]\n{_truncate_tool_result(message.content)}"
            )
    return "\n\n".join(blocks)


def _tail_messages(
    history: Sequence[Message], boundary: int, user_index: int | None
) -> list[Message]:
    """Messages retained after ``boundary`` with the current user preserved."""
    tail: list[Message] = []
    if user_index is not None and user_index < boundary:
        user = history[user_index]
        assert isinstance(user, UserMessage)
        tail.append(user)
    tail.extend(history[boundary:])
    return tail


def _choose_boundary(
    history: Sequence[Message],
    units: Sequence[_Unit],
    *,
    user_index: int | None,
    budget: ContextBudget,
    estimator: TokenEstimator,
    static_tokens: int,
    replay_thinking: bool,
) -> int:
    """Keep the unit crossing the recent target if the main request fits.

    Walk the tail once. The latest user request costs tokens even when its
    original position is in the summarized prefix. At least one other unit
    must be removed, including during forced recovery.
    """
    if not units:
        raise CompactionError("No compactable messages remain in the history")
    first_removable = 1 if units[0].start == user_index else 0
    if first_removable == len(units):
        raise CompactionError("No complete message unit can be compacted")
    minimum_cut = units[first_removable].end

    available = budget.available_input_tokens
    reserve = min(budget.summary_max_tokens, max(1, available // 4))
    limit = available - static_tokens - reserve
    retained = 0
    if user_index is not None:
        retained = estimator.estimate_message(
            history[user_index], replay_thinking=replay_thinking
        )
    if retained > limit:
        raise CompactionError(
            "No retained tail fits the context window together with a summary"
        )

    boundary = len(history)
    for unit in reversed(units):
        if unit.start < minimum_cut:
            break
        if unit.start != user_index:
            if retained >= budget.keep_recent_tokens:
                break
            cost = sum(
                estimator.estimate_message(message, replay_thinking=replay_thinking)
                for message in history[unit.start : unit.end]
            )
            if retained + cost > limit:
                break
            retained += cost
        boundary = unit.start
    return boundary


async def _consume_summary(
    stream_fn: StreamFn,
    context: Context,
    options: RequestOptions,
) -> AssistantMessage:
    """Consume a summary stream without forwarding it to the user."""
    stream: AsyncIterator[StreamEvent] = stream_fn(context, options)
    message: AssistantMessage | None = None
    tool_activity = False
    has_output = False
    try:
        async for event in stream:
            if isinstance(event, StreamError):
                if isinstance(event.error, ContextOverflowError):
                    raise event.error
                raise CompactionError(f"Summary request failed: {event.error}") from (
                    event.error
                )
            if isinstance(event, (TextDelta, ThinkingDelta)) and event.text:
                has_output = True
            elif isinstance(event, (ToolCallStart, ToolCallDelta, ToolCallEnd)):
                tool_activity = True
            elif isinstance(event, StreamDone):
                message = event.message
                break
        if message is None:
            raise CompactionError("Summary stream ended without a terminal event")
    except ContextOverflowError as exc:
        partial = exc.partial_message
        if (
            has_output
            or tool_activity
            or (partial and (partial.content or partial.thinking or partial.tool_calls))
        ):
            raise CompactionError(
                f"Summary request failed after output: {exc}"
            ) from exc
        raise
    finally:
        aclose = cast(
            Callable[[], Awaitable[None]] | None, getattr(stream, "aclose", None)
        )
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                pass
    if tool_activity or message.tool_calls:
        raise CompactionError("Summary response unexpectedly requested tools")
    if message.stop_reason == "length":
        raise CompactionError("Summary output was truncated by the output limit")
    if message.stop_reason != "stop":
        raise CompactionError(
            f"Summary response ended with unsupported reason {message.stop_reason!r}"
        )
    if not message.content.strip():
        raise CompactionError("Summary response was empty")
    return message


def _summary_chunk(
    blocks: Sequence[str],
    start: int,
    limit: int,
    *,
    previous: str | None,
    template: str,
    estimator: TokenEstimator,
    input_limit: int,
) -> tuple[int, Context]:
    """Fit the largest contiguous prefix of complete units in one request."""
    if previous is None:
        header = "Conversation to summarize:\n\n"
    else:
        header = f"Existing summary:\n\n{previous}\n\nNew conversation to merge:\n\n"

    def request(end: int) -> Context | None:
        payload = header + "\n\n".join(blocks[start:end])
        context = Context(system=template, messages=[UserMessage(content=payload)])
        if estimator.estimate_context(context, replay_thinking=False) <= input_limit:
            return context
        return None

    # The common path needs just one estimate. For rolling updates, grow
    # from the cursor to avoid rescanning the entire remaining transcript.
    if start == 0 and limit > 1:
        whole = request(limit)
        if whole is not None:
            return limit, whole
        limit -= 1
    end = start + 1
    best = request(end)
    if best is None:
        raise CompactionError(
            "Summary request cannot fit even one complete message unit"
        )
    while end < limit:
        upper = min(limit, end + (end - start))
        candidate = request(upper)
        if candidate is None:
            while end + 1 < upper:
                mid = (end + upper) // 2
                candidate = request(mid)
                if candidate is None:
                    upper = mid
                else:
                    end, best = mid, candidate
            break
        end, best = upper, candidate
    return end, best


def _total_usage(reports: Sequence[Usage]) -> Usage:
    """Sum each metric only if every successful stage reported it."""
    if len(reports) == 1:
        return reports[0]
    totals = {}
    for field in fields(Usage):
        values = [getattr(report, field.name) for report in reports]
        if None not in values:
            totals[field.name] = sum(values)
    return Usage(**totals)


async def _summarize(
    blocks: Sequence[str],
    *,
    previous: str | None,
    budget: ContextBudget,
    estimator: TokenEstimator,
    stream_fn: StreamFn,
    summarize_template: str,
    update_summary_template: str,
) -> tuple[str, Usage, float]:
    """Roll forward locally, advancing only after a valid summary."""
    started = time.monotonic()
    options = RequestOptions(max_output_tokens=budget.summary_max_tokens)
    reports: list[Usage] = []
    start = 0
    limit = len(blocks)
    while start < len(blocks):
        template = summarize_template if previous is None else update_summary_template
        end, request = _summary_chunk(
            blocks,
            start,
            limit,
            previous=previous,
            template=template,
            estimator=estimator,
            input_limit=budget.context_window - budget.summary_max_tokens,
        )
        try:
            message = await _consume_summary(stream_fn, request, options)
        except ContextOverflowError as exc:
            # The backend can count more tokens than our local estimate.
            # Never replay the same input or split a parallel tool batch.
            if end == start + 1:
                raise CompactionError(
                    f"Summary request rejected for one complete message unit: {exc}"
                ) from exc
            limit = start + (end - start) // 2
            continue
        previous = message.content.strip()
        reports.append(message.usage or Usage())
        start = end
        limit = len(blocks)
    assert previous is not None
    return previous, _total_usage(reports), (time.monotonic() - started) * 1000


async def compact(
    *,
    history: Sequence[Message],
    checkpoint: ContextCheckpoint | None,
    budget: ContextBudget,
    estimator: TokenEstimator,
    system: str | None,
    tools: Sequence[ToolDefinition],
    replay_thinking: bool,
    prefix_hash: str,
    stream_fn: StreamFn,
    summarize_template: str,
    update_summary_template: str,
    trigger_reason: str,
) -> tuple[ContextCheckpoint, CompactionRecord]:
    """Summarize the selected history and return one atomic checkpoint.

    The caller owns the committed checkpoint: nothing here mutates history or
    the previous checkpoint. On failure an exception is raised and the old
    checkpoint remains valid.

    Args:
        history: Complete validated committed history.
        checkpoint: Active checkpoint, if history was already compacted.
        budget: Token window budget.
        estimator: Token estimator used for boundaries and validation.
        system: Static system prompt text.
        tools: Static tool definitions.
        replay_thinking: Whether assistant reasoning is replayed on requests.
        prefix_hash: Static prefix digest stored on the new checkpoint.
        stream_fn: Injected chat stream used for the summary request.
        summarize_template: First-summary prompt template.
        update_summary_template: Template that merges a previous summary.
        trigger_reason: Why compaction is being attempted.

    Returns:
        The new checkpoint and its observable compaction record.

    Raises:
        CompactionError: If no valid shorter context could be produced.
    """
    validate_history(list(history))
    start = 0 if checkpoint is None else checkpoint.covered_until
    units = _build_units(history, start)
    user_index = current_request_index(history)
    retained_prefix_tokens = estimator.estimate_context(
        Context(messages=[], system=system, tools=list(tools)),
        replay_thinking=replay_thinking,
    )
    boundary = _choose_boundary(
        history,
        units,
        user_index=user_index,
        budget=budget,
        estimator=estimator,
        static_tokens=retained_prefix_tokens,
        replay_thinking=replay_thinking,
    )
    old_projection = project_messages(history, checkpoint)
    tokens_before = estimator.estimate_context(
        Context(messages=old_projection, system=system, tools=list(tools)),
        replay_thinking=replay_thinking,
    )
    blocks = [
        serialize_for_summary(history[unit.start : unit.end])
        for unit in units
        if unit.end <= boundary
    ]
    summary, usage, duration_ms = await _summarize(
        blocks,
        previous=checkpoint.summary if checkpoint is not None else None,
        budget=budget,
        estimator=estimator,
        stream_fn=stream_fn,
        summarize_template=summarize_template,
        update_summary_template=update_summary_template,
    )
    new_messages = [
        summary_user_message(summary),
        *_tail_messages(history, boundary, user_index),
    ]
    validate_history(new_messages)
    tokens_after = estimator.estimate_context(
        Context(messages=new_messages, system=system, tools=list(tools)),
        replay_thinking=replay_thinking,
    )
    if tokens_after >= tokens_before:
        raise CompactionError(
            "Compaction did not shorten the input; keeping the old checkpoint"
        )
    if tokens_after + budget.reserved_output_tokens > budget.context_window:
        raise CompactionError(
            "Compacted context still exceeds the context window; keeping the "
            "old checkpoint"
        )
    version = 1 if checkpoint is None else checkpoint.version + 1
    new_checkpoint = ContextCheckpoint(
        version=version,
        summary=summary,
        covered_until=boundary,
        prefix_hash=prefix_hash,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        usage=usage,
    )
    record = CompactionRecord(
        version=version,
        summary=summary,
        covered_until=boundary,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        retained_prefix_tokens=retained_prefix_tokens,
        usage=usage,
        duration_ms=duration_ms,
        trigger_reason=trigger_reason,
    )
    return new_checkpoint, record

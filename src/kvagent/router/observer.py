"""Observe main Chat requests and predict the reusable input prefix.

The observer wraps an application's ``stream_fn``. Before each main request
it builds the turn chain of the input and looks up the longest boundary the
target node has processed; after the request succeeds it registers the
boundary that was actually sent. It only watches: events, request bodies
and agent results pass through unchanged, and failed, cancelled or retried
attempts add no record.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from typing import Any

from agent_core.agent.context.estimation import HeuristicTokenEstimator, TokenEstimator
from agent_core.agent.types import StreamFn
from agent_core.ai.api.openai_completions import build_request_body, wire_projection
from agent_core.ai.compat import DEFAULT_PROFILE, CompatProfile, resolve_profile
from agent_core.ai.events import StreamDone, StreamError, StreamEvent
from agent_core.ai.models import ChatModelConfig
from agent_core.ai.types import Context, RequestOptions
from agent_core.ai.utils.multimodal import iter_message_images
from agent_core.ai.utils.serialize import context_digest
from kvagent.router.chain import build_chain, compute_root_hash, split_turn_segments
from kvagent.router.index import (
    ESTIMATE_SOURCE,
    USAGE_SOURCE,
    NodePrefixIndex,
)

__all__ = ["IMAGES_SKIPPED", "TurnHashObserver", "TurnObservation"]

IMAGES_SKIPPED = "images"
"""Reason recorded when the input contains images and matching is skipped."""


_LOGGER = logging.getLogger(__name__)
# Keep unknown backend extensions in the digest: they may affect rendering.
_NON_TEMPLATE_KEYS = {
    "messages",
    "tools",
    "stream",
    "stream_options",
    "request_id",
    "max_tokens",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
}


@dataclass
class TurnObservation:
    """Prediction and backend feedback for one main request.

    Attributes:
        sequence: Zero-based position of the request within the run.
        chain: Candidate digests from the root to the current input; empty
            when matching was skipped.
        match_depth: Depth of the matched boundary, ``-1`` when none.
        match_source: Whether the matched boundary's token count is
            ``usage`` or ``estimate``; ``None`` when none.
        estimated_input_tokens: Pre-check estimate of the current input.
        static_input_tokens: Estimate for system text and tools alone.
        logical_shared_tokens: Cumulative input at the matched boundary,
            capped at the current estimate; ``0`` when none.
        expected_cached_tokens: Calibrated hit prediction; not calibrated
            in this version, so always ``None``.
        cache_read_tokens: Cache hits the backend reported; ``None`` when
            not reported and an explicit zero kept as ``0``.
        input_tokens: Input tokens the backend reported for this request.
        recorded: Whether the input boundary was added to the node index.
        skipped: Reason matching was skipped, or ``None``.
        lookup_micros: Time spent building the chain and querying.
    """

    sequence: int
    chain: tuple[str, ...] = ()
    match_depth: int = -1
    match_source: str | None = None
    estimated_input_tokens: int | None = None
    logical_shared_tokens: int = 0
    expected_cached_tokens: int | None = None
    cache_read_tokens: int | None = None
    input_tokens: int | None = None
    recorded: bool = False
    skipped: str | None = None
    lookup_micros: int = 0
    static_input_tokens: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready view without the full candidate chain."""
        return {
            "sequence": self.sequence,
            "chain_depth": len(self.chain) - 1 if self.chain else -1,
            "node_hash": self.chain[-1] if self.chain else None,
            "match_depth": self.match_depth,
            "match_hash": self.chain[self.match_depth]
            if self.match_depth >= 0
            else None,
            "match_source": self.match_source,
            "estimated_input_tokens": self.estimated_input_tokens,
            "logical_shared_tokens": self.logical_shared_tokens,
            "expected_cached_tokens": self.expected_cached_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "input_tokens": self.input_tokens,
            "recorded": self.recorded,
            "skipped": self.skipped,
            "lookup_micros": self.lookup_micros,
        }


async def _aclose(stream: AsyncIterator[StreamEvent]) -> None:
    aclose = getattr(stream, "aclose", None)
    if aclose is not None:
        await aclose()


class TurnHashObserver:
    """Wrap ``stream_fn`` to record turn level prefix predictions.

    Supply the bound model's config and provider ID to reproduce the adapter's
    request projection. For streams with a fixed template, callers may instead
    supply a precomputed root, profile and tool image mode. Such streams skip
    template overrides because their model defaults are unknown.
    """

    def __init__(
        self,
        *,
        index: NodePrefixIndex,
        node_id: str,
        isolation: str,
        config: ChatModelConfig | None = None,
        provider_id: str | None = None,
        root_hash: str | None = None,
        profile: CompatProfile | None = None,
        inline_tool_images: bool = False,
        estimator: TokenEstimator | None = None,
        sink: Callable[[TurnObservation], None] | None = None,
        perf_counter: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._index = index
        self._node_id = node_id
        self._root_hash = root_hash
        self._isolation = isolation
        self._config = config
        self._provider_id = provider_id
        self._profile = (
            resolve_profile(config, provider_id=provider_id)
            if config is not None
            else profile or DEFAULT_PROFILE
        )
        self._inline_tool_images = inline_tool_images
        self._estimator = estimator or HeuristicTokenEstimator()
        self._sink = sink
        self._perf_counter = perf_counter
        self._observations: list[TurnObservation] = []

    @property
    def observations(self) -> tuple[TurnObservation, ...]:
        """Observations of main requests in call order."""
        return tuple(self._observations)

    def wrap(self, stream_fn: StreamFn) -> StreamFn:
        """Return a ``stream_fn`` that observes each main request."""

        def observed(
            context: Context, options: RequestOptions
        ) -> AsyncIterator[StreamEvent]:
            observation = TurnObservation(sequence=len(self._observations))
            self._observations.append(observation)
            try:
                self._prepare(context, options, observation)
            except Exception:
                # The real stream owns request validation and error reporting.
                observation.skipped = "projection"
            try:
                stream = stream_fn(context, options)
            except BaseException:
                self._emit(observation)
                raise
            return self._relay(stream, observation)

        return observed

    def _project(
        self, context: Context, options: RequestOptions, static: Context
    ) -> tuple[str, list[dict[str, Any]]] | None:
        """Resolve the root and history together under the active template."""
        config = self._config
        if config is None:
            if (
                self._root_hash is None
                or options.reasoning is not None
                or options.extra_body
            ):
                return None
            wire = wire_projection(
                context,
                profile=self._profile,
                inline_tool_images=self._inline_tool_images,
            )
            return (self._root_hash, wire) if wire is not None else None

        if config.api not in {"openai-completions", "vllm-completions", "faux-chat"}:
            return None
        # Use the adapter's final body, including profile defaults applied
        # after merging model, request and reasoning fields.
        body = build_request_body(
            config, context, options, provider_id=self._provider_id
        )
        if "tools" in body and not context.tools:
            # Tools injected via extra_body are missing from the static digest.
            return None
        root = compute_root_hash(
            prefix_hash=context_digest(static, namespace=self._isolation),
            namespace=self._isolation,
            template={k: v for k, v in body.items() if k not in _NON_TEMPLATE_KEYS},
        )
        messages = body["messages"]
        return root, messages[1:] if context.system else messages

    def _prepare(
        self, context: Context, options: RequestOptions, observation: TurnObservation
    ) -> None:
        """Query the node index for the input of one main request."""
        started = self._perf_counter()
        if any(iter_message_images(context.messages)):
            observation.skipped = IMAGES_SKIPPED
            return
        static = replace(context, messages=[])
        projection = self._project(context, options, static)
        if projection is None:
            observation.skipped = "template"
            return
        root, wire = projection
        projected = self._profile.project_thinking(context.messages)
        observation.static_input_tokens = self._estimator.estimate_context(
            static, replay_thinking=self._profile.replay_thinking
        )
        observation.estimated_input_tokens = self._estimator.estimate_context(
            replace(context, messages=projected),
            replay_thinking=self._profile.replay_thinking,
        )
        observation.chain = tuple(build_chain(root, split_turn_segments(wire)))
        match = self._index.query(self._node_id, observation.chain)
        if match is not None:
            observation.match_depth = match.depth
            observation.match_source = match.record.estimate_source
            if match.record.cumulative_input_tokens is not None:
                observation.logical_shared_tokens = min(
                    match.record.cumulative_input_tokens,
                    observation.estimated_input_tokens,
                )
        observation.lookup_micros = int((self._perf_counter() - started) * 1_000_000)

    def _emit(self, observation: TurnObservation) -> None:
        if self._sink is not None:
            try:
                self._sink(observation)
            except Exception:
                _LOGGER.warning(
                    "Turn hash sink failed for request %d", observation.sequence
                )

    async def _relay(
        self, stream: AsyncIterator[StreamEvent], observation: TurnObservation
    ) -> AsyncIterator[StreamEvent]:
        done = False
        failed = False
        primary: BaseException | None = None
        try:
            async for event in stream:
                if done or isinstance(event, StreamError):
                    failed = True
                if isinstance(event, StreamDone):
                    done = True
                    usage = event.message.usage
                    observation.input_tokens = usage.input_tokens if usage else None
                    observation.cache_read_tokens = (
                        usage.cache_read_tokens if usage else None
                    )
                yield event
        except GeneratorExit:
            # The agent loop closes the wrapper immediately after StreamDone.
            raise
        except BaseException as exc:
            primary = exc
            raise
        finally:
            try:
                await _aclose(stream)
            except Exception as cleanup:
                if primary is None:
                    raise
                primary.add_note(f"Stream cleanup failed: {cleanup!r}")
            else:
                if (
                    done
                    and not failed
                    and primary is None
                    and observation.skipped is None
                ):
                    try:
                        self._record(observation)
                    except Exception:
                        observation.skipped = "index"
            finally:
                self._emit(observation)

    def _record(self, observation: TurnObservation) -> None:
        """Register the input boundary of one successful main request."""
        chain = observation.chain
        root, leaf = chain[0], chain[-1]
        parent = chain[-2] if len(chain) > 1 else None
        if parent is not None:
            # Register the leaf last so a capacity-one index retains it.
            self._index.record(
                self._node_id,
                root,
                parent_hash=None,
                cumulative_input_tokens=observation.static_input_tokens,
                estimate_source=ESTIMATE_SOURCE,
                isolation=self._isolation,
            )
        source = (
            USAGE_SOURCE if observation.input_tokens is not None else ESTIMATE_SOURCE
        )
        self._index.record(
            self._node_id,
            leaf,
            parent_hash=parent,
            cumulative_input_tokens=observation.input_tokens
            if observation.input_tokens is not None
            else observation.estimated_input_tokens,
            estimate_source=source,
            isolation=self._isolation,
        )
        observation.recorded = True

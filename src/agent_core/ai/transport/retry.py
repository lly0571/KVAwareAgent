"""Retry policy execution shared by every transport.

The AI Layer is the only layer that retries a request. SDK clients are built
with implicit retries disabled, so each attempt here corresponds to exactly
one network call. A retry is allowed only while the error is retryable under
the policy, the attempt budget remains, the deadline allows the wait, and the
caller reports that no useful output has been delivered yet.

Waits grow exponentially with jitter and honour ``Retry-After`` when it is
longer than the computed backoff.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar

from agent_core.ai.errors import AIError, ContextOverflowError
from agent_core.ai.types import RetryPolicy

__all__ = ["DEFAULT_RETRY_POLICY", "RetryExecutor"]

T = TypeVar("T")

Sleep = Callable[[float], Awaitable[None]]
"""Suspends the caller for the given number of seconds."""

DEFAULT_RETRY_POLICY = RetryPolicy()
"""Policy used when neither the provider nor the call specifies one."""


@dataclass(frozen=True)
class RetryDecision:
    """Outcome of evaluating one failed attempt.

    Attributes:
        delay: Seconds to wait before the next attempt; ``None`` means the
            error must be raised to the caller.
        next_attempt: Index of the next attempt, ``0`` based.
    """

    delay: float | None
    next_attempt: int


class RetryExecutor:
    """Applies a :class:`~agent_core.ai.types.RetryPolicy` to failures.

    Dependencies are injectable so tests can run without sleeping or
    randomness.

    Args:
        policy: The policy to apply.
        sleep: Awaitable used to wait between attempts.
        random_fn: Returns a uniform float in ``[0, 1)`` for jitter.
        now: Monotonic clock used for deadline checks.
    """

    def __init__(
        self,
        policy: RetryPolicy,
        *,
        sleep: Sleep = asyncio.sleep,
        random_fn: Callable[[], float] = random.random,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        self.policy = policy
        self._sleep = sleep
        self._random = random_fn
        self._now = now

    def is_retryable(self, error: AIError) -> bool:
        """Whether the policy allows retrying after ``error``.

        Context overflow requires a different input. Other HTTP errors
        follow the configured statuses, then non-HTTP errors use their flag.
        """
        if isinstance(error, ContextOverflowError):
            return False
        if error.status_code is not None:
            return error.status_code in self.policy.retryable_status
        return error.retryable

    def decide(
        self, attempt: int, error: AIError, *, deadline: float | None = None
    ) -> RetryDecision:
        """Decide what to do after ``attempt`` (0 based) failed with ``error``.

        Args:
            attempt: Index of the attempt that just failed.
            error: The failure to evaluate.
            deadline: Monotonic time by which the whole call must finish.

        Returns:
            The wait before the next attempt, or ``None`` to give up.
        """
        if attempt >= self.policy.max_retries or not self.is_retryable(error):
            return RetryDecision(None, attempt)
        delay = min(self.policy.max_delay, self.policy.base_delay * (2**attempt))
        if self.policy.jitter:
            delay += delay * self.policy.jitter * self._random()
        if error.retry_after is not None:
            delay = max(delay, error.retry_after)
        if deadline is not None and self._now() + delay >= deadline:
            return RetryDecision(None, attempt)
        return RetryDecision(delay, attempt + 1)

    async def run(
        self,
        operation: Callable[[int], Awaitable[T]],
        *,
        can_retry: Callable[[], bool] | None = None,
        deadline: float | None = None,
    ) -> T:
        """Run ``operation`` until it succeeds or the policy gives up.

        Args:
            operation: Performs one attempt. It receives the 0 based attempt
                index and raises :class:`~agent_core.ai.errors.AIError` on
                failure.
            can_retry: Consulted after a failure; returning ``False`` stops
                the loop even when the error is retryable.
            deadline: Monotonic time by which the whole call must finish.

        Returns:
            The result of the first successful attempt.

        Raises:
            AIError: The last error. Its ``retryable`` flag is cleared when
                the policy would never retry it.
        """
        attempt = 0
        while True:
            try:
                return await operation(attempt)
            except AIError as error:
                decision = self.decide(attempt, error, deadline=deadline)
                if decision.delay is None or (
                    can_retry is not None and not can_retry()
                ):
                    if not self.is_retryable(error):
                        error.retryable = False
                    raise
                attempt = decision.next_attempt
                await self._sleep(decision.delay)

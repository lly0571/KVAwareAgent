"""System One structured decision adapter.

Talks to the ``/systemone`` endpoint through :class:`HttpTransport`. The
provider is duck-typed: it must expose a ``transport``, a default
:class:`RetryPolicy` and a default timeout.

Question ids keep their insertion order in the request. A 4xx validation
refusal is re-raised as :class:`ServiceRefusalError` and never interpreted
as a negative answer; 5xx, 429 and transport errors keep their retryable
semantics inside the transport.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Any, Protocol, cast

from agent_core.ai.errors import (
    APIStatusError,
    ConfigError,
    ProtocolError,
    ServiceRefusalError,
)
from agent_core.ai.models import DecisionModelConfig, ModelEntry
from agent_core.ai.providers.typesafe import SYSTEM_ONE_PATH
from agent_core.ai.registry import API_REGISTRY, APISpec, Provider
from agent_core.ai.transport.http import HttpTransport
from agent_core.ai.types import (
    Answer,
    BoolAnswer,
    BoolQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    ChoiceValue,
    DecisionResult,
    Question,
    RequestOptions,
    RetryPolicy,
    ScoreAnswer,
    ScoreQuestion,
)
from agent_core.ai.utils.extra_body import resolve_extra_body
from agent_core.ai.utils.usage import usage_from_details

__all__ = ["TypesafeSystemOneAdapter"]

_PROTOCOL_TYPE = {"choice": "choice", "bool": "noul", "score": "score"}
"""Public question type to the protocol type the server accepts."""

_SUM_TOLERANCE = 1e-3
_SCORE_TOLERANCE = 1e-6


class _DecisionProvider(Protocol):
    """Duck-typed view of a System One provider.

    Attributes:
        transport: Shared HTTP client used for every request.
        retry: Default retry policy for calls that do not override it.
        timeout: Default total request timeout in seconds.
    """

    transport: HttpTransport
    retry: RetryPolicy
    timeout: float


def _sent_key(key: ChoiceValue) -> str:
    """Return the JSON-safe form of a choice option key.

    Bool keys are sent as ``"true"``/``"false"`` because JSON object keys
    are always strings.
    """
    if isinstance(key, bool):
        return "true" if key else "false"
    return str(key)


def _build_spec(question: Question) -> dict[str, Any]:
    """Build the server-side spec for one question.

    Args:
        question: The question to translate.

    Returns:
        A mapping with ``type``, ``instructions`` and ``criteria`` shaped
        per protocol type.

    Raises:
        ConfigError: If the question carries criteria the server rejects.
    """
    if isinstance(question, ChoiceQuestion):
        criteria = {
            _sent_key(key): description
            for key, description in question.criteria.items()
        }
        return {
            "type": "choice",
            "instructions": question.instructions,
            "criteria": criteria,
        }
    if isinstance(question, BoolQuestion):
        unknown = set(question.criteria) - {"true", "false"}
        if unknown:
            raise ConfigError(
                f"BoolQuestion criteria keys must be 'true' or 'false', "
                f"got {sorted(unknown)!r}"
            )
        return {
            "type": "noul",
            "instructions": question.instructions,
            "criteria": dict(question.criteria),
        }
    if isinstance(question, ScoreQuestion):
        return {
            "type": "score",
            "instructions": question.instructions,
            "criteria": list(question.criteria),
        }
    raise ConfigError(f"Unsupported question type {type(question).__name__}")


def _check_distribution(probabilities: Mapping[Any, float], where: str) -> None:
    """Validate probability values and their sum.

    Args:
        probabilities: The distribution to check.
        where: Question id used in error messages.

    Raises:
        ProtocolError: If a value is not finite, outside ``[0, 1]``, or the
            distribution does not sum to 1 within tolerance.
    """
    total = 0.0
    for key, value in probabilities.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
        ):
            raise ProtocolError(
                f"Question '{where}': probability {value!r} for option {key!r} "
                f"is not a finite number in [0, 1]"
            )
        total += float(value)
    if abs(total - 1.0) > _SUM_TOLERANCE:
        raise ProtocolError(
            f"Question '{where}': probabilities sum to {total}, expected 1 "
            f"within {_SUM_TOLERANCE}"
        )


def _check_confidence(confidence: Any, where: str) -> float:
    """Validate a confidence value and return it as float.

    Args:
        confidence: The reported confidence.
        where: Question id used in error messages.

    Returns:
        The confidence as ``float``.

    Raises:
        ProtocolError: If the value is not finite or outside ``[0, 1]``.
    """
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, int | float)
        or not math.isfinite(confidence)
        or not 0.0 <= confidence <= 1.0
    ):
        raise ProtocolError(
            f"Question '{where}': confidence {confidence!r} is not a finite "
            f"number in [0, 1]"
        )
    return float(confidence)


class TypesafeSystemOneAdapter:
    """Asks typed questions about one state through System One."""

    async def decide(
        self,
        provider: Provider,
        entry: ModelEntry,
        state: str | Mapping[str, object],
        questions: Mapping[str, Question],
        options: RequestOptions | None,
        instructions: str | None = None,
    ) -> DecisionResult:
        """Answer every question about ``state`` in a single request.

        Args:
            provider: System One provider instance.
            entry: The resolved model configuration.
            state: Text or JSON object the questions are about.
            questions: Questions keyed by unique, non-empty ids.
            options: Per-call overrides, may be ``None``.
            instructions: Request-level instructions; ``None`` uses the
                model default.

        Returns:
            Exactly one typed answer per question id.

        Raises:
            ConfigError: If the questions are invalid or instructions are
                requested from a model that does not accept them.
            ServiceRefusalError: If the server refused the request (4xx).
            ProtocolError: If the response is malformed or inconsistent.
        """
        config = cast(DecisionModelConfig, entry.config)
        svc = cast(_DecisionProvider, provider)
        if not questions:
            raise ConfigError("At least one question is required")
        for qid in questions:
            if not isinstance(qid, str) or not qid:
                raise ConfigError(
                    f"Question ids must be non-empty strings, got {qid!r}"
                )

        effective = instructions if instructions is not None else config.instructions
        if effective and not config.supports_instructions:
            raise ConfigError(
                "The model reads a fixed prompt and takes no instructions, "
                "but instructions were requested"
            )

        specs: dict[str, Any] = {}
        for qid, question in questions.items():
            specs[qid] = _build_spec(question)

        body: dict[str, Any] = {
            "model": config.model,
            "state": state,
            "questions": specs,
        }
        if effective:
            body["instructions"] = effective
        if options is not None and options.request_id:
            body["request_id"] = options.request_id
        body.update(
            resolve_extra_body(
                config, options, managed=body, reserved=("instructions", "request_id")
            )
        )

        policy = (
            options.retry
            if options is not None and options.retry is not None
            else svc.retry
        )
        start = time.monotonic()
        try:
            data = await svc.transport.request_json(
                "POST",
                SYSTEM_ONE_PATH,
                json_body=body,
                options=options,
                policy=policy,
                default_timeout=svc.timeout,
            )
        except APIStatusError as exc:
            raise ServiceRefusalError(
                exc.message,
                status_code=exc.status_code,
                request_id=exc.request_id,
                retry_after=exc.retry_after,
                cause=exc.cause,
            ) from exc
        duration_ms = (time.monotonic() - start) * 1000.0
        return self._parse(data, questions, duration_ms)

    def _parse(
        self, data: Any, questions: Mapping[str, Question], duration_ms: float
    ) -> DecisionResult:
        """Validate one decision response and build the result.

        Args:
            data: Parsed JSON body.
            questions: The questions that were asked.
            duration_ms: Wall-clock milliseconds of the call.

        Returns:
            The decision result with typed answers.

        Raises:
            ProtocolError: If an answer is missing or inconsistent.
        """
        if not isinstance(data, Mapping):
            raise ProtocolError("Decision response must be a JSON object")
        raw_answers = data.get("answers")
        if not isinstance(raw_answers, Mapping):
            raise ProtocolError("Decision response is missing an 'answers' mapping")

        answers: dict[str, Answer] = {}
        for qid, question in questions.items():
            if qid not in raw_answers:
                raise ProtocolError(f"missing answer for question '{qid}'")
            answers[qid] = self._parse_answer(raw_answers[qid], qid, question)

        usage_raw = data.get("usage")
        usage = usage_from_details(
            input_tokens=(
                usage_raw.get("input_tokens")
                if isinstance(usage_raw, Mapping)
                else None
            ),
            output_tokens=(
                usage_raw.get("output_tokens")
                if isinstance(usage_raw, Mapping)
                else None
            ),
            duration_ms=duration_ms,
        )
        diagnostics = data.get("diagnostics")
        model = data.get("model")
        request_id = data.get("id")
        return DecisionResult(
            answers=answers,
            usage=usage,
            model=model if isinstance(model, str) else None,
            request_id=request_id if isinstance(request_id, str) else None,
            diagnostics=diagnostics if isinstance(diagnostics, Mapping) else None,
        )

    def _parse_answer(self, raw: Any, qid: str, question: Question) -> Answer:
        """Validate and convert one answer.

        Args:
            raw: The raw answer object from the response.
            qid: The question id, used in error messages.
            question: The question that was asked.

        Returns:
            The typed answer.

        Raises:
            ProtocolError: If the answer is malformed or inconsistent with
                the question.
        """
        if not isinstance(raw, Mapping):
            raise ProtocolError(f"Question '{qid}': answer is not an object: {raw!r}")
        expected_type = _PROTOCOL_TYPE[question.type]
        if raw.get("type") != expected_type:
            raise ProtocolError(
                f"Question '{qid}': answer type {raw.get('type')!r} does not "
                f"match the question type {expected_type!r}"
            )
        confidence = _check_confidence(raw.get("confidence"), qid)

        if isinstance(question, ChoiceQuestion):
            return self._parse_choice(raw, qid, question, confidence)
        if isinstance(question, BoolQuestion):
            return self._parse_bool(raw, qid, confidence)
        return self._parse_score(raw, qid, question, confidence)

    def _parse_choice(
        self,
        raw: Mapping[Any, Any],
        qid: str,
        question: ChoiceQuestion,
        confidence: float,
    ) -> ChoiceAnswer:
        """Validate a choice answer and map option keys back.

        Raises:
            ProtocolError: If the choice or distribution is inconsistent.
        """
        sent_to_original: dict[str, ChoiceValue] = {
            _sent_key(key): key for key in question.criteria
        }
        sent_keys = set(sent_to_original)
        raw_probs = raw.get("probabilities")
        if not isinstance(raw_probs, Mapping):
            raise ProtocolError(
                f"Question '{qid}': choice answer is missing 'probabilities'"
            )
        if set(raw_probs) != sent_keys:
            raise ProtocolError(
                f"Question '{qid}': probability keys {sorted(map(str, raw_probs))} "
                f"do not match the options {sorted(sent_keys)}"
            )
        _check_distribution(raw_probs, qid)
        probabilities = {
            sent_to_original[key]: float(value) for key, value in raw_probs.items()
        }
        choice = raw.get("choice")
        if not isinstance(choice, str) or choice not in sent_keys:
            raise ProtocolError(
                f"Question '{qid}': choice {choice!r} is not one of the options "
                f"{sorted(sent_keys)}"
            )
        return ChoiceAnswer(
            choice=sent_to_original[choice],
            probabilities=probabilities,
            confidence=confidence,
        )

    def _parse_bool(
        self, raw: Mapping[Any, Any], qid: str, confidence: float
    ) -> BoolAnswer:
        """Validate a noul (bool) answer.

        Raises:
            ProtocolError: If the probability or distribution is invalid.
        """
        probability = raw.get("noul")
        if (
            isinstance(probability, bool)
            or not isinstance(probability, int | float)
            or not math.isfinite(probability)
            or not 0.0 <= probability <= 1.0
        ):
            raise ProtocolError(
                f"Question '{qid}': noul value {probability!r} is not a finite "
                f"number in [0, 1]"
            )
        raw_probs = raw.get("probabilities")
        if not isinstance(raw_probs, Mapping):
            raise ProtocolError(
                f"Question '{qid}': bool answer is missing 'probabilities'"
            )
        _check_distribution(raw_probs, qid)
        return BoolAnswer(probability=float(probability), confidence=confidence)

    def _parse_score(
        self,
        raw: Mapping[Any, Any],
        qid: str,
        question: ScoreQuestion,
        confidence: float,
    ) -> ScoreAnswer:
        """Validate a score answer against the ordered levels.

        Raises:
            ProtocolError: If the score, distribution or legend is invalid.
        """
        levels = len(question.criteria)
        raw_probs = raw.get("probabilities")
        if not isinstance(raw_probs, Mapping):
            raise ProtocolError(
                f"Question '{qid}': score answer is missing 'probabilities'"
            )
        try:
            probs = {int(key): float(value) for key, value in raw_probs.items()}
        except (TypeError, ValueError):
            raise ProtocolError(
                f"Question '{qid}': score probability keys must be level indices"
            ) from None
        if set(probs) != set(range(levels)):
            raise ProtocolError(
                f"Question '{qid}': score probability keys {sorted(probs)} are not "
                f"exactly {list(range(levels))}"
            )
        _check_distribution(probs, qid)
        raw_legend = raw.get("legend")
        if not isinstance(raw_legend, Mapping):
            raise ProtocolError(f"Question '{qid}': score answer is missing 'legend'")
        try:
            legend = {int(key): str(value) for key, value in raw_legend.items()}
        except (TypeError, ValueError):
            raise ProtocolError(
                f"Question '{qid}': score legend keys must be level indices"
            ) from None
        if set(legend) != set(range(levels)):
            raise ProtocolError(
                f"Question '{qid}': score legend keys {sorted(legend)} are not "
                f"exactly {list(range(levels))}"
            )
        score = raw.get("score")
        if (
            isinstance(score, bool)
            or not isinstance(score, int | float)
            or not math.isfinite(score)
            or not -_SCORE_TOLERANCE <= score <= levels - 1 + _SCORE_TOLERANCE
        ):
            raise ProtocolError(
                f"Question '{qid}': score {score!r} is not within [0, {levels - 1}]"
            )
        return ScoreAnswer(
            score=float(score),
            probabilities=probs,
            legend=legend,
            confidence=confidence,
        )


API_REGISTRY.register(
    APISpec(
        id="typesafe-system-one",
        capability="decision",
        config_cls=DecisionModelConfig,
        adapter=TypesafeSystemOneAdapter(),
    )
)

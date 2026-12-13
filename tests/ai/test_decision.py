import json

import httpx
import pytest

from agent_core.ai.api.typesafe_system_one import TypesafeSystemOneAdapter
from agent_core.ai.errors import (
    ConfigError,
    ProtocolError,
    ServiceRefusalError,
)
from agent_core.ai.models import DecisionModelConfig, ModelEntry, ModelRef
from agent_core.ai.providers.typesafe import TypesafeProvider
from agent_core.ai.transport.http import HttpTransport
from agent_core.ai.types import (
    BoolAnswer,
    BoolQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    RequestOptions,
    RetryPolicy,
    ScoreAnswer,
    ScoreQuestion,
)


def make_provider(
    handler, *, sleeps=None, retry=None, timeout=10.0
) -> TypesafeProvider:
    async def fake_sleep(delay: float) -> None:
        if sleeps is not None:
            sleeps.append(delay)

    transport = HttpTransport(
        base_url="http://test/v1",
        client=httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://test/v1"
        ),
        sleep=fake_sleep,
    )
    return TypesafeProvider(
        transport=transport,
        retry=retry or RetryPolicy(max_retries=0, base_delay=0.01),
        timeout=timeout,
    )


def make_entry(**overrides) -> ModelEntry:
    config = DecisionModelConfig(
        model="elephant-1-w4a16", api="typesafe-system-one", **overrides
    )
    return ModelEntry(
        ref=ModelRef("p", "m"),
        provider_type="typesafe",
        config=config,
        capability="decision",
    )


def decision_body(
    answers, *, model="elephant-1-w4a16", req_id="decision-1", usage=None
):
    return {
        "id": req_id,
        "object": "structured_decision",
        "model": model,
        "answers": answers,
        "usage": (
            usage if usage is not None else {"input_tokens": 129, "output_tokens": 1}
        ),
        "diagnostics": None,
        "joint": None,
    }


CHOICE_ANSWER = {
    "type": "choice",
    "choice": "conflict",
    "probabilities": {"support": 0.0007, "conflict": 0.998, "unknown": 0.0012},
    "confidence": 0.93,
}

NOUL_ANSWER = {
    "type": "noul",
    "noul": 0.9196,
    "probabilities": {"yes": 0.9196, "no": 0.0804},
    "confidence": 0.43,
}

SCORE_ANSWER = {
    "type": "score",
    "score": 1.836,
    "legend": {"0": "无关", "1": "部分相关", "2": "高度相关"},
    "probabilities": {"0": 0.035, "1": 0.095, "2": 0.870},
    "confidence": 0.38,
}

SCORE2_ANSWER = {
    "type": "score",
    "score": 0.836,
    "legend": {"0": "low", "1": "high"},
    "probabilities": {"0": 0.1, "1": 0.9},
    "confidence": 0.38,
}


def choice_question():
    return ChoiceQuestion(
        instructions="Which stance does the reply take?",
        criteria={"support": "agrees", "conflict": "disagrees", "unknown": "unclear"},
    )


async def test_decision_extra_body_merged_and_guarded():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=decision_body({"q1": CHOICE_ANSWER}))

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    state = {"text": "original"}
    questions = {"q1": choice_question()}
    entry = make_entry(extra_body={"diagnostics": True}, supports_instructions=False)
    await adapter.decide(
        provider, entry, state, questions, RequestOptions(extra_body={"seed": 0})
    )
    assert bodies[0]["diagnostics"] is True and bodies[0]["seed"] == 0
    for key in ("state", "questions", "instructions"):
        with pytest.raises(ConfigError, match=key):
            await adapter.decide(
                provider,
                entry,
                state,
                questions,
                RequestOptions(extra_body={key: {"added": 1}}),
            )
    assert state == {"text": "original"} and len(bodies) == 1


async def test_choice_question_body_and_answer():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=decision_body({"q1": CHOICE_ANSWER}))

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    result = await adapter.decide(
        provider,
        make_entry(),
        {"text": "the reply disagrees"},
        {"q1": choice_question()},
        None,
    )

    body = requests[0]
    assert body["model"] == "elephant-1-w4a16"
    assert body["state"] == {"text": "the reply disagrees"}
    assert body["questions"] == {
        "q1": {
            "type": "choice",
            "instructions": "Which stance does the reply take?",
            "criteria": {
                "support": "agrees",
                "conflict": "disagrees",
                "unknown": "unclear",
            },
        }
    }
    answer = result.answers["q1"]
    assert isinstance(answer, ChoiceAnswer)
    assert answer.choice == "conflict"
    assert answer.probabilities == {
        "support": 0.0007,
        "conflict": 0.998,
        "unknown": 0.0012,
    }
    assert answer.confidence == 0.93
    assert result.usage.input_tokens == 129
    assert result.usage.output_tokens == 1
    assert result.request_id == "decision-1"


async def test_bool_question_without_criteria_sends_empty_object():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=decision_body({"q1": NOUL_ANSWER}))

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    result = await adapter.decide(
        provider,
        make_entry(),
        "state text",
        {"q1": BoolQuestion(instructions="Is the claim true?")},
        None,
    )

    assert requests[0]["questions"]["q1"] == {
        "type": "noul",
        "instructions": "Is the claim true?",
        "criteria": {},
    }
    answer = result.answers["q1"]
    assert isinstance(answer, BoolAnswer)
    assert answer.probability == 0.9196
    assert answer.confidence == 0.43


async def test_bool_question_with_criteria_sends_true_false_keys():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=decision_body({"q1": NOUL_ANSWER}))

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    await adapter.decide(
        provider,
        make_entry(),
        "state text",
        {
            "q1": BoolQuestion(
                instructions="Is the claim true?",
                criteria={"true": "the claim holds", "false": "the claim fails"},
            )
        },
        None,
    )

    assert requests[0]["questions"]["q1"]["criteria"] == {
        "true": "the claim holds",
        "false": "the claim fails",
    }


async def test_score_question_body_and_answer():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=decision_body({"q1": SCORE_ANSWER}))

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    result = await adapter.decide(
        provider,
        make_entry(),
        "state text",
        {
            "q1": ScoreQuestion(
                instructions="Rate relevance", criteria=["无关", "部分相关", "高度相关"]
            )
        },
        None,
    )

    assert requests[0]["questions"]["q1"] == {
        "type": "score",
        "instructions": "Rate relevance",
        "criteria": ["无关", "部分相关", "高度相关"],
    }
    answer = result.answers["q1"]
    assert isinstance(answer, ScoreAnswer)
    assert answer.score == 1.836
    assert answer.probabilities == {0: 0.035, 1: 0.095, 2: 0.870}
    assert answer.legend == {0: "无关", 1: "部分相关", 2: "高度相关"}
    assert answer.confidence == 0.38
    assert answer.argmax == 2


async def test_mixed_request_preserves_question_order():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json=decision_body(
                {"c": CHOICE_ANSWER, "b": NOUL_ANSWER, "s": SCORE2_ANSWER}
            ),
        )

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    result = await adapter.decide(
        provider,
        make_entry(),
        "state text",
        {
            "c": choice_question(),
            "b": BoolQuestion(instructions="Is it true?"),
            "s": ScoreQuestion(instructions="Rate", criteria=["low", "high"]),
        },
        None,
    )

    assert list(requests[0]["questions"]) == ["c", "b", "s"]
    assert requests[0]["questions"]["b"]["type"] == "noul"
    assert isinstance(result.answers["c"], ChoiceAnswer)
    assert isinstance(result.answers["b"], BoolAnswer)
    assert isinstance(result.answers["s"], ScoreAnswer)


async def test_per_call_instructions_override_config_instructions():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=decision_body({"q1": NOUL_ANSWER}))

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    entry = make_entry(instructions="config instructions")
    await adapter.decide(
        provider,
        entry,
        "state text",
        {"q1": BoolQuestion(instructions="Is it true?")},
        None,
        instructions="call instructions",
    )
    await adapter.decide(
        provider,
        entry,
        "state text",
        {"q1": BoolQuestion(instructions="Is it true?")},
        None,
    )

    assert requests[0]["instructions"] == "call instructions"
    assert requests[1]["instructions"] == "config instructions"


async def test_unsupported_instructions_raise_config_error():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=decision_body({"q1": NOUL_ANSWER}))

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    entry = make_entry(supports_instructions=False)
    with pytest.raises(ConfigError, match="instructions"):
        await adapter.decide(
            provider,
            entry,
            "state text",
            {"q1": BoolQuestion(instructions="Is it true?")},
            None,
            instructions="call instructions",
        )
    assert len(requests) == 0


async def test_request_id_sent_and_response_id_returned():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200, json=decision_body({"q1": NOUL_ANSWER}, req_id="decision-req-42")
        )

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    result = await adapter.decide(
        provider,
        make_entry(),
        "state text",
        {"q1": BoolQuestion(instructions="Is it true?")},
        RequestOptions(request_id="req-42"),
    )

    assert requests[0]["request_id"] == "req-42"
    assert result.request_id == "decision-req-42"


async def test_missing_answer_raises_protocol_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=decision_body({"q1": NOUL_ANSWER}))

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    with pytest.raises(ProtocolError, match="missing answer for question 'q2'"):
        await adapter.decide(
            provider,
            make_entry(),
            "state text",
            {
                "q1": BoolQuestion(instructions="first?"),
                "q2": BoolQuestion(instructions="second?"),
            },
            None,
        )


async def test_wrong_answer_type_raises_protocol_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=decision_body({"q1": NOUL_ANSWER}))

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    with pytest.raises(ProtocolError, match="does not match"):
        await adapter.decide(
            provider,
            make_entry(),
            "state text",
            {"q1": choice_question()},
            None,
        )


async def test_probability_out_of_range_raises_protocol_error():
    answer = dict(
        CHOICE_ANSWER,
        probabilities={"support": 1.5, "conflict": 0.998, "unknown": 0.0012},
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=decision_body({"q1": answer}))

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    with pytest.raises(ProtocolError, match=r"finite number in \[0, 1\]"):
        await adapter.decide(
            provider, make_entry(), "state text", {"q1": choice_question()}, None
        )


async def test_distribution_not_summing_to_one_raises_protocol_error():
    answer = dict(
        CHOICE_ANSWER, probabilities={"support": 0.2, "conflict": 0.3, "unknown": 0.1}
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=decision_body({"q1": answer}))

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    with pytest.raises(ProtocolError, match="sum to"):
        await adapter.decide(
            provider, make_entry(), "state text", {"q1": choice_question()}, None
        )


async def test_refusal_400_raises_service_refusal_error():
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "unknown question type 'predicate'; "
                    "supported: ['choice', 'noul', 'score']"
                }
            },
        )

    provider = make_provider(handler, retry=RetryPolicy(max_retries=3, base_delay=0.01))
    adapter = TypesafeSystemOneAdapter()
    with pytest.raises(ServiceRefusalError) as exc_info:
        await adapter.decide(
            provider,
            make_entry(),
            "state text",
            {"q1": BoolQuestion(instructions="Is it true?")},
            None,
        )

    error = exc_info.value
    assert len(attempts) == 1
    assert error.retryable is False
    assert error.status_code == 400
    assert "unknown question type 'predicate'" in error.message


async def test_5xx_retried_then_success():
    attempts = []
    sleeps = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(
                503, json={"error": {"message": "temporarily unavailable"}}
            )
        return httpx.Response(200, json=decision_body({"q1": NOUL_ANSWER}))

    provider = make_provider(
        handler,
        sleeps=sleeps,
        retry=RetryPolicy(max_retries=2, base_delay=0.01, jitter=0.0),
    )
    adapter = TypesafeSystemOneAdapter()
    result = await adapter.decide(
        provider,
        make_entry(),
        "state text",
        {"q1": BoolQuestion(instructions="Is it true?")},
        None,
    )

    assert len(attempts) == 2
    assert len(sleeps) == 1
    assert isinstance(result.answers["q1"], BoolAnswer)


def test_bool_question_bad_criteria_keys_raise_value_error():
    with pytest.raises(ValueError, match="true"):
        BoolQuestion(instructions="Is it true?", criteria={"maybe": "huh"})


async def test_empty_questions_raise_config_error():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=decision_body({}))

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    with pytest.raises(ConfigError):
        await adapter.decide(provider, make_entry(), "state text", {}, None)
    assert len(requests) == 0


async def test_bool_choice_keys_sent_as_strings_and_mapped_back():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        answer = dict(
            CHOICE_ANSWER, choice="true", probabilities={"true": 0.998, "no": 0.002}
        )
        return httpx.Response(200, json=decision_body({"q1": answer}))

    provider = make_provider(handler)
    adapter = TypesafeSystemOneAdapter()
    result = await adapter.decide(
        provider,
        make_entry(),
        "state text",
        {
            "q1": ChoiceQuestion(
                instructions="Pick",
                criteria={True: "yes", "no": "no"},  # type: ignore[dict-item]
            )
        },
        None,
    )

    assert requests[0]["questions"]["q1"]["criteria"] == {"true": "yes", "no": "no"}
    answer = result.answers["q1"]
    assert isinstance(answer, ChoiceAnswer)
    assert answer.choice is True
    assert answer.probabilities == {True: 0.998, "no": 0.002}

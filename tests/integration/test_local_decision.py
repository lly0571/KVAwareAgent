"""Real-service acceptance for the System One structured decision adapter.

Target: ``elephant-1-w4a16`` at ``http://localhost:8000/v1/systemone``.

Protocol correctness (typed answers, valid distributions, one answer per
question) is asserted. Classification quality is recorded in the test
output but only loosely asserted, because the model may legitimately be
uncertain on borderline material.
"""

from __future__ import annotations

import pytest

from agent_core.ai import (
    BoolAnswer,
    BoolQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    ModelRef,
    ScoreAnswer,
    ScoreQuestion,
)

pytestmark = pytest.mark.integration

DECISION = ModelRef("local-decision", "elephant")

RELATION = ChoiceQuestion(
    instructions="判断证据与说法的关系。",
    criteria={
        "support": "证据支持说法",
        "conflict": "证据与说法矛盾",
        "unknown": "证据不足，无法判断",
    },
)


def _distribution(answer) -> dict:
    if isinstance(answer, BoolAnswer):
        return {"true": answer.probability, "false": 1 - answer.probability}
    return dict(answer.probabilities)


@pytest.mark.asyncio
async def test_choice_question(client, require):
    require("decision")
    state = {"claim": "会议将于周五举行", "evidence": "主办方公告称会议改至周六。"}
    result = await client.decide(DECISION, state, {"relation": RELATION})
    answer = result.answers["relation"]
    assert isinstance(answer, ChoiceAnswer)
    assert answer.choice in {"support", "conflict", "unknown"}
    assert set(answer.probabilities) == {"support", "conflict", "unknown"}
    assert abs(sum(answer.probabilities.values()) - 1) < 1e-3
    assert 0 <= answer.confidence <= 1
    assert answer.choice == max(
        answer.probabilities, key=lambda k: answer.probabilities[k]
    )
    print(
        f"\nchoice: {answer.choice} p={dict(answer.probabilities)} conf={answer.confidence:.3f}"
    )
    assert answer.choice == "conflict", answer
    assert answer.probabilities["conflict"] > 0.5


@pytest.mark.asyncio
async def test_bool_question(client, require):
    require("decision")
    state = {"claim": "天空是蓝色的", "evidence": "晴朗天气下，天空呈现蓝色。"}
    result = await client.decide(
        DECISION,
        state,
        {"holds": BoolQuestion(instructions="陈述是否为真？")},
    )
    answer = result.answers["holds"]
    assert isinstance(answer, BoolAnswer)
    assert 0 <= answer.probability <= 1 and 0 <= answer.confidence <= 1
    print(f"\nbool: P(true)={answer.probability:.3f} conf={answer.confidence:.3f}")
    assert answer.probability > 0.5


@pytest.mark.asyncio
async def test_score_question(client, require):
    require("decision")
    state = {
        "query": "台风降雨影响",
        "evidence": "中央气象台预计台风将带来强降雨，沿海地区需防范。",
    }
    result = await client.decide(
        DECISION,
        state,
        {
            "relevance": ScoreQuestion(
                instructions="证据与查询的相关程度。",
                criteria=["无关", "略有相关", "基本相关", "高度相关"],
            )
        },
    )
    answer = result.answers["relevance"]
    assert isinstance(answer, ScoreAnswer)
    assert set(answer.probabilities) == {0, 1, 2, 3}
    assert set(answer.legend) == {0, 1, 2, 3}
    assert abs(sum(answer.probabilities.values()) - 1) < 1e-3
    assert 0 <= answer.score <= 3
    print(
        f"\nscore: {answer.score:.3f} argmax={answer.argmax} legend={answer.legend[answer.argmax]}"
    )
    assert answer.argmax >= 2, answer


@pytest.mark.asyncio
async def test_mixed_request_three_materials(client, require):
    """One request with choice + bool + score over three kinds of material."""
    require("decision")
    questions = {
        "relation": RELATION,
        "sufficient": BoolQuestion(
            instructions="证据是否足以判断说法真假？",
            criteria={"true": "足以判断", "false": "不足以判断"},
        ),
        "relevance": ScoreQuestion(
            instructions="证据与说法的相关程度。",
            criteria=["无关", "部分相关", "高度相关"],
        ),
    }
    materials = {
        "support": {
            "claim": "国家新版医保药品目录在泰州实施",
            "evidence": "泰州多家医院按新版医保药品目录调整了药品价格，目录已在当地实施。",
        },
        "conflict": {
            "claim": "会议将于周五举行",
            "evidence": "主办方公告称会议改至周六。",
        },
        "insufficient": {
            "claim": "明年该地区GDP将增长6%",
            "evidence": "天空晴朗，适合出行。",
        },
    }
    results = {}
    for name, state in materials.items():
        result = await client.decide(DECISION, state, questions)
        assert set(result.answers) == set(questions)
        relation = result.answers["relation"]
        sufficient = result.answers["sufficient"]
        relevance = result.answers["relevance"]
        assert isinstance(relation, ChoiceAnswer)
        assert isinstance(sufficient, BoolAnswer)
        assert isinstance(relevance, ScoreAnswer)
        for answer in result.answers.values():
            assert abs(sum(_distribution(answer).values()) - 1) < 1e-3
        results[name] = result
        print(
            f"\n{name}: relation={relation.choice} ({relation.probabilities[relation.choice]:.3f})"
            f" sufficient={sufficient.probability:.3f}"
            f" relevance={relevance.score:.2f} ({relevance.legend[relevance.argmax]})"
            f" diagnostics={dict(result.diagnostics or {})}"
        )
    assert results["support"].answers["relation"].choice == "support"
    assert results["conflict"].answers["relation"].choice == "conflict"
    assert results["insufficient"].answers["relation"].choice == "unknown"
    assert results["insufficient"].answers["sufficient"].probability < 0.5
    assert (
        results["support"].answers["relevance"].score
        > results["insufficient"].answers["relevance"].score
    )


@pytest.mark.asyncio
async def test_instructions_rejected_before_request(client, require):
    require("decision")
    import pytest

    from agent_core.ai import ConfigError

    with pytest.raises(ConfigError, match="instructions"):
        await client.decide(
            DECISION,
            {"claim": "x"},
            {"q": BoolQuestion(instructions="?")},
            instructions="你是一个核查员",
        )

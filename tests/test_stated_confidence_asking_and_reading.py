import json

import pytest
from fakes import QUESTIONS, URGENCY

from inspect_proba.methods.stated_confidence.asking import confidence_prompt, confidence_schema
from inspect_proba.methods.stated_confidence.reading import (
    answers_with_confidences,
    confidences_from_reply,
)


def test_the_follow_up_asks_for_one_probability_per_question_in_valid_json():
    prompt = confidence_prompt(QUESTIONS)
    assert prompt.startswith("For each of your answers above, give your probability")
    shape = prompt.split("in exactly this shape:\n")[1].split("\n")[0]
    assert json.loads(shape) == {
        "reasoning": "<one or two sentences>",
        "verdict": 0.0,
        "numbers": 0.0,
    }
    body = confidence_schema(QUESTIONS).json_schema.model_dump(exclude_none=True)
    assert body["required"] == ["reasoning", "verdict", "numbers"]


def test_confidences_are_clipped_and_must_all_be_numbers():
    reply = json.dumps({"reasoning": "x", "verdict": 1.4, "numbers": 0.3})
    assert confidences_from_reply(reply, QUESTIONS) == {"verdict": 1.0, "numbers": 0.3}
    assert confidences_from_reply(json.dumps({"verdict": 0.9}), QUESTIONS) is None


def test_a_no_with_confidence_becomes_a_probability_of_yes():
    answers = answers_with_confidences(
        {"verdict": "neutral", "numbers": False}, {"verdict": 0.8, "numbers": 0.9}, QUESTIONS
    )
    assert answers["verdict"].model_dump()["choice"] == "neutral"
    assert answers["verdict"].model_dump()["probabilities"] is None
    assert answers["numbers"].model_dump()["probability"] == pytest.approx(0.1)


def test_a_score_keeps_the_chosen_level_and_its_confidence():
    answers = answers_with_confidences({"urgency": "1"}, {"urgency": 0.7}, {"urgency": URGENCY})
    urgency = answers["urgency"]
    assert urgency.model_dump() == {
        "type": "score",
        "score": 1.0,
        "level": 1,
        "confidence": 0.7,
        "probabilities": None,
    }

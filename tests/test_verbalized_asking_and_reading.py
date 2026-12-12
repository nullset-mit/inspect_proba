import json

from fakes import QUESTIONS, STATE, URGENCY

from inspect_proba import YesNoAnswer
from inspect_proba.methods.verbalized.asking import (
    question_block,
    verbalized_prompt,
    verbalized_schema,
)
from inspect_proba.methods.verbalized.reading import answers_from_verbalized_reply
from inspect_proba.reading.answers import choice_answer_from_probabilities


def test_a_score_asks_for_a_probability_for_each_level():
    text = question_block("urgency", URGENCY)
    assert "Give your probability for each level:" in text and "   - 2: Today" in text


def test_the_prompt_shows_tagged_material_a_json_shape_and_the_value_rules():
    prompt = verbalized_prompt(STATE, QUESTIONS, "You will read an article and a headline.")
    assert prompt.startswith("You will read an article and a headline.")
    assert "<article>\nPrices rose 3%.\n</article>" in prompt
    shape = prompt.split("in exactly this shape:\n")[1].split("\n")[0]
    assert json.loads(shape)["reasoning"] == "<one or two sentences>"
    assert "The values in verdict must sum to 1. numbers is a single number from 0 to 1." in prompt


def test_verbalized_replies_become_normalised_answers():
    prompt = verbalized_prompt(STATE, QUESTIONS)
    assert "verdict: How does the article relate to the headline?" in prompt
    reply = json.dumps(
        {
            "verdict": {"support": 2, "neutral": 1, "contradict": 1},
            "numbers": 1.3,
            "reasoning": "x",
        }
    )
    answers = answers_from_verbalized_reply(reply, QUESTIONS)
    assert answers is not None
    assert answers["verdict"] == choice_answer_from_probabilities(
        {"support": 0.5, "neutral": 0.25, "contradict": 0.25}
    )
    assert answers["numbers"] == YesNoAnswer(probability=1.0)


def test_a_verbalized_reply_missing_an_option_is_unreadable():
    reply = json.dumps({"verdict": {"support": 1}, "numbers": 0.5})
    assert answers_from_verbalized_reply(reply, QUESTIONS) is None
    assert answers_from_verbalized_reply("no json here", QUESTIONS) is None


def test_the_schema_requires_every_question_and_nothing_else():
    body = verbalized_schema(QUESTIONS).json_schema.model_dump(exclude_none=True)
    assert body["required"] == ["reasoning", "verdict", "numbers"]
    assert body["additionalProperties"] is False

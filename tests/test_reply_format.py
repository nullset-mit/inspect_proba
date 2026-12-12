"""The prompt and schema every JSON-reply method shares, shown with the
verbalized and plain-answer formats."""

import json

from fakes import QUESTIONS, STATE, URGENCY

from inspect_proba.asking.question_text import question_block
from inspect_proba.asking.reply_format import DEFAULT_FRAMING, reply_prompt, reply_schema
from inspect_proba.methods.sampled.asking import PLAIN_ANSWER
from inspect_proba.methods.verbalized.asking import VERBALIZED


def shape_in(prompt: str) -> dict:
    """The reply shape a prompt asks for, parsed as JSON."""
    return json.loads(prompt.split("in exactly this shape:\n")[1].split("\n")[0])


def test_the_prompt_opens_with_the_framing_and_shows_tagged_material():
    prompt = reply_prompt(STATE, QUESTIONS, VERBALIZED, "You will read an article and a headline.")
    assert prompt.startswith("You will read an article and a headline.")
    assert "<article>\nPrices rose 3%.\n</article>" in prompt
    assert reply_prompt(STATE, QUESTIONS, VERBALIZED, None).startswith(DEFAULT_FRAMING)


def test_each_question_carries_the_methods_request():
    assert "Give your probability for each level:" in question_block(
        "urgency", URGENCY, VERBALIZED.requests["score"]
    )
    prompt = reply_prompt(STATE, QUESTIONS, PLAIN_ANSWER, None)
    assert (
        "verdict: How does the article relate to the headline? Give the option that applies:"
        in prompt
    )
    assert "   - support: The article supports it." in prompt


def test_the_shape_is_valid_json_with_the_reasoning_first():
    verbalized = shape_in(reply_prompt(STATE, QUESTIONS, VERBALIZED, None))
    plain = shape_in(reply_prompt(STATE, QUESTIONS, PLAIN_ANSWER, None))
    assert list(verbalized) == ["reasoning", "verdict", "numbers"]
    assert verbalized["verdict"] == {"support": 0.0, "neutral": 0.0, "contradict": 0.0}
    assert plain == {"reasoning": "<one or two sentences>", "verdict": "support", "numbers": True}


def test_the_rules_follow_the_format():
    assert (
        "For verdict, the values must sum to 1. For numbers, give a single number from 0 to 1."
        in reply_prompt(STATE, QUESTIONS, VERBALIZED, None)
    )
    assert (
        "For verdict, give one of the listed names. For numbers, give true or false."
        in reply_prompt(STATE, QUESTIONS, PLAIN_ANSWER, None)
    )


def test_the_schema_requires_the_reasoning_first_then_every_question():
    for reply in (VERBALIZED, PLAIN_ANSWER):
        body = reply_schema(QUESTIONS, reply).json_schema.model_dump(exclude_none=True)
        assert body["required"] == ["reasoning", "verdict", "numbers"]
        assert body["additionalProperties"] is False
    plain = reply_schema(QUESTIONS, PLAIN_ANSWER).json_schema.model_dump(exclude_none=True)
    assert plain["properties"]["verdict"]["enum"] == ["support", "neutral", "contradict"]

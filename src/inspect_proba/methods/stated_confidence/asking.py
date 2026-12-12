"""Asking for an answer, then for the confidence in it.

The first turn is the plain-answer prompt the sampled method uses
(PLAIN_ANSWER). The second turn, after the model's answers, asks how likely
each answer is to be correct, as JSON: reasoning first, then one probability
per question.
"""

from inspect_ai.model import ResponseSchema

from inspect_proba.asking.questions import Questions
from inspect_proba.asking.reply_format import json_shape, reasoning_first_schema
from inspect_proba.methods.sampled.asking import PLAIN_ANSWER

__all__ = ["PLAIN_ANSWER", "confidence_prompt", "confidence_schema"]

CONFIDENCE_TASK = "For each of your answers above, give your probability that it is correct."
CONFIDENCE_RULE = "Each value is a single number from 0 to 1."


def confidence_prompt(questions: Questions) -> str:
    """The follow-up message asking for a confidence in each answer."""
    shape = json_shape({name: "0.00" for name in questions})
    return f"{CONFIDENCE_TASK}\n\n{shape}\n\n{CONFIDENCE_RULE}"


def confidence_schema(questions: Questions) -> ResponseSchema:
    """The structured-output schema for the confidences, with the reasoning first."""
    return reasoning_first_schema("confidences", {name: {"type": "number"} for name in questions})

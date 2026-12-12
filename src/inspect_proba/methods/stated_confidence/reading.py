"""Reading the stated confidences, and combining them with the answers.

The first turn's plain answers are read as the sampled method reads them.
The second turn gives one probability per question, clipped into [0, 1].
A YesNo answer then becomes a full probability of yes: the confidence for a
yes, one minus it for a no. A Choice or Score answer keeps only the
confidence in its chosen option or level, with no probabilities for the
others, since splitting the rest among them would be a guess.
"""

from typing import Any

from inspect_proba.asking.questions import Question, Questions, YesNo
from inspect_proba.methods.sampled.reading import PlainAnswer, plain_answers_from_reply
from inspect_proba.reading.answers import Answer, YesNoAnswer
from inspect_proba.reading.json_reply import entries_from_reply, is_number
from inspect_proba.reading.option_answers import answer_from_chosen_option
from inspect_proba.reading.probabilities import clipped_to_unit_interval

__all__ = ["answers_with_confidences", "confidences_from_reply", "plain_answers_from_reply"]


def confidence(question: Question, value: Any) -> float | None:
    """A stated confidence, clipped into [0, 1], or None if it isn't a number."""
    return clipped_to_unit_interval(value) if is_number(value) else None


def confidences_from_reply(reply: str, questions: Questions) -> dict[str, float] | None:
    """Each question's stated confidence, or None if any is missing or not a number."""
    return entries_from_reply(reply, questions, confidence)


def answer_with_confidence(question: Question, plain: PlainAnswer, stated: float) -> Answer:
    """One question's answer from the model's answer and its confidence in it."""
    if isinstance(question, YesNo):
        return YesNoAnswer(probability=stated if plain else 1 - stated)
    return answer_from_chosen_option(question, str(plain), stated)


def answers_with_confidences(
    plain: dict[str, PlainAnswer], confidences: dict[str, float], questions: Questions
) -> dict[str, Answer]:
    """Every question's answer, with its stated confidence."""
    return {
        name: answer_with_confidence(question, plain[name], confidences[name])
        for name, question in questions.items()
    }

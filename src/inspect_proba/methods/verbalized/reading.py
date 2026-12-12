"""Reading a verbalized reply: the probabilities the model stated, as answers.

Stated probabilities are taken at face value but tidied up: a Choice's or
Score's are normalised to sum to one, and a YesNo's is clipped into [0, 1].
A reply missing any question, or with a malformed value, gives no answers.
"""

from typing import Any

from inspect_proba.asking.questions import (
    OptionQuestion,
    Question,
    Questions,
    YesNo,
    option_names_of,
)
from inspect_proba.reading.answers import Answer, YesNoAnswer
from inspect_proba.reading.json_reply import is_number, json_object_in
from inspect_proba.reading.option_answers import answer_from_option_probabilities
from inspect_proba.reading.probabilities import clipped_to_unit_interval, normalised


def stated_option_probabilities(question: OptionQuestion, stated: Any) -> Answer | None:
    """A Choice's or Score's answer from the stated object, or None if malformed."""
    if not isinstance(stated, dict) or set(stated) != set(option_names_of(question)):
        return None
    if not all(is_number(value) for value in stated.values()):
        return None
    return answer_from_option_probabilities(question, normalised(stated))


def verbalized_answer(question: Question, stated: Any) -> Answer | None:
    """One question's answer from the value the model stated, or None if malformed."""
    if not isinstance(question, YesNo):
        return stated_option_probabilities(question, stated)
    if not is_number(stated):
        return None
    return YesNoAnswer(probability=clipped_to_unit_interval(stated))


def answers_from_verbalized_reply(reply: str, questions: Questions) -> dict[str, Answer] | None:
    """Every question's answer from a verbalized reply, or None if any is missing or malformed."""
    found = json_object_in(reply)
    if found is None:
        return None
    answers = {}
    for name, question in questions.items():
        answer = verbalized_answer(question, found.get(name))
        if answer is None:
            return None
        answers[name] = answer
    return answers

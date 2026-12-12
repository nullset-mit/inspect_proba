"""Reading a plain-answer reply (see asking/plain_answer.py): one option or
level per Choice or Score and true or false per YesNo. A reply missing any
question, or with an answer that isn't allowed, is unreadable.
"""

from typing import Any

from inspect_proba.asking.questions import Question, Questions, YesNo, option_names_of
from inspect_proba.reading.json_reply import entries_from_reply

# A plain answer: an option or level name for a Choice or Score, True or False for a YesNo.
PlainAnswer = str | bool


def plain_answer(question: Question, value: Any) -> PlainAnswer | None:
    """The value, if it is a possible answer to this question; else None."""
    if isinstance(question, YesNo):
        return value if isinstance(value, bool) else None
    return value if value in option_names_of(question) else None


def plain_answers_from_reply(reply: str, questions: Questions) -> dict[str, PlainAnswer] | None:
    """Every question's plain answer from one reply, or None if any is missing or not allowed."""
    return entries_from_reply(reply, questions, plain_answer)

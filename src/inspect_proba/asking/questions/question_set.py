"""Several named questions asked about the same state.

Questions are kept in a plain dict, name to question, as TypeSafe's API does.
The names identify the answers and become keys in JSON replies, so they must
be simple identifiers.
"""

import re
from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import Field, TypeAdapter

from inspect_proba.asking.questions.choice import Choice
from inspect_proba.asking.questions.score import Score
from inspect_proba.asking.questions.yes_no import YesNo

Question = Annotated[Choice | YesNo | Score, Field(discriminator="type")]
# A read-only mapping, so that a dict of only Choice questions also counts.
Questions = Mapping[str, Question]

# Replies carry the model's reasoning next to the answers.
RESERVED_NAMES = {"reasoning"}
NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_questions_adapter = TypeAdapter(dict[str, Question])


def check_question_names(questions: Questions) -> None:
    """Raise ValueError unless there are questions and every name is usable."""
    if not questions:
        raise ValueError("ask at least one question")
    for name in questions:
        if not NAME_PATTERN.match(name):
            raise ValueError(f"question name {name!r} must be a simple identifier")
        if name in RESERVED_NAMES:
            raise ValueError(f"question name {name!r} is reserved")


def questions_to_json(questions: Questions) -> dict[str, Any]:
    """The questions as plain JSON-ready data, for logs and model handoffs."""
    return _questions_adapter.dump_python(dict(questions), mode="json")


def questions_from_json(data: dict[str, Any]) -> Questions:
    """Questions back from the data `questions_to_json` made."""
    return _questions_adapter.validate_python(data)

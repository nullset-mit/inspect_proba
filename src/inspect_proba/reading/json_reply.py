"""Finding the JSON object in a model's reply, and reading each question's
entry from it.

Servers without structured output often wrap JSON in prose or a code fence,
so the reply is searched for its outermost {...} rather than parsed whole.
"""

import json
import math
import re
from collections.abc import Callable
from typing import Any, TypeVar

from inspect_proba.asking.questions import Question, Questions

Value = TypeVar("Value")


def json_object_in(reply: str) -> dict[str, Any] | None:
    """The JSON object in a reply, or None if there is no valid one."""
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    if match is None:
        return None
    try:
        found = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return found if isinstance(found, dict) else None


def is_number(value: Any) -> bool:
    """Whether a JSON value is a finite number. Booleans don't count (Python treats
    them as numbers), nor do NaN and infinity (Python's JSON reader accepts them)."""
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def entries_from_reply(
    reply: str, questions: Questions, read: Callable[[Question, Any], Value | None]
) -> dict[str, Value] | None:
    """Every question's entry in a JSON reply, each read with `read`; None if the
    reply has no JSON, or any entry is missing or can't be read."""
    found = json_object_in(reply)
    if found is None:
        return None
    entries = {}
    for name, question in questions.items():
        entry = read(question, found.get(name))
        if entry is None:
            return None
        entries[name] = entry
    return entries

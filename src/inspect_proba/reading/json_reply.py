"""Finding the JSON object in a model's reply.

Servers without structured output often wrap JSON in prose or a code fence,
so the reply is searched for its outermost {...} rather than parsed whole.
"""

import json
import re
from typing import Any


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
    """Whether a JSON value is a number (not a boolean, which Python counts as one)."""
    return isinstance(value, int | float) and not isinstance(value, bool)

"""Asking natively: handing the typed questions to a model that answers them
itself, such as Jev.

Inspect talks to every model with chat messages, so the questions travel in
one user message: its text is a readable summary for the log, and its
metadata, under HANDOFF_KEY, holds the state and the questions as data. A
provider that answers natively reads that metadata with `read_handoff`;
a chat model ignores it.
"""

from typing import Any

from inspect_ai.model import ChatMessage, ChatMessageUser

from inspect_proba.asking.questions import Questions, questions_from_json, questions_to_json
from inspect_proba.asking.state import State, render_state

HANDOFF_KEY = "inspect_proba_handoff"


def handoff_message(state: State, questions: Questions) -> ChatMessageUser:
    """The message carrying the state and questions to a native provider."""
    data = {"state": state, "questions": questions_to_json(questions)}
    text = f"{render_state(state)}\n\nTyped questions: {', '.join(questions)}"
    return ChatMessageUser(content=text, metadata={HANDOFF_KEY: data})


def read_handoff(messages: list[ChatMessage]) -> tuple[State, Questions] | None:
    """For a provider: the state and questions handed over, or None if there are none."""
    for message in reversed(messages):
        data: dict[str, Any] | None = (message.metadata or {}).get(HANDOFF_KEY)
        if data is not None:
            return data["state"], questions_from_json(data["questions"])
    return None

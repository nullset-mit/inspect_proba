import asyncio
from types import SimpleNamespace
from typing import ClassVar

import pytest
from fakes import QUESTIONS, RUBRIC, STATE, choice_in, score_in, yes_no_in
from inspect_ai.model import ChatMessageUser, GenerateConfig, get_model

from inspect_proba import AskSettings
from inspect_proba.methods.native import ask_native

typesafe_api = pytest.importorskip("inspect_proba.providers.typesafe_api")


class FakeTypeSafeClient:
    """Stands in for TypeSafe's client: records what it was asked, replies as Jev would."""

    asked: ClassVar[list] = []

    def __init__(self, model):
        self.model = model

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def system_one(self, state, questions):
        FakeTypeSafeClient.asked.append((state, questions))
        return SimpleNamespace(
            model="jev-test",
            choices={
                "verdict": SimpleNamespace(
                    probabilities={"support": 0.05, "neutral": 0.15, "contradict": 0.8}
                )
            },
            nouls={"numbers": SimpleNamespace(noul=0.9)},
            scores={"urgency": SimpleNamespace(probabilities={"0": 0.1, "1": 0.2, "2": 0.7})},
        )


@pytest.fixture
def jev(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "test")
    monkeypatch.setattr(typesafe_api, "AsyncTypeSafeClient", FakeTypeSafeClient)
    FakeTypeSafeClient.asked = []
    return get_model("typesafe/jev-latest")


def test_jev_answers_every_question_type(jev):
    questions = {**QUESTIONS, **RUBRIC}
    answers = asyncio.run(ask_native(jev, STATE, questions, AskSettings()))
    assert choice_in(answers, "verdict").choice == "contradict"
    assert yes_no_in(answers, "numbers").probability == 0.9
    urgency = score_in(answers, "urgency")
    assert urgency.level == 2 and urgency.score == pytest.approx(0.2 + 1.4)
    state, asked = FakeTypeSafeClient.asked[0]
    assert state == STATE and set(asked) == {"verdict", "numbers", "urgency"}
    # YesNo meanings become TypeSafe's yes/no criteria.
    assert asked["numbers"].criteria == {
        "true": "A number is wrong.",
        "false": "The numbers are right.",
    }


def test_jev_refuses_ordinary_chat(jev):
    with pytest.raises(ValueError, match="typed questions only"):
        asyncio.run(jev.generate([ChatMessageUser(content="hi")], config=GenerateConfig()))

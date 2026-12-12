import asyncio
import json

import pytest
from fakes import QUESTIONS, RUBRIC, STATE, FakeModel, choice_in, score_in, yes_no_in

from inspect_proba import AskSettings, Questions
from inspect_proba.methods import ask_verbalized


def run(model, questions: Questions = QUESTIONS):
    return asyncio.run(ask_verbalized(model, STATE, questions, AskSettings()))


def test_verbalized_reads_the_stated_probabilities():
    reply = {
        "verdict": {"support": 0.7, "neutral": 0.2, "contradict": 0.1},
        "numbers": 0.1,
        "reasoning": "x",
    }
    model = FakeModel(lambda prompt: json.dumps(reply))
    answers = run(model)
    assert answers.method == "verbalized"
    assert choice_in(answers, "verdict").choice == "support"
    assert yes_no_in(answers, "numbers").probability == pytest.approx(0.1)
    assert model.configs[0].temperature == 0.0


def test_an_unreadable_reply_leaves_every_question_unanswered_and_keeps_the_reply():
    answers = run(FakeModel(lambda prompt: "I am not sure."))
    assert answers.answers == {} and answers.diagnostics["reply"] == "I am not sure."
    assert answers.unanswered == {"verdict": "unreadable reply", "numbers": "unreadable reply"}


def test_verbalized_scores_give_an_expected_level():
    reply = {"urgency": {"0": 0.2, "1": 0.3, "2": 0.5}, "reasoning": "x"}
    answers = run(FakeModel(lambda prompt: json.dumps(reply)), RUBRIC)
    urgency = score_in(answers, "urgency")
    assert urgency.level == 2 and urgency.confidence == pytest.approx(0.5)
    assert urgency.score == pytest.approx(0 * 0.2 + 1 * 0.3 + 2 * 0.5)

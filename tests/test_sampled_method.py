import asyncio
import json

import pytest
from fakes import QUESTIONS, RUBRIC, STATE, FakeModel, choice_in, score_in, yes_no_in

from inspect_proba import AskSettings, Questions
from inspect_proba.methods.sampled import ask_sampled

SETTINGS = AskSettings(runs=4)


def run(model, questions: Questions = QUESTIONS):
    return asyncio.run(ask_sampled(model, STATE, questions, SETTINGS))


def replies(*answers: str):
    """A model that gives these replies in turn."""
    remaining = iter(answers)
    return FakeModel(lambda prompt: next(remaining))


def test_votes_become_smoothed_shares_and_unreadable_runs_are_skipped():
    model = replies(
        json.dumps({"reasoning": "", "verdict": "support", "numbers": False}),
        json.dumps({"reasoning": "", "verdict": "support", "numbers": True}),
        json.dumps({"reasoning": "", "verdict": "neutral", "numbers": False}),
        "not json",
    )
    answers = run(model)
    assert answers.method == "sampled" and answers.diagnostics["readable_runs"] == 3
    assert choice_in(answers, "verdict").probabilities == pytest.approx(
        {"support": 2.5 / 4.5, "neutral": 1.5 / 4.5, "contradict": 0.5 / 4.5}
    )
    assert yes_no_in(answers, "numbers").probability == pytest.approx(1.5 / 4)
    assert len(model.prompts) == 4 and all(c.temperature == 1.0 for c in model.configs)


def test_no_readable_runs_gives_no_answers():
    answers = run(replies(*["sorry"] * 4))
    assert answers.answers == {} and answers.diagnostics["readable_runs"] == 0


def test_score_levels_are_counted():
    model = replies(*[json.dumps({"reasoning": "", "urgency": level}) for level in "2212"])
    urgency = score_in(run(model, RUBRIC), "urgency")
    assert urgency.level == 2
    assert urgency.probabilities == pytest.approx({0: 0.5 / 5.5, 1: 1.5 / 5.5, 2: 3.5 / 5.5})

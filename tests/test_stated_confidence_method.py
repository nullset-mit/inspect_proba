import asyncio
import json

import pytest
from fakes import QUESTIONS, STATE, FakeModel, choice_in, yes_no_in

from inspect_proba import AskSettings
from inspect_proba.methods.stated_confidence import ask_stated_confidence

ANSWERS = json.dumps({"reasoning": "", "verdict": "contradict", "numbers": True})
CONFIDENCES = json.dumps({"reasoning": "", "verdict": 0.9, "numbers": 0.8})


def run(model):
    return asyncio.run(ask_stated_confidence(model, STATE, QUESTIONS, AskSettings()))


def two_turns(first: str, second: str):
    """A model that answers the first turn with `first` and the follow-up with `second`."""
    return FakeModel(
        lambda prompt: second if "give your probability that it is correct" in prompt else first
    )


def test_the_answers_and_their_confidences_become_answers():
    model = two_turns(ANSWERS, CONFIDENCES)
    answers = run(model)
    verdict = choice_in(answers, "verdict")
    assert verdict.choice == "contradict" and verdict.confidence == 0.9
    assert verdict.probabilities is None
    assert yes_no_in(answers, "numbers").probability == pytest.approx(0.8)
    # The follow-up is asked in the same conversation, after the model's answers.
    assert len(model.prompts) == 2 and ANSWERS in model.prompts[1]
    assert all(config.temperature == 0.0 for config in model.configs)


def test_an_unreadable_answer_stops_before_the_follow_up():
    model = two_turns("no json", CONFIDENCES)
    answers = run(model)
    assert answers.answers == {} and len(model.prompts) == 1


def test_unreadable_confidences_give_no_answers():
    answers = run(two_turns(ANSWERS, "very sure"))
    assert answers.answers == {} and answers.diagnostics["confidence_reply"] == "very sure"

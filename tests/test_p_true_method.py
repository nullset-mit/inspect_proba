import asyncio

import pytest
from fakes import (
    QUESTIONS,
    RUBRIC,
    STATE,
    FakeModel,
    choice_in,
    next_token_output,
    score_in,
    yes_no_in,
)

from inspect_proba import AskSettings, Questions
from inspect_proba.methods.p_true import ask_p_true


def run(model, questions: Questions = QUESTIONS):
    return asyncio.run(ask_p_true(model, STATE, questions, AskSettings()))


def believes(proposals: set[str]):
    """A model whose P(True) is 0.8 for these proposals and 0.2 for others, in either order."""

    def reply(prompt):
        proposed = prompt.split("Proposed answer: ")[1].split("\n")[0]
        p_true = 0.8 if any(proposed.startswith(p) for p in proposals) else 0.2
        if "A: True" in prompt:
            return next_token_output({"A": p_true, "B": 1 - p_true})
        return next_token_output({"A": 1 - p_true, "B": p_true})

    return FakeModel(reply)


def test_p_true_values_are_normalised_into_a_distribution():
    model = believes({"neutral"})
    answers = run(model)
    assert choice_in(answers, "verdict").probabilities == pytest.approx(
        {"support": 0.2 / 1.2, "neutral": 0.8 / 1.2, "contradict": 0.2 / 1.2}
    )
    # "yes" is proposed for the yes/no question, and isn't believed.
    assert yes_no_in(answers, "numbers").probability == pytest.approx(0.2)
    assert answers.diagnostics["p_true"]["verdict"]["neutral"] == pytest.approx(0.8)
    # 3 proposals x 2 orders + 1 proposal x 2 orders.
    assert len(model.prompts) == 8
    assert answers.diagnostics["per_order"]["verdict"][0]["proposal"] == "support"


def test_a_score_proposes_each_level():
    urgency = score_in(run(believes({"level 2"}), RUBRIC), "urgency")
    assert urgency.level == 2
    assert urgency.probabilities == pytest.approx({0: 0.2 / 1.2, 1: 0.2 / 1.2, 2: 0.8 / 1.2})

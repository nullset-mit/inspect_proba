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
from inspect_proba.methods.option import ask_option


def run(model, questions: Questions = QUESTIONS, settings: AskSettings = AskSettings()):
    return asyncio.run(ask_option(model, STATE, questions, settings))


def favours_code_a(prompt):
    """Whatever sits under code A gets 0.7; yes/no questions lean to No."""
    if "\nA: " in prompt:
        return next_token_output({"A": 0.7, "B": 0.2, "C": 0.05, "Sure": 0.05})
    return next_token_output({"Yes": 0.1, "No": 0.9})


def test_averaging_over_orders_cancels_a_pure_position_bias():
    model = FakeModel(favours_code_a)
    answers = run(model)
    # Each class sits under A, B and C once across the three rotations, so all get 1/3.
    assert choice_in(answers, "verdict").probabilities == pytest.approx(
        {"support": 1 / 3, "neutral": 1 / 3, "contradict": 1 / 3}
    )
    assert yes_no_in(answers, "numbers").probability == pytest.approx(0.1)
    assert answers.diagnostics["valid_mass"]["verdict"] == pytest.approx(0.95)
    assert answers.diagnostics["low_mass"] == []
    # 3 rotations + 2 yes/no orders, each one token with log-probabilities.
    assert len(model.prompts) == 5
    # Each order is logged with its codes and their raw probabilities.
    second = answers.diagnostics["per_order"]["verdict"][1]
    assert second["codes"] == {"A": "neutral", "B": "contradict", "C": "support"}
    assert second["probabilities"] == pytest.approx({"A": 0.7, "B": 0.2, "C": 0.05})
    assert all(c.max_tokens == 1 and c.logprobs for c in model.configs)


def test_given_and_reversed_asks_a_choice_twice_and_records_it():
    model = FakeModel(favours_code_a)
    answers = run(model, settings=AskSettings(choice_orders="given_and_reversed"))
    # 2 orders of the verdict + 2 of the yes/no question.
    assert len(model.prompts) == 4 and answers.diagnostics["choice_orders"] == "given_and_reversed"
    # Support and contradict swap ends, so the bias between them cancels; neutral
    # stays in the middle both times, so the bias against it doesn't.
    assert choice_in(answers, "verdict").probabilities == pytest.approx(
        {"support": 0.375 / 0.95, "neutral": 0.2 / 0.95, "contradict": 0.375 / 0.95}
    )


def favours_level_two(prompt):
    """0.8 for whichever code shows level 2, the rest shared, in either order."""
    lines = [line for line in prompt.splitlines() if ": level " in line]
    favoured = next(line.split(":")[0] for line in lines if ": level 2" in line)
    return next_token_output(
        {line.split(":")[0]: 0.8 if line.startswith(favoured) else 0.1 for line in lines}
    )


def test_a_score_is_read_from_its_level_codes_in_both_orders():
    model = FakeModel(favours_level_two)
    urgency = score_in(run(model, RUBRIC), "urgency")
    assert urgency.probabilities == pytest.approx({0: 0.1, 1: 0.1, 2: 0.8})
    assert len(model.prompts) == 2


def test_a_question_whose_codes_never_appear_is_unanswered_not_uniform():
    model = FakeModel(lambda prompt: next_token_output({"Sure": 0.9, "I": 0.1}))
    answers = run(model)
    assert answers.answers == {}
    assert answers.unanswered == {
        "verdict": "no answer code among the model's likely first tokens",
        "numbers": "no answer code among the model's likely first tokens",
    }


def test_orders_without_evidence_are_left_out_of_the_average():
    def reply(prompt):
        if "Options:\nYes" in prompt:  # yes first: the codes never appear
            return next_token_output({"Sure": 1.0})
        return next_token_output({"No": 0.8, "Yes": 0.2})

    answers = run(model := FakeModel(reply))
    assert yes_no_in(answers, "numbers").probability == pytest.approx(0.2)
    assert answers.diagnostics["valid_mass"]["numbers"] == 0.0 and len(model.prompts) == 5

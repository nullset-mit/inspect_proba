"""Every method, called directly or through its solver, checks its inputs the
same way and returns the answer type each question promises."""

import asyncio
import json

import pytest
from fakes import QUESTIONS, RUBRIC, STATE, FakeModel, next_token_output

from inspect_proba import (
    ASK_BY_METHOD,
    Answers,
    AskSettings,
    ChoiceAnswer,
    ScoreAnswer,
    YesNoAnswer,
)
from inspect_proba.methods.native.reading import answers_output
from inspect_proba.reading.answers import (
    choice_answer_from_probabilities,
    score_answer_from_probabilities,
)

ALL_TYPES = {**QUESTIONS, **RUBRIC}  # verdict: Choice, numbers: YesNo, urgency: Score


def verbalized_reply(prompt):
    return json.dumps(
        {
            "reasoning": "",
            "verdict": {"support": 0.2, "neutral": 0.3, "contradict": 0.5},
            "numbers": 0.9,
            "urgency": {"0": 0.1, "1": 0.2, "2": 0.7},
        }
    )


def plain_reply(prompt):
    if "give your probability that it is correct" in prompt:
        return json.dumps({"reasoning": "", "verdict": 0.8, "numbers": 0.9, "urgency": 0.7})
    return json.dumps({"reasoning": "", "verdict": "contradict", "numbers": True, "urgency": "2"})


def native_reply(prompt):
    answers = Answers(
        method="native",
        answers={
            "verdict": choice_answer_from_probabilities(
                {"support": 0.1, "neutral": 0.1, "contradict": 0.8}
            ),
            "numbers": YesNoAnswer(probability=0.9),
            "urgency": score_answer_from_probabilities({0: 0.1, 1: 0.2, 2: 0.7}),
        },
    )
    return answers_output("typesafe/fake", answers)


def coded_reply(prompt):
    if "\nA: " in prompt:
        return next_token_output({"A": 0.6, "B": 0.3, "C": 0.1})
    return next_token_output({"Yes": 0.7, "No": 0.3})


REPLIES = {
    "verbalized": verbalized_reply,
    "sampled": plain_reply,
    "stated_confidence": plain_reply,
    "native": native_reply,
    "option": coded_reply,
    "p_true": coded_reply,
}


def ask(method: str, model, questions=ALL_TYPES, settings=AskSettings(runs=2)):
    return asyncio.run(ASK_BY_METHOD[method](model, STATE, questions, settings))


def test_every_method_has_a_reply_here():
    assert set(REPLIES) == set(ASK_BY_METHOD)


@pytest.mark.parametrize("method", sorted(ASK_BY_METHOD))
def test_each_question_gets_its_promised_answer_type(method):
    answers = ask(method, FakeModel(REPLIES[method]))
    assert answers.method == method and answers.unanswered == {}
    assert isinstance(answers.answers["verdict"], ChoiceAnswer)
    assert isinstance(answers.answers["numbers"], YesNoAnswer)
    assert isinstance(answers.answers["urgency"], ScoreAnswer)
    # Only stated_confidence gives a confidence in one answer instead of a distribution.
    spread = answers.answers["verdict"].probabilities
    assert (spread is None) == (method == "stated_confidence")


@pytest.mark.parametrize("method", sorted(ASK_BY_METHOD))
def test_bad_questions_are_rejected_before_the_model_is_called(method):
    model = FakeModel(REPLIES[method])
    with pytest.raises(ValueError):
        ask(method, model, questions={})
    with pytest.raises(ValueError):
        ask(method, model, questions={"has space": QUESTIONS["verdict"]})
    assert model.prompts == []


def test_unusable_settings_are_rejected_when_made():
    for bad in ({"runs": 0}, {"smoothing": -1}, {"top_logprobs": 0}, {"choice_orders": "random"}):
        with pytest.raises(ValueError):
            AskSettings(**bad)  # type: ignore[arg-type]

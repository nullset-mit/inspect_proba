import pytest
from fakes import QUESTIONS

from inspect_proba import Answers, Choice, YesNoAnswer
from inspect_proba.asking.questions import (
    check_question_names,
    questions_from_json,
    questions_to_json,
)
from inspect_proba.reading.answers import (
    answers_from_metadata,
    answers_to_metadata,
    choice_answer_from_probabilities,
)


def test_a_choice_needs_two_options():
    with pytest.raises(ValueError, match="at least two options"):
        Choice(instructions="Pick", criteria={"only": None})


def test_question_names_must_be_identifiers_and_not_reserved():
    check_question_names(QUESTIONS)
    for bad in ({}, {"has space": QUESTIONS["verdict"]}, {"reasoning": QUESTIONS["verdict"]}):
        with pytest.raises(ValueError):
            check_question_names(bad)


def test_questions_survive_a_round_trip_through_json():
    assert questions_from_json(questions_to_json(QUESTIONS)) == QUESTIONS


def test_a_distribution_implies_its_most_likely_choice():
    answer = choice_answer_from_probabilities({"support": 0.2, "neutral": 0.7, "contradict": 0.1})
    assert answer.choice == "neutral" and answer.confidence == 0.7


def test_answers_survive_a_round_trip_through_sample_metadata():
    answers = Answers(
        method="verbalized",
        answers={
            "verdict": choice_answer_from_probabilities({"support": 0.9, "neutral": 0.1}),
            "numbers": YesNoAnswer(probability=0.2),
        },
    )
    assert answers_from_metadata(answers_to_metadata(answers)) == answers
    assert answers_from_metadata({}) is None
    numbers = answers.yes_no_answer("numbers")
    assert numbers is not None and not numbers.says_yes()
    assert answers.choice_answer("numbers") is None

import json

from fakes import QUESTIONS

from inspect_proba import YesNoAnswer
from inspect_proba.methods.verbalized.reading import answers_from_verbalized_reply
from inspect_proba.reading.answers import choice_answer_from_probabilities


def test_stated_probabilities_are_normalised_and_clipped():
    reply = json.dumps(
        {"reasoning": "x", "verdict": {"support": 2, "neutral": 1, "contradict": 1}, "numbers": 1.3}
    )
    answers = answers_from_verbalized_reply(reply, QUESTIONS)
    assert answers is not None
    assert answers["verdict"] == choice_answer_from_probabilities(
        {"support": 0.5, "neutral": 0.25, "contradict": 0.25}
    )
    assert answers["numbers"] == YesNoAnswer(probability=1.0)


def test_a_reply_missing_an_option_or_without_json_is_unreadable():
    reply = json.dumps({"verdict": {"support": 1}, "numbers": 0.5})
    assert answers_from_verbalized_reply(reply, QUESTIONS) is None
    assert answers_from_verbalized_reply("no json here", QUESTIONS) is None


def test_non_finite_or_all_zero_probabilities_are_unreadable():
    nan = '{"reasoning": "x", "verdict": {"support": 1, "neutral": 0, "contradict": 0}, "numbers": NaN}'
    assert answers_from_verbalized_reply(nan, QUESTIONS) is None
    zeros = json.dumps({"verdict": {"support": 0, "neutral": 0, "contradict": 0}, "numbers": 0.5})
    assert answers_from_verbalized_reply(zeros, QUESTIONS) is None

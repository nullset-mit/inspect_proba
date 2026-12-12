import json

from fakes import QUESTIONS, URGENCY

from inspect_proba.methods.sampled.reading import answers_from_runs
from inspect_proba.reading.plain_answers import plain_answers_from_reply


def test_plain_answers_must_be_allowed_values():
    good = json.dumps({"reasoning": "x", "verdict": "neutral", "numbers": False})
    bad = json.dumps({"reasoning": "x", "verdict": "maybe", "numbers": False})
    assert plain_answers_from_reply(good, QUESTIONS) == {"verdict": "neutral", "numbers": False}
    assert plain_answers_from_reply(bad, QUESTIONS) is None
    assert plain_answers_from_reply("no json", QUESTIONS) is None


def test_a_score_is_answered_with_a_level_name_and_counted_per_level():
    runs = [{"urgency": "2"}, {"urgency": "2"}, {"urgency": "1"}]
    urgency = answers_from_runs(runs, {"urgency": URGENCY}, smoothing=0.5)["urgency"]
    assert urgency.model_dump()["probabilities"] == {0: 0.5 / 4.5, 1: 1.5 / 4.5, 2: 2.5 / 4.5}

import pytest

from inspect_proba.reading.probabilities import clipped_to_unit_interval, normalised


def test_normalised_clips_negatives_and_sums_to_one():
    assert normalised({"a": 2, "b": 1, "c": -1}) == pytest.approx({"a": 2 / 3, "b": 1 / 3, "c": 0})
    assert normalised({"a": 0, "b": 0}) == {"a": 0.5, "b": 0.5}


def test_stated_probabilities_are_kept_inside_the_unit_interval():
    assert clipped_to_unit_interval(1.3) == 1.0
    assert clipped_to_unit_interval(-0.2) == 0.0
    assert clipped_to_unit_interval(0.4) == 0.4

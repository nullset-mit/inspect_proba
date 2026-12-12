import pytest

from inspect_proba.reading.vote_shares import option_vote_shares, yes_vote_share


def test_every_option_gets_its_smoothed_share():
    shares = option_vote_shares(["a", "a", "b"], ["a", "b", "c"], smoothing=0.5)
    # Counts 2, 1, 0, each plus 0.5, over 3 votes plus 1.5.
    assert shares == pytest.approx({"a": 2.5 / 4.5, "b": 1.5 / 4.5, "c": 0.5 / 4.5})


def test_the_yes_share_is_smoothed_on_both_sides():
    assert yes_vote_share([True, True, False], smoothing=0.5) == pytest.approx(2.5 / 4)
    assert yes_vote_share([], smoothing=0.5) == 0.5

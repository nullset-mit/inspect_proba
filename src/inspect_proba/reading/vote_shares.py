"""Turning repeated answers into probabilities: the share of runs that gave
each answer, smoothed so that an answer never given keeps a small probability
(otherwise log loss is infinite the first time that answer turns out right).
Unreadable runs are left out before counting."""

from collections import Counter


def option_vote_shares(votes: list[str], options: list[str], smoothing: float) -> dict[str, float]:
    """Each option's share of the votes, with `smoothing` added to every count."""
    counts = Counter(votes)
    total = len(votes) + smoothing * len(options)
    return {option: (counts[option] + smoothing) / total for option in options}


def yes_vote_share(votes: list[bool], smoothing: float) -> float:
    """The share of votes for yes, with `smoothing` added to both counts."""
    return (sum(votes) + smoothing) / (len(votes) + 2 * smoothing)

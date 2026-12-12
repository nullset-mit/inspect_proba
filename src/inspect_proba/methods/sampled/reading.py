"""Turning the plain answers of several runs into probabilities: the sampled
method's calculation.

Each run's reply is read with reading/plain_answers.py. Across the readable
runs, a Choice's or Score's probabilities are its options' vote shares and a
YesNo's probability is the share of yes votes, each count smoothed (see
reading/vote_shares.py).
"""

from collections.abc import Mapping, Sequence

from inspect_proba.asking.questions import Question, Questions, YesNo, option_names_of
from inspect_proba.reading.answers import Answer, YesNoAnswer
from inspect_proba.reading.option_answers import answer_from_option_probabilities
from inspect_proba.reading.plain_answers import PlainAnswer
from inspect_proba.reading.vote_shares import option_vote_shares, yes_vote_share


def answer_from_votes(question: Question, votes: list[PlainAnswer], smoothing: float) -> Answer:
    """One question's answer from its votes across the readable runs."""
    if isinstance(question, YesNo):
        yes_votes = [bool(vote) for vote in votes]
        return YesNoAnswer(probability=yes_vote_share(yes_votes, smoothing))
    option_votes = [str(vote) for vote in votes]
    shares = option_vote_shares(option_votes, option_names_of(question), smoothing)
    return answer_from_option_probabilities(question, shares)


def answers_from_runs(
    runs: Sequence[Mapping[str, PlainAnswer]], questions: Questions, smoothing: float
) -> dict[str, Answer]:
    """Every question's answer from the readable runs' plain answers."""
    return {
        name: answer_from_votes(question, [run[name] for run in runs], smoothing)
        for name, question in questions.items()
    }

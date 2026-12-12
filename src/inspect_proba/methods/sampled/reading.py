"""Reading plain answers, and turning the answers of several runs into
probabilities.

Each run's reply gives one option (or level) per Choice or Score and true or
false per YesNo; a reply missing any question, or with an answer that isn't
allowed, counts as unreadable. Across the readable runs, a Choice's or
Score's probabilities are its options' vote shares and a YesNo's probability
is the share of yes votes, each count smoothed (see reading/vote_shares.py).
"""

from collections.abc import Mapping, Sequence
from typing import Any

from inspect_proba.asking.questions import Question, Questions, YesNo, option_names_of
from inspect_proba.reading.answers import Answer, YesNoAnswer
from inspect_proba.reading.json_reply import entries_from_reply
from inspect_proba.reading.option_answers import answer_from_option_probabilities
from inspect_proba.reading.vote_shares import option_vote_shares, yes_vote_share

# A plain answer: an option or level name for a Choice or Score, True or False for a YesNo.
PlainAnswer = str | bool


def plain_answer(question: Question, value: Any) -> PlainAnswer | None:
    """The value, if it is a possible answer to this question; else None."""
    if isinstance(question, YesNo):
        return value if isinstance(value, bool) else None
    return value if value in option_names_of(question) else None


def plain_answers_from_reply(reply: str, questions: Questions) -> dict[str, PlainAnswer] | None:
    """Every question's plain answer from one reply, or None if any is missing or not allowed."""
    return entries_from_reply(reply, questions, plain_answer)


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

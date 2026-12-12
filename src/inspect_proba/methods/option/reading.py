"""The option method's calculation: an answer's probability is its mean over
the orders its question was asked in (reading/code_probabilities.py reads
each order's code probabilities).
"""

from inspect_proba.asking.questions import Question, YesNo
from inspect_proba.methods.option.asking import YES_CODE
from inspect_proba.reading.answers import Answer, YesNoAnswer
from inspect_proba.reading.code_probabilities import CodedReply
from inspect_proba.reading.option_answers import answer_from_option_probabilities


def mean_over_orders(replies: list[CodedReply]) -> dict[str, float]:
    """Each answer's mean probability over the orders the question was asked in."""
    answers = replies[0].probabilities.keys()
    count = len(replies)
    return {answer: sum(r.probabilities[answer] for r in replies) / count for answer in answers}


def answer_from_orders(question: Question, replies: list[CodedReply]) -> Answer:
    """One question's answer: its answers' probabilities averaged over orders."""
    averaged = mean_over_orders(replies)
    if isinstance(question, YesNo):
        return YesNoAnswer(probability=averaged[YES_CODE])
    return answer_from_option_probabilities(question, averaged)

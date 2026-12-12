"""The option method's calculation: an answer's probability is its mean over
the orders its question was asked in, leaving out orders where no code was
among the model's likely first tokens. A question with no such order at all
is unanswered rather than given a made-up distribution.
"""

from inspect_proba.asking.questions import Question, Questions, YesNo
from inspect_proba.methods.option.asking import YES_CODE
from inspect_proba.reading.answers import Answer, YesNoAnswer
from inspect_proba.reading.code_probabilities import (
    NO_CODE_EVIDENCE,
    CodedReply,
    replies_about,
    with_evidence,
)
from inspect_proba.reading.option_answers import answer_from_option_probabilities


def mean_over_orders(replies: list[CodedReply]) -> dict[str, float]:
    """Each answer's mean probability over the orders the question was asked in."""
    answers = replies[0].probabilities.keys()
    count = len(replies)
    return {answer: sum(r.probabilities[answer] for r in replies) / count for answer in answers}


def answer_from_orders(question: Question, replies: list[CodedReply]) -> Answer | None:
    """One question's answer, averaged over the orders with evidence; None if none had any."""
    evidenced = with_evidence(replies)
    if not evidenced:
        return None
    averaged = mean_over_orders(evidenced)
    if isinstance(question, YesNo):
        return YesNoAnswer(probability=averaged[YES_CODE])
    return answer_from_option_probabilities(question, averaged)


def answers_from_replies(
    questions: Questions, replies: list[CodedReply]
) -> tuple[dict[str, Answer], dict[str, str]]:
    """Every question's answer, and the questions left unanswered for want of evidence."""
    answers, unanswered = {}, {}
    for name, question in questions.items():
        answer = answer_from_orders(question, replies_about(name, replies))
        if answer is None:
            unanswered[name] = NO_CODE_EVIDENCE
        else:
            answers[name] = answer
    return answers, unanswered

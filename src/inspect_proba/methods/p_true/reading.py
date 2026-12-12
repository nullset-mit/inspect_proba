"""The P(True) method's calculation: each proposal's probability of the "true" code, averaged
over its two orders, and the answers they add up to.

For a Choice or a Score, the P(True) values of its options or levels are
normalised into a distribution; they needn't sum to one, since each proposal
is asked on its own. For a YesNo, P(True) of "yes" is the probability of yes.
Orders where neither True's nor False's code was among the likely tokens are
left out; a question with a proposal that has no such order is unanswered.
"""

from inspect_proba.asking.questions import Question, Questions, YesNo
from inspect_proba.methods.p_true.asking import TRUE_ANSWER, YES_PROPOSAL, proposals
from inspect_proba.reading.answers import Answer, YesNoAnswer
from inspect_proba.reading.code_probabilities import (
    NO_CODE_EVIDENCE,
    CodedReply,
    replies_about,
    with_evidence,
)
from inspect_proba.reading.option_answers import answer_from_option_probabilities
from inspect_proba.reading.probabilities import normalised


def p_true_of_proposal(proposal: str, replies: list[CodedReply]) -> float | None:
    """One proposal's probability of True, averaged over its orders with evidence;
    None if neither order had any."""
    about = with_evidence([reply for reply in replies if reply.question.proposal == proposal])
    if not about:
        return None
    return sum(reply.probabilities[TRUE_ANSWER] for reply in about) / len(about)


def p_true_by_proposal(question: Question, replies: list[CodedReply]) -> dict[str, float] | None:
    """The P(True) of each answer proposed for one question; None if any lacks evidence."""
    p_true = {proposal: p_true_of_proposal(proposal, replies) for proposal in proposals(question)}
    if any(value is None for value in p_true.values()):
        return None
    return {proposal: value for proposal, value in p_true.items() if value is not None}


def answer_from_p_true(question: Question, p_true: dict[str, float]) -> Answer:
    """One question's answer from the P(True) of each of its proposals."""
    if isinstance(question, YesNo):
        return YesNoAnswer(probability=p_true[YES_PROPOSAL])
    return answer_from_option_probabilities(question, normalised(p_true))


def answers_from_proposals(
    questions: Questions, replies: list[CodedReply]
) -> tuple[dict[str, Answer], dict[str, str], dict[str, dict[str, float]]]:
    """Every question's answer, the questions left unanswered for want of evidence,
    and each answered question's P(True) by proposal."""
    answers, unanswered, p_true = {}, {}, {}
    for name, question in questions.items():
        found = p_true_by_proposal(question, replies_about(name, replies))
        if found is None:
            unanswered[name] = NO_CODE_EVIDENCE
            continue
        p_true[name] = found
        answers[name] = answer_from_p_true(question, found)
    return answers, unanswered, p_true

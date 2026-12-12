"""Reading P(True): each proposal's probability of the "true" code, averaged
over its two orders, and the answers they add up to.

For a Choice or a Score, the P(True) values of its options or levels are
normalised into a distribution; they needn't sum to one, since each proposal
is asked on its own. For a YesNo, P(True) of "yes" is the probability of yes.
"""

from inspect_proba.asking.questions import Question, YesNo
from inspect_proba.methods.p_true.asking import TRUE_ANSWER, YES_PROPOSAL, proposals
from inspect_proba.reading.answers import Answer, YesNoAnswer
from inspect_proba.reading.code_probabilities import CodedReply
from inspect_proba.reading.option_answers import answer_from_option_probabilities
from inspect_proba.reading.probabilities import normalised


def p_true_of_proposal(proposal: str, replies: list[CodedReply]) -> float:
    """One proposal's probability of True, averaged over its two orders."""
    about_proposal = [reply for reply in replies if reply.question.proposal == proposal]
    return sum(reply.probabilities[TRUE_ANSWER] for reply in about_proposal) / len(about_proposal)


def p_true_by_proposal(question: Question, replies: list[CodedReply]) -> dict[str, float]:
    """The P(True) of each answer proposed for one question."""
    return {proposal: p_true_of_proposal(proposal, replies) for proposal in proposals(question)}


def answer_from_p_true(question: Question, p_true: dict[str, float]) -> Answer:
    """One question's answer from the P(True) of each of its proposals."""
    if isinstance(question, YesNo):
        return YesNoAnswer(probability=p_true[YES_PROPOSAL])
    return answer_from_option_probabilities(question, normalised(p_true))

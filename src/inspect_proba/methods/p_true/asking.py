"""Asking P(True): "here is a proposed answer; is it correct?"

Following Kadavath et al. (2022), the model is shown the question with one
proposed answer and asked whether the proposal is correct, with the options
True and False coded A and B. For a Choice or a Score every option or level
is proposed in turn, shown with its meaning; for a YesNo, "yes" is proposed,
after what yes and no mean, so that every method judges against the same
definitions. Each proposal is asked with True first and with False first,
against position bias. The prompts are coded questions
(asking/coded_questions.py), as in the option method.
"""

from inspect_proba.asking.coded_questions import CodedOption, CodedQuestion
from inspect_proba.asking.question_text import meaning_lines
from inspect_proba.asking.questions import Question, Questions, Score, YesNo, options_of

TEMPLATE_VERSION = "p_true-2"
TRUE_ANSWER, FALSE_ANSWER = "true", "false"
TRUE_OPTION = (TRUE_ANSWER, "True: the proposed answer is correct.")
FALSE_OPTION = (FALSE_ANSWER, "False: the proposed answer is not correct.")
# What a YesNo question proposes.
YES_PROPOSAL = "yes"


def proposals(question: Question) -> list[str]:
    """The answers to propose: every option or level, or "yes" for a YesNo."""
    return [YES_PROPOSAL] if isinstance(question, YesNo) else list(options_of(question))


def shown_proposal(question: Question, proposal: str) -> str:
    """How a proposal appears in the prompt, with its meaning when it has one."""
    if isinstance(question, YesNo):
        return proposal
    meaning = options_of(question)[proposal]
    shown = f"level {proposal}" if isinstance(question, Score) else proposal
    return f"{shown} ({meaning})" if meaning else shown


def question_with_definitions(question: Question) -> str:
    """The question's instructions, followed for a YesNo by what yes and no mean."""
    if not isinstance(question, YesNo):
        return question.instructions
    return "\n".join([question.instructions, *meaning_lines(question)])


def proposal_text(question: Question, proposal: str) -> str:
    """The question with one proposed answer, as the text of a true/false question."""
    return (
        f"{question_with_definitions(question)}\n\n"
        f"Proposed answer: {shown_proposal(question, proposal)}\n\n"
        "Is the proposed answer correct?"
    )


def true_false_orders(name: str, question: Question, proposal: str) -> list[CodedQuestion]:
    """One proposal for one question, asked with True as A and then with False as A."""
    instructions = proposal_text(question, proposal)
    orders = []
    for first, second in ((TRUE_OPTION, FALSE_OPTION), (FALSE_OPTION, TRUE_OPTION)):
        options = (CodedOption("A", *first), CodedOption("B", *second))
        orders.append(CodedQuestion(name, instructions, options, proposal=proposal))
    return orders


def all_proposal_orders(questions: Questions) -> list[CodedQuestion]:
    """Every proposal for every question, each in both true/false orders."""
    orders = []
    for name, question in questions.items():
        for proposal in proposals(question):
            orders.extend(true_false_orders(name, question, proposal))
    return orders

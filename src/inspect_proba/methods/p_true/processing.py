"""The P(True) method, run: ask whether every proposed answer is correct, all
at once, read the probability of True from each reply's first token, and
turn those into answers.

Needs next-token log-probabilities, like the option method (see
methods/option/processing.py), whose way of asking and reading coded
questions it reuses. A Choice costs two requests per option.
"""

from inspect_ai.model import Model
from inspect_ai.solver import Solver, solver

from inspect_proba.asking.questions import Questions
from inspect_proba.asking.settings import AskSettings
from inspect_proba.asking.state import State
from inspect_proba.methods.option.processing import ask_coded_questions
from inspect_proba.methods.option.reading import replies_about, valid_mass_diagnostics
from inspect_proba.methods.p_true.asking import TEMPLATE_VERSION, all_proposal_orders
from inspect_proba.methods.p_true.reading import answer_from_p_true, p_true_by_proposal
from inspect_proba.methods.solver import answering_solver
from inspect_proba.reading.answers import Answers

METHOD = "p_true"


async def ask_p_true(
    model: Model, state: State, questions: Questions, settings: AskSettings
) -> Answers:
    """Ask whether each proposed answer is correct and turn P(True) into answers."""
    replies = await ask_coded_questions(model, state, all_proposal_orders(questions), settings)
    p_true = {
        name: p_true_by_proposal(question, replies_about(name, replies))
        for name, question in questions.items()
    }
    answers = {
        name: answer_from_p_true(question, p_true[name]) for name, question in questions.items()
    }
    per_order = {
        name: [reply.record() for reply in replies_about(name, replies)] for name in questions
    }
    diagnostics = {
        "template_version": TEMPLATE_VERSION,
        **valid_mass_diagnostics(replies, list(questions)),
        "p_true": p_true,
        "per_order": per_order,
    }
    return Answers(method=METHOD, answers=answers, diagnostics=diagnostics)


@solver
def p_true(questions: Questions, settings: AskSettings = AskSettings()) -> Solver:
    """Solver: P(True) of every proposed answer, from next-token probabilities."""
    return answering_solver(ask_p_true, questions, settings)

"""The P(True) method, run: ask whether every proposed answer is correct, all
at once, read the probability of True from each reply's first token, and
turn those into answers.

Needs next-token log-probabilities, like the option method; both ask coded
questions with methods/coded_calls.py. A Choice costs two requests per option.
"""

from inspect_ai.model import Model
from inspect_ai.solver import Solver, solver

from inspect_proba.asking.questions import Questions, check_question_names
from inspect_proba.asking.settings import AskSettings
from inspect_proba.asking.state import State
from inspect_proba.methods.coded_calls import ask_coded_questions
from inspect_proba.methods.p_true.asking import TEMPLATE_VERSION, all_proposal_orders
from inspect_proba.methods.p_true.reading import answers_from_proposals
from inspect_proba.methods.solver import answering_solver
from inspect_proba.reading.answers import Answers
from inspect_proba.reading.code_probabilities import per_order_records, valid_mass_diagnostics

METHOD = "p_true"


async def ask_p_true(
    model: Model, state: State, questions: Questions, settings: AskSettings
) -> Answers:
    """Ask whether each proposed answer is correct and turn P(True) into answers."""
    check_question_names(questions)
    replies = await ask_coded_questions(model, state, all_proposal_orders(questions), settings)
    answers, unanswered, p_true = answers_from_proposals(questions, replies)
    diagnostics = {
        "template_version": TEMPLATE_VERSION,
        **valid_mass_diagnostics(replies, list(questions)),
        "p_true": p_true,
        "per_order": per_order_records(replies, list(questions)),
    }
    return Answers(method=METHOD, answers=answers, unanswered=unanswered, diagnostics=diagnostics)


@solver
def p_true(questions: Questions, settings: AskSettings = AskSettings()) -> Solver:
    """Solver: P(True) of every proposed answer, from next-token probabilities."""
    return answering_solver(ask_p_true, questions, settings)

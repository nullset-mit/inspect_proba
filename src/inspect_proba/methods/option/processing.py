"""The option method, run: ask every question in every order at once (with
methods/coded_calls.py), read
each reply's first-token probabilities, and average over orders.

Needs a provider that reports next-token log-probabilities, such as vLLM
(``vllm/<model>``) or Inspect's local Hugging Face provider (``hf/<model>``).
Hosted OpenAI models report only the most likely token, which leaves most
answer codes at probability 0 (the valid-code mass shows it).
"""

from inspect_ai.model import Model
from inspect_ai.solver import Solver, solver

from inspect_proba.asking.questions import Questions, check_question_names
from inspect_proba.asking.settings import AskSettings
from inspect_proba.asking.state import State
from inspect_proba.methods.coded_calls import ask_coded_questions
from inspect_proba.methods.option.asking import TEMPLATE_VERSION, all_question_orders
from inspect_proba.methods.option.reading import answer_from_orders
from inspect_proba.methods.solver import answering_solver
from inspect_proba.reading.answers import Answers
from inspect_proba.reading.code_probabilities import (
    per_order_records,
    replies_about,
    valid_mass_diagnostics,
)

METHOD = "option"


async def ask_option(
    model: Model, state: State, questions: Questions, settings: AskSettings
) -> Answers:
    """Ask every question in every order and average the code probabilities."""
    check_question_names(questions)
    asked = all_question_orders(questions, settings.choice_orders)
    replies = await ask_coded_questions(model, state, asked, settings)
    answers = {
        name: answer_from_orders(question, replies_about(name, replies))
        for name, question in questions.items()
    }
    diagnostics = {
        "template_version": TEMPLATE_VERSION,
        "choice_orders": settings.choice_orders,
        **valid_mass_diagnostics(replies, list(questions)),
        "per_order": per_order_records(replies, list(questions)),
    }
    return Answers(method=METHOD, answers=answers, diagnostics=diagnostics)


@solver
def option(questions: Questions, settings: AskSettings = AskSettings()) -> Solver:
    """Solver: the probability of each option code as the model's first token."""
    return answering_solver(ask_option, questions, settings)

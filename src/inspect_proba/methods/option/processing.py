"""The option method, run: ask every question in every order at once, read
each reply's first-token probabilities, and average over orders.

Needs a provider that reports next-token log-probabilities, such as vLLM
(``vllm/<model>``) or Inspect's local Hugging Face provider (``hf/<model>``).
Hosted OpenAI models report only the most likely token, which leaves most
answer codes at probability 0 (the valid-code mass shows it).
"""

import asyncio

from inspect_ai.model import Model
from inspect_ai.solver import Solver, solver

from inspect_proba.asking.questions import Questions
from inspect_proba.asking.settings import AskSettings
from inspect_proba.asking.state import State
from inspect_proba.methods.option.asking import (
    TEMPLATE_VERSION,
    CodedQuestion,
    all_question_orders,
    coded_prompt,
)
from inspect_proba.methods.option.reading import (
    CodedReply,
    answer_from_orders,
    replies_about,
    reply_for,
    valid_mass_diagnostics,
)
from inspect_proba.methods.solver import answering_solver
from inspect_proba.reading.answers import Answers

METHOD = "option"


async def ask_coded_questions(
    model: Model, state: State, questions: list[CodedQuestion], settings: AskSettings
) -> list[CodedReply]:
    """Ask every coded question at once and read each reply's code probabilities."""
    config = settings.next_token_config()
    outputs = await asyncio.gather(
        *(
            model.generate(coded_prompt(state, question, settings.framing), config=config)
            for question in questions
        )
    )
    return [
        reply_for(question, output) for question, output in zip(questions, outputs, strict=True)
    ]


async def ask_option(
    model: Model, state: State, questions: Questions, settings: AskSettings
) -> Answers:
    """Ask every question in every order and average the code probabilities."""
    asked = all_question_orders(questions, settings.choice_orders)
    replies = await ask_coded_questions(model, state, asked, settings)
    answers = {
        name: answer_from_orders(question, replies_about(name, replies))
        for name, question in questions.items()
    }
    per_order = {
        name: [reply.record() for reply in replies_about(name, replies)] for name in questions
    }
    diagnostics = {
        "template_version": TEMPLATE_VERSION,
        "choice_orders": settings.choice_orders,
        **valid_mass_diagnostics(replies, list(questions)),
        "per_order": per_order,
    }
    return Answers(method=METHOD, answers=answers, diagnostics=diagnostics)


@solver
def option(questions: Questions, settings: AskSettings = AskSettings()) -> Solver:
    """Solver: the probability of each option code as the model's first token."""
    return answering_solver(ask_option, questions, settings)

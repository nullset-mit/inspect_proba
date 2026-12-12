"""Asking coded questions (asking/coded_questions.py): every one at once, one
token each, and reading the code probabilities from each reply. Shared by the
option and P(True) methods.

Needs a provider that reports next-token log-probabilities, such as vLLM
(``vllm/<model>``) or Inspect's local Hugging Face provider (``hf/<model>``).
"""

import asyncio

from inspect_ai.model import Model

from inspect_proba.asking.coded_questions import CodedQuestion, coded_prompt
from inspect_proba.asking.settings import AskSettings
from inspect_proba.asking.state import State
from inspect_proba.reading.code_probabilities import CodedReply, reply_for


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

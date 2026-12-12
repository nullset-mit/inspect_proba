"""The sampled method, run: ask for a plain answer several times at once, read
each reply, and count the answers into probabilities.

Each sample draws `settings.runs` answers at `settings.sampling_temperature`
(10 at temperature 1 by default). Works with any chat model, and costs one
generation per run.
"""

import asyncio

from inspect_ai.model import Model
from inspect_ai.solver import Solver, solver

from inspect_proba.asking.plain_answer import PLAIN_ANSWER
from inspect_proba.asking.questions import Questions, check_question_names
from inspect_proba.asking.reply_format import reply_prompt, reply_schema
from inspect_proba.asking.settings import AskSettings
from inspect_proba.asking.state import State
from inspect_proba.methods.sampled.reading import answers_from_runs
from inspect_proba.methods.solver import answering_solver
from inspect_proba.reading.answers import Answers, every_question_unanswered
from inspect_proba.reading.plain_answers import PlainAnswer, plain_answers_from_reply

METHOD = "sampled"


async def draw_runs(
    model: Model, state: State, questions: Questions, settings: AskSettings
) -> list[dict[str, PlainAnswer] | None]:
    """`settings.runs` independent plain answers; None for each unreadable reply."""
    prompt = reply_prompt(state, questions, PLAIN_ANSWER, settings.framing)
    schema = reply_schema(questions, PLAIN_ANSWER)
    config = settings.reply_config(schema, settings.sampling_temperature)
    outputs = await asyncio.gather(
        *(model.generate(prompt, config=config) for _ in range(settings.runs))
    )
    return [plain_answers_from_reply(output.completion, questions) for output in outputs]


async def ask_sampled(
    model: Model, state: State, questions: Questions, settings: AskSettings
) -> Answers:
    """Draw several answers and turn their votes into probabilities."""
    check_question_names(questions)
    runs = await draw_runs(model, state, questions, settings)
    readable = [run for run in runs if run is not None]
    diagnostics = {"runs": settings.runs, "readable_runs": len(readable), "votes": readable}
    if not readable:
        unanswered = every_question_unanswered(questions, "no readable runs")
        return Answers(method=METHOD, unanswered=unanswered, diagnostics=diagnostics)
    answers = answers_from_runs(readable, questions, settings.smoothing)
    return Answers(method=METHOD, answers=answers, diagnostics=diagnostics)


@solver
def sampled(questions: Questions, settings: AskSettings = AskSettings()) -> Solver:
    """Solver: several plain answers per sample, counted into probabilities."""
    return answering_solver(ask_sampled, questions, settings)

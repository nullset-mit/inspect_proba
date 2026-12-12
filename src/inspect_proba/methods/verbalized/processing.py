"""The verbalized method, run: ask for stated probabilities, call the model
once, read the reply.

One generation per sample, at temperature 0. Works with any chat model. The
probabilities are whatever the model writes, so they tend to be round
numbers (0.8, 0.95) and overconfident.
"""

from inspect_ai.model import Model
from inspect_ai.solver import Solver, solver

from inspect_proba.asking.questions import Questions, check_question_names
from inspect_proba.asking.reply_format import reply_prompt, reply_schema
from inspect_proba.asking.settings import AskSettings
from inspect_proba.asking.state import State
from inspect_proba.methods.solver import answering_solver
from inspect_proba.methods.verbalized.asking import VERBALIZED
from inspect_proba.methods.verbalized.reading import answers_from_verbalized_reply
from inspect_proba.reading.answers import Answers, every_question_unanswered

METHOD = "verbalized"


async def ask_verbalized(
    model: Model, state: State, questions: Questions, settings: AskSettings
) -> Answers:
    """Ask once for stated probabilities; no answers if the reply can't be read."""
    check_question_names(questions)
    config = settings.reply_config(reply_schema(questions, VERBALIZED))
    prompt = reply_prompt(state, questions, VERBALIZED, settings.framing)
    output = await model.generate(prompt, config=config)
    answers = answers_from_verbalized_reply(output.completion, questions)
    diagnostics = {"reply": output.completion}
    if answers is None:
        unanswered = every_question_unanswered(questions, "unreadable reply")
        return Answers(method=METHOD, unanswered=unanswered, diagnostics=diagnostics)
    return Answers(method=METHOD, answers=answers, diagnostics=diagnostics)


@solver
def verbalized(questions: Questions, settings: AskSettings = AskSettings()) -> Solver:
    """Solver: the model states a probability for every answer."""
    return answering_solver(ask_verbalized, questions, settings)

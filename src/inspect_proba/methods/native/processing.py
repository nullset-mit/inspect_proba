"""The native method, run: hand the typed questions to the model and take
the answers and probabilities it reports itself. One call per sample; needs a
model that answers natively, such as Jev (``typesafe/jev-latest``).
"""

from inspect_ai.model import GenerateConfig, Model
from inspect_ai.solver import Solver, solver

from inspect_proba.asking.questions import Questions, check_question_names
from inspect_proba.asking.settings import AskSettings
from inspect_proba.asking.state import State
from inspect_proba.methods.native.asking import handoff_message
from inspect_proba.methods.native.reading import answers_from_output
from inspect_proba.methods.solver import answering_solver
from inspect_proba.reading.answers import Answers, every_question_unanswered

METHOD = "native"


async def ask_native(
    model: Model, state: State, questions: Questions, settings: AskSettings
) -> Answers:
    """Hand over the questions and take the model's answers (none if its service failed)."""
    check_question_names(questions)
    output = await model.generate([handoff_message(state, questions)], config=GenerateConfig())
    answers = answers_from_output(output)
    if answers is None:
        unanswered = every_question_unanswered(questions, "the service returned no answers")
        return Answers(method=METHOD, unanswered=unanswered)
    return answers


@solver
def native(questions: Questions, settings: AskSettings = AskSettings()) -> Solver:
    """Solver: the model answers the typed questions with its own probabilities."""
    return answering_solver(ask_native, questions, settings)

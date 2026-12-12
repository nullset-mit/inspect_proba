"""Running a method as an Inspect solver.

Each method is an async function `ask(model, state, questions, settings)`
returning Answers, so it can be called directly (for instance on a grader
model). This module wraps such a function as a solver: it takes the state
from the sample, asks the model under test, and stores the answers in the
sample's metadata, where `answers_from_metadata` finds them again.
"""

from collections.abc import Callable, Coroutine
from typing import Any

from inspect_ai.model import Model, ModelOutput, get_model
from inspect_ai.solver import Generate, Solver, TaskState

from inspect_proba.asking.questions import Questions, check_question_names
from inspect_proba.asking.settings import AskSettings
from inspect_proba.asking.state import State
from inspect_proba.reading.answers import Answers, answers_to_metadata

Ask = Callable[[Model, State, Questions, AskSettings], Coroutine[Any, Any, Answers]]

# Where a sample keeps its state; samples without it are asked about their input text.
STATE_KEY = "state"


def state_of_sample(sample: TaskState) -> State:
    """The state a sample asks about: its metadata's "state", else its input text."""
    metadata: dict[str, Any] = sample.metadata or {}
    return metadata.get(STATE_KEY, sample.input_text)


def answering_solver(ask: Ask, questions: Questions, settings: AskSettings) -> Solver:
    """A solver that asks the model under test with `ask` and stores the answers."""
    # Each ask_* checks the questions too; checking here as well makes a bad
    # task fail when it is built rather than at its first sample.
    check_question_names(questions)

    # Inspect calls solvers with the sample's TaskState as `state`; it is not
    # the `state` the questions are about, which state_of_sample extracts.
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        model = get_model()
        answers = await ask(model, state_of_sample(state), questions, settings)
        state.metadata.update(answers_to_metadata(answers))
        state.output = ModelOutput.from_content(str(model), answers.model_dump_json())
        return state

    return solve

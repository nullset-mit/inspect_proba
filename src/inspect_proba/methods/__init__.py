"""The ways of getting probabilities out of a model, by name.

Each method is a folder with three files: asking.py (the prompt, before the
call), reading.py (the reply, after it) and processing.py (running the call).
processing.py defines an `ask_*` function with the signature of `Ask` in
solver.py, (model, state, questions, settings) -> Answers, which can be called
with any model, such as a grader (ASK_BY_METHOD), and a registered solver for
tasks (SOLVER_BY_METHOD). A new method adds a folder here and one entry in
each table.

| method     | probabilities from                    | needs log-probabilities |
|------------|---------------------------------------|-------------------------|
| verbalized | probabilities the model writes        | no                      |
| sampled    | vote shares over several plain answers | no                      |
"""

from inspect_proba.asking.settings import AskSettings
from inspect_proba.methods.sampled import ask_sampled, sampled
from inspect_proba.methods.solver import Ask, answering_solver
from inspect_proba.methods.verbalized import ask_verbalized, verbalized

ASK_BY_METHOD: dict[str, Ask] = {
    "verbalized": ask_verbalized,
    "sampled": ask_sampled,
}

# The registered solver for each method, for tasks that let the user pick one.
SOLVER_BY_METHOD = {
    "verbalized": verbalized,
    "sampled": sampled,
}

__all__ = [
    "ASK_BY_METHOD",
    "SOLVER_BY_METHOD",
    "Ask",
    "AskSettings",
    "answering_solver",
    "ask_sampled",
    "ask_verbalized",
    "sampled",
    "verbalized",
]

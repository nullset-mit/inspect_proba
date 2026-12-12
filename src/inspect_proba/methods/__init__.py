"""The ways of getting probabilities out of a model, by name.

Each method is a folder holding what is particular to it: asking.py (its own
prompt or the orders it asks in, before the call), reading.py (its own
calculation, after the call) and processing.py (running the call). Pieces two
methods share live in asking/ and reading/ (and coded_calls.py), so a method
folder may lack asking.py. processing.py defines an `ask_*` function with the
signature of `Ask` in solver.py, (model, state, questions, settings) ->
Answers, which can be called with any model, such as a grader
(ASK_BY_METHOD), and a registered solver for tasks (SOLVER_BY_METHOD). A new method adds a folder here and one entry in
each table.

| method            | probabilities from                                    | log-probabilities |
|-------------------|-------------------------------------------------------|-------------------|
| verbalized        | probabilities the model writes                        | not needed        |
| sampled           | vote shares over several plain answers                | not needed        |
| stated_confidence | an answer, then how sure it is (no spread over options) | not needed      |
| native            | the model's own typed answers, such as Jev's          | not needed        |
| option            | each answer code's probability as the first token     | needed            |
| p_true            | "is this proposed answer correct?" for every answer   | needed            |
"""

from inspect_proba.asking.settings import AskSettings
from inspect_proba.methods.native import ask_native, native
from inspect_proba.methods.option import ask_option, option
from inspect_proba.methods.p_true import ask_p_true, p_true
from inspect_proba.methods.sampled import ask_sampled, sampled
from inspect_proba.methods.solver import Ask, answering_solver
from inspect_proba.methods.stated_confidence import ask_stated_confidence, stated_confidence
from inspect_proba.methods.verbalized import ask_verbalized, verbalized

ASK_BY_METHOD: dict[str, Ask] = {
    "verbalized": ask_verbalized,
    "sampled": ask_sampled,
    "stated_confidence": ask_stated_confidence,
    "native": ask_native,
    "option": ask_option,
    "p_true": ask_p_true,
}

# The registered solver for each method, for tasks that let the user pick one.
SOLVER_BY_METHOD = {
    "verbalized": verbalized,
    "sampled": sampled,
    "stated_confidence": stated_confidence,
    "native": native,
    "option": option,
    "p_true": p_true,
}

__all__ = [
    "ASK_BY_METHOD",
    "SOLVER_BY_METHOD",
    "Ask",
    "AskSettings",
    "answering_solver",
    "ask_native",
    "ask_option",
    "ask_p_true",
    "ask_sampled",
    "ask_stated_confidence",
    "ask_verbalized",
    "native",
    "option",
    "p_true",
    "sampled",
    "stated_confidence",
    "verbalized",
]

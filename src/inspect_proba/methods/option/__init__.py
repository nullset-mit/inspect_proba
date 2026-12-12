"""The option method: the probability of each answer code as the model's first token.

asking.py builds a prompt per question and order, reading.py reads the code
probabilities and averages them, and processing.py runs the calls and
provides the solver.
"""

from inspect_proba.methods.option.processing import ask_option, option

__all__ = ["ask_option", "option"]

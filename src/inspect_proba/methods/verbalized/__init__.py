"""The verbalized method: the model states its probabilities.

asking.py builds the prompt, reading.py turns the reply into answers, and
processing.py runs the call and provides the solver.
"""

from inspect_proba.methods.verbalized.processing import ask_verbalized, verbalized

__all__ = ["ask_verbalized", "verbalized"]

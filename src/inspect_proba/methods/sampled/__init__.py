"""The sampled method: the model answers several times and the answers are counted.

asking.py builds the prompt, reading.py reads each reply and counts the
answers, and processing.py runs the calls and provides the solver.
"""

from inspect_proba.methods.sampled.processing import ask_sampled, sampled

__all__ = ["ask_sampled", "sampled"]

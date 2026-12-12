"""The P(True) method: propose each answer and ask whether it is correct.

asking.py builds a true/false question per proposal and order, reading.py
turns P(True) into answers, and processing.py runs the calls (with the
option method's coded asking) and provides the solver.
"""

from inspect_proba.methods.p_true.processing import ask_p_true, p_true

__all__ = ["ask_p_true", "p_true"]

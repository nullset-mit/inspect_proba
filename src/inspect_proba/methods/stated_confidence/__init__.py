"""The stated-confidence method: the model answers, then says how sure it is.

asking.py builds both prompts, reading.py reads both replies and combines
them, and processing.py runs the two turns and provides the solver.
"""

from inspect_proba.methods.stated_confidence.processing import (
    ask_stated_confidence,
    stated_confidence,
)

__all__ = ["ask_stated_confidence", "stated_confidence"]

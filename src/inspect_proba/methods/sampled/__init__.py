"""The sampled method: the model answers several times and the answers are counted.

It asks the shared plain-answer prompt (asking/plain_answer.py) and reads
each reply with reading/plain_answers.py; reading.py here counts the answers
into probabilities, and processing.py runs the calls and provides the solver.
"""

from inspect_proba.methods.sampled.processing import ask_sampled, sampled

__all__ = ["ask_sampled", "sampled"]

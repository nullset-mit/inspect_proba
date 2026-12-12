"""Turning probabilities over a question's options into its answer.

Every method that asks a Choice or a Score ends with a probability for each
option name; this is the one place that turns those into a ChoiceAnswer or,
for a Score's levels "0", "1", ..., a ScoreAnswer.
"""

from inspect_proba.asking.questions import Choice, OptionQuestion
from inspect_proba.reading.answers.choice_answer import (
    ChoiceAnswer,
    choice_answer_from_probabilities,
)
from inspect_proba.reading.answers.score_answer import ScoreAnswer, score_answer_from_probabilities


def answer_from_option_probabilities(
    question: OptionQuestion, probabilities: dict[str, float]
) -> ChoiceAnswer | ScoreAnswer:
    """The answer implied by each option's probability."""
    if isinstance(question, Choice):
        return choice_answer_from_probabilities(probabilities)
    by_level = {int(name): probability for name, probability in probabilities.items()}
    return score_answer_from_probabilities(by_level)


def answer_from_chosen_option(
    question: OptionQuestion, chosen: str, confidence: float
) -> ChoiceAnswer | ScoreAnswer:
    """The answer from a chosen option and the confidence in it, with no other probabilities."""
    if isinstance(question, Choice):
        return ChoiceAnswer(choice=chosen, confidence=confidence, probabilities=None)
    level = int(chosen)
    return ScoreAnswer(score=level, level=level, confidence=confidence)

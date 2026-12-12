"""The answer to a Score question: the score, how confident, and each level's
probability when the method gives one."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class ScoreAnswer(BaseModel):
    """An answer to a Score question.

    Attributes:
        score: The expected level (levels weighted by their probabilities), or
            the chosen level for a method that gives no probabilities.
        level: The most likely level.
        confidence: The probability of the most likely level.
        probabilities: Each level's probability, keyed by level from 0, or
            None for a method that only rates its own answer (stated confidence).
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["score"] = "score"
    score: float
    level: int
    confidence: float
    probabilities: dict[int, float] | None = None


def score_answer_from_probabilities(probabilities: dict[int, float]) -> ScoreAnswer:
    """The answer a distribution over levels implies: its expected level and most likely level."""
    level = max(probabilities, key=lambda each: probabilities[each])
    expected = sum(each * probability for each, probability in probabilities.items())
    return ScoreAnswer(
        score=expected,
        level=level,
        confidence=probabilities[level],
        probabilities=probabilities,
    )

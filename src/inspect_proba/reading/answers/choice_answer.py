"""The answer to a Choice question: the chosen option, how confident, and
the probability of every option when the method gives one."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class ChoiceAnswer(BaseModel):
    """An answer to a Choice question.

    Attributes:
        choice: The chosen option, the most likely one.
        confidence: The probability that the choice is right.
        probabilities: Every option's probability, or None for a method that
            only rates its own choice (stated confidence).
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["choice"] = "choice"
    choice: str
    confidence: float
    probabilities: dict[str, float] | None = None


def choice_answer_from_probabilities(probabilities: dict[str, float]) -> ChoiceAnswer:
    """The answer a distribution implies: its most likely option and that option's probability."""
    choice = max(probabilities, key=lambda option: probabilities[option])
    return ChoiceAnswer(
        choice=choice,
        confidence=probabilities[choice],
        probabilities=probabilities,
    )

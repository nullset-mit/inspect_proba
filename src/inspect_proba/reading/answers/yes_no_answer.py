"""The answer to a YesNo question: the probability of yes."""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class YesNoAnswer(BaseModel):
    """An answer to a YesNo question.

    Attributes:
        probability: The probability that the answer is yes, from 0 to 1.
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["yes_no"] = "yes_no"
    probability: float

    def says_yes(self, threshold: float = 0.5) -> bool:
        """Whether the answer counts as yes at this threshold."""
        return self.probability >= threshold

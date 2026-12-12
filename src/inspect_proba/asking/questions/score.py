"""A question answered on an ordered scale, such as a 0-4 rubric.

Every method asks it like a Choice whose options are the levels "0", "1", ...
(see options.py); the answer is a ScoreAnswer with the expected level.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator


class Score(BaseModel):
    """Rate something on an ordered rubric.

    Attributes:
        instructions: The question, as the model will read it.
        criteria: One description per level, from level 0 upwards.
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["score"] = "score"
    instructions: str
    criteria: list[str]

    @field_validator("criteria")
    @classmethod
    def at_least_one_level(cls, criteria: list[str]) -> list[str]:
        """A rubric needs at least one level."""
        if not criteria:
            raise ValueError("a Score needs at least one level in its criteria")
        return criteria

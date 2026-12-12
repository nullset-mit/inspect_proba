"""A question whose answer is yes or no.

Example: "Does the label incorrect_number apply to the headline?" Every
method returns the probability of yes.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict


class YesNoCriteria(BaseModel):
    """What a yes and a no mean, when the instructions alone don't say."""

    model_config = ConfigDict(frozen=True)

    yes: str | None = None
    no: str | None = None


class YesNo(BaseModel):
    """A yes/no question.

    Attributes:
        instructions: The question, as the model will read it.
        criteria: Optional descriptions of what counts as yes and as no.
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["yes_no"] = "yes_no"
    instructions: str
    criteria: YesNoCriteria = YesNoCriteria()

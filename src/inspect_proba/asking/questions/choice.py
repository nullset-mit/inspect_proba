"""A question whose answer is one of several named options.

Example: "How does the article relate to the headline?" with the options
support, neutral and contradict. Every method returns a probability for each
option.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator


class Choice(BaseModel):
    """Pick one of several named options.

    Attributes:
        instructions: The question, as the model will read it.
        criteria: Each option's name and what it means (or None to give
            only the name).
    """

    model_config = ConfigDict(frozen=True)

    type: Literal["choice"] = "choice"
    instructions: str
    criteria: dict[str, str | None]

    @field_validator("criteria")
    @classmethod
    def at_least_two_options(cls, criteria: dict[str, str | None]) -> dict[str, str | None]:
        """A choice needs two or more options to choose between."""
        if len(criteria) < 2:
            raise ValueError("a Choice needs at least two options in its criteria")
        return criteria

    def option_names(self) -> list[str]:
        """The options, in the order they were given."""
        return list(self.criteria)

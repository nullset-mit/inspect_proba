"""Settings shared by the methods, gathered in one place so that every
method takes the same four arguments: model, state, questions, settings.
Each method uses the fields that apply to it."""

from dataclasses import dataclass
from typing import Literal

from inspect_ai.model import GenerateConfig, ResponseSchema

# The reasoning efforts Inspect accepts.
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


@dataclass(frozen=True)
class AskSettings:
    """How to ask.

    Attributes:
        structured_output: Ask the server for JSON matching a schema. Turn off
            for servers without structured output; replies are then searched
            for their JSON.
        max_tokens: The cap on each reply.
        reasoning_effort: The model's reasoning effort, if it has one.
        framing: A sentence introducing the material, such as "You will read
            a news article and a headline written for it."; a neutral one is
            used when it is None.
        runs: How many answers the sampled method draws.
        sampling_temperature: The temperature of those draws.
        smoothing: Added to every vote count, so no answer gets probability 0.
    """

    structured_output: bool = True
    max_tokens: int = 600
    reasoning_effort: ReasoningEffort | None = None
    framing: str | None = None
    runs: int = 10
    sampling_temperature: float = 1.0
    smoothing: float = 0.5

    def reply_config(self, schema: ResponseSchema, temperature: float = 0.0) -> GenerateConfig:
        """Generation settings for a JSON reply, at temperature 0 unless given."""
        return GenerateConfig(
            temperature=temperature,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
            response_schema=schema if self.structured_output else None,
        )

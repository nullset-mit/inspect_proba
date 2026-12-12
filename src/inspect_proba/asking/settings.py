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
    """

    structured_output: bool = True
    max_tokens: int = 600
    reasoning_effort: ReasoningEffort | None = None
    framing: str | None = None

    def reply_config(self, schema: ResponseSchema) -> GenerateConfig:
        """Generation settings for a JSON reply, at temperature 0."""
        return GenerateConfig(
            temperature=0.0,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
            response_schema=schema if self.structured_output else None,
        )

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
        top_logprobs: How many likely first tokens to ask for (option method).
        choice_orders: How the option method orders a Choice's options:
            "rotations" (every cyclic order, one request per option) or
            "given_and_reversed" (two requests, but position bias only
            partly cancels).
    """

    structured_output: bool = True
    max_tokens: int = 600
    reasoning_effort: ReasoningEffort | None = None
    framing: str | None = None
    runs: int = 10
    sampling_temperature: float = 1.0
    smoothing: float = 0.5
    top_logprobs: int = 20
    choice_orders: Literal["rotations", "given_and_reversed"] = "rotations"

    def reply_config(self, schema: ResponseSchema, temperature: float = 0.0) -> GenerateConfig:
        """Generation settings for a JSON reply, at temperature 0 unless given."""
        return GenerateConfig(
            temperature=temperature,
            max_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
            response_schema=schema if self.structured_output else None,
        )

    def next_token_config(self) -> GenerateConfig:
        """Generation settings for reading next-token probabilities: one token,
        with the likely tokens' log-probabilities. Temperature 1, so that the
        reported probabilities are the model's own on servers that report them
        after temperature scaling."""
        return GenerateConfig(
            temperature=1.0,
            max_tokens=1,
            logprobs=True,
            top_logprobs=self.top_logprobs,
        )

    def __post_init__(self) -> None:
        """Reject settings no method could use, before any model is called."""
        checks = {
            "max_tokens must be at least 1": self.max_tokens >= 1,
            "runs must be at least 1": self.runs >= 1,
            "sampling_temperature must not be negative": self.sampling_temperature >= 0,
            "smoothing must not be negative": self.smoothing >= 0,
            "top_logprobs must be at least 1": self.top_logprobs >= 1,
            "choice_orders must be rotations or given_and_reversed": self.choice_orders
            in ("rotations", "given_and_reversed"),
        }
        problems = [problem for problem, ok in checks.items() if not ok]
        if problems:
            raise ValueError("; ".join(problems))

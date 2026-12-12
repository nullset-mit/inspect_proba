"""Stand-ins for models, so tests run without network or downloads."""

import math
from collections.abc import Callable

from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessage,
    ChatMessageAssistant,
    GenerateConfig,
    Logprob,
    Logprobs,
    ModelOutput,
    TopLogprob,
)

from inspect_proba import (
    Answers,
    Choice,
    ChoiceAnswer,
    Questions,
    Score,
    ScoreAnswer,
    YesNo,
    YesNoAnswer,
    YesNoCriteria,
)

VERDICT = Choice(
    instructions="How does the article relate to the headline?",
    criteria={
        "support": "The article supports it.",
        "neutral": "Neither.",
        "contradict": "The article contradicts it.",
    },
)
NUMBERS = YesNo(
    instructions="Does the headline get a number wrong?",
    criteria=YesNoCriteria(yes="A number is wrong.", no="The numbers are right."),
)
QUESTIONS: Questions = {"verdict": VERDICT, "numbers": NUMBERS}
URGENCY = Score(
    instructions="How urgent is a correction?",
    criteria=["Can wait", "This week", "Today"],
)
RUBRIC: Questions = {"urgency": URGENCY}
STATE = {"article": "Prices rose 3%.", "headline": "Prices rise 3%"}


def prompt_text(prompt: str | list[ChatMessage]) -> str:
    """The text of a prompt, whether a string or a list of messages."""
    if isinstance(prompt, str):
        return prompt
    return "\n".join(message.text for message in prompt)


def choice_in(answers: Answers, name: str) -> ChoiceAnswer:
    """The answer to a Choice question, which the test expects to exist."""
    answer = answers.choice_answer(name)
    assert answer is not None, f"no Choice answer for {name}"
    return answer


def score_in(answers: Answers, name: str) -> ScoreAnswer:
    """The answer to a Score question, which the test expects to exist."""
    answer = answers.score_answer(name)
    assert answer is not None, f"no Score answer for {name}"
    return answer


def yes_no_in(answers: Answers, name: str) -> YesNoAnswer:
    """The answer to a YesNo question, which the test expects to exist."""
    answer = answers.yes_no_answer(name)
    assert answer is not None, f"no YesNo answer for {name}"
    return answer


class FakeModel:
    """A model whose reply to each prompt comes from a function of the prompt text.

    Records every prompt and config it was given.
    """

    def __init__(self, reply: Callable[[str], str | ModelOutput]):
        self.reply = reply
        self.prompts: list[str] = []
        self.configs: list[GenerateConfig] = []

    def __str__(self) -> str:
        return "fake/model"

    async def generate(
        self, prompt: str | list[ChatMessage], config: GenerateConfig = GenerateConfig()
    ) -> ModelOutput:
        text = prompt_text(prompt)
        self.prompts.append(text)
        self.configs.append(config)
        reply = self.reply(text)
        return reply if isinstance(reply, ModelOutput) else ModelOutput.from_content("fake", reply)


def next_token_output(probabilities: dict[str, float]) -> ModelOutput:
    """A one-token reply whose likely first tokens have these probabilities."""
    tokens = [TopLogprob(token=t, logprob=math.log(p)) for t, p in probabilities.items() if p > 0]
    best = max(tokens, key=lambda top: top.logprob)
    logprob = Logprob(token=best.token, logprob=best.logprob, top_logprobs=tokens)
    choice = ChatCompletionChoice(
        message=ChatMessageAssistant(content=best.token),
        logprobs=Logprobs(content=[logprob]),
    )
    return ModelOutput(model="fake", choices=[choice])

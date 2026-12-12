"""Jev, TypeSafe AI's judging model, answering inspect-proba's typed questions.

Questions map one to one: Choice to TypeSafe's Choice, YesNo to its yes/no
question ("noul"), Score to Score. The answers keep TypeSafe's probabilities;
a Choice's or Score's confidence is the chosen option's probability, since
TypeSafe's own "confidence" field is a score for flagging answers for review.
"""

from typing import Any

from inspect_ai.model import ChatMessage, GenerateConfig, ModelAPI, ModelOutput
from inspect_ai.tool import ToolChoice, ToolInfo
from typesafe_sdk import AsyncTypeSafeClient, Noul, NoulCriteria, TypeSafeError
from typesafe_sdk import Choice as TypeSafeChoice
from typesafe_sdk import Score as TypeSafeScore

from inspect_proba.asking.questions import Choice, Question, Questions, YesNo
from inspect_proba.methods.native.asking import read_handoff
from inspect_proba.methods.native.reading import answers_output
from inspect_proba.reading.answers import (
    Answer,
    Answers,
    YesNoAnswer,
    choice_answer_from_probabilities,
    score_answer_from_probabilities,
)

METHOD = "native"


def noul_criteria(question: YesNo) -> NoulCriteria | None:
    """What yes and no mean, as TypeSafe's yes/no criteria (None if undescribed)."""
    criteria: NoulCriteria = {}
    if question.criteria.yes:
        criteria["true"] = question.criteria.yes
    if question.criteria.no:
        criteria["false"] = question.criteria.no
    return criteria or None


def typesafe_question(question: Question) -> Any:
    """The TypeSafe question for one of ours."""
    if isinstance(question, Choice):
        return TypeSafeChoice(instructions=question.instructions, criteria=question.criteria)
    if isinstance(question, YesNo):
        return Noul(instructions=question.instructions, criteria=noul_criteria(question))
    return TypeSafeScore(instructions=question.instructions, criteria=question.criteria)


def answer_from_response(name: str, question: Question, response: Any) -> Answer:
    """Our answer to one question, from TypeSafe's response."""
    if isinstance(question, Choice):
        return choice_answer_from_probabilities(dict(response.choices[name].probabilities))
    if isinstance(question, YesNo):
        return YesNoAnswer(probability=response.nouls[name].noul)
    probabilities = response.scores[name].probabilities
    return score_answer_from_probabilities({int(level): p for level, p in probabilities.items()})


async def ask_typesafe(model_name: str, state: Any, questions: Questions) -> Answers | None:
    """Jev's answers to the questions, or None if the API call failed."""
    try:
        async with AsyncTypeSafeClient(model=model_name) as client:
            response = await client.system_one(
                state=state,
                questions={name: typesafe_question(q) for name, q in questions.items()},
            )
    except TypeSafeError:
        return None
    answers = {name: answer_from_response(name, q, response) for name, q in questions.items()}
    return Answers(method=METHOD, answers=answers, diagnostics={"model": response.model})


class TypeSafeAPI(ModelAPI):
    """Inspect's view of a Jev model: typed questions in (see methods/native), answers out."""

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),
        **model_args: Any,
    ) -> None:
        super().__init__(model_name, base_url, api_key, ["TYPESAFE_API_KEY"], config)

    async def generate(
        self,
        input: list[ChatMessage],
        tools: list[ToolInfo],
        tool_choice: ToolChoice,
        config: GenerateConfig,
    ) -> ModelOutput:
        """Answer the handed-over questions; refuse ordinary chat."""
        handoff = read_handoff(input)
        if handoff is None:
            raise ValueError("typesafe models answer typed questions only: use the native method")
        state, questions = handoff
        answers = await ask_typesafe(self.model_name, state, questions)
        return answers_output(f"typesafe/{self.model_name}", answers)

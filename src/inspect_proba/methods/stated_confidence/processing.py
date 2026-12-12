"""The stated-confidence method, run: two turns of one conversation (Tian et
al., 2023). The model answers each question at temperature 0, then says how
likely each answer is to be correct. Works with any chat model; costs two
generations per sample.
"""

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageUser, Model
from inspect_ai.solver import Solver, solver

from inspect_proba.asking.plain_answer import PLAIN_ANSWER
from inspect_proba.asking.questions import Questions, check_question_names
from inspect_proba.asking.reply_format import reply_prompt, reply_schema
from inspect_proba.asking.settings import AskSettings
from inspect_proba.asking.state import State
from inspect_proba.methods.solver import answering_solver
from inspect_proba.methods.stated_confidence.asking import confidence_prompt, confidence_schema
from inspect_proba.methods.stated_confidence.reading import (
    answers_with_confidences,
    confidences_from_reply,
)
from inspect_proba.reading.answers import Answers, every_question_unanswered
from inspect_proba.reading.plain_answers import plain_answers_from_reply

METHOD = "stated_confidence"


async def answer_turn(
    model: Model, prompt: str, questions: Questions, settings: AskSettings
) -> list[ChatMessage]:
    """The first turn: the prompt and the model's reply to it."""
    config = settings.reply_config(reply_schema(questions, PLAIN_ANSWER))
    output = await model.generate(prompt, config=config)
    return [ChatMessageUser(content=prompt), ChatMessageAssistant(content=output.completion)]


async def confidence_turn(
    model: Model, conversation: list[ChatMessage], questions: Questions, settings: AskSettings
) -> str:
    """The second turn: the model's reply when asked how sure it is."""
    question = ChatMessageUser(content=confidence_prompt(questions))
    config = settings.reply_config(confidence_schema(questions))
    output = await model.generate([*conversation, question], config=config)
    return output.completion


async def ask_stated_confidence(
    model: Model, state: State, questions: Questions, settings: AskSettings
) -> Answers:
    """Ask for answers, then a confidence in each; no answers if either reply can't be read."""
    check_question_names(questions)
    prompt = reply_prompt(state, questions, PLAIN_ANSWER, settings.framing)
    conversation = await answer_turn(model, prompt, questions, settings)
    answer_reply = conversation[-1].text
    plain = plain_answers_from_reply(answer_reply, questions)
    if plain is None:
        unanswered = every_question_unanswered(questions, "unreadable answer")
        return Answers(
            method=METHOD, unanswered=unanswered, diagnostics={"answer_reply": answer_reply}
        )
    confidence_reply = await confidence_turn(model, conversation, questions, settings)
    confidences = confidences_from_reply(confidence_reply, questions)
    diagnostics = {"answer_reply": answer_reply, "confidence_reply": confidence_reply}
    if confidences is None:
        unanswered = every_question_unanswered(questions, "unreadable confidences")
        return Answers(method=METHOD, unanswered=unanswered, diagnostics=diagnostics)
    answers = answers_with_confidences(plain, confidences, questions)
    return Answers(method=METHOD, answers=answers, diagnostics=diagnostics)


@solver
def stated_confidence(questions: Questions, settings: AskSettings = AskSettings()) -> Solver:
    """Solver: the model answers, then states how likely each answer is to be right."""
    return answering_solver(ask_stated_confidence, questions, settings)

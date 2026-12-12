import pytest
from fakes import QUESTIONS, STATE
from inspect_ai.model import ChatMessageUser, ModelOutput

from inspect_proba import Answers, YesNoAnswer
from inspect_proba.methods.native.asking import handoff_message, read_handoff
from inspect_proba.methods.native.reading import answers_from_output, answers_output


def test_the_questions_travel_as_data_with_a_readable_summary():
    message = handoff_message(STATE, QUESTIONS)
    assert "<article>" in message.text and "Typed questions: verdict, numbers" in message.text
    assert read_handoff([ChatMessageUser(content="earlier"), message]) == (STATE, QUESTIONS)
    assert read_handoff([ChatMessageUser(content="plain chat")]) is None


def test_answers_come_back_in_the_output():
    answers = Answers(method="native", answers={"numbers": YesNoAnswer(probability=0.3)})
    assert answers_from_output(answers_output("typesafe/jev", answers)) == answers
    # The service failed: no answers, but no error either.
    assert answers_from_output(answers_output("typesafe/jev", None)) is None


def test_a_chat_model_that_ignores_the_handoff_is_an_error():
    with pytest.raises(ValueError, match="doesn't answer typed questions natively"):
        answers_from_output(ModelOutput.from_content("openai/gpt", "hello"))

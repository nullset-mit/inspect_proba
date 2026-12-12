import asyncio

import pytest
from fakes import QUESTIONS, STATE, FakeModel

from inspect_proba import AskSettings
from inspect_proba.methods.native import ask_native


def run(model):
    return asyncio.run(ask_native(model, STATE, QUESTIONS, AskSettings()))


def test_native_refuses_a_chat_model():
    with pytest.raises(ValueError, match="doesn't answer typed questions natively"):
        run(FakeModel(lambda prompt: "hello"))

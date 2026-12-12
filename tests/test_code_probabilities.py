import pytest
from fakes import VERDICT, next_token_output
from inspect_ai.model import ModelOutput

from inspect_proba.methods.option.asking import choice_orders
from inspect_proba.reading.code_probabilities import reply_for


def test_code_probabilities_are_renormalised_and_report_their_mass():
    rotation = choice_orders("verdict", VERDICT, "rotations")[
        0
    ]  # A support, B neutral, C contradict
    # A .3, B .2; " B" with a leading space is another token and doesn't count.
    output = next_token_output({"A": 0.3, "B": 0.2, " B": 0.4, "Sure": 0.1})
    reply = reply_for(rotation, output)
    assert reply.valid_mass == pytest.approx(0.5)
    assert reply.probabilities == pytest.approx({"support": 0.6, "neutral": 0.4, "contradict": 0.0})


def test_a_reply_without_log_probabilities_is_an_error():
    rotation = choice_orders("verdict", VERDICT, "rotations")[0]
    with pytest.raises(ValueError, match="reported no log-probabilities"):
        reply_for(rotation, ModelOutput.from_content("openai/gpt", "A"))

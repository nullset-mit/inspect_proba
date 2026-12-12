import pytest
from fakes import NUMBERS, STATE, URGENCY, VERDICT

from inspect_proba import Choice, YesNo
from inspect_proba.asking.coded_questions import coded_prompt
from inspect_proba.methods.option.asking import (
    all_question_orders,
    choice_orders,
    score_orders,
    yes_no_orders,
)


def choice_rotations(name, question):
    return choice_orders(name, question, "rotations")


def test_a_choice_is_asked_in_every_cyclic_order():
    rotations = choice_rotations("verdict", VERDICT)
    assert [r.options[0].answer for r in rotations] == ["support", "neutral", "contradict"]
    assert all(r.codes() == ["A", "B", "C"] for r in rotations)
    assert rotations[1].answer_for_code("A") == "neutral"


def test_a_choice_can_be_asked_as_given_and_reversed_only():
    given, reversed_ = choice_orders("verdict", VERDICT, "given_and_reversed")
    assert [o.answer for o in given.options] == ["support", "neutral", "contradict"]
    assert [o.answer for o in reversed_.options] == ["contradict", "neutral", "support"]


def test_a_score_is_asked_ascending_and_descending_with_its_level_numbers():
    ascending, descending = score_orders("urgency", URGENCY)
    assert [o.answer for o in ascending.options] == ["0", "1", "2"]
    assert [o.answer for o in descending.options] == ["2", "1", "0"]
    assert ascending.options[2].meaning == "level 2: Today"


def test_a_yes_no_question_is_asked_both_ways_round():
    yes_first, no_first = yes_no_orders("numbers", NUMBERS)
    assert yes_first.codes() == ["Yes", "No"] and no_first.codes() == ["No", "Yes"]


def test_a_coded_prompt_shows_the_material_options_and_reply_rule():
    text = coded_prompt(STATE, choice_rotations("verdict", VERDICT)[0])
    assert "<article>\nPrices rose 3%.\n</article>" in text
    assert "Question: How does the article relate to the headline?" in text
    assert "A: The article supports it." in text
    assert text.endswith("Reply with the option code only.")


def test_options_without_meanings_are_shown_by_name_in_every_order():
    bare = Choice(instructions="Which?", criteria={"support": None, "contradict": None})
    first, second = choice_orders("verdict", bare, "rotations")
    assert coded_prompt(STATE, first) != coded_prompt(STATE, second)
    assert "A: support\nB: contradict" in coded_prompt(STATE, first)
    # A YesNo's code is its own name, so it isn't repeated.
    undescribed = YesNo(instructions="Is a number wrong?")
    assert "Options:\nYes\nNo" in coded_prompt(STATE, yes_no_orders("x", undescribed)[0])


def test_more_options_than_letter_codes_is_rejected_before_asking():
    many = Choice(instructions="Which?", criteria={f"option{i}": None for i in range(27)})
    with pytest.raises(ValueError, match="at most 26"):
        all_question_orders({"many": many}, "rotations")

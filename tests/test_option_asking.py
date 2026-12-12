from fakes import NUMBERS, STATE, URGENCY, VERDICT

from inspect_proba.asking.coded_questions import coded_prompt
from inspect_proba.methods.option.asking import choice_orders, score_orders, yes_no_orders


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

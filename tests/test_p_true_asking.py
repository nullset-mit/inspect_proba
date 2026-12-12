from fakes import NUMBERS, URGENCY, VERDICT

from inspect_proba.methods.p_true.asking import (
    proposal_text,
    proposals,
    true_false_orders,
)


def test_every_option_or_level_is_proposed_and_yes_for_yes_no():
    assert proposals(VERDICT) == ["support", "neutral", "contradict"]
    assert proposals(URGENCY) == ["0", "1", "2"]
    assert proposals(NUMBERS) == ["yes"]


def test_a_proposal_is_shown_with_its_meaning():
    assert "Proposed answer: neutral (Neither.)" in proposal_text(VERDICT, "neutral")
    assert "Proposed answer: level 2 (Today)" in proposal_text(URGENCY, "2")
    yes_no = proposal_text(NUMBERS, "yes")
    # The yes/no definitions come with the proposal, as in every other method.
    assert "   - yes: A number is wrong.\n   - no: The numbers are right." in yes_no
    assert yes_no.endswith("Proposed answer: yes\n\nIs the proposed answer correct?")


def test_each_proposal_is_asked_with_true_first_and_with_false_first():
    true_first, false_first = true_false_orders("verdict", VERDICT, "neutral")
    assert true_first.proposal == "neutral" and true_first.name == "verdict"
    assert true_first.answer_for_code("A") == "true" and false_first.answer_for_code("A") == "false"

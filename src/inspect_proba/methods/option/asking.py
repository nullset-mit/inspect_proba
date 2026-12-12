"""The orders the option method asks each question in, as coded questions
(asking/coded_questions.py).

The method reads the probability of each code as the model's first token.
Models lean toward options by position, so each question is asked in
several orders: a Choice in every cyclic rotation of its options, so each
option appears in each position once (or, with `choice_orders="given_and_reversed"`,
only in the given order and reversed: two requests however many options, but
position bias only partly cancels); a Score with its levels ascending and
descending (rotating an ordered scale would scramble it); a YesNo with yes
first and with no first.
"""

from typing import Literal

from inspect_proba.asking.coded_questions import (
    CodedOption,
    CodedQuestion,
    check_codes_suffice,
    given_and_reversed,
    lettered,
)
from inspect_proba.asking.questions import Choice, Question, Questions, Score, YesNo, options_of

# Bump when the wording changes, so logs say which prompt produced them.
TEMPLATE_VERSION = "option-2"

# How a Choice is ordered: every rotation, or just as given and reversed.
ChoiceOrders = Literal["rotations", "given_and_reversed"]

# A YesNo's codes; each also names the answer it stands for.
YES_CODE, NO_CODE = "Yes", "No"


def choice_orders(name: str, question: Choice, orders: ChoiceOrders) -> list[CodedQuestion]:
    """The Choice in every cyclic order of its options, or as given and reversed."""
    options = list(options_of(question).items())
    if orders == "given_and_reversed":
        return given_and_reversed(name, question.instructions, options)
    return [
        lettered(name, question.instructions, options[shift:] + options[:shift])
        for shift in range(len(options))
    ]


def score_orders(name: str, question: Score) -> list[CodedQuestion]:
    """The Score with its levels ascending, then descending, coded A, B, C, ...

    Each option shows its level number, since the code letters don't."""
    levels = [
        (level, f"level {level}: {meaning}" if meaning else f"level {level}")
        for level, meaning in options_of(question).items()
    ]
    return given_and_reversed(name, question.instructions, levels)


def yes_no_orders(name: str, question: YesNo) -> list[CodedQuestion]:
    """The YesNo with yes first, then with no first, coded (and answered) Yes and No."""
    yes = CodedOption(YES_CODE, YES_CODE, question.criteria.yes)
    no = CodedOption(NO_CODE, NO_CODE, question.criteria.no)
    return [
        CodedQuestion(name, question.instructions, (yes, no)),
        CodedQuestion(name, question.instructions, (no, yes)),
    ]


def question_orders(name: str, question: Question, orders: ChoiceOrders) -> list[CodedQuestion]:
    """Every order one question is asked in."""
    if isinstance(question, Choice):
        return choice_orders(name, question, orders)
    if isinstance(question, Score):
        return score_orders(name, question)
    return yes_no_orders(name, question)


def all_question_orders(questions: Questions, orders: ChoiceOrders) -> list[CodedQuestion]:
    """Every order of every question."""
    check_codes_suffice(questions)
    asked = []
    for name, question in questions.items():
        asked.extend(question_orders(name, question, orders))
    return asked

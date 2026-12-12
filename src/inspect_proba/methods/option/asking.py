"""Asking with coded options: each question on its own, its options listed
under codes, and "Reply with the option code only."

The option method reads the probability of each code as the model's first
token. Models lean toward options by position, so each question is asked in
several orders: a Choice in every cyclic rotation of its options, so each
option appears in each position once (or, with `choice_orders="given_and_reversed"`,
only in the given order and reversed: two requests however many options, but
position bias only partly cancels); a Score with its levels ascending and
descending (rotating an ordered scale would scramble it); a YesNo with yes
first and with no first.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from inspect_proba.asking.questions import Choice, Question, Questions, Score, YesNo, options_of
from inspect_proba.asking.reply_format import DEFAULT_FRAMING
from inspect_proba.asking.state import State, render_state

# Bump when the wording changes, so logs say which prompt produced them.
TEMPLATE_VERSION = "option-1"
LETTER_CODES = [chr(ord("A") + index) for index in range(26)]
# How a Choice is ordered: every rotation, or just as given and reversed.
ChoiceOrders = Literal["rotations", "given_and_reversed"]
# A YesNo's codes; each also names the answer it stands for.
YES_CODE, NO_CODE = "Yes", "No"


@dataclass(frozen=True)
class CodedOption:
    """One option as shown in a prompt: its code, the answer it stands for, its meaning."""

    code: str
    answer: str
    meaning: str | None


@dataclass(frozen=True)
class CodedQuestion:
    """One question asked with its options in one particular order.

    Attributes:
        name: The question's name, which its answer will be filed under.
        instructions: The question text.
        options: The options in the order shown.
        proposal: For the p_true method, the answer being proposed; else None.
    """

    name: str
    instructions: str
    options: tuple[CodedOption, ...]
    proposal: str | None = None

    def codes(self) -> list[str]:
        """The codes the model may reply with."""
        return [option.code for option in self.options]

    def answer_for_code(self, code: str) -> str:
        """The answer a code stands for in this ordering."""
        return next(option.answer for option in self.options if option.code == code)


def lettered(
    name: str, instructions: str, ordered: Sequence[tuple[str, str | None]]
) -> CodedQuestion:
    """A question whose options, in this order, are coded A, B, C, ..."""
    coded = tuple(
        CodedOption(code, answer, meaning)
        for code, (answer, meaning) in zip(LETTER_CODES, ordered, strict=False)
    )
    return CodedQuestion(name, instructions, coded)


def given_and_reversed(
    name: str, instructions: str, options: Sequence[tuple[str, str | None]]
) -> list[CodedQuestion]:
    """The options in the order given, then reversed, coded A, B, C, ..."""
    reversed_options = list(reversed(options))
    return [lettered(name, instructions, options), lettered(name, instructions, reversed_options)]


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
        (level, f"level {level}: {meaning}") for level, meaning in options_of(question).items()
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
    asked = []
    for name, question in questions.items():
        asked.extend(question_orders(name, question, orders))
    return asked


def option_line(option: CodedOption) -> str:
    """One option as a line of the prompt."""
    return f"{option.code}: {option.meaning}" if option.meaning else option.code


def coded_prompt(state: State, question: CodedQuestion, framing: str | None = None) -> str:
    """The prompt for one ordering of one question."""
    options = "\n".join(option_line(option) for option in question.options)
    return "\n\n".join(
        [
            framing or DEFAULT_FRAMING,
            render_state(state),
            f"Question: {question.instructions}",
            f"Options:\n{options}",
            "Reply with the option code only.",
        ]
    )

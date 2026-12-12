"""Coded questions: one question on its own, its options listed under codes,
and "Reply with the option code only.", so that the model's first token is
its answer. The option and P(True) methods both ask these; each decides
which questions to code and in which orders.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from inspect_proba.asking.reply_format import DEFAULT_FRAMING
from inspect_proba.asking.state import State, render_state

LETTER_CODES = [chr(ord("A") + index) for index in range(26)]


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

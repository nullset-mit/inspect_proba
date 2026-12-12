"""What each answer to a question means, written out for a prompt.

Methods word their own requests (a probability for each option, a plain
choice, ...), but list the answers the same way: one indented line per
option or level, with its meaning, and for a YesNo the meanings of yes and
no where they are described.
"""

from inspect_proba.asking.questions import Question, YesNo, options_of


def meanings_of(question: Question) -> dict[str, str | None]:
    """What each answer means: every option or level, or yes and no where described."""
    if isinstance(question, YesNo):
        described = {"yes": question.criteria.yes, "no": question.criteria.no}
        return {answer: meaning for answer, meaning in described.items() if meaning}
    return options_of(question)


def meaning_lines(question: Question) -> list[str]:
    """One indented line per answer, with its meaning when it has one."""
    return [
        f"   - {answer}: {meaning}" if meaning else f"   - {answer}"
        for answer, meaning in meanings_of(question).items()
    ]


def question_block(name: str, question: Question, request: str) -> str:
    """One question: its name, instructions and what the method asks for, then the
    meanings of its answers."""
    first_line = f"{name}: {question.instructions} {request}"
    return "\n".join([first_line, *meaning_lines(question)])


def english_list(names: list[str]) -> str:
    """Names joined for a sentence: "a", "a and b", "a, b and c"."""
    if len(names) <= 1:
        return "".join(names)
    return ", ".join(names[:-1]) + f" and {names[-1]}"

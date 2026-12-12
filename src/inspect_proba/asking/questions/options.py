"""The options of a question answered by picking one of them.

A Choice's options are its named options. A Score's options are its levels,
named "0", "1", ... with the rubric text as each level's meaning; so every
method that asks a Choice can ask a Score the same way, and only turning the
probabilities into an answer differs (see reading/option_answers.py).
"""

from inspect_proba.asking.questions.choice import Choice
from inspect_proba.asking.questions.score import Score

# A question answered by picking one option: a Choice, or a Score's levels.
OptionQuestion = Choice | Score


def options_of(question: OptionQuestion) -> dict[str, str | None]:
    """Each option's name and meaning, in order."""
    if isinstance(question, Choice):
        return dict(question.criteria)
    return {level_name(level): meaning for level, meaning in enumerate(question.criteria)}


def option_names_of(question: OptionQuestion) -> list[str]:
    """The options' names, in order."""
    return list(options_of(question))


def level_name(level: int) -> str:
    """The option name a Score level goes by in prompts and replies."""
    return str(level)

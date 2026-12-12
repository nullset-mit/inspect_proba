"""Asking for verbalized probabilities: for a Choice or a Score, the model's
probability that each option (or level) is correct; for a YesNo, its
probability that the answer is yes. The prompt itself is built by
asking/reply_format.py from VERBALIZED.
"""

from typing import Any

from inspect_proba.asking.questions import Question, YesNo, option_names_of
from inspect_proba.asking.reply_format import ReplyFormat
from inspect_proba.asking.schema import object_schema


def example(question: Question) -> str:
    """A question's entry in the reply's shape: a probability, or one per option."""
    if isinstance(question, YesNo):
        return "0.00"
    return "{" + ", ".join(f'"{option}": 0.00' for option in option_names_of(question)) + "}"


def entry_schema(question: Question) -> dict[str, Any]:
    """A question's entry as a JSON schema: a number, or a number per option."""
    if isinstance(question, YesNo):
        return {"type": "number"}
    return object_schema({option: {"type": "number"} for option in option_names_of(question)})


VERBALIZED = ReplyFormat(
    task=(
        "For each question, give your probability that each answer is correct under the "
        "definitions given."
    ),
    requests={
        "choice": "Give your probability for each option:",
        "score": "Give your probability for each level:",
        "yes_no": "Give your probability that the answer is yes.",
    },
    option_rule="For {names}, the values must sum to 1.",
    yes_no_rule="For {names}, give a single number from 0 to 1.",
    example=example,
    entry_schema=entry_schema,
    schema_name="stated_probabilities",
)

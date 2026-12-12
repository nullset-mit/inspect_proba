"""Asking for a plain answer: for a Choice or a Score, the option (or level)
that applies; for a YesNo, true or false. The sampled method asks this
several times; the stated-confidence method asks it once before asking how
sure the model is. The prompt itself is built by reply_format.py from
PLAIN_ANSWER.
"""

from typing import Any

from inspect_proba.asking.questions import Question, YesNo, option_names_of
from inspect_proba.asking.reply_format import ReplyFormat


def example(question: Question) -> str:
    """A question's entry in the reply's shape: true, or its first option."""
    if isinstance(question, YesNo):
        return "true"
    return f'"{option_names_of(question)[0]}"'


def entry_schema(question: Question) -> dict[str, Any]:
    """A question's entry as a JSON schema: a boolean, or one of the option names."""
    if isinstance(question, YesNo):
        return {"type": "boolean"}
    return {"type": "string", "enum": option_names_of(question)}


PLAIN_ANSWER = ReplyFormat(
    task="Answer each question under the definitions given.",
    requests={
        "choice": "Give the option that applies:",
        "score": "Give the level that applies:",
        "yes_no": "Answer true for yes or false for no.",
    },
    option_rule="For {names}, give one of the listed names.",
    yes_no_rule="For {names}, give true or false.",
    example=example,
    entry_schema=entry_schema,
    schema_name="answers",
)

"""Prompts that ask every question at once and want a JSON reply, built the
same way for every such method.

A prompt is: an opening sentence, the material, the method's task line, one
block per question (its instructions, what the method asks for, and the
meaning of each answer), the instruction to reply with only JSON in a given
shape (reasoning first, so the model reasons before it answers), and rules
saying what each entry may be. The structured-output schema mirrors the shape.

What differs between methods is described by a ReplyFormat: what to ask for,
and how each question's entry looks and is checked.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from inspect_ai.model import ResponseSchema

from inspect_proba.asking.question_text import english_list, question_block
from inspect_proba.asking.questions import Question, Questions, YesNo
from inspect_proba.asking.schema import object_schema, response_schema
from inspect_proba.asking.state import State, render_state

DEFAULT_FRAMING = "Read the material below, then answer the questions about it."
FORMAT_INSTRUCTION = (
    "Reply with only a JSON object, with no code fences and no text before or after it, "
    "in exactly this shape:"
)
REASONING_EXAMPLE = '"reasoning": "<one or two sentences>"'


@dataclass(frozen=True)
class ReplyFormat:
    """What a method asks for, and how each question's entry in the reply looks.

    Attributes:
        task: The line before the questions, such as "Answer each question...".
        requests: What to ask for, by question type ("choice", "score", "yes_no").
        option_rule: The rule for Choice and Score entries, with "{names}" for
            their names, such as "For {names}, the values must sum to 1."
        yes_no_rule: The rule for YesNo entries, likewise.
        example: A question's entry as JSON text, for the reply's shape.
        entry_schema: A question's entry as a JSON schema.
        schema_name: The name the structured-output schema goes by.
    """

    task: str
    requests: dict[str, str]
    option_rule: str
    yes_no_rule: str
    example: Callable[[Question], str]
    entry_schema: Callable[[Question], dict[str, Any]]
    schema_name: str


def json_shape(examples: dict[str, str]) -> str:
    """The format instruction and a reply's shape: reasoning, then each entry's example."""
    entries = [f'"{name}": {example}' for name, example in examples.items()]
    return FORMAT_INSTRUCTION + "\n{" + ", ".join([REASONING_EXAMPLE, *entries]) + "}"


def reply_shape(questions: Questions, reply: ReplyFormat) -> str:
    """The format instruction and the reply's shape: reasoning, then every question."""
    return json_shape({name: reply.example(question) for name, question in questions.items()})


def entry_rules(questions: Questions, reply: ReplyFormat) -> str:
    """The sentences saying what each entry may be."""
    yes_no = [name for name, question in questions.items() if isinstance(question, YesNo)]
    with_options = [name for name in questions if name not in yes_no]
    rules = []
    if with_options:
        rules.append(reply.option_rule.format(names=english_list(with_options)))
    if yes_no:
        rules.append(reply.yes_no_rule.format(names=english_list(yes_no)))
    return " ".join(rules)


def reply_prompt(
    state: State, questions: Questions, reply: ReplyFormat, framing: str | None
) -> str:
    """The whole prompt, as one user message."""
    blocks = [question_block(name, q, reply.requests[q.type]) for name, q in questions.items()]
    return "\n\n".join(
        [
            framing or DEFAULT_FRAMING,
            render_state(state),
            reply.task,
            *blocks,
            reply_shape(questions, reply),
            entry_rules(questions, reply),
        ]
    )


def reasoning_first_schema(name: str, entries: dict[str, dict[str, Any]]) -> ResponseSchema:
    """A structured-output schema: a "reasoning" string first, then these entries."""
    properties: dict[str, dict[str, Any]] = {"reasoning": {"type": "string"}}
    properties |= entries
    return response_schema(name, object_schema(properties))


def reply_schema(questions: Questions, reply: ReplyFormat) -> ResponseSchema:
    """The structured-output schema: a "reasoning" string first, then every question's entry."""
    entries = {name: reply.entry_schema(question) for name, question in questions.items()}
    return reasoning_first_schema(reply.schema_name, entries)

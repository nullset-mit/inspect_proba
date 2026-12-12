"""Asking for verbalized probabilities: the prompt and the reply's schema.

The model is shown the material and every question, and asked to reply with
only a JSON object: its reasoning first, then for a Choice or a Score its
probability that each option (or level) is correct, and for a YesNo its
probability that the answer is yes.
"""

from typing import Any

from inspect_ai.model import ResponseSchema

from inspect_proba.asking.question_text import english_list, meaning_lines
from inspect_proba.asking.questions import Question, Questions, Score, YesNo, option_names_of
from inspect_proba.asking.schema import object_schema, response_schema
from inspect_proba.asking.state import State, render_state

DEFAULT_FRAMING = "Read the material below, then answer the questions about it."
TASK = (
    "For each question, give your probability that each answer is correct under the "
    "definitions given."
)
FORMAT = (
    "Reply with only a JSON object, with no code fences and no text before or after it, "
    "in exactly this shape:"
)
REASONING_EXAMPLE = '"reasoning": "<one or two sentences>"'


def request_for(question: Question) -> str:
    """What the question asks the model to give."""
    if isinstance(question, YesNo):
        return "Give your probability that the answer is yes."
    if isinstance(question, Score):
        return "Give your probability for each level:"
    return "Give your probability for each option:"


def question_block(name: str, question: Question) -> str:
    """One question: its name, instructions and request, then its answers' meanings."""
    first_line = f"{name}: {question.instructions} {request_for(question)}"
    return "\n".join([first_line, *meaning_lines(question)])


def reply_example_for(name: str, question: Question) -> str:
    """How one question's entry in the reply should look, as valid JSON."""
    if isinstance(question, YesNo):
        return f'"{name}": 0.00'
    options = ", ".join(f'"{option}": 0.00' for option in option_names_of(question))
    return f'"{name}": {{{options}}}'


def reply_example(questions: Questions) -> str:
    """The whole reply's shape: reasoning first, then every question."""
    entries = [reply_example_for(name, question) for name, question in questions.items()]
    return "{" + ", ".join([REASONING_EXAMPLE, *entries]) + "}"


def sum_rule(names: list[str]) -> str:
    """The sentence saying these questions' probabilities sum to 1."""
    if len(names) == 1:
        return f"The values in {names[0]} must sum to 1."
    return f"The values in each of {english_list(names)} must sum to 1."


def single_number_rule(names: list[str]) -> str:
    """The sentence saying these questions' answers are single probabilities."""
    verb = "is a single number" if len(names) == 1 else "are each a single number"
    return f"{english_list(names)} {verb} from 0 to 1."


def value_rules(questions: Questions) -> str:
    """The sentences saying which values sum to 1 and which are single numbers."""
    yes_no = [name for name, question in questions.items() if isinstance(question, YesNo)]
    with_options = [name for name in questions if name not in yes_no]
    rules = [sum_rule(with_options)] if with_options else []
    if yes_no:
        rules.append(single_number_rule(yes_no))
    return " ".join(rules)


def verbalized_prompt(state: State, questions: Questions, framing: str | None = None) -> str:
    """The whole verbalized prompt, as one user message."""
    blocks = [question_block(name, question) for name, question in questions.items()]
    return "\n\n".join(
        [
            framing or DEFAULT_FRAMING,
            render_state(state),
            TASK,
            *blocks,
            f"{FORMAT}\n{reply_example(questions)}",
            value_rules(questions),
        ]
    )


def schema_for(question: Question) -> dict[str, Any]:
    """The JSON schema of one question's entry: a number, or a number per option."""
    if isinstance(question, YesNo):
        return {"type": "number"}
    return object_schema({option: {"type": "number"} for option in option_names_of(question)})


def verbalized_schema(questions: Questions) -> ResponseSchema:
    """The structured-output schema for a verbalized reply, with the reasoning first."""
    properties: dict[str, dict[str, Any]] = {"reasoning": {"type": "string"}}
    properties |= {name: schema_for(question) for name, question in questions.items()}
    return response_schema("stated_probabilities", object_schema(properties))

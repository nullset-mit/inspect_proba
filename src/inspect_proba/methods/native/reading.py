"""Reading native answers: a provider that answers typed questions puts its
answers in its output's metadata, under the same HANDOFF_KEY as the questions.

An entry of None means the provider's service failed; no entry at all means
the model doesn't answer natively, which is an error in how it was used.
"""

from inspect_ai.model import ModelOutput

from inspect_proba.methods.native.asking import HANDOFF_KEY
from inspect_proba.reading.answers import Answers


def answers_output(model_name: str, answers: Answers | None) -> ModelOutput:
    """For a provider: its output carrying these answers (None if its service failed)."""
    output = ModelOutput.from_content(model_name, answers.model_dump_json() if answers else "")
    output.metadata = {HANDOFF_KEY: answers.model_dump(mode="json") if answers else None}
    return output


def answers_from_output(output: ModelOutput) -> Answers | None:
    """The answers a native provider returned, or None if its service failed.

    Raises:
        ValueError: The model doesn't answer typed questions natively.
    """
    metadata = output.metadata or {}
    if HANDOFF_KEY not in metadata:
        raise ValueError(
            f"{output.model} doesn't answer typed questions natively; "
            "use another method, such as verbalized"
        )
    stored = metadata[HANDOFF_KEY]
    return Answers.model_validate(stored) if stored else None

"""All the answers for one sample, the method that produced them, and how
they are kept in the sample's metadata so that scorers and analysis can find
them in the Inspect log."""

from collections.abc import Iterable
from typing import Annotated, Any

from pydantic import BaseModel, Field

from inspect_proba.reading.answers.choice_answer import ChoiceAnswer
from inspect_proba.reading.answers.score_answer import ScoreAnswer
from inspect_proba.reading.answers.yes_no_answer import YesNoAnswer

Answer = Annotated[ChoiceAnswer | YesNoAnswer | ScoreAnswer, Field(discriminator="type")]

# The key under which a sample's answers are stored in its metadata.
METADATA_KEY = "inspect_proba"


class Answers(BaseModel):
    """The answers to a set of questions, from one method.

    Attributes:
        method: How the probabilities were obtained, such as "verbalized".
        answers: Each question's answer, by question name.
        unanswered: The questions without an answer, each with the reason,
            such as "unreadable reply". A question is never in both.
        diagnostics: Method-specific details worth keeping in the log, such as
            the share of probability on the answer codes, or raw votes.
    """

    method: str
    answers: dict[str, Answer] = {}
    unanswered: dict[str, str] = {}
    diagnostics: dict[str, Any] = {}

    def is_complete(self, question_names: list[str]) -> bool:
        """Whether every question named has an answer."""
        return all(name in self.answers for name in question_names)

    def choice_answer(self, name: str) -> ChoiceAnswer | None:
        """The answer to the Choice question `name`, or None if it has none."""
        answer = self.answers.get(name)
        return answer if isinstance(answer, ChoiceAnswer) else None

    def score_answer(self, name: str) -> ScoreAnswer | None:
        """The answer to the Score question `name`, or None if it has none."""
        answer = self.answers.get(name)
        return answer if isinstance(answer, ScoreAnswer) else None

    def yes_no_answer(self, name: str) -> YesNoAnswer | None:
        """The answer to the YesNo question `name`, or None if it has none."""
        answer = self.answers.get(name)
        return answer if isinstance(answer, YesNoAnswer) else None


def every_question_unanswered(names: Iterable[str], reason: str) -> dict[str, str]:
    """The `unanswered` entry for a reply that answers none of the questions."""
    return dict.fromkeys(names, reason)


def answers_to_metadata(answers: Answers) -> dict[str, Any]:
    """The metadata entry that stores these answers."""
    return {METADATA_KEY: answers.model_dump(mode="json")}


def answers_from_metadata(metadata: dict[str, Any] | None) -> Answers | None:
    """The answers stored in sample metadata, or None if there are none."""
    stored = (metadata or {}).get(METADATA_KEY)
    return Answers.model_validate(stored) if stored else None

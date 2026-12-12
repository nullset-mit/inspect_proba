"""What methods return: one answer per question, with probabilities."""

from inspect_proba.reading.answers.answer_set import (
    METADATA_KEY,
    Answer,
    Answers,
    answers_from_metadata,
    answers_to_metadata,
)
from inspect_proba.reading.answers.choice_answer import (
    ChoiceAnswer,
    choice_answer_from_probabilities,
)
from inspect_proba.reading.answers.score_answer import ScoreAnswer, score_answer_from_probabilities
from inspect_proba.reading.answers.yes_no_answer import YesNoAnswer

__all__ = [
    "METADATA_KEY",
    "Answer",
    "Answers",
    "ChoiceAnswer",
    "ScoreAnswer",
    "YesNoAnswer",
    "answers_from_metadata",
    "answers_to_metadata",
    "choice_answer_from_probabilities",
    "score_answer_from_probabilities",
]

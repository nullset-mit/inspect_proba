"""inspect-proba: probabilities for typed questions from language models.

Ask a model questions about a state (Choice, YesNo or Score) with a method
(so far: verbalized) and get answers with probabilities, stored in the
Inspect log.
"""

from inspect_proba.asking.questions import Choice, Questions, Score, YesNo, YesNoCriteria
from inspect_proba.methods import ASK_BY_METHOD, SOLVER_BY_METHOD, AskSettings, answering_solver
from inspect_proba.reading.answers import (
    Answers,
    ChoiceAnswer,
    ScoreAnswer,
    YesNoAnswer,
    answers_from_metadata,
)

__all__ = [
    "ASK_BY_METHOD",
    "SOLVER_BY_METHOD",
    "Answers",
    "AskSettings",
    "Choice",
    "ChoiceAnswer",
    "Questions",
    "Score",
    "ScoreAnswer",
    "YesNo",
    "YesNoAnswer",
    "YesNoCriteria",
    "answering_solver",
    "answers_from_metadata",
]

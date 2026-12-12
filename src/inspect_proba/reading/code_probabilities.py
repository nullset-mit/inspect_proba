"""Reading code probabilities: each answer code's probability as the model's
first token, and the answers they add up to.

Only the most likely first tokens are reported (top_logprobs), so a code
outside them counts as probability 0. A code counts only as its own token:
" A" with a leading space is a different token. The codes' total, the
valid-code mass, says how much of the model's probability went to a
well-formed answer; questions below LOW_VALID_MASS are flagged. Orders where no code
was among the likely tokens carry no evidence about the answer; the methods
leave them out.
"""

import math
from dataclasses import dataclass
from typing import Any

from inspect_ai.model import ModelOutput

from inspect_proba.asking.coded_questions import CodedQuestion
from inspect_proba.reading.probabilities import normalised

# Below this share of probability on the answer codes, a question is flagged.
LOW_VALID_MASS = 0.93

NO_CODE_EVIDENCE = "no answer code among the model's likely first tokens"


@dataclass(frozen=True)
class CodedReply:
    """What the model's first token said about one ordering of one question.

    Attributes:
        question: The coded question asked.
        code_probabilities: Each code's raw probability as the first token
            (0 for a code outside the likely tokens reported).
    """

    question: CodedQuestion
    code_probabilities: dict[str, float]

    @property
    def valid_mass(self) -> float:
        """The share of probability the answer codes held."""
        return sum(self.code_probabilities.values())

    @property
    def probabilities(self) -> dict[str, float]:
        """Each answer's probability (not each code's), renormalised over the answers.

        Only meaningful when the codes hold some probability (`has_evidence`)."""
        renormalised = normalised(self.code_probabilities)
        return {self.question.answer_for_code(code): p for code, p in renormalised.items()}

    @property
    def has_evidence(self) -> bool:
        """Whether any answer code was among the model's likely first tokens."""
        return self.valid_mass > 0

    def record(self) -> dict[str, Any]:
        """This order as logged: which answer each code stood for, and the codes'
        raw probabilities, so a later analysis can estimate bias per position
        (and, for p_true, the answer proposed)."""
        codes = {option.code: option.answer for option in self.question.options}
        record: dict[str, Any] = {"codes": codes, "probabilities": self.code_probabilities}
        if self.question.proposal is not None:
            record["proposal"] = self.question.proposal
        return record


def first_token_log_probabilities(output: ModelOutput) -> dict[str, float]:
    """The likely first tokens of a reply and their log-probabilities."""
    logprobs = output.choices[0].logprobs if output.choices else None
    if logprobs is None or not logprobs.content:
        raise ValueError(
            f"{output.model} reported no log-probabilities; the option method needs a "
            "provider that does, such as vllm/ or hf/"
        )
    first_token = logprobs.content[0]
    likely_tokens = {top.token: top.logprob for top in first_token.top_logprobs or []}
    likely_tokens.setdefault(first_token.token, first_token.logprob)
    return likely_tokens


def reply_for(question: CodedQuestion, output: ModelOutput) -> CodedReply:
    """One coded question's code probabilities, read from the model's output."""
    likely_tokens = first_token_log_probabilities(output)
    by_code = {code: math.exp(likely_tokens.get(code, -math.inf)) for code in question.codes()}
    return CodedReply(question, by_code)


def replies_about(name: str, replies: list[CodedReply]) -> list[CodedReply]:
    """The replies to the question called `name`, in every order it was asked."""
    return [reply for reply in replies if reply.question.name == name]


def with_evidence(replies: list[CodedReply]) -> list[CodedReply]:
    """The replies where some answer code was among the likely first tokens."""
    return [reply for reply in replies if reply.has_evidence]


def valid_mass_diagnostics(replies: list[CodedReply], names: list[str]) -> dict[str, Any]:
    """Each question's lowest valid-code mass, and the questions below LOW_VALID_MASS."""
    valid_mass = {
        name: min(reply.valid_mass for reply in replies_about(name, replies)) for name in names
    }
    low_mass = sorted(name for name, mass in valid_mass.items() if mass < LOW_VALID_MASS)
    return {"valid_mass": valid_mass, "low_mass": low_mass}


def per_order_records(replies: list[CodedReply], names: list[str]) -> dict[str, list[dict]]:
    """Every order asked of each question, as logged (see CodedReply.record)."""
    return {name: [reply.record() for reply in replies_about(name, replies)] for name in names}

# inspect-proba

Ask a language model typed questions and get a probability for every answer,
on [Inspect AI](https://inspect.aisi.org.uk/).

```bash
pip install inspect-proba
```

## Use

```python
import asyncio

from inspect_ai.model import get_model
from inspect_proba import AskSettings, Choice, Score, YesNo
from inspect_proba.methods.verbalized import ask_verbalized

state = {
    "article": "The council approved a 3 million pound budget.",
    "headline": "Council rejects 30 million pound budget",
}
questions = {
    "verdict": Choice(
        instructions="How does the article relate to the headline?",
        criteria={"support": None, "neutral": None, "contradict": None},
    ),
    "number_wrong": YesNo(instructions="Does the headline get a number wrong?"),
    "severity": Score(
        instructions="How serious is the headline's problem?",
        criteria=["accurate", "misleading", "false"],
    ),
}

model = get_model("openai/gpt-6-luna")
answers = asyncio.run(ask_verbalized(model, state, questions, AskSettings()))

answers.choice_answer("verdict")       # the choice, and a probability per option
answers.yes_no_answer("number_wrong")  # the probability of yes
answers.score_answer("severity")       # the expected score, and a probability per level
```

In an Inspect task, use the solver; each sample's `metadata["state"]` is what
it asks about, and `answers_from_metadata` reads the answers back from the log:

```python
from inspect_proba.methods.verbalized import verbalized

Task(dataset=samples, solver=verbalized(questions))
```

## Methods

- `verbalized`: the model states its probabilities. Works with any chat model.
- `sampled`: the model answers several times (10 by default) at temperature 1,
  and the answers are counted. Works with any chat model.
- `stated_confidence`: the model answers, then says how likely each answer is
  to be correct. A Choice or Score gets only the confidence in its answer.
  Works with any chat model.
- `native`: the model answers the typed questions itself and reports its own
  probabilities. For Jev, TypeSafe AI's judging model: `typesafe/jev-latest`,
  with `pip install "inspect-proba[typesafe]"` and `TYPESAFE_API_KEY`.
- `option`: each answer is listed under a code ("A: ...") and the model's
  probability of each code as its first token is read off, averaged over
  option orders. Needs a provider reporting log-probabilities, such as
  `vllm/<model>` or `hf/<model>`.
- `p_true`: each answer is proposed in turn and the model's probability that
  the proposal is correct is read off the same way. Same requirements as
  `option`.

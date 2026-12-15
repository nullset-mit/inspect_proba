# inspect-proba

Ask a language model typed questions and get a probability for every answer,
on [Inspect AI](https://inspect.aisi.org.uk/).

Source: [github.com/nullset-mit/inspect_proba](https://github.com/nullset-mit/inspect_proba).
For example usage, see [HedBench](https://github.com/nullset-mit/hedbench), a
benchmark of how well language models judge whether a headline is faithful to
its article.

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

The `state` is the material the questions are about: a string, or a dict
whose fields are shown to the model as tagged sections. (It is not Inspect's
`TaskState`.)

## In an Inspect task

Each method has a solver. A sample's `metadata["state"]` is its state (its
input text if there is none), and the answers are stored in the sample's
metadata:

```python
from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_proba import answers_from_metadata
from inspect_proba.methods.verbalized import verbalized

task = Task(dataset=[Sample(input="", metadata={"state": state})], solver=verbalized(questions))
log = eval(task, model="openai/gpt-6-luna")[0]

answers = answers_from_metadata(log.samples[0].metadata)
answers.choice_answer("verdict")
answers.unanswered  # questions the reply gave no usable answer to, with the reason
```

## Methods

| Method | Model calls per sample | Needs | Returns |
|---|---|---|---|
| `verbalized` | 1 | any chat model | a probability per answer |
| `sampled` | `runs` (10) | any chat model | a probability per answer |
| `stated_confidence` | 2 | any chat model | confidence in its one answer (YesNo: P(yes)) |
| `native` | 1 | a model that answers typed questions (Jev) | a probability per answer |
| `option` | per Choice, one per option (or 2); per Score or YesNo, 2 | next-token log-probabilities | a probability per answer |
| `p_true` | 2 per option or level; 2 per YesNo | next-token log-probabilities | a probability per answer |

- `verbalized`: the model states its probabilities.
- `sampled`: the model answers `runs` times at temperature 1, and the answers
  are counted.
- `stated_confidence`: the model answers, then says how likely each answer is
  to be correct.
- `native`: the model reports its own probabilities. For Jev, TypeSafe AI's
  judging model: `typesafe/jev-latest`, with
  `pip install "inspect-proba[typesafe]"` and `TYPESAFE_API_KEY`.
- `option`: each answer is listed under a code ("A: ...") and the model's
  probability of each code as its first token is read off, averaged over
  option orders (`AskSettings(choice_orders="given_and_reversed")` asks a
  Choice only twice). Use `vllm/<model>` or `hf/<model>`; hosted APIs report
  too few log-probabilities.
- `p_true`: each answer is proposed in turn, and the model's probability that
  the proposal is true is read off the same way, then normalised.

Every method is in `src/inspect_proba/methods/<method>/`: `asking.py` builds
its prompts, `reading.py` turns replies into answers, and `processing.py`
runs the calls. Pieces they share are in `asking/` and `reading/`.

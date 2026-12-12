"""The verbalized method as an Inspect solver, run through Inspect itself."""

import json

from fakes import QUESTIONS, STATE, choice_in
from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ModelOutput, get_model

from inspect_proba import answers_from_metadata
from inspect_proba.methods import verbalized


def test_a_verbalized_task_stores_answers_in_the_log(tmp_path):
    reply = json.dumps(
        {
            "verdict": {"support": 0.6, "neutral": 0.3, "contradict": 0.1},
            "numbers": 0.2,
            "reasoning": "x",
        }
    )
    task = Task(
        dataset=[Sample(id=i, input="pair", metadata={"state": STATE}) for i in (1, 2)],
        solver=verbalized(QUESTIONS),
    )
    model = get_model("mockllm/model", custom_outputs=[ModelOutput.from_content("m", reply)] * 2)
    log = inspect_eval(task, model=model, log_dir=str(tmp_path), display="none")[0]
    assert log.status == "success" and log.samples, log.error
    answers = answers_from_metadata(log.samples[0].metadata)
    assert answers is not None and choice_in(answers, "verdict").choice == "support"

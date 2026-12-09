# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Missing proactive responses cannot earn credit from the reference answer."""

import json

import pytest

from vllm_omni.benchmarks.duplex.omni_duplex_eval_dataset import DuplexSample
from vllm_omni.benchmarks.duplex.omni_duplex_eval_eval import evaluate_sample, summarize_scores

pytestmark = [pytest.mark.core_model, pytest.mark.benchmark, pytest.mark.cpu]


@pytest.mark.parametrize("task", ["correction", "proactive_reminder", "post_event_reminder"])
@pytest.mark.parametrize("reminder", [None, 1.0])
@pytest.mark.parametrize(
    "response",
    [
        {"chunks": []},
        {"chunks": [{"text": " \n\t", "current_time": 1.0}]},
        {"sentences": []},
        {"sentences": [{"sentence": " \n\t", "start": 1.0, "end": 2.0}]},
    ],
)
def test_empty_proactive_response_fails_without_judge(tmp_path, task, reminder, response):
    class Judge:
        model = "false-positive-judge"
        calls = 0

        def chat(self, *args, **kwargs):
            self.calls += 1
            return '{"success_score": 1}'

    sample = DuplexSample(
        id="0",
        split="PR_correction",
        family="pr",
        task_type=task,
        video=None,
        question_text="The girl wears black trousers.",
        answer1="She wears an orange dress.",
        reminder1=reminder,
    )
    response_path = tmp_path / "response.json"
    response_path.write_text(json.dumps(response))
    score_path = tmp_path / "score.json"
    judge = Judge()
    result = evaluate_sample(sample, response_path, score_path, judge)

    assert result["pr"]["all_success"] is False
    assert result["pr"]["total_score"] == 0
    assert all(event["success_score"] == 0 for event in result["pr"]["events"])
    assert judge.calls == 0
    assert json.loads(score_path.read_text())["pr"] == result["pr"]


@pytest.mark.parametrize(
    ("task", "reminder"), [("correction", 1.0), ("proactive_reminder", None), ("post_event_reminder", 1.0)]
)
def test_judge_cannot_replace_response_text_or_reminder_time(tmp_path, task, reminder):
    class Judge:
        def chat(self, *args, **kwargs):
            return '{"success_score": 1, "reasoning": "Correct.", "response_segment": "", "start_time": 99}'

    sample = DuplexSample(id="0", split=f"PR_{task}", family="pr", task_type=task, video=None, reminder1=reminder)
    response_path = tmp_path / "response.json"
    response_path.write_text(json.dumps({"chunks": [{"text": "It is red.", "current_time": 1.0}]}))
    score_root = tmp_path / "scores"
    score_path = score_root / sample.split / "0.json"
    evaluate_sample(sample, response_path, score_path, Judge())

    expected = {"response_segment": "It is red.", "success_score": 1, "reasoning": "Correct."}
    if task == "post_event_reminder":
        expected["start_time"] = reminder
    assert json.loads(score_path.read_text())["pr"]["events"] == [expected]
    assert summarize_scores(score_root)["pr"]["mean_all_success"] == 1.0

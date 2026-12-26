# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exercise Full-Duplex-Bench through the shared bench command tree."""

from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from vllm_omni.benchmarks.duplex import full_duplex_bench_eval as replay
from vllm_omni.benchmarks.duplex import full_duplex_bench_v2 as live
from vllm_omni.benchmarks.duplex import full_duplex_bench_v2_eval as v2
from vllm_omni.entrypoints.cli.benchmark.main import OmniBenchmarkSubcommand
from vllm_omni.utils.tracking_parser import TrackingArgumentParser

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


@pytest.fixture(scope="module")
def bench():
    parser = TrackingArgumentParser()
    OmniBenchmarkSubcommand().subparser_init(parser.add_subparsers(dest="subparser"))

    def invoke(*argv):
        args = parser.parse_args(["bench", "full-duplex-bench", "--omni", *argv])
        args.dispatch_function(args)

    return invoke


def test_evaluate_replay(bench, monkeypatch, tmp_path):
    detect = Mock()
    evaluate = Mock(return_value={"coverage": {"exported_pairs": 1}, "subsets": {}})
    monkeypatch.setattr(replay, "_silero", lambda: detect)
    monkeypatch.setattr(replay, "evaluate", evaluate)
    monkeypatch.setattr(replay, "version", lambda name: "test")
    bench("evaluate", "--root", str(tmp_path))
    evaluate.assert_called_once_with(tmp_path, detect, None, None, None)
    assert (tmp_path / "timing.json").is_file()


def test_evaluate_v2_with_saved_scores(bench, monkeypatch, tmp_path):
    detect = Mock()
    evaluate = Mock(return_value={"judge_results": "scores", "subsets": {}})
    monkeypatch.setattr(v2, "_silero", lambda: detect)
    monkeypatch.setattr(v2, "evaluate_v2", evaluate)
    bench("evaluate-v2", "--root", str(tmp_path), "--judge-results", "scores")
    evaluate.assert_called_once_with(
        tmp_path, detect, official=None, asr=False, judge_model=None, judge_results=Path("scores")
    )
    assert (tmp_path / "quality.json").is_file()


def test_run_v2(bench, monkeypatch):
    run = AsyncMock()
    monkeypatch.setattr(live, "_run", run)
    bench(
        "run-v2",
        "--official-dir",
        "tasks",
        "--root",
        "run",
        "--url",
        "ws://local",
        "--model",
        "model",
        "--examiner-url",
        "ws://examiner",
        "--examiner-mode",
        "barge-in",
        "--splits",
        "Correction",
    )
    run.assert_awaited_once()
    args = run.await_args_list[0].args[0]
    assert args.root == Path("run") and args.official_dir == Path("tasks")
    assert args.examiner_mode == "barge-in" and args.splits == ["Correction"]
    assert args.duration == 60 and args.barge_in_ms == 1000


def test_v2_judge_inputs_are_exclusive(bench, capsys):
    with pytest.raises(SystemExit) as exc:
        bench("evaluate-v2", "--root", "run", "--judge-model", "model", "--judge-results", "results")
    assert exc.value.code == 2
    assert "--judge-results" in capsys.readouterr().err

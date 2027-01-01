# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# ruff: noqa: E402, I001
import argparse
import json
import logging
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import pytest
import requests
from PIL import Image

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.accuracy.common import VllmOmniImageClient
from benchmarks.accuracy.image_to_image.gedit_bench import (
    GROUPS as GEDIT_GROUPS,
    GEditBenchEvaluator,
    GEditBenchRunner,
    _load_gedit_dataset,
    _resolve_gedit_split,
    infer_model_name,
    resolve_model_name,
    select_balanced_gedit_rows,
    parse_score_payload,
    summarize_generated_records as summarize_gedit_generated_records,
    summarize_gedit_rows,
    summarize_gedit_rows_with_backbone,
)
from benchmarks.accuracy.text_to_image.gbench import (
    _expand_sample_path,
    _trajectory_judge_payload,
    _write_json_with_timestamp,
    LocalJudgeClient,
    GEBenchEvaluator,
    TYPE_TO_FOLDER,
    select_balanced_gebench_samples,
    summarize_generated_records as summarize_gebench_generated_records,
    summarize_gebench_results,
)
from tests.e2e.accuracy.qwen3_omni.qwen3_omni_acc_bench_core import (
    build_serve_common_argv,
    seed_tts_bench_argv,
    videomme_bench_argv,
)
from tests.e2e.accuracy import helpers as acc_helpers
from tests.e2e.accuracy.helpers import (
    _acc_result_filename,
    _validate_seed_tts,
    _write_accuracy_result_metadata,
    _DUPLEX_EVAL_DEFAULT_ACC_DIR,
    dfx_accuracy_result_dir,
    flatten_omniinteract_accuracy_metrics,
    omniinteract_accuracy_result_dir,
    parse_acc_benchmark_args,
    seed_tts_eval_env,
    sync_dataset_env_from_ns,
    write_dfx_accuracy_result,
)
from vllm_omni.benchmarks.data_modules.seed_tts_dataset import resolve_seed_tts_root


def test_videomme_bench_argv_preserves_hf_repo_id_from_env(monkeypatch):
    monkeypatch.setenv("VLLM_VIDEOMME_DATASET_PATH", "lmms-eval/Video-MME")
    monkeypatch.delenv("VLLM_VIDEOMME_REPO", raising=False)
    monkeypatch.delenv("VIDEOMME_ROOT", raising=False)

    argv = videomme_bench_argv()

    dataset_idx = argv.index("--dataset-path")
    assert argv[argv.index("--dataset-name") + 1] == "videomme"
    assert argv[dataset_idx + 1] == "lmms-eval/Video-MME"


def test_videomme_bench_argv_uses_local_directory(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("VLLM_VIDEOMME_DATASET_PATH", str(tmp_path))
    monkeypatch.delenv("VIDEOMME_ROOT", raising=False)

    argv = videomme_bench_argv()

    assert argv[argv.index("--dataset-path") + 1] == str(tmp_path.resolve())


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (
            "Qwen/Qwen3-Omni-30B-A3B-Instruct",
            "result_acc_Qwen3-Omni-30B-A3B-Instruct_daily_omni_20261014_164800.json",
        ),
        (
            "openbmb/MiniCPM-o-4_5",
            "result_acc_MiniCPM-o-4_5_daily_omni_20261014_164800.json",
        ),
        (
            "/models/MiniCPM-o-4_5/",
            "result_acc_MiniCPM-o-4_5_daily_omni_20261014_164800.json",
        ),
    ],
)
def test_acc_result_filename(model: str, expected: str) -> None:
    when = datetime(2026, 10, 14, 16, 48, 0)
    assert _acc_result_filename(model, "daily_omni", when=when) == expected


def test_flatten_omniinteract_accuracy_metrics_lifts_summary_scores() -> None:
    payload = flatten_omniinteract_accuracy_metrics(
        {
            "status": "ok",
            "summary": {"IA_QTF1": 0.25, "Global_TP": 1.0, "Global_FP": 2, "Global_FN": 3},
        }
    )
    assert payload["status"] == "ok"
    assert payload["IA_QTF1"] == 0.25
    assert payload["Global_TP"] == 1.0
    assert payload["Global_FP"] == 2
    assert payload["Global_FN"] == 3


def test_flatten_omniinteract_accuracy_metrics_keeps_existing_top_level() -> None:
    payload = flatten_omniinteract_accuracy_metrics(
        {
            "status": "ok",
            "IA_QTF1": 0.9,
            "summary": {"IA_QTF1": 0.1, "Precision": 0.5},
        }
    )
    assert payload["IA_QTF1"] == 0.9
    assert payload["Precision"] == 0.5


def test_omniinteract_accuracy_result_dir_prefers_acc_then_benchmark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ACC_BENCH_RESULT_DIR", raising=False)
    monkeypatch.delenv("BENCHMARK_DIR", raising=False)
    assert omniinteract_accuracy_result_dir() == Path("tests/e2e/accuracy/omniinteract/results")
    monkeypatch.setenv("BENCHMARK_DIR", str(tmp_path / "perf"))
    assert omniinteract_accuracy_result_dir() == tmp_path / "perf"
    monkeypatch.setenv("ACC_BENCH_RESULT_DIR", str(tmp_path / "acc"))
    assert omniinteract_accuracy_result_dir() == tmp_path / "acc"


def test_duplex_eval_accuracy_result_dir_ignores_benchmark_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ACC_BENCH_RESULT_DIR", raising=False)
    monkeypatch.setenv("BENCHMARK_DIR", str(tmp_path / "perf"))
    assert dfx_accuracy_result_dir(_DUPLEX_EVAL_DEFAULT_ACC_DIR) == _DUPLEX_EVAL_DEFAULT_ACC_DIR
    monkeypatch.setenv("ACC_BENCH_RESULT_DIR", str(tmp_path / "acc"))
    assert dfx_accuracy_result_dir(_DUPLEX_EVAL_DEFAULT_ACC_DIR) == tmp_path / "acc"


def test_write_dfx_accuracy_result_envelope(tmp_path: Path) -> None:
    path = tmp_path / "result_acc_MiniCPM-o-4_5_omniinteract_20261027_120000.json"
    write_dfx_accuracy_result(
        path,
        test_name="test_minicpmo_4_5_omniinteract",
        name="1q1a",
        model_id="openbmb/MiniCPM-o-4_5",
        dataset="omniinteract",
        dataset_path="lucky-lance/OmniInteract",
        date="20261027-120000",
        hardware="H100",
        baseline={"omniinteract_aggregate_min_ia_qtf1": 0.2, "unused": None},
        branch="main",
        num_prompts=4,
        max_concurrency=8,
        benchmark_exit_code=0,
        generation={"completed": 4, "failed": 0},
        accuracy={"status": "ok", "IA_QTF1": 0.25},
    )
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["dataset"] == "omniinteract"
    assert saved["name"] == "1q1a"
    assert saved["model_id"] == "openbmb/MiniCPM-o-4_5"
    assert saved["accuracy"]["IA_QTF1"] == 0.25
    assert saved["max_concurrency"] == 8
    assert saved["baseline"] == {"omniinteract_aggregate_min_ia_qtf1": 0.2}
    assert saved["num_prompts"] == 4
    assert saved["benchmark_exit_code"] == 0


def test_write_accuracy_result_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import tests.helpers.hardware as hardware

    monkeypatch.setattr(hardware, "get_runtime_resource_label", lambda: "H100")
    monkeypatch.setenv("BUILDKITE_BRANCH", "main")
    path = tmp_path / "result_acc_MiniCPM-o-4_5_daily_omni_20261014_164800.json"
    path.write_text(
        json.dumps({"model_id": "openbmb/MiniCPM-o-4_5", "daily_omni_accuracy": 0.8}),
        encoding="utf-8",
    )
    data = json.loads(path.read_text(encoding="utf-8"))

    _write_accuracy_result_metadata(
        path,
        data,
        {"min_daily_omni_accuracy": 0.77, "min_seed_tts_mean_sim": None},
        dataset="daily_omni",
    )

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["daily_omni_accuracy"] == 0.8
    assert saved["dataset"] == "daily_omni"
    assert saved["model_id"] == "openbmb/MiniCPM-o-4_5"
    assert saved["baseline"] == {"H100": {"min_daily_omni_accuracy": 0.77}}
    assert saved["Hardware"] == "H100"
    assert saved["branch"] == "main"


def test_write_accuracy_result_metadata_hardware_failure_keeps_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import tests.helpers.hardware as hardware

    def _boom() -> str:
        raise RuntimeError("device_count unavailable")

    monkeypatch.setattr(hardware, "get_runtime_resource_label", _boom)
    monkeypatch.delenv("BUILDKITE_BRANCH", raising=False)
    path = tmp_path / "result_acc_Qwen3-Omni-30B-A3B-Instruct_daily_omni_20261015_110000.json"
    path.write_text(
        json.dumps({"model_id": "Qwen/Qwen3-Omni-30B-A3B-Instruct", "daily_omni_accuracy": 0.8}),
        encoding="utf-8",
    )
    data = json.loads(path.read_text(encoding="utf-8"))

    with caplog.at_level(logging.WARNING):
        _write_accuracy_result_metadata(
            path,
            data,
            {"min_daily_omni_accuracy": 0.69},
            dataset="daily_omni",
        )

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["daily_omni_accuracy"] == 0.8
    assert saved["dataset"] == "daily_omni"
    assert saved["model_id"] == "Qwen/Qwen3-Omni-30B-A3B-Instruct"
    assert saved["baseline"] == {"default": {"min_daily_omni_accuracy": 0.69}}
    assert saved["Hardware"] == ""
    assert saved["branch"] == ""
    assert "Hardware" in caplog.text


def test_sync_dataset_env_preserves_videomme_hf_repo_id(monkeypatch):
    ns = argparse.Namespace(
        daily_omni_repo=None,
        daily_omni_qa_json=None,
        daily_omni_video_dir=None,
        videomme_repo=None,
        videomme_dataset_path="lmms-eval/Video-MME",
        seed_tts_dataset_path=None,
        seed_tts_root=None,
    )

    monkeypatch.delenv("VLLM_VIDEOMME_DATASET_PATH", raising=False)
    sync_dataset_env_from_ns(ns)

    assert os.environ["VLLM_VIDEOMME_DATASET_PATH"] == "lmms-eval/Video-MME"


def test_validate_seed_tts_floor_fails_closed_when_score_is_missing():
    base = {
        "seed_tts_session_count": 4,
        "completed": 4,
        "failed": 0,
        "seed_tts_content_evaluated": 4,
        "seed_tts_content_error_mean": 0.02,
        "seed_tts_sim_mean": None,
        "seed_tts_sim_evaluated": 0,
        "seed_tts_utmos_mean": None,
        "seed_tts_utmos_evaluated": 0,
    }

    missing = _validate_seed_tts(base, max_mean_wer=0.05, min_mean_sim=0.80, min_mean_utmos=3.5)
    assert any("seed_tts_sim_mean is missing" in err for err in missing)
    assert any("seed_tts_utmos_mean is missing" in err for err in missing)

    low = _validate_seed_tts(
        {
            **base,
            "seed_tts_sim_mean": 0.70,
            "seed_tts_sim_evaluated": 4,
            "seed_tts_utmos_mean": 3.1,
            "seed_tts_utmos_evaluated": 4,
        },
        max_mean_wer=0.05,
        min_mean_sim=0.80,
        min_mean_utmos=3.5,
    )
    assert any("seed_tts_sim_mean=0.700000" in err for err in low)
    assert any("seed_tts_utmos_mean=3.100000" in err for err in low)

    ok = _validate_seed_tts(
        {
            **base,
            "seed_tts_sim_mean": 0.86,
            "seed_tts_sim_evaluated": 4,
            "seed_tts_utmos_mean": 4.1,
            "seed_tts_utmos_evaluated": 4,
        },
        max_mean_wer=0.05,
        min_mean_sim=0.80,
        min_mean_utmos=3.5,
    )
    assert ok == []


def test_seed_tts_floor_rejects_incomplete_sim_and_utmos_coverage():
    """A mean above the floor must not pass when most utterances were not scored."""
    partial = {
        "seed_tts_session_count": 1088,
        "completed": 1088,
        "failed": 0,
        "seed_tts_content_evaluated": 1088,
        "seed_tts_content_error_mean": 0.02,
        "seed_tts_turn_count": 1088,
        "seed_tts_request_failed": 0,
        "seed_tts_no_pcm": 0,
        "seed_tts_sim_mean": 0.90,
        "seed_tts_sim_evaluated": 10,
        "seed_tts_sim_failed": 1078,
        "seed_tts_utmos_mean": 3.35,
        "seed_tts_utmos_evaluated": 10,
        "seed_tts_utmos_failed": 1078,
    }
    errs = _validate_seed_tts(partial, max_mean_wer=0.05, min_mean_sim=0.80, min_mean_utmos=3.10)
    assert any("seed_tts_sim_evaluated=10" in err and "failed=1078" in err for err in errs)
    assert any("seed_tts_utmos_evaluated=10" in err and "failed=1078" in err for err in errs)
    assert not any("seed_tts_sim_mean=0.900000" in err for err in errs)
    assert not any("seed_tts_utmos_mean=3.350000" in err for err in errs)


@pytest.mark.parametrize(
    ("timed_out_requests", "cancelled_after_timeout_requests"),
    [(1, 0), (0, 3)],
)
def test_validate_seed_tts_rejects_high_scoring_partial_timeout_result(
    timed_out_requests: int,
    cancelled_after_timeout_requests: int,
) -> None:
    partial = {
        "seed_tts_session_count": 1,
        "completed": 1,
        "failed": 0,
        "seed_tts_content_evaluated": 1,
        "seed_tts_content_error_mean": 0.01,
        "seed_tts_turn_count": 1,
        "seed_tts_request_failed": 0,
        "seed_tts_no_pcm": 0,
        "seed_tts_sim_mean": 0.95,
        "seed_tts_sim_evaluated": 1,
        "seed_tts_sim_failed": 0,
        "seed_tts_utmos_mean": 4.5,
        "seed_tts_utmos_evaluated": 1,
        "seed_tts_utmos_failed": 0,
        "timed_out_requests": timed_out_requests,
        "cancelled_after_timeout_requests": cancelled_after_timeout_requests,
    }

    errs = _validate_seed_tts(partial, max_mean_wer=0.05, min_mean_sim=0.80, min_mean_utmos=3.10)

    assert any(
        f"timed_out_requests={timed_out_requests}" in err
        and f"cancelled_after_timeout_requests={cancelled_after_timeout_requests}" in err
        for err in errs
    )


@pytest.mark.parametrize(
    "counts",
    [
        pytest.param({"completed": 3}, id="missing-success"),
        pytest.param({"completed": 5}, id="extra-success"),
        pytest.param({"failed": 1}, id="failed-request"),
        pytest.param({"seed_tts_request_failed": 1}, id="failed-turn"),
        pytest.param({"seed_tts_session_count": 0, "completed": 0}, id="no-requests"),
        pytest.param({"seed_tts_session_count": None}, id="missing-request-count"),
        pytest.param({"completed": None}, id="missing-success-count"),
    ],
)
def test_seed_tts_rejects_incomplete_request_coverage(counts: dict[str, int | None]) -> None:
    result = {
        "seed_tts_session_count": 4,
        "completed": 4,
        "failed": 0,
        "seed_tts_request_failed": 0,
        "seed_tts_content_evaluated": 4,
        "seed_tts_content_error_mean": 0.02,
        **counts,
    }

    errs = _validate_seed_tts(result, max_mean_wer=0.05, min_mean_sim=None, min_mean_utmos=None)

    assert any("request coverage is incomplete" in err for err in errs)


def test_seed_tts_request_coverage_counts_sessions_not_turns() -> None:
    result = {
        "seed_tts_session_count": 2,
        "seed_tts_turn_count": 6,
        "completed": 2,
        "failed": 0,
        "seed_tts_request_failed": 0,
        "seed_tts_content_evaluated": 6,
        "seed_tts_content_error_mean": 0.02,
    }

    assert _validate_seed_tts(result, max_mean_wer=0.05, min_mean_sim=None, min_mean_utmos=None) == []


@pytest.mark.parametrize(("completed", "exit_code"), [(902, 1), (1088, 0)])
def test_seed_tts_accuracy_runner_requires_all_sampled_requests_to_succeed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], completed: int, exit_code: int
) -> None:
    """Build #20013 passed with 186 engine failures and good scores on 902 rows."""
    result = {
        "num_prompts": 2000,
        "seed_tts_session_count": 1088,
        "seed_tts_turn_count": 1088,
        "completed": completed,
        "failed": 1088 - completed,
        "seed_tts_request_failed": 1088 - completed,
        "seed_tts_content_evaluated": completed,
        "seed_tts_content_error_mean": 0.021654617247743636,
        "seed_tts_sim_evaluated": completed,
        "seed_tts_sim_mean": 0.8647334091282737,
        "seed_tts_utmos_evaluated": completed,
        "seed_tts_utmos_mean": 3.3628016609838953,
    }
    path = tmp_path / "seed_tts.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    monkeypatch.setattr(acc_helpers, "run_seed_tts", lambda ns, vllm: path)
    monkeypatch.setattr(acc_helpers._omni_acc_bench_core(), "find_vllm_cli", lambda: "vllm")
    monkeypatch.setattr(acc_helpers, "_accuracy_hardware_label", lambda: "CPU")
    ns = parse_acc_benchmark_args(
        [
            "--model",
            "openbmb/MiniCPM-o-4_5",
            "--skip-daily-omni",
            "--num-prompts",
            "2000",
            "--max-seed-tts-mean-wer",
            "0.05",
            "--min-seed-tts-mean-sim",
            "0.80",
            "--min-seed-tts-mean-utmos",
            "3.10",
        ]
    )

    assert acc_helpers.run_acc_benchmark(ns) == exit_code
    captured = capsys.readouterr()
    if exit_code:
        assert "request coverage is incomplete" in captured.err
        assert "completed=902" in captured.err
        assert "seed_tts_session_count=1088" in captured.err
        assert "All configured accuracy checks passed" not in captured.out
    else:
        assert "All configured accuracy checks passed" in captured.out


def test_seed_tts_floor_coverage_excludes_rows_the_scorer_never_sees():
    """ASR failures skip SIM, empty audio skips UTMOS; neither is a coverage gap."""
    result = {
        "seed_tts_session_count": 1088,
        "completed": 1088,
        "failed": 0,
        "seed_tts_turn_count": 1088,
        "seed_tts_request_failed": 0,
        "seed_tts_no_pcm": 0,
        "seed_tts_asr_failed": 2,
        "seed_tts_empty_audio": 1,
        "seed_tts_content_evaluated": 1086,
        "seed_tts_content_error_mean": 0.02,
        "seed_tts_sim_skipped_no_ref": 3,
        "seed_tts_sim_mean": 0.86,
        "seed_tts_sim_evaluated": 1083,
        "seed_tts_sim_failed": 0,
        "seed_tts_utmos_mean": 3.35,
        "seed_tts_utmos_evaluated": 1087,
        "seed_tts_utmos_failed": 0,
    }
    assert _validate_seed_tts(result, max_mean_wer=0.05, min_mean_sim=0.80, min_mean_utmos=3.10) == []

    short = _validate_seed_tts(
        {**result, "seed_tts_sim_evaluated": 1082, "seed_tts_utmos_evaluated": 1086},
        max_mean_wer=0.05,
        min_mean_sim=0.80,
        min_mean_utmos=3.10,
    )
    assert any("seed_tts_sim_evaluated=1082" in err and "expected=1083" in err for err in short)
    assert any("seed_tts_utmos_evaluated=1086" in err and "expected=1087" in err for err in short)


def test_seed_tts_eval_env_enables_only_configured_floors(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("SEED_TTS_SIM_EVAL", raising=False)
    monkeypatch.delenv("SEED_TTS_UTMOS_EVAL", raising=False)
    ns = parse_acc_benchmark_args(
        [
            "--skip-daily-omni",
            "--skip-videomme",
            "--min-seed-tts-mean-sim",
            "0.80",
            "--seed-tts-eval-device",
            "cuda:1",
        ]
    )

    env = seed_tts_eval_env(ns)

    assert env["SEED_TTS_WER_EVAL"] == "1"
    assert env["SEED_TTS_SIM_EVAL"] == "1"
    assert env["SEED_TTS_EVAL_DEVICE"] == "cuda:1"
    assert "SEED_TTS_UTMOS_EVAL" not in env


def test_seed_tts_eval_env_keeps_explicit_disable(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SEED_TTS_SIM_EVAL", "0")
    ns = parse_acc_benchmark_args(["--skip-daily-omni", "--skip-videomme", "--min-seed-tts-mean-sim", "0.80"])

    env = seed_tts_eval_env(ns)

    assert "SEED_TTS_SIM_EVAL" not in env


def test_seed_tts_bench_argv_preserves_hf_repo_id_from_env(monkeypatch):
    monkeypatch.setenv("VLLM_SEED_TTS_DATASET_PATH", "zhaochenyang20/seed-tts-eval")
    monkeypatch.delenv("VLLM_SEED_TTS_REPO", raising=False)

    argv = seed_tts_bench_argv(locale="en")

    dataset_idx = argv.index("--dataset-path")
    assert argv[dataset_idx + 1] == "zhaochenyang20/seed-tts-eval"


def test_build_serve_common_argv_accepts_realtime_seed_tts_route(tmp_path):
    argv = build_serve_common_argv(
        host="127.0.0.1",
        port=8000,
        model="openbmb/MiniCPM-o-4_5",
        num_prompts=4,
        max_concurrency=1,
        num_warmups=0,
        percentile_metrics="ttft,audio_ttfp,audio_rtf",
        result_dir=tmp_path,
        result_filename="result.json",
        backend="openai-realtime-tts",
        endpoint="/v1/realtime",
    )

    assert argv[argv.index("--backend") + 1] == "openai-realtime-tts"
    assert argv[argv.index("--endpoint") + 1] == "/v1/realtime"


def test_sync_dataset_env_preserves_seed_tts_hf_repo_id(monkeypatch):
    ns = argparse.Namespace(
        daily_omni_repo=None,
        daily_omni_qa_json=None,
        daily_omni_video_dir=None,
        seed_tts_dataset_path="zhaochenyang20/seed-tts-eval",
        seed_tts_root=None,
    )

    monkeypatch.delenv("VLLM_SEED_TTS_DATASET_PATH", raising=False)
    sync_dataset_env_from_ns(ns)

    assert os.environ["VLLM_SEED_TTS_DATASET_PATH"] == "zhaochenyang20/seed-tts-eval"


@pytest.mark.parametrize("revision", [None, "pinned-revision"])
def test_resolve_seed_tts_root_downloads_only_requested_locale(monkeypatch, tmp_path: Path, revision):
    downloaded_root = tmp_path / "seed_tts_cache"
    (downloaded_root / "zh" / "prompt-wavs").mkdir(parents=True)
    (downloaded_root / "zh" / "meta.lst").write_text("", encoding="utf-8")
    captured: dict[str, object] = {}

    def fake_snapshot_download(*, repo_id, repo_type, revision, allow_patterns):
        captured["revision"] = revision
        captured["repo_id"] = repo_id
        captured["repo_type"] = repo_type
        captured["allow_patterns"] = allow_patterns
        return str(downloaded_root)

    from vllm_omni.transformers_utils import repo_utils

    monkeypatch.setattr(repo_utils.hf_api(), "snapshot_download", fake_snapshot_download)

    repo = "zhaochenyang20/seed-tts-eval"
    resolved = resolve_seed_tts_root(
        f"{repo}@{revision}" if revision else repo,
        explicit_root=None,
        locale="zh",
    )

    assert resolved == downloaded_root.resolve()
    assert captured["repo_id"] == repo
    assert captured["revision"] == revision
    assert captured["repo_type"] == "dataset"
    assert captured["allow_patterns"] == ["zh/**"]


def test_summarize_gebench_generated_records_groups_by_type():
    records = [
        {"data_type": "type1", "sample_name": "english_phone/folder_1", "output_path": "a.png"},
        {"data_type": "type1", "sample_name": "english_phone/folder_2", "output_path": "b.png"},
        {"data_type": "type2", "sample_name": "english_phone/folder_3", "output_path": "c.png"},
    ]

    summary = summarize_gebench_generated_records(records)

    assert summary["count"] == 3
    assert summary["by_type"]["type1"]["count"] == 2
    assert summary["by_type"]["type2"]["count"] == 1
    assert "samples" not in summary["by_type"]["type1"]


def test_summarize_gebench_results_computes_type_and_global_means():
    results = [
        {"data_type": "type1", "overall": 0.8, "scores": {"goal": 5, "logic": 4}},
        {"data_type": "type1", "overall": 0.6, "scores": {"goal": 3, "logic": 4}},
        {"data_type": "type2", "overall": 0.5, "scores": {"goal": 2, "logic": 3}},
    ]

    summary = summarize_gebench_results(results)

    assert math.isclose(summary["overall_mean"], (0.8 + 0.6 + 0.5) / 3)
    assert math.isclose(summary["by_type"]["type1"]["overall_mean"], 0.7)
    assert math.isclose(summary["by_type"]["type2"]["overall_mean"], 0.5)
    assert math.isclose(summary["by_type"]["type1"]["score_means"]["goal"], 4.0)


def test_write_json_with_timestamp_writes_stable_and_timestamped_files(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(
        "benchmarks.accuracy.text_to_image.gbench._utc_timestamp",
        lambda: "20260325T130000Z",
    )

    timestamped_path = _write_json_with_timestamp(tmp_path / "summary.json", {"ok": True})

    assert (tmp_path / "summary.json").exists()
    assert timestamped_path == tmp_path / "summary_20260325T130000Z.json"
    assert timestamped_path.exists()


def test_select_balanced_gebench_samples_limits_each_type_independently():
    sample_paths_by_type = {
        "type1": [Path(f"/tmp/type1_{idx}") for idx in range(12)],
        "type2": [Path(f"/tmp/type2_{idx}") for idx in range(8)],
        "type3": [Path(f"/tmp/type3_{idx}") for idx in range(15)],
    }

    selected = select_balanced_gebench_samples(sample_paths_by_type, samples_per_type=10)

    assert len(selected["type1"]) == 10
    assert len(selected["type2"]) == 8
    assert len(selected["type3"]) == 10
    assert selected["type1"][0].name == "type1_0"
    assert selected["type3"][-1].name == "type3_9"


def test_expand_sample_path_flattens_json_list_samples(tmp_path: Path):
    sample_path = tmp_path / "trajectories.json"
    sample_path.write_text(
        """
[
  {"id": "sample_a", "lang_device": "english_phone", "instruction": "do a"},
  {"id": "sample_b", "lang_device": "english_phone", "instruction": "do b"}
]
""".strip(),
        encoding="utf-8",
    )

    specs = _expand_sample_path(sample_path)

    assert len(specs) == 2
    assert specs[0].sample_name == "sample_a"
    assert specs[1].sample_name == "sample_b"
    assert specs[0].lang_device == "english_phone"


def test_gebench_evaluate_skips_missing_output_folder(tmp_path: Path):
    dataset_type_root = tmp_path / TYPE_TO_FOLDER["type3"] / "english_phone"
    sample_dir = dataset_type_root / "sample_a"
    sample_dir.mkdir(parents=True)
    (sample_dir / "meta_data.json").write_text("{}", encoding="utf-8")

    judge = LocalJudgeClient(base_url="http://127.0.0.1:8094", api_key="EMPTY", model="judge")
    evaluator = GEBenchEvaluator(dataset_root=tmp_path, output_root=tmp_path / "outputs", judge=judge)

    payload = evaluator.evaluate(data_type="type3")

    assert payload["results"] == []
    assert payload["summary"]["count"] == 0


def test_local_judge_client_retries_when_first_response_is_not_json(monkeypatch):
    responses = iter(
        [
            "The image looks like a GUI screenshot with several controls.",
            '{"goal": 4, "logic": 4, "cons": 5, "ui": 4, "qual": 4, "reasoning": "mostly correct"}',
        ]
    )

    def fake_request_text(self, prompt, images):
        return next(responses)

    monkeypatch.setattr(LocalJudgeClient, "_request_text", fake_request_text)

    judge = LocalJudgeClient(base_url="http://127.0.0.1:8094", api_key="EMPTY", model="judge")
    result = judge.evaluate(prompt="Evaluate this GUI trajectory.", images=[Image.new("RGB", (2, 2), color="white")])

    assert result["goal"] == 4
    assert result["cons"] == 5


def test_local_judge_client_returns_zero_scores_when_retry_is_still_invalid(monkeypatch):
    responses = iter(
        [
            "not json",
            "still not json",
        ]
    )

    def fake_request_text(self, prompt, images):
        return next(responses)

    monkeypatch.setattr(LocalJudgeClient, "_request_text", fake_request_text)

    judge = LocalJudgeClient(base_url="http://127.0.0.1:8094", api_key="EMPTY", model="judge")
    result = judge.evaluate(prompt="Evaluate this GUI trajectory.", images=[Image.new("RGB", (2, 2), color="white")])

    assert result["goal"] == 0
    assert result["logic"] == 0
    assert result["cons"] == 0
    assert result["ui"] == 0
    assert result["qual"] == 0
    assert result["reasoning"] == "still not json"


def test_trajectory_judge_payload_collapses_six_frames_into_single_storyboard():
    frames = [Image.new("RGB", (8, 6), color=(idx * 10, idx * 10, idx * 10)) for idx in range(6)]

    prompt_suffix, judge_images = _trajectory_judge_payload(frames)

    assert "frame0" in prompt_suffix
    assert len(judge_images) == 1
    assert judge_images[0].size == (24, 12)


@pytest.mark.parametrize("num_images", [1, 2])
def test_image_edit_client_uses_openai_image_edit_endpoint(monkeypatch, num_images):
    captured = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "data": [
                    {
                        "b64_json": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aY0cAAAAASUVORK5CYII="
                    }
                ]
            }

    def fake_post(url, data=None, files=None, headers=None, timeout=None, **kwargs):
        captured["url"] = url
        captured["data"] = data
        captured["files"] = files
        captured["headers"] = headers
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("benchmarks.accuracy.common.requests.post", fake_post)

    client = VllmOmniImageClient(base_url="http://127.0.0.1:8093", api_key="EMPTY")
    image = Image.new("RGB", (2, 2), color="white")
    output = client.generate_image_edit(
        model="Qwen/Qwen-Image-Edit",
        prompt="edit this image",
        images=image if num_images == 1 else [image] * num_images,
        width=512,
        height=512,
        guidance_scale=2.5,
        seed=42,
        bot_task="think_recaption",
        sys_type="en_unified",
    )

    assert output.size == (1, 1)
    assert captured["url"] == "http://127.0.0.1:8093/v1/images/edits"
    assert captured["data"]["prompt"] == "edit this image"
    assert captured["data"]["size"] == "512x512"
    assert len(captured["files"]) == num_images
    assert all(field == ("image" if num_images == 1 else "image[]") for field, _ in captured["files"])
    assert captured["data"]["guidance_scale"] == "2.5"
    assert captured["data"]["seed"] == "42"
    assert captured["data"]["bot_task"] == "think_recaption"
    assert captured["data"]["sys_type"] == "en_unified"


@pytest.mark.parametrize("status_code", [400, 500])
def test_image_edit_client_preserves_server_error_detail(mocker, status_code):
    response = requests.Response()
    response.status_code = status_code
    response._content = b'{"error": "image input limit exceeded"}'
    post = mocker.patch("benchmarks.accuracy.common.requests.post", return_value=response)
    client = VllmOmniImageClient(base_url="http://127.0.0.1:8093")

    with pytest.raises(requests.HTTPError, match="image input limit exceeded") as exc:
        client.generate_image_edit(
            model="test-model",
            prompt="edit this image",
            images=Image.new("RGB", (2, 2)),
            width=512,
            height=512,
        )

    assert exc.value.response is response
    post.assert_called_once()


def test_text_to_image_client_forwards_output_compression(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "data": [
                    {
                        "b64_json": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aY0cAAAAASUVORK5CYII="
                    }
                ]
            }

    def fake_post(url, json=None, headers=None, timeout=None, **kwargs):
        captured["url"] = url
        captured["json"] = json
        return FakeResponse()

    monkeypatch.setattr("benchmarks.accuracy.common.requests.post", fake_post)

    client = VllmOmniImageClient(base_url="http://127.0.0.1:8093", api_key="EMPTY")
    output = client.generate_text_to_image(
        model="Qwen/Qwen-Image",
        prompt="generate a gui",
        width=768,
        height=576,
        num_inference_steps=8,
        output_compression=98,
    )

    assert output.size == (1, 1)
    assert captured["url"] == "http://127.0.0.1:8093/v1/images/generations"
    assert captured["json"]["size"] == "768x576"
    assert captured["json"]["num_inference_steps"] == 8
    assert captured["json"]["output_compression"] == 98


def test_parse_score_payload_handles_raw_json_and_delimited_json():
    raw = '{"score": [7, 8], "reasoning": "ok"}'
    wrapped = 'prefix ||V^=^V|| {"score": [6], "reasoning": "fine"} ||V^=^V|| suffix'

    assert parse_score_payload(raw)["score"] == [7, 8]
    assert parse_score_payload(wrapped)["score"] == [6]


def test_parse_score_payload_handles_qwen_vl_nested_score_dicts():
    qwen_style = '{"score": [{"naturalness": 8, "artifact_free": 7}], "reasoning": "good quality"}'
    assert parse_score_payload(qwen_style)["score"] == [8, 7]

    nested_values = '{"score": [{"score": 9}, {"score": 6}], "reasoning": "ok"}'
    assert parse_score_payload(nested_values)["score"] == [9, 6]


def test_summarize_gedit_generated_records_groups_by_task_and_language():
    records = []
    for group in GEDIT_GROUPS[:2]:
        records.append(
            {
                "task_type": group,
                "instruction_language": "en",
                "key": f"{group}_en",
                "output_path": f"{group}_en.png",
            }
        )
        records.append(
            {
                "task_type": group,
                "instruction_language": "cn",
                "key": f"{group}_cn",
                "output_path": f"{group}_cn.png",
            }
        )

    summary = summarize_gedit_generated_records(records)

    assert summary["count"] == 4
    assert summary["by_task"][GEDIT_GROUPS[0]]["count"] == 2
    assert summary["by_language"]["en"]["count"] == 2
    assert summary["by_language"]["cn"]["samples"] == [
        f"{GEDIT_GROUPS[0]}_cn",
        f"{GEDIT_GROUPS[1]}_cn",
    ]


def test_select_balanced_gedit_rows_limits_each_group_independently():
    rows = []
    for idx in range(12):
        rows.append(
            {
                "task_type": "background_change",
                "instruction_language": "en",
                "key": f"background_change_{idx}",
            }
        )
    for idx in range(7):
        rows.append(
            {
                "task_type": "color_alter",
                "instruction_language": "en",
                "key": f"color_alter_{idx}",
            }
        )

    selected = select_balanced_gedit_rows(
        rows,
        task_type="all",
        instruction_language="en",
        samples_per_group=10,
    )

    selected_background = [row for row in selected if row["task_type"] == "background_change"]
    selected_color = [row for row in selected if row["task_type"] == "color_alter"]

    assert len(selected_background) == 10
    assert len(selected_color) == 7
    assert selected_background[0]["key"] == "background_change_0"
    assert selected_background[-1]["key"] == "background_change_9"


def test_select_balanced_gedit_rows_balances_languages_when_all_requested():
    rows = []
    for idx in range(10):
        rows.append(
            {
                "task_type": "background_change",
                "instruction_language": "cn",
                "key": f"background_change_cn_{idx}",
            }
        )
    for idx in range(10):
        rows.append(
            {
                "task_type": "background_change",
                "instruction_language": "en",
                "key": f"background_change_en_{idx}",
            }
        )

    selected = select_balanced_gedit_rows(
        rows,
        task_type="all",
        instruction_language="all",
        samples_per_group=10,
    )

    selected_background = [row for row in selected if row["task_type"] == "background_change"]

    assert len(selected_background) == 10
    assert sum(1 for row in selected_background if row["instruction_language"] == "en") == 5
    assert sum(1 for row in selected_background if row["instruction_language"] == "cn") == 5


def test_infer_model_name_uses_last_path_segment():
    assert infer_model_name("/workspace/models/Qwen/Qwen-Image-Edit") == "Qwen-Image-Edit"


def test_resolve_model_name_prefers_explicit_value_then_model_then_output_root(tmp_path: Path):
    assert (
        resolve_model_name(
            model_name="explicit_name",
            model="/workspace/models/Qwen/Qwen-Image-Edit",
        )
        == "explicit_name"
    )
    assert (
        resolve_model_name(
            model_name=None,
            model="/workspace/models/Qwen/Qwen-Image-Edit",
        )
        == "Qwen-Image-Edit"
    )

    output_root = tmp_path / "results"
    (output_root / "qwen_image_edit").mkdir(parents=True)
    assert resolve_model_name(model_name=None, output_root=output_root) == "qwen_image_edit"


def test_resolve_gedit_split_accepts_dataset_dict_like_input():
    train_rows = [{"key": "a"}]
    dataset = {"train": train_rows}

    assert _resolve_gedit_split(dataset) == train_rows


def test_resolve_gedit_split_accepts_dataset_like_input():
    rows = [{"key": "a"}]

    assert _resolve_gedit_split(rows) == rows


def test_load_gedit_dataset_uses_load_from_disk_for_saved_dataset(monkeypatch, tmp_path: Path):
    (tmp_path / "state.json").write_text("{}", encoding="utf-8")
    (tmp_path / "dataset_info.json").write_text("{}", encoding="utf-8")
    captured = {}

    def fake_load_dataset(path):
        captured["load_dataset"] = path
        return "load_dataset"

    def fake_load_from_disk(path):
        captured["load_from_disk"] = path
        return "load_from_disk"

    monkeypatch.setattr(
        "benchmarks.accuracy.image_to_image.gedit_bench._require_datasets",
        lambda: (fake_load_dataset, fake_load_from_disk),
    )

    result = _load_gedit_dataset(str(tmp_path))

    assert result == "load_from_disk"
    assert captured["load_from_disk"] == str(tmp_path)
    assert "load_dataset" not in captured


def test_load_gedit_dataset_uses_load_dataset_for_local_snapshot_path(monkeypatch, tmp_path: Path):
    (tmp_path / "README.md").write_text("dataset repo snapshot", encoding="utf-8")
    captured = {}

    def fake_load_dataset(path):
        captured["load_dataset"] = path
        return "load_dataset"

    def fake_load_from_disk(path):
        captured["load_from_disk"] = path
        return "load_from_disk"

    monkeypatch.setattr(
        "benchmarks.accuracy.image_to_image.gedit_bench._require_datasets",
        lambda: (fake_load_dataset, fake_load_from_disk),
    )

    result = _load_gedit_dataset(str(tmp_path))

    assert result == "load_dataset"
    assert captured["load_dataset"] == str(tmp_path)
    assert "load_from_disk" not in captured


def test_gedit_runner_generate_skips_failed_samples(monkeypatch, tmp_path: Path):
    rows = [
        {"key": "ok", "task_type": "background_change", "instruction_language": "en"},
        {"key": "bad", "task_type": "background_change", "instruction_language": "en"},
    ]

    monkeypatch.setattr("benchmarks.accuracy.image_to_image.gedit_bench._load_gedit_dataset", lambda ref: rows)
    runner = GEditBenchRunner(
        dataset_ref="dataset",
        output_root=tmp_path,
        base_url="http://127.0.0.1:8093",
        model="model",
    )

    def fake_generate_one(self, model_name, item):
        if item["key"] == "bad":
            raise RuntimeError("boom")
        return {
            "key": item["key"],
            "task_type": item["task_type"],
            "instruction_language": item["instruction_language"],
        }

    monkeypatch.setattr(GEditBenchRunner, "_generate_one", fake_generate_one)

    outputs = runner.generate(model_name="demo", workers=1)

    assert outputs == [{"key": "ok", "task_type": "background_change", "instruction_language": "en"}]


def test_gedit_runner_uses_tqdm_progress(monkeypatch, tmp_path: Path):
    rows = [
        {"key": "one", "task_type": "background_change", "instruction_language": "en"},
        {"key": "two", "task_type": "background_change", "instruction_language": "en"},
    ]
    updates = []

    monkeypatch.setattr("benchmarks.accuracy.image_to_image.gedit_bench._load_gedit_dataset", lambda ref: rows)
    runner = GEditBenchRunner(
        dataset_ref="dataset",
        output_root=tmp_path,
        base_url="http://127.0.0.1:8093",
        model="model",
    )

    def fake_generate_one(self, model_name, item):
        return {
            "key": item["key"],
            "task_type": item["task_type"],
            "instruction_language": item["instruction_language"],
        }

    monkeypatch.setattr(GEditBenchRunner, "_generate_one", fake_generate_one)

    class FakeTqdm:
        def __init__(self, total, desc, unit):
            self.total = total
            self.desc = desc
            self.unit = unit

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def update(self, value):
            updates.append(value)

    monkeypatch.setattr("benchmarks.accuracy.image_to_image.gedit_bench.tqdm", FakeTqdm)

    runner.generate(model_name="demo", workers=1)

    assert updates == [1, 1]


def test_gedit_evaluator_skips_failed_samples(monkeypatch, tmp_path: Path):
    rows = [
        {"key": "ok", "task_type": "background_change", "instruction_language": "en"},
        {"key": "bad", "task_type": "background_change", "instruction_language": "en"},
    ]

    monkeypatch.setattr("benchmarks.accuracy.image_to_image.gedit_bench._load_gedit_dataset", lambda ref: rows)
    evaluator = GEditBenchEvaluator(dataset_ref="dataset", output_root=tmp_path / "results", scorer=object())

    def fake_evaluate_one(self, model_name, item):
        if item["key"] == "bad":
            raise RuntimeError("boom")
        return {
            "key": item["key"],
            "task_type": item["task_type"],
            "edited_image": "ok.png",
            "instruction": "edit",
            "semantics_score": 8.0,
            "quality_score": 7.0,
            "overall_score": math.sqrt(56.0),
            "intersection_exist": True,
            "instruction_language": item["instruction_language"],
        }

    monkeypatch.setattr(GEditBenchEvaluator, "_evaluate_one", fake_evaluate_one)
    monkeypatch.setattr(
        "benchmarks.accuracy.image_to_image.gedit_bench._utc_timestamp",
        lambda: "20260325T120000Z",
    )

    payload = evaluator.evaluate(
        model_name="demo",
        save_dir=tmp_path / "scores",
        instruction_language="en",
        workers=1,
    )

    assert len(payload["results"]) == 1
    assert payload["results"][0]["key"] == "ok"
    assert payload["summary"]["overall"]["count"] == 1
    assert Path(payload["csv_path"]).name == "demo_all_en_vie_score.csv"
    assert Path(payload["summary_path"]).name == "demo_all_en_summary.json"
    assert Path(payload["timestamped_csv_path"]).name == "demo_all_en_vie_score_20260325T120000Z.csv"
    assert Path(payload["timestamped_summary_path"]).name == "demo_all_en_summary_20260325T120000Z.json"
    assert Path(payload["timestamped_csv_path"]).exists()
    assert Path(payload["timestamped_summary_path"]).exists()


def test_summarize_gedit_rows_computes_group_and_intersection_means():
    rows = []
    for group in GEDIT_GROUPS:
        rows.append(
            {
                "task_type": group,
                "instruction_language": "en",
                "semantics_score": 8.0,
                "quality_score": 9.0,
                "intersection_exist": True,
            }
        )
        rows.append(
            {
                "task_type": group,
                "instruction_language": "en",
                "semantics_score": 6.0,
                "quality_score": 4.0,
                "intersection_exist": False,
            }
        )

    summary = summarize_gedit_rows(rows, language="en")

    expected_overall = (math.sqrt(8.0 * 9.0) + math.sqrt(6.0 * 4.0)) / 2
    assert math.isclose(summary["overall"]["Q_SC"], 7.0)
    assert math.isclose(summary["overall"]["Q_PQ"], 6.5)
    assert math.isclose(summary["overall"]["Q_O"], expected_overall)
    assert math.isclose(summary["intersection"]["Q_SC"], 8.0)


def test_summarize_gedit_rows_uses_macro_average_across_groups():
    rows = []
    for idx in range(10):
        rows.append(
            {
                "task_type": "background_change",
                "instruction_language": "en",
                "semantics_score": 10.0,
                "quality_score": 10.0,
                "intersection_exist": True,
            }
        )
    for group in GEDIT_GROUPS[1:]:
        rows.append(
            {
                "task_type": group,
                "instruction_language": "en",
                "semantics_score": 1.0,
                "quality_score": 1.0,
                "intersection_exist": True,
            }
        )

    summary = summarize_gedit_rows_with_backbone(rows, language="en")

    expected_macro = (10.0 + 10.0 * 1.0) / 11
    assert math.isclose(summary["overall"]["Q_SC"], expected_macro)
    assert math.isclose(summary["overall"]["Q_O"], expected_macro)
    assert math.isclose(summary["by_group"]["background_change"]["Q_SC"], 10.0)


def test_summarize_gedit_rows_with_all_language_splits_en_and_cn():
    rows = []
    for group in GEDIT_GROUPS:
        rows.append(
            {
                "task_type": group,
                "instruction_language": "en",
                "semantics_score": 8.0,
                "quality_score": 6.0,
                "intersection_exist": True,
            }
        )
        rows.append(
            {
                "task_type": group,
                "instruction_language": "cn",
                "semantics_score": 4.0,
                "quality_score": 2.0,
                "intersection_exist": True,
            }
        )

    summary = summarize_gedit_rows_with_backbone(rows, language="all")

    assert set(summary["languages"]) == {"en", "cn"}
    assert math.isclose(summary["languages"]["en"]["overall"]["Q_SC"], 8.0)
    assert math.isclose(summary["languages"]["en"]["overall"]["Q_PQ"], 6.0)
    assert math.isclose(summary["languages"]["cn"]["overall"]["Q_O"], math.sqrt(8.0))

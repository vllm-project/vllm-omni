# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""The standalone Seed-TTS accuracy bench must use the shared evaluator
(``compute_seed_tts_wer_metrics``) with the typed request/output flow it
expects — the same evaluation the inline ``--wer-eval`` path runs."""

import importlib.util
import sys
from pathlib import Path

import pytest

BENCH_PATH = Path(__file__).parents[2] / "benchmarks" / "accuracy" / "text_to_speech" / "seed_tts_bench.py"

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _load_bench():
    spec = importlib.util.spec_from_file_location("seed_tts_bench_under_test", BENCH_PATH)
    bench = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = bench
    spec.loader.exec_module(bench)
    return bench


def _make_request():
    from vllm_omni.benchmarks.data_modules.seed_tts_dataset import SeedTTSSampleRequest

    return SeedTTSSampleRequest(
        prompt="Hello, this is a test sentence.",
        prompt_len=0,
        expected_output_len=0,
        seed_tts_utterance_id="standalone-test-000",
        seed_tts_locale="en",
    )


def test_standalone_uses_the_shared_evaluator():
    """The bench must call the same evaluator as the inline --wer-eval path."""
    import vllm_omni.benchmarks.data_modules.seed_tts_eval as seed_tts_eval

    bench = _load_bench()
    assert bench.compute_seed_tts_wer_metrics is seed_tts_eval.compute_seed_tts_wer_metrics


def test_standalone_eval_path_with_one_successful_sample(tmp_path, monkeypatch):
    """Typed requests must flow through generation outputs to the evaluator.

    One successful sample must produce a metrics dict — never the ``None``
    that crashed ``summarize_results`` when plain dicts were passed to
    ``compute_seed_tts_wer_metrics``. The dependency check is pinned so the
    test always exercises the deterministic setup-error payload instead of
    loading ASR models.
    """
    import vllm_omni.benchmarks.data_modules.seed_tts_eval as seed_tts_eval

    monkeypatch.setattr(seed_tts_eval, "_missing_deps_message", lambda lang: "deps disabled in test")

    bench = _load_bench()
    # Tiny valid PCM: 24 kHz mono int16 silence.
    output = bench.TTSBenchOutput(success=True, tts_output_pcm_bytes=b"\x00\x00" * 2400)

    metrics = bench.evaluate_generated_audio([_make_request()], [output])
    assert metrics is not None
    assert metrics["seed_tts_eval_protocol"] == "seed-tts-eval"
    assert metrics["seed_tts_eval_setup_error"] == "deps disabled in test"

    summary = bench.summarize_results(metrics, tmp_path)
    assert "error" not in summary

    bench.save_generated_audio([_make_request()], [output], tmp_path)
    assert (tmp_path / "audio" / "standalone-test-000.wav").exists()


def test_standalone_eval_path_with_failed_output(tmp_path, monkeypatch):
    """A failed generation must also flow through without crashing."""
    import vllm_omni.benchmarks.data_modules.seed_tts_eval as seed_tts_eval

    monkeypatch.setattr(seed_tts_eval, "_missing_deps_message", lambda lang: "deps disabled in test")

    bench = _load_bench()
    failed = bench.TTSBenchOutput(success=False, error="HTTP 500")

    metrics = bench.evaluate_generated_audio([_make_request()], [failed])
    assert metrics is not None
    summary = bench.summarize_results(metrics, tmp_path)
    assert "error" not in summary


def test_summarize_results_handles_none_metrics(tmp_path):
    bench = _load_bench()
    summary = bench.summarize_results(None, tmp_path)
    assert "error" in summary

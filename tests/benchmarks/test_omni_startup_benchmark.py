# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the fresh-process startup benchmark harness."""

from __future__ import annotations

import pytest

from vllm_omni.benchmarks.startup import (
    TrialConfig,
    TrialResult,
    _format_summary_table,
    _run_diffusion_trial_in_process,
    _run_omni_trial_in_process,
    aggregate_experiment_results,
    build_arg_parser,
    build_trial_env,
    main,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_build_trial_env_isolates_inherited_cache_vars(tmp_path):
    base_env = {
        "PATH": "/usr/bin",
        "VLLM_CACHE_ROOT": "/stale/vllm",
        "TORCHINDUCTOR_CACHE_DIR": "/stale/inductor",
        "TRITON_CACHE_DIR": "/stale/triton",
        "VLLM_DISABLE_COMPILE_CACHE": "1",
        "VLLM_OMNI_DIFFUSION_MEGA_CACHE": "1",
        "VLLM_OMNI_DIFFUSION_REQUIRE_MEGA_CACHE": "1",
    }

    cold_env = build_trial_env(
        base_env=base_env,
        experiment="compiler-cold",
        cache_root=str(tmp_path / "cold_vllm"),
        inductor_dir=str(tmp_path / "cold_inductor"),
        triton_dir=str(tmp_path / "cold_triton"),
    )
    assert cold_env["VLLM_CACHE_ROOT"] == str(tmp_path / "cold_vllm")
    assert cold_env["TORCHINDUCTOR_CACHE_DIR"] == str(tmp_path / "cold_inductor")
    assert cold_env["TRITON_CACHE_DIR"] == str(tmp_path / "cold_triton")
    assert "VLLM_DISABLE_COMPILE_CACHE" not in cold_env
    assert "VLLM_OMNI_DIFFUSION_MEGA_CACHE" not in cold_env
    assert "VLLM_OMNI_DIFFUSION_REQUIRE_MEGA_CACHE" not in cold_env

    mega_env = build_trial_env(
        base_env=base_env,
        experiment="mega-cache-portable",
        cache_root=str(tmp_path / "mega_vllm"),
        inductor_dir=str(tmp_path / "empty_inductor"),
        triton_dir=str(tmp_path / "empty_triton"),
        mega_cache_dir=str(tmp_path / "mega_blobs"),
        require_mega_cache=True,
    )
    assert mega_env["VLLM_OMNI_DIFFUSION_MEGA_CACHE"] == "1"
    assert mega_env["VLLM_OMNI_DIFFUSION_MEGA_CACHE_DIR"] == str(tmp_path / "mega_blobs")
    assert mega_env["VLLM_OMNI_DIFFUSION_REQUIRE_MEGA_CACHE"] == "1"


def test_aggregate_and_format_summary_table():
    trials = [
        TrialResult(
            experiment="compiler-cold",
            iteration=0,
            ok=True,
            import_time_s=2.0,
            engine_init_time_s=10.0,
            max_model_load_time_s=8.0,
            max_compile_setup_time_s=0.5,
            warmup_time_s=30.0,
            total_startup_time_s=40.0,
            first_request_time_s=5.0,
            second_request_time_s=2.0,
        ),
        TrialResult(
            experiment="compiler-cold",
            iteration=1,
            ok=True,
            import_time_s=2.0,
            engine_init_time_s=12.0,
            max_model_load_time_s=10.0,
            max_compile_setup_time_s=0.5,
            warmup_time_s=34.0,
            total_startup_time_s=46.0,
            first_request_time_s=7.0,
            second_request_time_s=2.0,
        ),
        TrialResult(experiment="compiler-cold", iteration=2, ok=False, error="timeout"),
    ]
    agg = aggregate_experiment_results(trials)
    assert agg["num_trials"] == 3
    assert agg["num_succeeded"] == 2
    assert agg["num_failed"] == 1
    assert agg["metrics"]["total_startup_time_s"]["avg"] == pytest.approx(43.0)
    assert agg["metrics"]["max_model_load_time_s"]["avg"] == pytest.approx(9.0)

    report = {
        "config": {"model": "test-org/model", "mode": "diffusion"},
        "experiments": {"compiler-cold": agg},
    }
    table = _format_summary_table(report)
    assert "compiler-cold" in table
    assert "43.00" in table
    assert "2/3" in table


def test_arg_parser_accepts_colab_cli_flags():
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--model",
            "black-forest-labs/FLUX.1-schnell",
            "--experiments",
            "compiler-cold",
            "compiler-warm",
            "mega-cache-portable",
            "--load-format",
            "fastsafetensors",
            "--safetensors-load-strategy",
            "prefetch",
            "--safetensors-prefetch-num-threads",
            "8",
            "--shuffle-safetensors-files",
            "--num-inference-steps",
            "4",
        ]
    )
    assert args.model == "black-forest-labs/FLUX.1-schnell"
    assert args.experiments == ["compiler-cold", "compiler-warm", "mega-cache-portable"]
    assert args.load_format == "fastsafetensors"
    assert args.safetensors_load_strategy == "prefetch"
    assert args.safetensors_prefetch_num_threads == 8
    assert args.shuffle_safetensors_files is True
    assert args.num_inference_steps == 4


def test_run_diffusion_trial_enriches_config_before_make_engine(monkeypatch):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine

    events: list[str] = []

    def _fake_enrich(self):
        events.append("enrich")
        self.model_class_name = "FluxPipeline"

    class _FakeEngine:
        def __init__(self) -> None:
            self.startup_metrics = {
                "engine_init_time_s": 0.4,
                "warmup_time_s": 0.3,
                "compile_cache_save_time_s": 0.1,
                "max_model_load_time_s": 0.2,
                "max_compile_setup_time_s": 0.05,
                "any_compile_applied": True,
                "worker_metrics": [],
            }

        def close(self) -> None:
            events.append("close")

    def _fake_make_engine(od_config):
        assert od_config.model_class_name == "FluxPipeline"
        events.append("make_engine")
        return _FakeEngine()

    monkeypatch.setattr(OmniDiffusionConfig, "enrich_config", _fake_enrich)
    monkeypatch.setattr(DiffusionEngine, "make_engine", staticmethod(_fake_make_engine))

    cfg = TrialConfig(model="black-forest-labs/FLUX.1-schnell", skip_requests=True)
    res = _run_diffusion_trial_in_process(cfg, iteration=0)
    assert res.ok is True
    assert events == ["enrich", "make_engine", "close"]
    assert res.compile_cache_save_time_s == pytest.approx(0.1)


def test_omni_trial_forwards_startup_options(monkeypatch):
    import vllm_omni

    captured_kwargs: dict = {}

    class _FakeOmni:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

        def close(self):
            captured_kwargs["closed"] = True

    monkeypatch.setattr(vllm_omni, "Omni", _FakeOmni)

    cfg = TrialConfig(
        model="org/omni-model",
        mode="omni",
        enforce_eager=True,
        dtype="bfloat16",
        load_format="safetensors",
        safetensors_load_strategy="prefetch",
        safetensors_prefetch_num_threads=8,
        shuffle_safetensors_files=True,
        num_weight_load_threads=6,
    )
    res = _run_omni_trial_in_process(cfg, iteration=0)
    assert res.ok is True
    assert captured_kwargs["enforce_eager"] is True
    assert captured_kwargs["dtype"] == "bfloat16"
    assert captured_kwargs["load_format"] == "safetensors"
    assert captured_kwargs["safetensors_load_strategy"] == "prefetch"
    assert captured_kwargs["safetensors_prefetch_num_threads"] == 8
    assert captured_kwargs["shuffle_safetensors_files"] is True
    assert captured_kwargs["num_weight_load_threads"] == 6
    assert captured_kwargs["closed"] is True


def test_main_returns_nonzero_when_any_trial_fails(monkeypatch):
    import vllm_omni.benchmarks.startup as startup_mod

    monkeypatch.setattr(
        startup_mod,
        "run_benchmark_suite",
        lambda *_args, **_kwargs: {
            "config": {"model": "org/m", "mode": "diffusion"},
            "experiments": {
                "compiler-cold": {"num_trials": 1, "num_succeeded": 0, "num_failed": 1, "metrics": {}},
            },
        },
    )
    assert main(["--model", "org/m"]) == 1

    monkeypatch.setattr(
        startup_mod,
        "run_benchmark_suite",
        lambda *_args, **_kwargs: {
            "config": {"model": "org/m", "mode": "diffusion"},
            "experiments": {
                "compiler-cold": {
                    "num_trials": 1,
                    "num_succeeded": 1,
                    "num_failed": 0,
                    "metrics": {
                        "total_startup_time_s": {"avg": 1.0},
                        "max_model_load_time_s": {"avg": 0.5},
                        "warmup_time_s": {"avg": 0.5},
                        "first_request_time_s": {"avg": 0.2},
                        "second_request_time_s": {"avg": 0.1},
                    },
                },
            },
        },
    )
    assert main(["--model", "org/m"]) == 0

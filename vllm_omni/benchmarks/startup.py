# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fresh-process cold vs warm startup & compilation benchmark for vLLM-Omni.

Each trial runs in a brand-new Python subprocess with environment variables
configured *before* importing ``torch``, ``vllm``, or ``vllm_omni``.

Supported experiments (``--experiments``):
- ``compiler-cold``: Fresh empty Inductor, Triton, and vLLM cache directories
  for every trial (measures true cold compilation on already-downloaded weights).
- ``compiler-warm``: Seeds a persistent local cache directory in a separate
  process, then measures fresh processes reusing that local cache.
- ``mega-cache-portable``: Exports a single-shot diffusion mega-cache blob in a
  seed process, then measures fresh processes with **empty** local Inductor and
  Triton directories and only the mega-cache blob present (proving portable
  artifact loading rather than local-cache reuse).

Example (Colab CLI / single-GPU Diffusion):
    python -m vllm_omni.benchmarks.startup \\
        --model black-forest-labs/FLUX.1-schnell \\
        --experiments compiler-cold compiler-warm mega-cache-portable \\
        --num-iters 2 \\
        --height 512 --width 512 --num-inference-steps 2 \\
        --output-json startup_results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PERCENTILES = (50, 90, 99)
VALID_EXPERIMENTS = ("compiler-cold", "compiler-warm", "mega-cache-portable")
VALID_MODES = ("diffusion", "omni")


@dataclass
class TrialConfig:
    model: str
    mode: str = "diffusion"
    experiment: str = "compiler-cold"
    prompt: str = "a photo of a red fox in autumn forest"
    height: int = 512
    width: int = 512
    num_inference_steps: int = 2
    guidance_scale: float = 0.0
    seed: int = 42
    new_shape_height: int | None = None
    new_shape_width: int | None = None
    skip_requests: bool = False
    enforce_eager: bool = False
    diffusion_compile_granularity: str = "regional"
    diffusion_compile_dynamic: bool = True
    load_format: str = "auto"
    download_dir: str | None = None
    safetensors_load_strategy: str | None = None
    safetensors_prefetch_num_threads: int | None = None
    shuffle_safetensors_files: bool = False
    enable_multithread_weight_load: bool = True
    num_weight_load_threads: int = 4
    num_gpus: int = 1
    trust_remote_code: bool = False
    dtype: str | None = None


@dataclass
class TrialResult:
    experiment: str
    iteration: int
    ok: bool
    import_time_s: float = 0.0
    engine_init_time_s: float = 0.0
    max_model_load_time_s: float = 0.0
    max_compile_setup_time_s: float = 0.0
    warmup_time_s: float = 0.0
    compile_cache_save_time_s: float = 0.0
    warmup_skipped: bool = False
    total_startup_time_s: float = 0.0
    first_request_time_s: float = 0.0
    second_request_time_s: float = 0.0
    new_shape_request_time_s: float | None = None
    any_compile_applied: bool = False
    output_summary: dict[str, Any] = field(default_factory=dict)
    worker_metrics: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def build_trial_env(
    *,
    base_env: dict[str, str],
    experiment: str,
    cache_root: str,
    inductor_dir: str | None = None,
    triton_dir: str | None = None,
    mega_cache_dir: str | None = None,
    require_mega_cache: bool = False,
) -> dict[str, str]:
    """Construct an isolated environment dict for a fresh trial subprocess."""
    env = dict(base_env)
    env["VLLM_CACHE_ROOT"] = cache_root

    # Clear inherited compiler-cache overrides unless explicitly assigned for this trial.
    for var in (
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "VLLM_DISABLE_COMPILE_CACHE",
        "VLLM_OMNI_DISABLE_DIFFUSION_COMPILE_CACHE",
        "VLLM_OMNI_DIFFUSION_MEGA_CACHE",
        "VLLM_OMNI_DIFFUSION_MEGA_CACHE_DIR",
        "VLLM_OMNI_DIFFUSION_REQUIRE_MEGA_CACHE",
    ):
        env.pop(var, None)

    if inductor_dir is not None:
        os.makedirs(inductor_dir, exist_ok=True)
        env["TORCHINDUCTOR_CACHE_DIR"] = inductor_dir
    if triton_dir is not None:
        os.makedirs(triton_dir, exist_ok=True)
        env["TRITON_CACHE_DIR"] = triton_dir

    if experiment == "mega-cache-portable":
        env["VLLM_OMNI_DIFFUSION_MEGA_CACHE"] = "1"
        if mega_cache_dir is not None:
            os.makedirs(mega_cache_dir, exist_ok=True)
            env["VLLM_OMNI_DIFFUSION_MEGA_CACHE_DIR"] = mega_cache_dir
        if require_mega_cache:
            env["VLLM_OMNI_DIFFUSION_REQUIRE_MEGA_CACHE"] = "1"

    return env


def _summarize_output(output: Any) -> dict[str, Any]:
    """Compute a lightweight deterministic parity summary for a diffusion output."""
    summary: dict[str, Any] = {"type": type(output).__name__}
    try:
        arr: np.ndarray | None = None
        images = getattr(output, "images", None)
        if images:
            first = images[0]
            if hasattr(first, "size") and hasattr(first, "mode"):
                arr = np.asarray(first)
            elif hasattr(first, "detach"):
                arr = first.detach().float().cpu().numpy()
        elif hasattr(output, "output") and getattr(output.output, "detach", None) is not None:
            arr = output.output.detach().float().cpu().numpy()
        if arr is not None:
            summary["shape"] = list(arr.shape)
            summary["dtype"] = str(arr.dtype)
            summary["mean"] = float(np.mean(arr))
            summary["std"] = float(np.std(arr))
            summary["sha256_prefix"] = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]
    except Exception as exc:
        summary["summary_error"] = str(exc)
    return summary


def _run_diffusion_trial_in_process(cfg: TrialConfig, iteration: int) -> TrialResult:
    """Execute one diffusion startup + request trial in this fresh process."""
    t_import_0 = time.perf_counter()
    import torch

    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniTextPrompt

    import_time_s = time.perf_counter() - t_import_0

    od_kwargs: dict[str, Any] = {
        "model": cfg.model,
        "num_gpus": cfg.num_gpus,
        "enforce_eager": cfg.enforce_eager,
        "diffusion_compile_granularity": cfg.diffusion_compile_granularity,
        "diffusion_compile_dynamic": cfg.diffusion_compile_dynamic,
        "load_format": cfg.load_format,
        "download_dir": cfg.download_dir,
        "safetensors_load_strategy": cfg.safetensors_load_strategy,
        "safetensors_prefetch_num_threads": cfg.safetensors_prefetch_num_threads,
        "shuffle_safetensors_files": cfg.shuffle_safetensors_files,
        "enable_multithread_weight_load": cfg.enable_multithread_weight_load,
        "num_weight_load_threads": cfg.num_weight_load_threads,
        "trust_remote_code": cfg.trust_remote_code,
    }
    if cfg.dtype is not None:
        od_kwargs["dtype"] = cfg.dtype
    from dataclasses import fields as dataclass_fields

    supported_fields = {f.name for f in dataclass_fields(OmniDiffusionConfig)}
    unsupported_nondefault: list[str] = []
    for opt_name, default_val in (
        ("load_format", "auto"),
        ("download_dir", None),
        ("safetensors_load_strategy", None),
        ("safetensors_prefetch_num_threads", None),
        ("shuffle_safetensors_files", False),
    ):
        val = od_kwargs.get(opt_name)
        if opt_name not in supported_fields and val is not None and val != default_val:
            unsupported_nondefault.append(f"{opt_name}={val!r}")
    if unsupported_nondefault:
        raise ValueError(
            "Requested diffusion loader option(s) are not supported by this OmniDiffusionConfig build: "
            + ", ".join(unsupported_nondefault)
        )
    od_config = OmniDiffusionConfig(**{k: v for k, v in od_kwargs.items() if v is not None and k in supported_fields})
    # Resolve model_class_name and checkpoint metadata exactly as stage clients do.
    od_config.enrich_config()

    engine = None
    try:
        t_start = time.perf_counter()
        engine = DiffusionEngine.make_engine(od_config)
        wall_startup_s = time.perf_counter() - t_start
        metrics = dict(getattr(engine, "startup_metrics", {}) or {})

        first_req_s = 0.0
        second_req_s = 0.0
        new_shape_req_s: float | None = None
        output_summary: dict[str, Any] = {}

        if not cfg.skip_requests:

            def _make_req(req_id: str, h: int, w: int) -> OmniDiffusionRequest:
                generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
                return OmniDiffusionRequest(
                    prompt=OmniTextPrompt(prompt=cfg.prompt),
                    request_id=req_id,
                    sampling_params=OmniDiffusionSamplingParams(
                        height=h,
                        width=w,
                        num_inference_steps=max(2, cfg.num_inference_steps),
                        guidance_scale=cfg.guidance_scale,
                        generator=generator,
                    ),
                )

            t0 = time.perf_counter()
            out1 = engine.add_req_and_wait_for_response(_make_req("bench-req-1", cfg.height, cfg.width))
            first_req_s = time.perf_counter() - t0
            if getattr(out1, "error", None):
                raise RuntimeError(f"First request failed: {out1.error}")
            output_summary = _summarize_output(out1)

            t1 = time.perf_counter()
            out2 = engine.add_req_and_wait_for_response(_make_req("bench-req-2", cfg.height, cfg.width))
            second_req_s = time.perf_counter() - t1
            if getattr(out2, "error", None):
                raise RuntimeError(f"Second request failed: {out2.error}")

            if cfg.new_shape_height and cfg.new_shape_width:
                t2 = time.perf_counter()
                out3 = engine.add_req_and_wait_for_response(
                    _make_req("bench-req-new-shape", cfg.new_shape_height, cfg.new_shape_width)
                )
                new_shape_req_s = time.perf_counter() - t2
                if getattr(out3, "error", None):
                    raise RuntimeError(f"New-shape request failed: {out3.error}")

        return TrialResult(
            experiment=cfg.experiment,
            iteration=iteration,
            ok=True,
            import_time_s=import_time_s,
            engine_init_time_s=float(metrics.get("engine_init_time_s", 0.0)),
            max_model_load_time_s=float(metrics.get("max_model_load_time_s", 0.0)),
            max_compile_setup_time_s=float(metrics.get("max_compile_setup_time_s", 0.0)),
            warmup_time_s=float(metrics.get("warmup_time_s", 0.0)),
            compile_cache_save_time_s=float(metrics.get("compile_cache_save_time_s", 0.0)),
            warmup_skipped=bool(metrics.get("warmup_skipped", False)),
            total_startup_time_s=wall_startup_s,
            first_request_time_s=first_req_s,
            second_request_time_s=second_req_s,
            new_shape_request_time_s=new_shape_req_s,
            any_compile_applied=bool(metrics.get("any_compile_applied", False)),
            output_summary=output_summary,
            worker_metrics=list(metrics.get("worker_metrics", [])),
        )
    finally:
        if engine is not None:
            try:
                engine.close()
            except Exception:
                pass


def _run_omni_trial_in_process(cfg: TrialConfig, iteration: int) -> TrialResult:
    """Execute one Omni multi-stage startup trial in this fresh process."""
    t_import_0 = time.perf_counter()
    from vllm_omni import Omni

    import_time_s = time.perf_counter() - t_import_0

    omni = None
    try:
        t_start = time.perf_counter()
        omni_kwargs: dict[str, Any] = {
            "model": cfg.model,
            "trust_remote_code": cfg.trust_remote_code,
            "enforce_eager": cfg.enforce_eager,
            "diffusion_compile_granularity": cfg.diffusion_compile_granularity,
            "diffusion_compile_dynamic": cfg.diffusion_compile_dynamic,
            "enable_multithread_weight_load": cfg.enable_multithread_weight_load,
            "num_weight_load_threads": cfg.num_weight_load_threads,
            "shuffle_safetensors_files": cfg.shuffle_safetensors_files,
        }
        if cfg.download_dir is not None:
            omni_kwargs["download_dir"] = cfg.download_dir
        if cfg.load_format != "auto":
            omni_kwargs["load_format"] = cfg.load_format
        if cfg.dtype is not None:
            omni_kwargs["dtype"] = cfg.dtype
        if cfg.safetensors_load_strategy is not None:
            omni_kwargs["safetensors_load_strategy"] = cfg.safetensors_load_strategy
        if cfg.safetensors_prefetch_num_threads is not None:
            omni_kwargs["safetensors_prefetch_num_threads"] = cfg.safetensors_prefetch_num_threads
        omni = Omni(**omni_kwargs)
        total_startup_s = time.perf_counter() - t_start
        return TrialResult(
            experiment=cfg.experiment,
            iteration=iteration,
            ok=True,
            import_time_s=import_time_s,
            engine_init_time_s=total_startup_s,
            total_startup_time_s=total_startup_s,
        )
    finally:
        if omni is not None:
            close_fn = getattr(omni, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    """Terminate an entire trial process group and reap the leader."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    except OSError:
        proc.terminate()
    try:
        proc.wait(timeout=10.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        proc.kill()
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        pass


def run_trial_subprocess(
    cfg: TrialConfig,
    *,
    iteration: int,
    env: dict[str, str],
    timeout_s: float = 900.0,
) -> TrialResult:
    """Launch a fresh Python interpreter in its own process group for one trial."""
    with tempfile.NamedTemporaryFile(mode="w+", suffix=".json", delete=False) as tf:
        result_path = tf.name
    proc: subprocess.Popen[str] | None = None
    try:
        cmd = [
            sys.executable,
            "-m",
            "vllm_omni.benchmarks.startup",
            "--_worker-trial-json",
            json.dumps(asdict(cfg)),
            "--_worker-iteration",
            str(iteration),
            "--_worker-output-path",
            result_path,
        ]
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        stdout, stderr = proc.communicate(timeout=timeout_s)
        if os.path.isfile(result_path) and os.path.getsize(result_path) > 0:
            with open(result_path) as f:
                data = json.load(f)
            return TrialResult(**data)
        err_tail = (stderr or stdout or "")[-2000:]
        return TrialResult(
            experiment=cfg.experiment,
            iteration=iteration,
            ok=False,
            error=f"Trial subprocess exited with code {proc.returncode}: {err_tail}",
        )
    except subprocess.TimeoutExpired:
        if proc is not None:
            _terminate_process_group(proc)
        return TrialResult(
            experiment=cfg.experiment,
            iteration=iteration,
            ok=False,
            error=f"Trial subprocess timed out after {timeout_s:.1f}s (process group terminated)",
        )
    finally:
        if proc is not None and proc.poll() is None:
            _terminate_process_group(proc)
        try:
            os.unlink(result_path)
        except OSError:
            pass


def aggregate_experiment_results(trials: Sequence[TrialResult]) -> dict[str, Any]:
    """Compute averages and percentiles over successful trials for one experiment."""
    ok_trials = [t for t in trials if t.ok]
    failed_trials = [t for t in trials if not t.ok]
    metric_names = (
        "import_time_s",
        "engine_init_time_s",
        "max_model_load_time_s",
        "max_compile_setup_time_s",
        "warmup_time_s",
        "compile_cache_save_time_s",
        "total_startup_time_s",
        "first_request_time_s",
        "second_request_time_s",
    )
    summary: dict[str, Any] = {
        "num_trials": len(trials),
        "num_succeeded": len(ok_trials),
        "num_failed": len(failed_trials),
        "metrics": {},
        "trials": [asdict(t) for t in trials],
    }
    if not ok_trials:
        return summary

    for name in metric_names:
        values = [float(getattr(t, name)) for t in ok_trials]
        arr = np.asarray(values, dtype=np.float64)
        summary["metrics"][name] = {
            "avg": float(np.mean(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "percentiles": {str(p): float(v) for p, v in zip(PERCENTILES, np.percentile(arr, PERCENTILES).tolist())},
        }
    return summary


def run_benchmark_suite(
    base_cfg: TrialConfig,
    *,
    experiments: Sequence[str],
    num_iters: int = 2,
    cache_dir: str | None = None,
    timeout_s: float = 900.0,
) -> dict[str, Any]:
    """Execute the selected cold/warm/mega-cache startup experiments."""
    work_root = cache_dir or tempfile.mkdtemp(prefix="vllm_omni_startup_bench_")
    owns_work_root = cache_dir is None
    os.makedirs(work_root, exist_ok=True)
    results_by_exp: dict[str, Any] = {}

    try:
        for exp in experiments:
            if exp not in VALID_EXPERIMENTS:
                raise ValueError(f"Unknown experiment {exp!r}; expected one of {VALID_EXPERIMENTS}")

            trials: list[TrialResult] = []
            cfg = TrialConfig(**{**asdict(base_cfg), "experiment": exp})

            if exp == "compiler-cold":
                for i in range(num_iters):
                    trial_root = tempfile.mkdtemp(prefix=f"cold_{i}_", dir=work_root)
                    try:
                        env = build_trial_env(
                            base_env=dict(os.environ),
                            experiment=exp,
                            cache_root=os.path.join(trial_root, "vllm_cache"),
                            inductor_dir=os.path.join(trial_root, "inductor"),
                            triton_dir=os.path.join(trial_root, "triton"),
                        )
                        trials.append(run_trial_subprocess(cfg, iteration=i, env=env, timeout_s=timeout_s))
                    finally:
                        shutil.rmtree(trial_root, ignore_errors=True)

            elif exp == "compiler-warm":
                warm_cache_root = os.path.join(work_root, "warm_vllm_cache")
                os.makedirs(warm_cache_root, exist_ok=True)
                seed_env = build_trial_env(
                    base_env=dict(os.environ),
                    experiment=exp,
                    cache_root=warm_cache_root,
                )
                # Seed persistent local caches in a separate completed process.
                seed_res = run_trial_subprocess(cfg, iteration=-1, env=seed_env, timeout_s=timeout_s)
                if not seed_res.ok:
                    trials.append(seed_res)
                else:
                    for i in range(num_iters):
                        trials.append(run_trial_subprocess(cfg, iteration=i, env=seed_env, timeout_s=timeout_s))

            elif exp == "mega-cache-portable":
                mega_dir = os.path.join(work_root, "mega_cache_blobs")
                seed_root = tempfile.mkdtemp(prefix="mega_seed_", dir=work_root)
                try:
                    seed_env = build_trial_env(
                        base_env=dict(os.environ),
                        experiment=exp,
                        cache_root=os.path.join(seed_root, "vllm_cache"),
                        inductor_dir=os.path.join(seed_root, "inductor"),
                        triton_dir=os.path.join(seed_root, "triton"),
                        mega_cache_dir=mega_dir,
                        require_mega_cache=False,
                    )
                    seed_res = run_trial_subprocess(cfg, iteration=-1, env=seed_env, timeout_s=timeout_s)
                finally:
                    shutil.rmtree(seed_root, ignore_errors=True)

                if not seed_res.ok:
                    trials.append(seed_res)
                else:
                    for i in range(num_iters):
                        trial_root = tempfile.mkdtemp(prefix=f"mega_trial_{i}_", dir=work_root)
                        try:
                            # Empty local Inductor & Triton dirs; only mega_dir is shared.
                            env = build_trial_env(
                                base_env=dict(os.environ),
                                experiment=exp,
                                cache_root=os.path.join(trial_root, "vllm_cache"),
                                inductor_dir=os.path.join(trial_root, "empty_inductor"),
                                triton_dir=os.path.join(trial_root, "empty_triton"),
                                mega_cache_dir=mega_dir,
                                require_mega_cache=True,
                            )
                            trials.append(run_trial_subprocess(cfg, iteration=i, env=env, timeout_s=timeout_s))
                        finally:
                            shutil.rmtree(trial_root, ignore_errors=True)

            results_by_exp[exp] = aggregate_experiment_results(trials)
    finally:
        if owns_work_root:
            shutil.rmtree(work_root, ignore_errors=True)

    return {
        "config": asdict(base_cfg),
        "experiments": results_by_exp,
    }


def _format_summary_table(report: dict[str, Any]) -> str:
    lines = [
        f"vLLM-Omni Startup Benchmark | model={report['config']['model']} | mode={report['config']['mode']}",
        "-" * 96,
        (
            f"{'Experiment':<22} {'Startup(s)':>11} {'Load(s)':>9} "
            f"{'Warmup(s)':>10} {'Req1(s)':>9} {'Req2(s)':>9} {'OK':>6}"
        ),
        "-" * 96,
    ]
    for exp_name, data in report["experiments"].items():
        m = data.get("metrics", {})
        ok_str = f"{data['num_succeeded']}/{data['num_trials']}"
        if not m:
            lines.append(f"{exp_name:<22} {'FAIL':>11} {'-':>9} {'-':>10} {'-':>9} {'-':>9} {ok_str:>6}")
            continue
        lines.append(
            f"{exp_name:<22} "
            f"{m['total_startup_time_s']['avg']:>11.2f} "
            f"{m['max_model_load_time_s']['avg']:>9.2f} "
            f"{m['warmup_time_s']['avg']:>10.2f} "
            f"{m['first_request_time_s']['avg']:>9.2f} "
            f"{m['second_request_time_s']['avg']:>9.2f} "
            f"{ok_str:>6}"
        )
    lines.append("-" * 96)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark vLLM-Omni cold/warm startup and compilation latency.")
    parser.add_argument("--model", type=str, default="", help="Model ID or local checkpoint path.")
    parser.add_argument("--mode", choices=VALID_MODES, default="diffusion")
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=VALID_EXPERIMENTS,
        default=["compiler-cold", "compiler-warm"],
    )
    parser.add_argument("--num-iters", type=int, default=2, help="Iterations per experiment.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Optional persistent workspace dir for caches.")
    parser.add_argument("--timeout-s", type=float, default=900.0, help="Per-trial subprocess timeout in seconds.")
    parser.add_argument("--prompt", type=str, default="a photo of a red fox in autumn forest")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num-inference-steps", type=int, default=2)
    parser.add_argument("--guidance-scale", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--new-shape-height", type=int, default=None)
    parser.add_argument("--new-shape-width", type=int, default=None)
    parser.add_argument("--skip-requests", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--diffusion-compile-granularity", choices=("regional", "full"), default="regional")
    parser.add_argument("--no-diffusion-compile-dynamic", action="store_true")
    parser.add_argument("--load-format", type=str, default="auto")
    parser.add_argument("--download-dir", type=str, default=None)
    parser.add_argument("--safetensors-load-strategy", type=str, default=None)
    parser.add_argument("--safetensors-prefetch-num-threads", type=int, default=None)
    parser.add_argument("--shuffle-safetensors-files", action="store_true")
    parser.add_argument("--disable-multithread-weight-load", action="store_true")
    parser.add_argument("--num-weight-load-threads", type=int, default=4)
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--dtype", type=str, default=None)
    parser.add_argument("--output-json", type=str, default=None)

    # Internal child-process execution flags.
    parser.add_argument("--_worker-trial-json", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-iteration", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-output-path", type=str, default=None, help=argparse.SUPPRESS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args._worker_trial_json is not None:
        cfg = TrialConfig(**json.loads(args._worker_trial_json))
        try:
            if cfg.mode == "diffusion":
                result = _run_diffusion_trial_in_process(cfg, args._worker_iteration)
            else:
                result = _run_omni_trial_in_process(cfg, args._worker_iteration)
        except Exception as exc:
            result = TrialResult(
                experiment=cfg.experiment,
                iteration=args._worker_iteration,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
            )
        if args._worker_output_path:
            with open(args._worker_output_path, "w") as f:
                json.dump(asdict(result), f, indent=2)
        return 0 if result.ok else 1

    if not args.model:
        parser.error("--model is required")
    if args.mode == "omni" and (args.new_shape_height is not None or args.new_shape_width is not None):
        parser.error("--new-shape-height/--new-shape-width are only supported with --mode diffusion")
    if args.mode == "omni" and args.num_gpus != 1:
        parser.error("--num-gpus is only supported with --mode diffusion; configure stages via deploy config")

    base_cfg = TrialConfig(
        model=args.model,
        mode=args.mode,
        prompt=args.prompt,
        height=args.height,
        width=args.width,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        new_shape_height=args.new_shape_height,
        new_shape_width=args.new_shape_width,
        skip_requests=args.skip_requests,
        enforce_eager=args.enforce_eager,
        diffusion_compile_granularity=args.diffusion_compile_granularity,
        diffusion_compile_dynamic=not args.no_diffusion_compile_dynamic,
        load_format=args.load_format,
        download_dir=args.download_dir,
        safetensors_load_strategy=args.safetensors_load_strategy,
        safetensors_prefetch_num_threads=args.safetensors_prefetch_num_threads,
        shuffle_safetensors_files=args.shuffle_safetensors_files,
        enable_multithread_weight_load=not args.disable_multithread_weight_load,
        num_weight_load_threads=args.num_weight_load_threads,
        num_gpus=args.num_gpus,
        trust_remote_code=args.trust_remote_code,
        dtype=args.dtype,
    )
    report = run_benchmark_suite(
        base_cfg,
        experiments=args.experiments,
        num_iters=args.num_iters,
        cache_dir=args.cache_dir,
        timeout_s=args.timeout_s,
    )
    print(_format_summary_table(report))
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
        print(f"Saved startup benchmark JSON to {out_path}")
    any_failed = any(
        exp_data.get("num_failed", 0) > 0 or exp_data.get("num_succeeded", 0) == 0
        for exp_data in report["experiments"].values()
    )
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

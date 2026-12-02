# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Benchmark Qwen-Image-Edit's final transformer block.

Run this script from separate baseline and candidate checkouts with identical
arguments. Set ``PYTHONPATH`` and ``--source-root`` to the checkout under test
when the runner itself is outside that checkout. The output records source and
runner identities, wall time, profiler stages, peak device memory, and output
hashes for every generation.

Example:

    python benchmarks/diffusion/benchmark_qwen_image_final_block.py \
      --label candidate --images ref1.png ref2.png ref3.png \
      --prompt-file prompt.txt --output-dir results/candidate \
      --enforce-eager --enable-cpu-offload
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import vllm
from PIL import Image

import vllm_omni
from vllm_omni.diffusion.profiler.diffusion_pipeline_profiler import DiffusionPipelineProfilerMixin
from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.entrypoints.openai.stage_params import clone_sampling_params
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_extras import build_image_to_image_prompt, get_model_class_name
from vllm_omni.platforms import current_omni_platform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=Path.cwd())
    parser.add_argument("--model", default="Qwen/Qwen-Image-Edit-2511")
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--measured-runs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resolution", type=int, default=640)
    parser.add_argument("--true-cfg-scale", type=float, default=1.0)
    parser.add_argument("--guidance-scale", type=float, default=1.0)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--enable-cpu-offload", action="store_true")
    return parser.parse_args()


def git_output(source_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(source_root), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def iter_output_objects(value: Any):
    seen: set[int] = set()
    pending = [value]
    while pending:
        item = pending.pop()
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        yield item
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, (list, tuple)):
            pending.extend(item)
        else:
            for name in ("outputs", "output", "request_output", "custom_output"):
                child = getattr(item, name, None)
                if child is not None and child is not item:
                    pending.append(child)


def output_metadata(outputs: Any) -> dict[str, Any]:
    stage_durations: dict[str, float] = {}
    peak_memory_mb = 0.0
    for item in iter_output_objects(outputs):
        stages = getattr(item, "stage_durations", None)
        if isinstance(stages, dict):
            for key, value in stages.items():
                if isinstance(value, int | float):
                    stage_durations[key] = max(stage_durations.get(key, 0.0), float(value))
        peak = getattr(item, "peak_memory_mb", None)
        if isinstance(peak, int | float):
            peak_memory_mb = max(peak_memory_mb, float(peak))
    return {"stage_durations_s": stage_durations, "peak_memory_mb": peak_memory_mb}


def build_sampling_params(omni: Omni, args: argparse.Namespace) -> list[Any]:
    generator = torch.Generator(device=current_omni_platform.device_type).manual_seed(args.seed)
    diffusion_params = OmniDiffusionSamplingParams(
        generator=generator,
        seed=args.seed,
        true_cfg_scale=args.true_cfg_scale,
        guidance_scale=args.guidance_scale,
        num_inference_steps=args.steps,
        num_outputs_per_prompt=1,
        resolution=args.resolution,
    )
    params_list = [clone_sampling_params(value) for value in (omni.default_sampling_params_list or [])]
    for index, value in enumerate(params_list):
        if isinstance(value, OmniDiffusionSamplingParams):
            params_list[index] = diffusion_params
            return params_list
    return [diffusion_params]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / f"{args.label}_results.json"
    runner_path = Path(__file__).resolve()
    runner_root = runner_path.parents[2]
    prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    images = [Image.open(path).convert("RGB") for path in args.images]

    DiffusionPipelineProfilerMixin._PROFILER_TARGETS = [
        "vae.encode",
        "vae.decode",
        "diffuse",
        "text_encoder.forward",
        "transformer.forward",
        "transformer.transformer_blocks[59].forward",
    ]
    omni_kwargs: dict[str, Any] = {
        "model": args.model,
        "enable_diffusion_pipeline_profiler": True,
        "init_timeout": 1200,
    }
    if args.enforce_eager:
        omni_kwargs["enforce_eager"] = True
    if args.enable_cpu_offload:
        omni_kwargs["enable_cpu_offload"] = True

    load_started = time.perf_counter()
    omni = Omni(**omni_kwargs)
    load_seconds = time.perf_counter() - load_started
    model_class_name = get_model_class_name(omni)
    prompt_dict = build_image_to_image_prompt(
        model_class_name=model_class_name,
        prompt=prompt,
        negative_prompt=None,
        input_image=images,
        height=None,
        width=None,
    )
    result: dict[str, Any] = {
        "label": args.label,
        "source_root": str(args.source_root.resolve()),
        "source_commit": git_output(args.source_root, "rev-parse", "HEAD"),
        "source_dirty": bool(git_output(args.source_root, "status", "--porcelain")),
        "benchmark_runner": str(runner_path),
        "benchmark_runner_commit": git_output(runner_root, "rev-parse", "HEAD"),
        "benchmark_runner_dirty": bool(git_output(runner_root, "status", "--porcelain")),
        "benchmark_runner_sha256": hashlib.sha256(runner_path.read_bytes()).hexdigest(),
        "versions": {
            "torch": torch.__version__,
            "vllm": vllm.__version__,
            "vllm_omni": vllm_omni.__version__,
        },
        "model": args.model,
        "images": args.images,
        "prompt": prompt,
        "steps": args.steps,
        "seed": args.seed,
        "resolution": args.resolution,
        "true_cfg_scale": args.true_cfg_scale,
        "guidance_scale": args.guidance_scale,
        "enforce_eager": args.enforce_eager,
        "enable_cpu_offload": args.enable_cpu_offload,
        "warmup_runs": args.warmup_runs,
        "measured_runs": args.measured_runs,
        "model_load_seconds": load_seconds,
        "runs": [],
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    for run_index in range(args.warmup_runs + args.measured_runs):
        is_warmup = run_index < args.warmup_runs
        measured_index = run_index - args.warmup_runs + 1
        run_name = f"warmup_{run_index + 1:02d}" if is_warmup else f"run_{measured_index:02d}"
        started = time.perf_counter()
        outputs = omni.generate(prompt_dict, sampling_params_list=build_sampling_params(omni, args))
        elapsed = time.perf_counter() - started
        output_images = extract_images_from_outputs(outputs)
        if not output_images:
            raise RuntimeError(f"{run_name}: no output image")
        image_path = args.output_dir / f"{args.label}_{run_name}.png"
        output_images[0].save(image_path)
        run_result = {
            "name": run_name,
            "warmup": is_warmup,
            "generation_seconds": elapsed,
            "output": str(image_path),
            "output_size": list(output_images[0].size),
            "output_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            **output_metadata(outputs),
        }
        result["runs"].append(run_result)
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(run_result, indent=2), flush=True)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Time MAGI-2 BF16 expert dispatch against the PyTorch reference on NVIDIA GPUs.

    python -m benchmarks.kernels.benchmark_magi2_bf16_moe --tokens 2 4096 10000

Both paths include the router. The FlashInfer path uses resident prepared weights.
Use --stages to time the native router separately.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[2, 4096])
    parser.add_argument("--heads", type=int, default=3, help="EP4 local head count for MAGI-2 Preview.")
    parser.add_argument("--experts", type=int, default=256, help="Released experts per head.")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=419)
    parser.add_argument("--mode", choices=["dispatch"], default="dispatch")
    parser.add_argument("--stages", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if min(*args.tokens, args.heads, args.experts, args.top_k, args.iters) < 1 or args.warmup < 0:
        parser.error("Shapes/iters must be positive; warmup must be nonnegative")
    if args.top_k > args.experts:
        parser.error("top-k must not exceed experts per head")
    return args


def stats(values):
    if not values or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("Missing/non-positive/non-finite timing sample")
    ordered = sorted(values)
    return {
        "mean_us": statistics.mean(values),
        "p50_us": statistics.median(values),
        "p90_us": ordered[math.ceil(0.9 * len(ordered)) - 1],
        "samples_us": values,
    }


def measure(torch, calls, args):
    """Alternating AB/BA; cold-cache flush is outside each timed region."""
    cuda = getattr(torch, "cuda")
    names = list(calls)
    sequence = names + names[::-1]
    wall_samples = []
    labels = []
    counter = 0

    def invoke():
        nonlocal counter
        name = sequence[counter % len(sequence)]
        counter += 1
        cuda.synchronize()
        start = time.perf_counter_ns()
        output = calls[name]()
        cuda.synchronize()
        elapsed = (time.perf_counter_ns() - start) / 1000
        wall_samples.append(elapsed)
        labels.append(name)
        return output

    count = len(names) * args.iters
    cache = torch.empty(512 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    gpu_ms = []
    for index in range(len(names) * args.warmup + count):
        cache.zero_()
        cuda.synchronize()
        begin, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
        begin.record()
        invoke()
        end.record()
        end.synchronize()
        if index >= len(names) * args.warmup:
            gpu_ms.append(begin.elapsed_time(end))
    labels, wall_samples = labels[-count:], wall_samples[-count:]
    result = {}
    for name in names:
        wall = [x for label, x in zip(labels, wall_samples) if label == name]
        event = [float(x) * 1000 for label, x in zip(labels, gpu_ms) if label == name]
        if len(wall) != args.iters or len(event) != args.iters:
            raise RuntimeError("Timing harness did not return the requested sample counts")
        result[name] = {"synchronized_wall": stats(wall), "gpu_event": stats(event)}
    return result


def make_inputs(torch, tokens, args):
    torch.manual_seed(args.seed)
    x = torch.randn(tokens, args.heads, 256, device="cuda").to(torch.bfloat16)
    shape = (args.heads * args.experts, 256, 1280)
    gate, up = [(torch.randn(shape, device="cuda") / 16).to(torch.bfloat16) for _ in range(2)]
    down = (torch.randn(shape[0], 1280, 256, device="cuda") / math.sqrt(1280)).to(torch.bfloat16)
    return x, gate, up, down


def benchmark_cuda_dispatch(torch, moe, tokens, args):
    from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import Magi2MultiHeadMoE as NativeMoE
    from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import Magi2MultiHeadMoEConfig

    x, gate, up, down = make_inputs(torch, tokens, args)
    config = Magi2MultiHeadMoEConfig(args.heads * 256, args.heads, args.experts, args.top_k, 1280, torch.bfloat16)
    layer = moe.Magi2MultiHeadMoE(config).to(x.device)
    native = NativeMoE(config).to(x.device)
    for p, value in ((layer.W_gate, gate), (layer.W_up, up), (layer.W_down, down)):
        p.copy_(value)
    layer.gate.normal_(std=1 / 16)
    native.load_state_dict(layer.state_dict())
    layer.prepare_bf16_weights()
    flat_x = x.flatten(1)
    calls = {"torch_reference_dispatch": lambda: native(flat_x), "flashinfer_dispatch": lambda: layer(flat_x)}
    actual = calls["flashinfer_dispatch"]().float()
    expected = calls["torch_reference_dispatch"]().float()
    relative_l2 = ((actual - expected).norm() / expected.norm().clamp_min(1e-6)).item()
    # The reference rounds the BF16 projections before SwiGLU7. FlashInfer
    # fuses that activation and combines expert slots in FP32.
    if not math.isfinite(relative_l2) or relative_l2 >= 0.01:
        raise AssertionError(f"MoE relative L2 {relative_l2} >= 0.01")
    timings = measure(torch, calls, args)
    result = {
        "status": "pass",
        "tokens": tokens,
        "mode": "dispatch",
        "correctness": {"relative_l2": relative_l2},
        "timings": timings,
        "speedup_p50_wall": timings["torch_reference_dispatch"]["synchronized_wall"]["p50_us"]
        / timings["flashinfer_dispatch"]["synchronized_wall"]["p50_us"],
    }
    if args.stages:
        result["standalone_stages_not_additive"] = measure(torch, {"native_router": lambda: native._route(x)}, args)
    return result


def main():
    args = parse_args()
    import torch

    cuda = getattr(torch, "cuda")
    if not cuda.is_available():
        print(json.dumps({"status": "skip", "reason": "No visible NVIDIA CUDA device"}))
        return
    from vllm_omni.platforms import current_omni_platform

    if not current_omni_platform.is_cuda():
        print(json.dumps({"status": "skip", "reason": "Benchmark requires NVIDIA CUDA"}))
        return
    from vllm_omni.diffusion.models.magi2.layers.cuda import mh_moe as moe

    moe.require_flashinfer_moe(cuda.current_device())
    root = Path(__file__).resolve().parents[2]
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        sha = os.environ.get("MAGI2_BENCH_SOURCE_SHA", "unknown")
    report = {
        "device": cuda.get_device_name(),
        "sm_count": cuda.get_device_properties(0).multi_processor_count,
        "source_sha": sha,
        "module_path": moe.__file__,
        "torch": torch.__version__,
        "args": {**vars(args), "output": str(args.output)},
        "cache": "512 MiB flush outside each region",
        "capture": "eager; JIT warmed; no graph/compile",
        "results": [],
    }
    with torch.inference_mode():
        for tokens in args.tokens:
            result = benchmark_cuda_dispatch(torch, moe, tokens, args)
            report["results"].append(result)
            print(json.dumps(result), flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

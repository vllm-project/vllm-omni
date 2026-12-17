# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare two slice updates with one shared-A gate/up LoRA update on an idle NPU.

Run with one device visible. This measures the LoRA update, including B packing,
not the base projection, activation or video generation.

    python benchmarks/kernels/benchmark_shared_a_lora.py --rows 26016 13008
"""

import argparse
import json
import time
from statistics import mean, median

import torch
from vllm.platforms import current_platform

from vllm_omni.lora.layers.base_linear import OmniBaseLinearLayerWithLoRA
from vllm_omni.lora.layers.column_parallel_linear import OmniMergedColumnParallelLinearWithLoRA


@torch.inference_mode()
def benchmark(args: argparse.Namespace, rows: int, device: torch.device) -> dict:
    backend = torch.get_device_module(device)
    width = args.width
    rank = args.rank

    def rand(*size):
        return torch.randn(*size, device=device, dtype=torch.bfloat16)

    layer = OmniMergedColumnParallelLinearWithLoRA.__new__(OmniMergedColumnParallelLinearWithLoRA)
    torch.nn.Module.__init__(layer)
    layer.tp_size = 1
    layer.n_slices = 2
    layer.output_slices = (width, width)
    a = rand(rank, args.hidden) / args.hidden**0.5
    b = [rand(width, rank) / rank**0.5 for _ in range(2)]
    layer.lora_a_stacked = tuple(torch.zeros_like(a)[None, None] for _ in b)
    layer.lora_b_stacked = tuple(torch.zeros_like(t)[None, None] for t in b)
    layer.set_lora(0, [a, a], b)
    if not layer._shared_lora_a:
        raise RuntimeError("The shared-A path is not active")

    x = rand(rows, args.hidden)
    initial = rand(rows, 2 * width)
    output = initial.clone()
    reference = OmniBaseLinearLayerWithLoRA._add_lora_delta(layer, x, initial.clone())
    actual = layer._add_lora_delta(x, output)
    if (
        not torch.equal(reference.view(torch.int16), actual.view(torch.int16))
        or not torch.isfinite(actual).all().item()
    ):
        raise ValueError(f"Non-finite or non-identical BF16 output for {rows} rows")
    del reference, actual

    paths = (OmniBaseLinearLayerWithLoRA._add_lora_delta, OmniMergedColumnParallelLinearWithLoRA._add_lora_delta)
    samples: list[list[float]] = [[], []]
    peaks = [0, 0]
    for step in range(-args.warmup, args.pairs):
        for i in (0, 1) if step % 2 == 0 else (1, 0):
            output.copy_(initial)
            backend.synchronize()
            backend.reset_peak_memory_stats()
            start = time.perf_counter_ns()
            paths[i](layer, x, output)
            backend.synchronize()
            elapsed_ms = (time.perf_counter_ns() - start) / 1e6
            if step >= 0:
                samples[i].append(elapsed_ms)
                peaks[i] = max(peaks[i], backend.max_memory_allocated())

    differences = [x - y for x, y in zip(*samples, strict=True)]
    return {
        "rows": rows,
        "exact": True,
        "per_slice_ms": samples[0],
        "shared_a_ms": samples[1],
        "mean_saved_ms": mean(differences),
        "median_saved_ms": median(differences),
        "wins": sum(t > 0 for t in differences),
        "peak_allocated_bytes": dict(per_slice=peaks[0], shared_a=peaks[1]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[26016, 13008])
    parser.add_argument("--hidden", type=int, default=5376)
    parser.add_argument("--width", type=int, default=14336, help="Width of each half of the output")
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=24)
    args = parser.parse_args()
    if min(*args.rows, args.hidden, args.width, args.rank, args.pairs) <= 0 or args.warmup < 0:
        parser.error("Dimensions and pair count must be positive, warmup must be non-negative")
    if current_platform.device_type != "npu":
        parser.error("This benchmark requires Ascend NPU")
    device = torch.device("npu:0")
    torch.manual_seed(1101)
    print(json.dumps({"torch": torch.__version__, "settings": vars(args)}), flush=True)
    for rows in args.rows:
        print(json.dumps(benchmark(args, rows, device)), flush=True)


if __name__ == "__main__":
    main()

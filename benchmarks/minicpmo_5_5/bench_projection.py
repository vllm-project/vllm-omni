# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure MiniCPM-o 5.5 Listen/Speak projection and decisions on one GPU.

Use --inputs for identical BF16 rows across devices. A CUDA seed alone does not
identify an input tensor across GPUs. The reference head is from OpenBMB 360ce87c.
"""

import argparse
import hashlib
import json
import math
import statistics
import time
import warnings
from pathlib import Path

import torch
from safetensors import safe_open
from torch.nn.functional import linear

from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import DuplexOptions
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.projection import project_pair
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.sampling import UnitSampler

LISTEN = 248102
SAMPLER = UnitSampler(0, 1, 2, 3, (), frozenset())
HEAD_SHA = "3fa87fcfdd75fd0f8dbf7474a87ddcbc69b7605789a75690fd1b0ea6e1ad1fa9"


def compare(x, w, batch, threshold=0.3):
    options = DuplexOptions(ls_speak_threshold=threshold)

    def project(h, mode):
        if mode == "guarded":
            pair = project_pair(h, w, LISTEN, [threshold] * len(h))
            if pair is not None:
                return pair[1], False
        elif mode == "unguarded":
            return linear(h, w[LISTEN : LISTEN + 2]), False
        return linear(h, w)[:, LISTEN : LISTEN + 2], mode == "guarded"

    def run(h, mode):
        pair, fallback = project(h, mode)
        return [SAMPLER.binary_decision(row, options) for row in pair], fallback

    groups = x.split(batch)
    modes = ["full", "unguarded", "guarded"]
    data = {}
    reference = []
    for mode in modes:
        results = [run(h, mode) for h in groups]
        choices = [v for row, _ in results for v in row]
        if mode == "full":
            reference = choices
        data[mode] = dict(
            speak=sum(choices),
            mismatches=sum(a != b for a, b in zip(reference, choices, strict=True)),
            fallback_batches=sum(hit for _, hit in results),
            batches=len(results),
            timed_hits=0,
            us=[],
        )
    for r in range(8):
        inputs = [groups[((8 * k + r) * len(groups)) // 96] for k in range(12)]
        for mode in modes if r % 2 == 0 else reversed(modes):
            torch.accelerator.synchronize()
            start = time.perf_counter_ns()
            hits = sum(run(h, mode)[1] for h in inputs)
            torch.accelerator.synchronize()
            data[mode]["us"].append((time.perf_counter_ns() - start) / (1000 * len(inputs)))
            data[mode]["timed_hits"] += hits
    for values in data.values():
        values["median_us"] = statistics.median(values["us"])
    return data


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path, help="Local safetensors shard containing llm.lm_head.weight")
    parser.add_argument("--strict-sha", action="store_true", help="Require the original reference checkpoint")
    parser.add_argument(
        "--inputs", type=Path, help="Replay ordered raw BF16 rows of width 2048 instead of synthetic data"
    )
    args = parser.parse_args()
    with safe_open(args.shard, framework="pt") as f:
        w = f.get_tensor("llm.lm_head.weight")
    if w.shape != (248168, 2048) or w.dtype != torch.bfloat16:
        raise ValueError("Expected the MiniCPM-o 5.5 BF16 output matrix")
    digest = hashlib.sha256(w.contiguous().view(torch.uint8).numpy()).hexdigest()
    if digest != HEAD_SHA:
        message = f"Head SHA-256 {digest} differs from the reference {HEAD_SHA}."
        if args.strict_sha:
            raise ValueError(message)
        warnings.warn(message, stacklevel=1)

    if args.inputs:
        size = args.inputs.stat().st_size
        if not size or size % (2048 * 2):
            raise ValueError("Expected one or more complete BF16 rows of width 2048")
        inputs = {"replay": torch.from_file(str(args.inputs), size=size // 2, dtype=torch.bfloat16).view(-1, 2048)}
    else:
        x = torch.randn(256, 2048, generator=torch.Generator().manual_seed(13382))
        axis = w[LISTEN + 1].float() - w[LISTEN].float()
        delta = math.log(0.3 / 0.7) + torch.linspace(-0.012, 0.012, len(x))
        edge = x + ((delta - x @ axis) / (axis @ axis))[:, None] * axis
        inputs = {"random": x.bfloat16(), "edge": edge.bfloat16()}

    w = w.cuda()
    w = torch.cat((w, w.new_zeros(24, 2048)))
    results = {"head_sha256": digest, "input_sha256": {}}
    for name, rows in inputs.items():
        results["input_sha256"][name] = hashlib.sha256(rows.view(torch.uint8).numpy()).hexdigest()
        gpu_rows = rows.cuda()
        results[name] = {b: compare(gpu_rows, w, b) for b in (1, 2, 8) if len(rows) % b == 0}
    results["tie"] = compare(torch.zeros_like(w[:8]), w, 8, 0.5)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

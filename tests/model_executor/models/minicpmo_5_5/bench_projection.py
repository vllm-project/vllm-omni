# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay seed 13382 against the MiniCPM-o 5.5 head from 360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be.

The initial random matrix draw preserves the input sequence of the original BF16 counterexample.
"""

import argparse
import hashlib
import json
import math
import statistics
import time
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
                return pair, False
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
        if batch == 2 and len(x) >= 96:
            data[mode]["logits_95"] = project(groups[47], mode)[0][1].tolist()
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
    args = parser.parse_args()
    with safe_open(args.shard, framework="pt") as f:
        w = f.get_tensor("llm.lm_head.weight")
    if w.shape != (248168, 2048) or w.dtype != torch.bfloat16:
        raise ValueError("Expected the MiniCPM-o 5.5 BF16 output matrix")
    if hashlib.sha256(w.view(torch.uint8).numpy()).hexdigest() != HEAD_SHA:
        raise ValueError("Unexpected MiniCPM-o 5.5 output head. Check the checkpoint revision.")
    torch.manual_seed(13382)
    _ = torch.empty_like(w, device="cuda").normal_(std=1 / math.sqrt(2048))
    del _
    w = w.cuda()
    w = torch.cat((w, w.new_zeros(24, 2048)))
    axis = w[LISTEN + 1].float() - w[LISTEN].float()
    x = torch.randn(256, 2048, device="cuda")
    delta = math.log(0.3 / 0.7) + torch.linspace(-0.012, 0.012, len(x), device="cuda")
    edge = x + ((delta - x @ axis) / (axis @ axis))[:, None] * axis
    results = {name: {b: compare(h.bfloat16(), w, b) for b in (1, 2, 8)} for name, h in (("random", x), ("edge", edge))}
    results["tie"] = compare(torch.zeros_like(w[:8]), w, 8, 0.5)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Benchmark zero-padding pad1d early return against F.pad on the active device.

The default shape (B=15, C=1024, T=843) matches the pre-CFG batch from the
IndexTTS-2.5 stage-1 S2Mel profile.

Run: python tests/model_executor/models/indextts2/benchmark_pad1d.py
"""

import argparse
import json
import platform
import statistics
import time

import torch
from torch.nn import functional as F

from vllm_omni.model_executor.models.indextts2.s2mel.modules.encodec import pad1d


def _parse_shape(value: str) -> tuple[int, int, int]:
    parts = tuple(int(part) for part in value.split(","))
    if len(parts) != 3 or any(part <= 0 for part in parts):
        raise argparse.ArgumentTypeError("shape must be B,C,T with positive integers")
    return parts


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", type=_parse_shape, default=(15, 1024, 843), help="B,C,T tensor shape")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--mode", default="reflect")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 0 or args.rounds < 1 or args.repeats < 1:
        parser.error("require warmup >= 0, rounds >= 1, repeats >= 1")

    device = torch.accelerator.current_accelerator() or torch.device("cpu")
    dtype = getattr(torch, args.dtype)
    x = torch.randn(args.shape, device=device, dtype=dtype)

    def baseline():
        return F.pad(x, (0, 0), mode=args.mode)

    def candidate():
        return pad1d(x, (0, 0), mode=args.mode)

    def synchronize():
        if device.type != "cpu":
            torch.accelerator.synchronize()

    if not torch.equal(baseline(), candidate()):
        raise AssertionError("pad1d zero-padding result differs from F.pad")

    timings: dict[str, list[float]] = {"baseline": [], "candidate": []}
    for round_index in range(-args.warmup, args.rounds):
        order = ("baseline", "candidate") if round_index % 2 == 0 else ("candidate", "baseline")
        for name in order:
            fn = baseline if name == "baseline" else candidate
            synchronize()
            start = time.perf_counter()
            for _ in range(args.repeats):
                fn()
            synchronize()
            if round_index >= 0:
                timings[name].append((time.perf_counter() - start) * 1000.0 / args.repeats)

    result = {
        "device": str(device),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "dtype": args.dtype,
        "shape": list(args.shape),
        "mode": args.mode,
        "warmup": args.warmup,
        "rounds": args.rounds,
        "repeats": args.repeats,
        "bit_exact": True,
        "baseline_ms": timings["baseline"],
        "candidate_ms": timings["candidate"],
        "baseline_median_ms": statistics.median(timings["baseline"]),
        "candidate_median_ms": statistics.median(timings["candidate"]),
    }
    result["speedup"] = result["baseline_median_ms"] / result["candidate_median_ms"]
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

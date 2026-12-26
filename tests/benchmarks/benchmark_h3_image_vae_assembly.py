# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure MiniMax-H3-Image tile assembly without model weights or communication.

Run the same script on each revision, e.g. with --device npu:0 --size 4096.
Input tiles are already resident. Peak allocated bytes above that baseline
include the output. The SHA-256 covers the assembled FP32 pixels.
"""

import argparse
import hashlib
import json
import statistics
import time

import torch

from vllm_omni.diffusion.models.minimax_h3.image_vae import _assemble_tiles, _split_tiles


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=torch.device, default="cpu")
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=12)
    args = parser.parse_args()
    if args.size <= 256 or args.size % 16 or args.repeats < 1 or args.warmup < 0:
        parser.error("Expected a tiled size > 256 divisible by 16, positive repeats and nonnegative warmup.")

    starts, _, overlaps = _split_tiles(args.size, 256, 64)
    side = len(starts)
    tiles = torch.randn(side, side, 1, 3, 1, 256, 256, dtype=torch.float32, generator=torch.Generator().manual_seed(17))
    rows = [list(row) for row in tiles.to(args.device)]
    backend = torch.get_device_module(args.device) if args.device.type != "cpu" else None
    samples = []
    peaks = []
    for i in range(args.warmup + args.repeats):
        if backend is not None:
            backend.synchronize(args.device)
            backend.reset_peak_memory_stats(args.device)
        baseline = backend.memory_allocated(args.device) if backend is not None else 0
        start = time.perf_counter_ns()
        pixels = _assemble_tiles(rows, overlaps, overlaps)
        if backend is not None:
            backend.synchronize(args.device)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if i >= args.warmup:
            samples.append(elapsed)
            if backend is not None:
                peaks.append(backend.max_memory_allocated(args.device) - baseline)
        if i == args.warmup + args.repeats - 1:
            digest = hashlib.sha256(pixels.cpu().contiguous().numpy()).hexdigest()
        del pixels

    print(
        json.dumps(
            dict(
                device=str(args.device),
                size=args.size,
                warmup=args.warmup,
                median_ms=statistics.median(samples),
                times_ms=samples,
                peak_delta_bytes=max(peaks, default=None),
                sha256=digest,
            )
        )
    )


if __name__ == "__main__":
    main()

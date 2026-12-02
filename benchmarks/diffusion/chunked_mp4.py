# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Benchmark the shared MP4 consumer with recorded normalized BCTHW frames."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from vllm_omni.diffusion.utils.chunked_video import ChunkedVideoMP4Session


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--chunk-frames", type=int, default=17)
    parser.add_argument("--fps", type=float, default=24)
    parser.add_argument("--value-range", type=float, nargs=2, default=(0.0, 1.0))
    parser.add_argument("--max-pending", type=int, default=2)
    parser.add_argument("--transfer-slots", type=int, default=2)
    parser.add_argument("--max-pending-bytes", type=int, default=256 * 1024**2)
    parser.add_argument("--single-chunk", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.iterations <= 0 or args.warmup < 0:
        parser.error("iterations must be positive and warmup non-negative")
    data = torch.load(args.input, map_location="cpu", weights_only=True)
    frames = data["prequant"] if isinstance(data, dict) else data
    if not isinstance(frames, torch.Tensor) or frames.ndim != 5 or not frames.is_floating_point():
        parser.error("input must contain normalized floating BCTHW frames or a prequant tensor")
    device = torch.device(args.device)
    chunks = [part.contiguous().to(device) for part in frames.split(args.chunk_frames, dim=2)]
    device_module = torch.get_device_module(device) if device.type != "cpu" else None
    results: list[dict[str, object]] = []
    samples: list[float] = []
    for index in range(args.warmup + args.iterations):
        session = ChunkedVideoMP4Session(
            value_range=(args.value_range[0], args.value_range[1]),
            fps=args.fps,
            batch_frames=args.chunk_frames,
            max_pending=args.max_pending,
            transfer_slots=args.transfer_slots,
            max_pending_bytes=args.max_pending_bytes,
            single_chunk=args.single_chunk,
            video_codec_options={"threads": "1", "mbtree": "0"},
        )
        try:
            if device_module is not None:
                device_module.synchronize()
            started = time.perf_counter()
            for chunk in chunks:
                session.push(chunk)
            videos = session.finish()
            if device_module is not None:
                device_module.synchronize()
            elapsed = time.perf_counter() - started
            if index >= args.warmup:
                samples.append(elapsed)
                files = []
                if args.output is not None:
                    for batch, video in enumerate(videos):
                        path = args.output.with_name(f"{args.output.stem}-{index - args.warmup + 1}-{batch}.mp4")
                        path.write_bytes(video)
                        files.append(path.name)
                results.append(
                    {
                        "seconds": elapsed,
                        "bytes": [len(v) for v in videos],
                        "sha256": [hashlib.sha256(v).hexdigest() for v in videos],
                        "files": files,
                    }
                )
        finally:
            session.abort()
    summary = {
        "scope": "consumer only; excludes VAE decode and weight offload",
        "device": str(device),
        "shape": list(frames.shape),
        "single_chunk": args.single_chunk,
        "mean_seconds": statistics.mean(samples),
        "samples": results,
    }
    rendered = json.dumps(summary, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.write_text(rendered + "\n")


if __name__ == "__main__":
    main()

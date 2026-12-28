# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure the CPU time of decoding one Realtime audio append.

``clip`` resamples every append on its own. ``stream`` keeps the resampling
state between appends, as a duplex session does.
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import time

import numpy as np
import pybase64 as base64

from vllm_omni.protocol.duplex import PCM16InputStream, RealtimeInputDefaults, decode_audio_append


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rates", type=int, nargs="+", default=[8_000, 24_000, 44_100, 48_000])
    parser.add_argument("--append-ms", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=50)
    parser.add_argument("--samples", type=int, default=2000)
    return parser.parse_args()


def median_us(event: dict[str, object], stream: PCM16InputStream | None, *, warmups: int, samples: int) -> float:
    defaults = RealtimeInputDefaults()
    elapsed_ns = []
    for _ in range(warmups + samples):
        started = time.perf_counter_ns()
        decode_audio_append(event, defaults=defaults, stream=stream)
        elapsed_ns.append(time.perf_counter_ns() - started)
    return statistics.median(elapsed_ns[warmups:]) / 1000


def main() -> None:
    args = parse_args()
    print(f"python={platform.python_version()} numpy={np.__version__}")
    print(f"platform={platform.platform()} cpus={os.cpu_count()}")
    print(f"append_ms={args.append_ms} warmups={args.warmups} samples={args.samples}")
    print("rate_hz,clip_us,stream_us,clip_over_stream")
    for rate in args.rates:
        noise = np.random.default_rng(0).integers(-9000, 9000, rate * args.append_ms // 1000, dtype="<i2")
        event = {"audio": base64.b64encode(noise.tobytes()).decode("ascii"), "sample_rate_hz": rate}
        clip_us = median_us(event, None, warmups=args.warmups, samples=args.samples)
        stream_us = median_us(event, PCM16InputStream(), warmups=args.warmups, samples=args.samples)
        print(f"{rate},{clip_us:.1f},{stream_us:.1f},{clip_us / stream_us:.1f}")


if __name__ == "__main__":
    main()

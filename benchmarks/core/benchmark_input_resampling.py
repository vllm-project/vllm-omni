# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Time the decoding of Realtime audio appends and check that their size does not change the audio.

Each row sends a 440 Hz tone through a new ``RealtimeEnvelope``, as one WebSocket
connection does, in appends of one size. It reports the median time to decode an
append, the largest difference from the tone sent in a single append (in 16-bit
steps) and how much longer the result is.

Run it with vLLM-Omni installed. To compare two revisions, run this same file
with each checkout on ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import time

import numpy as np
import pybase64 as base64

import vllm_omni
from vllm_omni.engine.duplex.commands import AppendAudio
from vllm_omni.entrypoints.duplex.realtime_input import RealtimeEnvelope


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rates", type=int, nargs="+", default=[8_000, 24_000, 44_100, 48_000])
    parser.add_argument("--seconds", type=int, default=2, help="length of the test tone")
    parser.add_argument("--rounds", type=int, default=20, help="times the tone is sent")
    return parser.parse_args()


def send(tone: np.ndarray, rate: int, append_samples: int) -> tuple[np.ndarray, list[int]]:
    """Return the decoded tone in 16-bit steps and the nanoseconds each append took."""
    envelope = RealtimeEnvelope()
    decoded: list[np.ndarray] = []
    elapsed_ns: list[int] = []
    for start in range(0, tone.size, append_samples):
        audio = base64.b64encode(tone[start : start + append_samples].tobytes()).decode("ascii")
        event = {"type": "input_audio_buffer.append", "audio": audio, "sample_rate_hz": rate}
        started = time.perf_counter_ns()
        command = envelope.translate(event)
        elapsed_ns.append(time.perf_counter_ns() - started)
        assert isinstance(command, AppendAudio)
        decoded.append(np.frombuffer(command.audio, dtype="<f4"))
    return np.concatenate(decoded) * 32768, elapsed_ns


def main() -> None:
    args = parse_args()
    print(f"vllm_omni={os.path.dirname(vllm_omni.__file__)}")
    print(f"python={platform.python_version()} numpy={np.__version__}")
    print(f"platform={platform.platform()} cpus={os.cpu_count()}")
    print(f"seconds={args.seconds} rounds={args.rounds}")
    print("rate_hz,append_samples,median_us,max_error,extra_ms")
    for rate in args.rates:
        tone = (9000 * np.sin(2 * np.pi * 440 * np.arange(rate * args.seconds) / rate)).astype("<i2")
        whole, _ = send(tone, rate, tone.size)
        for append_samples in (rate // 50, 1024):
            elapsed_ns: list[int] = []
            for _ in range(args.rounds):
                joined, appends_ns = send(tone, rate, append_samples)
                elapsed_ns += appends_ns
            median_us = statistics.median(elapsed_ns) / 1000
            shared = min(joined.size, whole.size)
            max_error = np.abs(joined[:shared] - whole[:shared]).max()
            extra_ms = (joined.size - whole.size) / 16
            print(f"{rate},{append_samples},{median_us:.1f},{max_error:.0f},{extra_ms:.2f}")


if __name__ == "__main__":
    main()

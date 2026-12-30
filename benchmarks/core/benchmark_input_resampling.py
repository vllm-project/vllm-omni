# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Time a session taking Realtime audio appends and check that their size does not change the audio.

Each row opens a session on the test harness, whose stages only record what
they receive, and sends a 440 Hz tone in appends of one size. It reports the
median CPU time from the client's event to the audio being in the model's input
buffer, the largest difference from the tone sent in a single append (in 16-bit
steps) and how much longer the result is.

Run it from the repository root in an environment that runs the tests. To
compare two revisions, run this same file with each checkout on ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import platform
import statistics
import time

import numpy as np
import pybase64 as base64

import vllm_omni
from tests.engine.duplex.test_session_runner import close_harness, open_harness
from vllm_omni.entrypoints.duplex.realtime_input import RealtimeEnvelope


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rates", type=int, nargs="+", default=[8_000, 24_000, 44_100, 48_000])
    parser.add_argument("--seconds", type=int, default=2, help="length of the test tone")
    parser.add_argument("--rounds", type=int, default=20, help="times the tone is sent")
    return parser.parse_args()


async def send(tone: np.ndarray, rate: int, append_samples: int) -> tuple[np.ndarray, int, list[int]]:
    """Return the audio in whole units (16-bit steps), the samples beyond them and the CPU nanoseconds per append."""
    envelope = RealtimeEnvelope()
    cpu_ns: list[int] = []
    session = await open_harness(extra_body={"silence_continuation": False})
    handle_append = session.runner._on_append_audio
    handled = asyncio.Event()

    async def handle(*args: object, **kwargs: object) -> None:
        await handle_append(*args, **kwargs)
        handled.set()

    session.runner._on_append_audio = handle
    try:
        for start in range(0, tone.size, append_samples):
            audio = base64.b64encode(tone[start : start + append_samples].tobytes()).decode("ascii")
            event = {"type": "input_audio_buffer.append", "audio": audio, "sample_rate_hz": rate}
            handled.clear()
            started = time.process_time_ns()
            session.submit(envelope.translate(event))
            await handled.wait()
            cpu_ns.append(time.process_time_ns() - started)
        await session.settle()
        payloads = [unit.prompt["model_intermediate_buffer"]["duplex"]["payload"] for unit in session.port.submissions]
        units = np.concatenate([np.frombuffer(base64.b64decode(payload["audio"]), "<f4") for payload in payloads])
        rest = session.runner.model_state.audio_buffer.pending_byte_count // 4
        return units * 32768, rest, cpu_ns
    finally:
        await close_harness(session)


async def main() -> None:
    args = parse_args()
    print(f"vllm_omni={os.path.dirname(vllm_omni.__file__)}")
    print(f"python={platform.python_version()} numpy={np.__version__}")
    print(f"platform={platform.platform()} cpus={os.cpu_count()}")
    print(f"seconds={args.seconds} rounds={args.rounds}")
    print("rate_hz,append_samples,median_cpu_us,max_error,extra_ms")
    for rate in args.rates:
        tone = (9000 * np.sin(2 * np.pi * 440 * np.arange(rate * args.seconds) / rate)).astype("<i2")
        whole, _, _ = await send(tone, rate, tone.size)
        for append_samples in (rate // 50, 1024, rate // 5, rate):
            cpu_ns: list[int] = []
            for _ in range(args.rounds):
                units, rest, appends_ns = await send(tone, rate, append_samples)
                cpu_ns += appends_ns
            median_us = statistics.median(cpu_ns) / 1000
            shared = min(units.size, whole.size)
            max_error = np.abs(units[:shared] - whole[:shared]).max()
            extra_ms = (units.size + rest - whole.size) / 16
            print(f"{rate},{append_samples},{median_us:.1f},{max_error:.0f},{extra_ms:.2f}")


if __name__ == "__main__":
    asyncio.run(main())

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare MiniCPM-o 5.5 streaming fbank on identical CPU inputs.

Run from the repository root with the trusted MiniCPM-o-5_5 directory
(containing processing_minicpmo.py) on PYTHONPATH. No weights are needed.
For example, with OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1:

    python tests/dfx/perf/scripts/benchmark_minicpmo_5_5_incremental_fbank.py --threads 1

The first 90 one-second units cross seven window slides. Reset before
unit 91 and replay the first six chunks. Only process() is timed.
The extra diagnostic pass counts work at both edges of the STFT window.
"""

import argparse
import csv
import hashlib
import platform
import time
import wave
from contextlib import ExitStack
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

import numpy as np
import torch
from processing_minicpmo import MiniCPMAAudioProcessor, StreamingMelProcessorExact

from vllm_omni.model_executor.models.minicpmo_4_5.duplex import incremental_fbank as fb


def processor():
    return StreamingMelProcessorExact(
        feature_extractor=MiniCPMAAudioProcessor(),
        chunk_ms=1000,
        first_chunk_ms=1035,
        cnn_redundancy_ms=20,
        enable_sliding_window=True,
        slide_trigger_seconds=30.0,
        slide_stride_seconds=10.0,
    )


def samples():
    audio = Path(__file__).resolve().parents[3] / "assets/minicpmo_4_5/response_required_16k.wav"
    with wave.open(str(audio)) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) == (
            16000,
            1,
            2,
        )
        voice = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32768
    speech = np.resize(voice, (90, 16000))
    noise = (
        np.random.default_rng(13382).integers(-3200, 3201, size=speech.shape, dtype=np.int16).astype(np.float32) / 32768
    )
    silence = np.zeros_like(speech)
    mixed = np.where((np.arange(90)[:, None] // 5) % 2, speech, silence)
    return dict(speech=speech, noise=noise, silence=silence, alternating=mixed)


def measure(proc, pcm):
    cpu = time.process_time_ns()
    start = time.perf_counter_ns()
    features, info = proc.process(pcm)
    elapsed = time.perf_counter_ns() - start
    cpu = time.process_time_ns() - cpu
    return features, info, elapsed / 1e6, cpu / 1e6


def trace_hooks(stack, a, b, trace):
    power = fb._stft_power
    rebase = b._ifb_rebase

    def counted(*args):
        trace["candidate"] = rebase(*args)
        return trace["candidate"]

    stack.enter_context(patch.object(b, "_ifb_rebase", counted))
    original = StreamingMelProcessorExact._extract_full

    def tracked(buffer, start, stop, *args):
        trace["computed"] += stop - start
        if not start and stop == fb._ALIGN_FRAMES:
            trace["left"] = stop
        return power(buffer, start, stop, *args)

    def fallback(self):
        if self is b:
            trace["fallback"] = True
        return original(self)

    stack.enter_context(patch.object(fb, "_stft_power", tracked))
    stack.enter_context(patch.object(StreamingMelProcessorExact, "_extract_full", fallback))
    for key, proc in enumerate((a, b)):
        extract = proc._extract_full

        def save(extract=extract, key=key):
            trace[key] = extract()
            return trace[key]

        stack.enter_context(patch.object(proc, "_extract_full", save))


def diff(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype == torch.float32
    return torch.equal(x, y), (x - y).abs().max().item()


def run_pair(a, b, chunks, order, trace_run):
    a.reset()
    b.reset()
    dropped = 0
    trace: dict[str | int, int | torch.Tensor] = {}
    with ExitStack() as stack:
        if trace_run:
            trace_hooks(stack, a, b, trace)
        for i, pcm in enumerate(chunks):
            if i == 90:
                a.reset()
                b.reset()
                dropped = 0
                assert not b.left_samples_dropped and len(b.buffer) == 0
                assert getattr(b, "_ifb_valid", 0) == 0
            trace.clear()
            trace.update(computed=0, fallback=False)
            if order:
                y, iy, on, cpu_on = measure(b, pcm)
                x, ix, off, cpu_off = measure(a, pcm)
            else:
                x, ix, off, cpu_off = measure(a, pcm)
                y, iy, on, cpu_on = measure(b, pcm)
            assert ix == iy
            exact, delta = diff(x, y)
            slide = b.left_samples_dropped > dropped
            if slide != (i + 1 in range(30, 91, 10)):
                raise RuntimeError(f"Unexpected window slide behavior at unit {i + 1}")
            dropped = b.left_samples_dropped
            result = dict(
                unit=i + 1,
                slide=int(slide),
                dropped=dropped,
                frames=ix["T_full"],
                emitted=ix["emitted_frames"],
                exact=int(exact),
                delta=delta,
                off_ms=off,
                on_ms=on,
                cpu_off_ms=cpu_off,
                cpu_on_ms=cpu_on,
            )
            if trace_run:
                full_exact, full_delta = diff(trace[0], trace[1])
                if trace["fallback"]:
                    kind, reused = "fallback", 0
                elif not trace["computed"]:
                    assert not np.any(b.buffer)
                    kind, reused = "zero", 0
                else:
                    reused = ix["T_full"] - trace["computed"]
                    assert reused >= 0
                    kind = "reuse" if reused else "rebuild"
                result.update(
                    path=kind,
                    candidate=trace.get("candidate", ""),
                    left=trace.get("left", 0),
                    reused=reused,
                    computed=trace["computed"],
                    full_exact=int(full_exact),
                    full_delta=full_delta,
                )
            yield result


def report(name, trace, timed):
    for phase, units in (
        ("startup", range(1, 30)),
        ("steady", [i for i in range(31, 90) if i % 10]),
        ("slide", range(30, 91, 10)),
        ("first_reset", [91]),
        ("after_reset", range(92, 97)),
    ):
        rows = [r for r in timed if r["unit"] in units]
        diagnostic = [r for r in trace if r["unit"] in units]
        reused = [r["reused"] for r in diagnostic]
        candidates = [r["candidate"] for r in diagnostic if r["candidate"] != ""]
        print(
            name,
            phase,
            f"cpu_ms_off={mean(r['cpu_off_ms'] for r in rows):.4f}",
            f"cpu_ms_on={mean(r['cpu_on_ms'] for r in rows):.4f}",
            f"wall_ms_p50_off={median(r['off_ms'] for r in rows):.4f}",
            f"wall_ms_p50_on={median(r['on_ms'] for r in rows):.4f}",
            f"rebase={min(candidates)}..{max(candidates)}" if candidates else "rebase=n/a",
            f"reused={min(reused)}..{max(reused)}",
            f"zero={sum(r['path'] == 'zero' for r in diagnostic)}",
            f"fallback={sum(r['path'] == 'fallback' for r in diagnostic)}",
            f"max_abs={max(r['delta'] for r in rows)}",
            f"max_full_abs={max(r['full_delta'] for r in diagnostic)}",
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, required=True)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--csv", type=Path, help="Optional per-unit records. Run -1 is diagnostic only.")
    args = parser.parse_args()
    if min(args.threads, args.reps) < 1 or args.warmup < 0:
        parser.error("threads and reps must be positive and warmup must be non-negative")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    a, b = processor(), processor()
    enabled = fb.enable_incremental_fbank(b)
    print(platform.machine(), torch.__version__, args, "enabled", enabled)
    if not enabled:
        raise RuntimeError("Incremental fbank self-check failed")
    failed = False
    with ExitStack() as stack:
        out = stack.enter_context(args.csv.open("x", newline="")) if args.csv else None
        writer = None
        for name, audio in samples().items():
            print(name, "sha256", hashlib.sha256(audio.tobytes()).hexdigest())
            chunks = list(audio) + list(audio[:6])
            for i in (0, 90):
                chunks[i] = np.pad(chunks[i], (560, 0))
            trace = list(run_pair(a, b, chunks, False, True))
            for i in range(args.warmup):
                list(run_pair(a, b, chunks, i % 2, False))
            timed = []
            for run in range(args.reps):
                rows = list(run_pair(a, b, chunks, run % 2, False))
                for row in rows:
                    row["run"] = run
                timed.extend(rows)
            report(name, trace, timed)
            failed |= any(not r["exact"] for r in timed)
            failed |= any(not r["exact"] or not r["full_exact"] or r["path"] == "fallback" for r in trace)
            if name == "speech":
                failed |= any(r["path"] != ("rebuild" if r["unit"] in (1, 91) else "reuse") for r in trace)
            if out:
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=["workload", "run", *trace[0]])
                    writer.writeheader()
                for row in trace + timed:
                    writer.writerow(dict(workload=name, run=-1) | row)
    if failed:
        raise RuntimeError("Feature mismatch, fallback or unexpected speech cache behavior")


if __name__ == "__main__":
    main()

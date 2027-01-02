# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Alternating A/B CPU benchmark for StreamingAudioResampler.

Compares the frozen baseline gather-matmul implementation from commit
a623d2a2e6e5c21a82e6349de2a92a5c599b722d against the current
StreamingAudioResampler in the same process, recording per-round latencies,
tracemalloc peak heap, and numerical equivalence.

Usage:
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. \\
        python benchmarks/utils/bench_audio_resample.py \\
        --rounds 9 \\
        --output benchmarks/utils/audio_resample_baseline_vs_optimized.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import statistics
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vllm_omni.utils.audio_resample import StreamingAudioResampler

BASE_SHA = "a623d2a2e6e5c21a82e6349de2a92a5c599b722d"


class _BaselineStreamingAudioResampler:
    """Frozen baseline implementation from commit a623d2a2e6e5c21a82e6349de2a92a5c599b722d."""

    _half_filter_width = 10
    _kaiser_beta = 5.0
    max_polyphase_factor = 2_048

    def __init__(self, source_rate: int, target_rate: int):
        if source_rate <= 0 or target_rate <= 0:
            raise ValueError("Audio sample rates must be positive")
        self.source_rate = source_rate
        self.target_rate = target_rate
        rate_gcd = math.gcd(source_rate, target_rate)
        self._up = target_rate // rate_gcd
        self._down = source_rate // rate_gcd
        if max(self._up, self._down) > self.max_polyphase_factor:
            raise ValueError("source and target sample rates have an unsupported resampling ratio")
        self._half_len, self._phase_kernels = self._design_polyphase_filter()
        self._history_samples = self._phase_kernels.shape[1] - 1
        self._history: np.ndarray
        self._input_samples: int
        self._output_samples: int
        self._flushed: bool
        self.reset()

    def _design_polyphase_filter(self) -> tuple[int, np.ndarray]:
        if self._up == self._down:
            return 0, np.ones((1, 1), dtype=np.float32)

        max_rate = max(self._up, self._down)
        half_len = self._half_filter_width * max_rate
        offsets: np.ndarray = np.arange(-half_len, half_len + 1, dtype=np.float64)
        cutoff = 1.0 / max_rate
        taps: np.ndarray = np.asarray(cutoff * np.sinc(cutoff * offsets), dtype=np.float64)
        taps *= np.kaiser(taps.size, self._kaiser_beta)
        taps /= np.sum(taps)
        taps *= self._up
        taps = np.ascontiguousarray(taps, dtype=np.float32)

        phases = [taps[phase :: self._up] for phase in range(self._up)]
        phase_width = max(phase.size for phase in phases)
        kernels: np.ndarray = np.zeros((self._up, phase_width), dtype=np.float32)
        for phase_index, phase in enumerate(phases):
            kernels[phase_index, -phase.size :] = phase[::-1]
        return half_len, kernels

    @staticmethod
    def _ceil_div(numerator: int, denominator: int) -> int:
        return -(-numerator // denominator)

    def _render_outputs(
        self,
        combined: np.ndarray,
        *,
        first_output: int,
        output_count: int,
        input_start: int,
    ) -> np.ndarray:
        if output_count <= 0:
            return np.empty(0, dtype=np.float32)

        windows = np.lib.stride_tricks.sliding_window_view(
            combined,
            self._phase_kernels.shape[1],
        )
        if self._up == 1:
            start = first_output * self._down + self._half_len - input_start
            stop = start + output_count * self._down
            return np.sum(windows[start : stop : self._down] * self._phase_kernels[0], axis=1, dtype=np.float32)

        output_indexes: np.ndarray = np.arange(first_output, first_output + output_count, dtype=np.int64)
        filter_indexes: np.ndarray = output_indexes * self._down + self._half_len
        source_indexes: np.ndarray = filter_indexes // self._up
        phases: np.ndarray = filter_indexes % self._up
        selected_windows = windows[source_indexes - input_start]
        return np.sum(
            selected_windows * self._phase_kernels[phases],
            axis=1,
            dtype=np.float32,
        )

    def _push(self, chunk: np.ndarray) -> np.ndarray:
        if chunk.size == 0:
            return np.empty(0, dtype=np.float32)
        if self._flushed:
            raise RuntimeError("cannot process audio after the resampler has been finalized; call reset first")

        combined = np.concatenate((self._history, chunk))
        next_input_samples = self._input_samples + chunk.size
        stable_output_samples = max(
            0,
            self._ceil_div(next_input_samples * self._up - self._half_len, self._down),
        )
        output = self._render_outputs(
            combined,
            first_output=self._output_samples,
            output_count=stable_output_samples - self._output_samples,
            input_start=self._input_samples,
        )
        if self._history_samples:
            self._history = combined[-self._history_samples :].copy()
        self._input_samples = next_input_samples
        self._output_samples = stable_output_samples
        return output

    def _flush(self) -> np.ndarray:
        if self._flushed:
            return np.empty(0, dtype=np.float32)

        total_output_samples = self._ceil_div(self._input_samples * self._up, self._down)
        output_count = total_output_samples - self._output_samples
        if output_count:
            last_output = total_output_samples - 1
            last_source_index = (last_output * self._down + self._half_len) // self._up
            right_padding = max(0, last_source_index - self._input_samples + 1)
            combined = np.concatenate((self._history, np.zeros(right_padding, dtype=np.float32)))
            output = self._render_outputs(
                combined,
                first_output=self._output_samples,
                output_count=output_count,
                input_start=self._input_samples,
            )
        else:
            output = np.empty(0, dtype=np.float32)
        self._output_samples = total_output_samples
        self._flushed = True
        return output

    def process(self, audio: np.ndarray, *, final: bool = False) -> np.ndarray:
        chunk = np.asarray(audio, dtype=np.float32)
        if chunk.ndim != 1:
            raise ValueError(f"Streaming audio resampling only supports mono audio, got shape {chunk.shape}")
        chunk = np.ascontiguousarray(chunk, dtype=np.float32)
        output = self._push(chunk)
        if not final:
            return output
        tail = self._flush()
        if not output.size:
            return tail
        if not tail.size:
            return output
        return np.concatenate((output, tail))

    def reset(self) -> None:
        self._history = np.zeros(self._history_samples, dtype=np.float32)
        self._input_samples = 0
        self._output_samples = 0
        self._flushed = False


@dataclass(frozen=True)
class Workload:
    name: str
    source_rate: int
    target_rate: int
    duration_s: float
    chunk_ms: float
    inner_iters: int = 1


WORKLOADS: tuple[Workload, ...] = (
    Workload("24k -> 8k 20 ms chunk", 24000, 8000, 0.02, 20.0, inner_iters=10),
    Workload("24k -> 16k 20 ms chunk", 24000, 16000, 0.02, 20.0, inner_iters=10),
    Workload("16k -> 24k 20 ms chunk", 16000, 24000, 0.02, 20.0, inner_iters=10),
    Workload("48k -> 16k 20 ms chunk", 48000, 16000, 0.02, 20.0, inner_iters=10),
    Workload("16k -> 48k 20 ms chunk", 16000, 48000, 0.02, 20.0, inner_iters=10),
    Workload("44.1k -> 48k 20 ms chunk", 44100, 48000, 0.02, 20.0, inner_iters=10),
    Workload("48k -> 44.1k 20 ms chunk", 48000, 44100, 0.02, 20.0, inner_iters=10),
    Workload("24k -> 24k 20 ms chunk", 24000, 24000, 0.02, 20.0, inner_iters=10),
    Workload("24k -> 8k 1.0 s (20 ms chunks)", 24000, 8000, 1.0, 20.0, inner_iters=1),
    Workload("48k -> 16k 1.0 s (20 ms chunks)", 48000, 16000, 1.0, 20.0, inner_iters=1),
    Workload("24k -> 16k 1.0 s (20 ms chunks)", 24000, 16000, 1.0, 20.0, inner_iters=1),
    Workload("44.1k -> 48k 1.0 s (20 ms chunks)", 44100, 48000, 1.0, 20.0, inner_iters=1),
    Workload("48k -> 44.1k 1.0 s (20 ms chunks)", 48000, 44100, 1.0, 20.0, inner_iters=1),
    Workload("16k -> 48k 1.0 s (20 ms chunks)", 16000, 48000, 1.0, 20.0, inner_iters=1),
    Workload("16k -> 48k 5.0 s (20 ms chunks)", 16000, 48000, 5.0, 20.0, inner_iters=1),
    Workload("44.1k -> 48k 0.25 s large chunk (>=48*up)", 44100, 48000, 0.25, 250.0, inner_iters=1),
    Workload("48k -> 44.1k 0.25 s large chunk (>=48*up)", 48000, 44100, 0.25, 250.0, inner_iters=1),
)


def _build_chunks(workload: Workload, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    num_chunks = max(1, round(workload.duration_s * 1000.0 / workload.chunk_ms))
    samples_per_chunk = max(1, round(workload.source_rate * workload.chunk_ms / 1000.0))
    return [rng.standard_normal(samples_per_chunk).astype(np.float32) for _ in range(num_chunks)]


def _run_stream(
    cls: type[_BaselineStreamingAudioResampler] | type[StreamingAudioResampler],
    source_rate: int,
    target_rate: int,
    chunks: list[np.ndarray],
) -> np.ndarray:
    resampler = cls(source_rate, target_rate)
    empty: np.ndarray = np.empty(0, dtype=np.float32)
    pieces = [resampler.process(chunk, final=False) for chunk in chunks]
    pieces.append(resampler.process(empty, final=True))
    return np.concatenate(pieces)


def _measure_peak_heap_mb(
    cls: type[_BaselineStreamingAudioResampler] | type[StreamingAudioResampler],
    source_rate: int,
    target_rate: int,
    chunks: list[np.ndarray],
    mem_rounds: int,
) -> list[float]:
    peaks_mb: list[float] = []
    empty: np.ndarray = np.empty(0, dtype=np.float32)
    for _ in range(mem_rounds):
        resampler = cls(source_rate, target_rate)
        gc.collect()
        tracemalloc.start()
        for chunk in chunks:
            resampler.process(chunk, final=False)
        resampler.process(empty, final=True)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks_mb.append(peak_bytes / 1e6)
    return peaks_mb


def _time_stream_us(
    cls: type[_BaselineStreamingAudioResampler] | type[StreamingAudioResampler],
    source_rate: int,
    target_rate: int,
    chunks: list[np.ndarray],
    iters: int,
) -> float:
    empty: np.ndarray = np.empty(0, dtype=np.float32)
    elapsed_s = 0.0
    for _ in range(iters):
        resampler = cls(source_rate, target_rate)
        t0 = time.perf_counter()
        for chunk in chunks:
            resampler.process(chunk, final=False)
        resampler.process(empty, final=True)
        elapsed_s += time.perf_counter() - t0
    return (elapsed_s * 1e6) / iters


def benchmark_workload(
    workload: Workload,
    *,
    seed: int,
    warmups: int,
    rounds: int,
    mem_rounds: int,
) -> dict[str, Any]:
    chunks = _build_chunks(workload, seed)

    # Warmup both paths.
    for _ in range(warmups):
        _run_stream(_BaselineStreamingAudioResampler, workload.source_rate, workload.target_rate, chunks)
        _run_stream(StreamingAudioResampler, workload.source_rate, workload.target_rate, chunks)

    # Numerical equivalence & chunk-boundary invariance check.
    base_out = _run_stream(_BaselineStreamingAudioResampler, workload.source_rate, workload.target_rate, chunks)
    opt_out = _run_stream(StreamingAudioResampler, workload.source_rate, workload.target_rate, chunks)
    abs_err = np.abs(base_out.astype(np.float64) - opt_out.astype(np.float64))
    max_abs_diff = float(np.max(abs_err)) if abs_err.size else 0.0
    denom = np.maximum(np.abs(base_out.astype(np.float64)), 1e-12)
    max_rel_diff = float(np.max(abs_err / denom)) if abs_err.size else 0.0
    exact_match = bool(np.array_equal(base_out, opt_out))
    allclose_atol_2e6 = bool(np.allclose(opt_out, base_out, atol=2e-6, rtol=0.0))

    opt_single = StreamingAudioResampler(workload.source_rate, workload.target_rate).process(
        np.concatenate(chunks),
        final=True,
    )
    chunk_boundary_bit_exact = bool(np.array_equal(opt_out, opt_single))

    # Isolated tracemalloc peak heap measurements.
    base_peaks = _measure_peak_heap_mb(
        _BaselineStreamingAudioResampler,
        workload.source_rate,
        workload.target_rate,
        chunks,
        mem_rounds,
    )
    opt_peaks = _measure_peak_heap_mb(
        StreamingAudioResampler,
        workload.source_rate,
        workload.target_rate,
        chunks,
        mem_rounds,
    )

    # Alternating A/B timed rounds (timing process() only, excluding one-time __init__ filter design).
    base_us: list[float] = []
    opt_us: list[float] = []
    iters = workload.inner_iters
    for round_idx in range(rounds):
        if round_idx % 2 == 0:
            base_us.append(
                _time_stream_us(
                    _BaselineStreamingAudioResampler, workload.source_rate, workload.target_rate, chunks, iters
                )
            )
            opt_us.append(
                _time_stream_us(StreamingAudioResampler, workload.source_rate, workload.target_rate, chunks, iters)
            )
        else:
            opt_us.append(
                _time_stream_us(StreamingAudioResampler, workload.source_rate, workload.target_rate, chunks, iters)
            )
            base_us.append(
                _time_stream_us(
                    _BaselineStreamingAudioResampler, workload.source_rate, workload.target_rate, chunks, iters
                )
            )

    base_med = statistics.median(base_us)
    opt_med = statistics.median(opt_us)
    base_peak_med = statistics.median(base_peaks)
    opt_peak_med = statistics.median(opt_peaks)

    return {
        "name": workload.name,
        "source_rate": workload.source_rate,
        "target_rate": workload.target_rate,
        "duration_s": workload.duration_s,
        "chunk_ms": workload.chunk_ms,
        "num_chunks": len(chunks),
        "inner_iters": iters,
        "total_input_samples": sum(c.size for c in chunks),
        "total_output_samples": int(opt_out.size),
        "baseline_us_per_round": [round(v, 3) for v in base_us],
        "optimized_us_per_round": [round(v, 3) for v in opt_us],
        "baseline_median_us": round(base_med, 3),
        "baseline_mean_us": round(statistics.mean(base_us), 3),
        "baseline_stdev_us": round(statistics.stdev(base_us) if len(base_us) > 1 else 0.0, 3),
        "baseline_min_us": round(min(base_us), 3),
        "baseline_max_us": round(max(base_us), 3),
        "optimized_median_us": round(opt_med, 3),
        "optimized_mean_us": round(statistics.mean(opt_us), 3),
        "optimized_stdev_us": round(statistics.stdev(opt_us) if len(opt_us) > 1 else 0.0, 3),
        "optimized_min_us": round(min(opt_us), 3),
        "optimized_max_us": round(max(opt_us), 3),
        "speedup": round(base_med / opt_med, 3) if opt_med > 0 else 0.0,
        "baseline_peak_heap_mb_per_round": [round(v, 5) for v in base_peaks],
        "optimized_peak_heap_mb_per_round": [round(v, 5) for v in opt_peaks],
        "baseline_peak_heap_mb": round(base_peak_med, 5),
        "optimized_peak_heap_mb": round(opt_peak_med, 5),
        "heap_reduction_ratio": round(base_peak_med / opt_peak_med, 2) if opt_peak_med > 0 else None,
        "max_abs_diff": float(f"{max_abs_diff:.3e}"),
        "max_rel_diff": float(f"{max_rel_diff:.3e}"),
        "exact_match": exact_match,
        "allclose_atol_2e6": allclose_atol_2e6,
        "chunk_boundary_bit_exact": chunk_boundary_bit_exact,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Alternating A/B CPU benchmark for StreamingAudioResampler.")
    parser.add_argument("--warmups", type=int, default=1, help="Warmup runs per workload (default: 1)")
    parser.add_argument("--rounds", type=int, default=9, help="Alternating A/B measured rounds (default: 9)")
    parser.add_argument(
        "--mem-rounds",
        type=int,
        default=3,
        help="Isolated tracemalloc peak heap passes per workload (default: 3)",
    )
    parser.add_argument("--seed", type=int, default=42, help="NumPy RNG seed (default: 42)")
    parser.add_argument("--output", type=str, default="", help="Optional path to write full JSON results")
    args = parser.parse_args()
    if args.warmups < 0 or args.rounds < 1 or args.mem_rounds < 1:
        parser.error("--warmups must be >= 0, and --rounds / --mem-rounds must be >= 1")
    return args


def main() -> None:
    args = parse_args()
    results = [
        benchmark_workload(
            w,
            seed=args.seed + idx,
            warmups=args.warmups,
            rounds=args.rounds,
            mem_rounds=args.mem_rounds,
        )
        for idx, w in enumerate(WORKLOADS)
    ]

    payload: dict[str, Any] = {
        "benchmark": "StreamingAudioResampler alternating A/B",
        "base_sha": BASE_SHA,
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "os_arch": f"{platform.system()}-{platform.machine()}",
            "device": "cpu",
            "omp_num_threads": "1",
            "openblas_num_threads": "1",
        },
        "protocol": {
            "warmups": args.warmups,
            "rounds": args.rounds,
            "mem_rounds": args.mem_rounds,
            "seed": args.seed,
            "order": "alternating_base_head_per_round",
        },
        "reproducer_command": (
            "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=. "
            "python benchmarks/utils/bench_audio_resample.py "
            "--rounds 9 --output benchmarks/utils/audio_resample_baseline_vs_optimized.json"
        ),
        "workloads": results,
    }

    print(
        f"StreamingAudioResampler A/B ({platform.python_version()}, NumPy {np.__version__}, "
        f"{platform.system()}-{platform.machine()}, {args.rounds} alternating rounds)"
    )
    print(
        f"{'Workload':44s} | {'Base med±sd (us)':>18s} | {'Opt med±sd (us)':>18s} | "
        f"{'Speedup':>7s} | {'Base Heap':>9s} | {'Opt Heap':>9s} | {'MaxAbsErr':>9s}"
    )
    print("-" * 129)
    for r in results:
        print(
            f"{r['name']:44s} | "
            f"{r['baseline_median_us']:8.1f}±{r['baseline_stdev_us']:6.1f}   | "
            f"{r['optimized_median_us']:8.1f}±{r['optimized_stdev_us']:6.1f}   | "
            f"{r['speedup']:6.2f}x | "
            f"{r['baseline_peak_heap_mb']:7.4f}MB | "
            f"{r['optimized_peak_heap_mb']:7.4f}MB | "
            f"{r['max_abs_diff']:9.2e}"
        )

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON results to {args.output}")


if __name__ == "__main__":
    main()

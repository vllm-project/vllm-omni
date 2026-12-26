# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A/B benchmark for parallel AAC encoding in MP4 response muxing.

Run from the repository root:

    python tests/diffusion/utils/bench_mux_parallel_audio.py --reps 3

The script forces the production direct-planar path by passing the same kind of
frame converter the serving layer builds, asserts that the legacy fallback is
not taken, and reports serial vs parallel time for the whole
``_encode_video_bytes`` stage and for the muxer alone. It also checks that the
MP4 bytes and the decoded audio/video match between the serial and parallel
paths, and that the three mux modes agree on randomized inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import statistics
import time
from pathlib import Path

import av
import numpy as np

from vllm_omni.diffusion.utils import media_utils
from vllm_omni.diffusion.utils.media_utils import mux_av_video_audio_bytes
from vllm_omni.entrypoints.openai import video_api_utils
from vllm_omni.entrypoints.openai.video_api_utils import _encode_video_bytes, _PlanarFrameConverter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=3, help="measured runs after one warmup")
    parser.add_argument("--durations", type=int, nargs="+", default=[5, 10, 15])
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--audio-rate", type=int, default=32000)
    parser.add_argument("--workers", type=int, default=8, help="frame converter workers")
    parser.add_argument("--x264-threads", type=int, default=None)
    parser.add_argument("--parity-trials", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("/tmp/vllm-omni-mux-bench"))
    args = parser.parse_args()
    if args.reps < 2:
        parser.error("--reps must be at least 2 so a standard deviation exists")
    return args


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    video_codec_options = {} if args.x264_threads is None else {"threads": str(args.x264_threads)}
    converter = _PlanarFrameConverter(max_workers=args.workers)
    rows = []
    try:
        for duration in args.durations:
            frames = np.random.default_rng(duration).integers(
                0, 256, size=(duration * args.fps, args.height, args.width, 3), dtype=np.uint8
            )
            audio = _audio(duration, args.audio_rate)

            fallback = video_api_utils._direct_planar_fallback_reason(
                list(frames), frames.shape[1:], frames.dtype, allow_strided_rgb_planes=True
            )
            if fallback is not None:
                raise RuntimeError(f"direct-planar path not selected: {fallback}")

            stage = _stage_ab(frames, audio, args, converter, video_codec_options)
            mux = _mux_ab(frames, audio, args)
            serial_p50, serial_max = stage["serial_p50"], stage["serial_max"]
            parallel_p50, parallel_max = stage["parallel_p50"], stage["parallel_max"]
            serial_bytes, parallel_bytes = stage["serial_bytes"], stage["parallel_bytes"]
            serial_mux, parallel_mux = mux["serial_p50"], mux["parallel_p50"]

            serial_info = _decode(serial_bytes)
            parallel_info = _decode(parallel_bytes)
            (args.output / f"serial_{duration}s.mp4").write_bytes(serial_bytes)
            (args.output / f"parallel_{duration}s.mp4").write_bytes(parallel_bytes)

            row = {
                "duration_s": duration,
                "stage_serial_p50_ms": round(serial_p50, 1),
                "stage_serial_max_ms": round(serial_max, 1),
                "stage_parallel_p50_ms": round(parallel_p50, 1),
                "stage_parallel_max_ms": round(parallel_max, 1),
                "stage_saved_pct": round(100 * (serial_p50 - parallel_p50) / serial_p50, 1),
                "stage_serial_stdev_ms": round(statistics.stdev(stage["serial_ms"]), 1),
                "stage_parallel_stdev_ms": round(statistics.stdev(stage["parallel_ms"]), 1),
                "stage_paired_saved_ms": round(statistics.median(stage["paired_saved_ms"]), 1),
                "mux_serial_p50_ms": round(serial_mux, 1),
                "mux_parallel_p50_ms": round(parallel_mux, 1),
                "mux_saved_pct": round(100 * (serial_mux - parallel_mux) / serial_mux, 1),
                "mp4_bytes": len(parallel_bytes),
                "mp4_md5": hashlib.md5(parallel_bytes).hexdigest(),
                "byte_identical": serial_bytes == parallel_bytes,
                "decode_parity": serial_info == parallel_info,
                "streams": parallel_info[0],
                "decoded_frames": parallel_info[1],
                "decoded_audio_samples": parallel_info[2],
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    finally:
        converter.shutdown()

    trials, mismatches = _parity_trials(args.parity_trials)
    summary = {
        "reps": args.reps,
        "width": args.width,
        "height": args.height,
        "fps": args.fps,
        "audio_rate": args.audio_rate,
        "x264_threads": args.x264_threads,
        "workers": args.workers,
        "parity_trials": trials,
        "parity_mismatches": mismatches,
        "rows": rows,
    }
    (args.output / "results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def _audio(duration: int, rate: int) -> np.ndarray:
    time_axis = np.arange(duration * rate, dtype=np.float32) / rate
    return np.stack([0.2 * np.sin(2 * np.pi * 220 * time_axis), 0.2 * np.sin(2 * np.pi * 330 * time_axis)])


def _run_stage(frames, audio, args, converter, options, *, parallel: bool) -> bytes:
    original = media_utils.mux_av_video_audio_bytes

    def forced(*call_args, **call_kwargs):
        call_kwargs["parallel_audio"] = parallel
        return original(*call_args, **call_kwargs)

    try:
        media_utils.mux_av_video_audio_bytes = forced
        return _encode_video_bytes(
            frames, fps=args.fps, audio=audio, frame_converter=converter, video_codec_options=options
        )
    finally:
        media_utils.mux_av_video_audio_bytes = original


def _stage_ab(frames, audio, args, converter, options) -> dict:
    for parallel in (False, True):
        _run_stage(frames, audio, args, converter, options, parallel=parallel)
    times: dict[bool, list[float]] = {False: [], True: []}
    results: dict[bool, bytes] = {}
    paired: list[float] = []
    for rep in range(args.reps):
        round_times = {}
        for parallel in (False, True) if rep % 2 == 0 else (True, False):
            start = time.perf_counter()
            results[parallel] = _run_stage(frames, audio, args, converter, options, parallel=parallel)
            round_times[parallel] = (time.perf_counter() - start) * 1000
            times[parallel].append(round_times[parallel])
        paired.append(round_times[False] - round_times[True])
    return {
        "serial_p50": statistics.median(times[False]),
        "serial_max": max(times[False]),
        "parallel_p50": statistics.median(times[True]),
        "parallel_max": max(times[True]),
        "paired_saved_ms": paired,
        "serial_ms": times[False],
        "parallel_ms": times[True],
        "serial_bytes": results[False],
        "parallel_bytes": results[True],
    }


def _run_mux(frames, audio, args, *, parallel: bool) -> None:
    mux_av_video_audio_bytes(
        (av.VideoFrame.from_ndarray(frame, format="rgb24") for frame in frames),
        width=args.width,
        height=args.height,
        fps=args.fps,
        audio_waveform=audio,
        audio_sample_rate=args.audio_rate,
        parallel_audio=parallel,
    )


def _mux_ab(frames, audio, args) -> dict:
    for parallel in (False, True):
        _run_mux(frames, audio, args, parallel=parallel)
    times: dict[bool, list[float]] = {False: [], True: []}
    for rep in range(args.reps):
        for parallel in (False, True) if rep % 2 == 0 else (True, False):
            start = time.perf_counter()
            _run_mux(frames, audio, args, parallel=parallel)
            times[parallel].append((time.perf_counter() - start) * 1000)
    return {
        "serial_p50": statistics.median(times[False]),
        "parallel_p50": statistics.median(times[True]),
    }


def _parity_trials(trials: int) -> tuple[int, int]:
    rng = np.random.default_rng(0)
    mismatches = 0
    for _ in range(trials):
        count = int(rng.integers(6, 40))
        width = int(rng.integers(8, 31)) * 2
        height = int(rng.integers(8, 31)) * 2
        frames = rng.integers(0, 256, size=(count, height, width, 3), dtype=np.uint8)
        audio = rng.standard_normal((2, int(rng.integers(800, 20000)))).astype(np.float32) * 0.05
        options = {
            "width": width,
            "height": height,
            "fps": int(rng.integers(8, 31)),
            "audio_waveform": audio,
            "audio_sample_rate": int(rng.choice([16000, 24000, 32000, 44100])),
            "video_codec_options": {"threads": "1", "mbtree": "0"},
        }
        digests = {
            hashlib.md5(
                mux_av_video_audio_bytes(
                    (av.VideoFrame.from_ndarray(frame, format="rgb24") for frame in frames), **options, **extra
                )
            ).hexdigest()
            for extra in ({}, {"encode_audio_first": True}, {"parallel_audio": True})
        }
        mismatches += len(digests) != 1
    return trials, mismatches


def _decode(data: bytes) -> tuple[list[str], int, int, str, str]:
    digest = hashlib.sha256()
    frames = 0
    with av.open(io.BytesIO(data)) as container:
        streams = [stream.type for stream in container.streams]
        for frame in container.decode(video=0):
            digest.update(frame.to_ndarray(format="rgb24").tobytes())
            frames += 1
    with av.open(io.BytesIO(data)) as container:
        audio = np.concatenate([frame.to_ndarray() for frame in container.decode(audio=0)], axis=1)
    return streams, frames, audio.shape[1], hashlib.sha256(audio.tobytes()).hexdigest(), digest.hexdigest()


if __name__ == "__main__":
    main()

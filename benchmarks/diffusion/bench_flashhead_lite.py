# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Time received and playable 960 ms avatar chunks using a local AsyncOmni engine."""

import argparse
import asyncio
import io
import json
import time
from pathlib import Path

import av
import numpy as np
from PIL import Image
from vllm.multimodal.media.audio import load_audio

from vllm_omni.diffusion.models.flashhead.conditioning import CHUNK_FRAMES, CHUNK_SAMPLES, FPS, SAMPLE_RATE
from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

_CHUNK_MS = 1000 * CHUNK_FRAMES / FPS


def _play(video: np.ndarray, audio: np.ndarray) -> None:
    data = mux_video_audio_bytes(video, audio, fps=FPS, audio_sample_rate=SAMPLE_RATE)
    with av.open(io.BytesIO(data)) as container:
        frames = samples = 0
        for frame in container.decode():
            if isinstance(frame, av.VideoFrame):
                frames += 1
            elif isinstance(frame, av.AudioFrame):
                samples += frame.samples
    if frames != CHUNK_FRAMES or samples < CHUNK_SAMPLES:
        raise RuntimeError(f"Incomplete MP4 chunk with {frames} frames and {samples} audio samples")


async def _stream(
    engine: AsyncOmni, image: Image.Image, wave: np.ndarray, run_id: str, row: int, stagger_ms: int
) -> list[tuple[float, float]]:
    audio = np.roll(wave, row * 3175)
    prompt = {"prompt": "", "multi_modal_data": {"image": image.copy(), "audio": (audio, SAMPLE_RATE)}}
    params = OmniDiffusionSamplingParams(seed=42 + row)
    await asyncio.sleep(stagger_ms * row / 1000)
    start = time.monotonic()
    times = []
    async for out in engine.generate(prompt, params, request_id=f"{run_id}-{row}"):
        if not out.images:
            continue
        received = time.monotonic()
        samples = out.multimodal_output["audio"]
        offset = len(times) * CHUNK_SAMPLES
        np.testing.assert_array_equal(samples[:, 0], audio[offset : offset + CHUNK_SAMPLES])
        await asyncio.to_thread(_play, out.images[0], samples)
        times.append(((received - start) * 1000, (time.monotonic() - start) * 1000))
    if len(times) * CHUNK_SAMPLES != len(audio):
        raise RuntimeError(f"Incomplete stream with {len(times)} chunks")
    return times


def _summarize(times: np.ndarray) -> dict:
    result = {}
    for label, timeline in zip(("received", "playable"), times.transpose(2, 0, 1), strict=True):
        intervals = np.diff(timeline, axis=1)
        result[label] = {
            "first_ms_p95": float(np.percentile(timeline[:, 0], 95)),
            "interval_ms_p95": float(np.percentile(intervals, 95)),
            "late_intervals": int((intervals > _CHUNK_MS).sum()),
            "intervals": intervals.size,
        }
    ready = times[:, :, 1]
    deadlines = ready[:, :1] + np.arange(ready.shape[1]) * _CHUNK_MS
    delay = (ready - deadlines).max(axis=1)
    result["simulated_playback"] = [
        {
            "initial_delay_ms": ms,
            "first_ms_p95": float(np.percentile(ready[:, 0], 95) + ms),
            "streams_with_gaps": int((delay > ms).sum()),
            "streams": len(ready),
            "total_gap_ms": float(np.maximum(delay - ms, 0).sum()),
        }
        for ms in (0, 50, 100, 200)
    ]
    return result


async def run(engine: AsyncOmni, args: argparse.Namespace) -> None:
    with Image.open(args.image) as source:
        portrait = source.convert("RGB")
    wave, _ = load_audio(str(args.audio), sr=SAMPLE_RATE, mono=True)
    if not len(wave):
        raise ValueError("Supply a nonempty audio clip")
    audio = np.resize(wave, args.chunks * CHUNK_SAMPLES)
    await _stream(engine, portrait, audio[: 2 * CHUNK_SAMPLES], "warmup", 0, 0)
    for count in args.concurrency:
        samples = []
        for i in range(args.rounds):
            group = [_stream(engine, portrait, audio, f"n{count}-run{i}", j, args.stagger_ms) for j in range(count)]
            samples.extend(await asyncio.gather(*group))
        print(
            json.dumps(
                {
                    "concurrency": count,
                    "stagger_ms": args.stagger_ms,
                    "summary": _summarize(np.asarray(samples)),
                    "receive_playable_pairs_ms": samples,
                }
            ),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--wav2vec2-path", required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True, help="Repeated or trimmed to --chunks full chunks")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--stagger-ms", type=int, default=0)
    parser.add_argument("--chunks", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--ulysses-degree", type=int, default=1)
    args = parser.parse_args()
    if args.chunks < 2 or args.rounds < 1 or min(args.concurrency) < 1 or args.stagger_ms < 0:
        parser.error("Use >=2 chunks, positive rounds and concurrency, and nonnegative stagger")
    engine = AsyncOmni(
        model=args.model,
        model_config={"wav2vec2_path": args.wav2vec2_path},
        parallel_config={"ulysses_degree": args.ulysses_degree},
        dtype="bfloat16",
        enforce_eager=True,
        step_execution=True,
        diffusion_streaming_output=True,
        max_num_seqs=max(args.concurrency),
    )
    try:
        asyncio.run(run(engine, args))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()

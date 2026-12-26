# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Time one Vidu S3 Pro TP4 offline engine using the official inputs.

See recipes/GensPI/Vidu-S3-RTX-5090.md for checkpoint layout and commands.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import statistics
import time
from pathlib import Path

OUTPUT_SIZES = {"avatar": (768, 1376), "editing": (832, 1248)}


def inputs(assets: Path, task: str) -> tuple[str, dict]:
    if task == "avatar":
        prompt = assets / "avatar_example_prompt.json"
        media = {
            "image_path": str(assets / "avatar_example_image.png"),
            "audio_path": str(assets / "avatar_example_audio.wav"),
        }
    else:
        prompt = assets / "editing_example_prompt.txt"
        media = {
            "video_path": str(assets / "editing_example_source.mp4"),
            "reference_image_paths": [
                str(assets / "editing_example_subject.webp"),
                str(assets / "editing_example_background.png"),
            ],
        }
    return prompt.read_text(encoding="utf-8"), {"backbone_resolution": "512", **media}


def validate_clip(clip: bytes, task: str, frames: int) -> None:
    """Check complete video and audio tracks outside the timed generation loop."""
    import av

    with av.open(io.BytesIO(clip)) as container:
        if len(container.streams.video) != 1 or len(container.streams.audio) != int(task == "avatar"):
            raise ValueError(f"Unexpected video or audio track count for {task}")
        video = container.streams.video[0]
        video.codec_context.thread_count = 1
        if video.average_rate != 24:
            raise ValueError(f"Expected 24 fps, received {video.average_rate}")
        expected = OUTPUT_SIZES[task]
        count = 0
        for frame in container.decode(video=0):
            actual = frame.width, frame.height
            if actual != expected:
                raise ValueError(f"Expected {task} resolution {expected}, decoded {actual} at frame {count}")
            if frame.pts is None or frame.pts * frame.time_base * 24 != count:
                raise ValueError(f"Unexpected video timestamp at frame {count}")
            count += 1
        if count != frames:
            raise ValueError(f"Expected {frames} frames, decoded {count}")
    if task == "avatar":
        with av.open(io.BytesIO(clip)) as container:
            audio = container.streams.audio[0]
            if audio.codec_context.sample_rate != 48_000:
                raise ValueError("Expected 48 kHz Avatar audio")
            samples = 0
            for chunk in container.decode(audio=0):
                if chunk.pts is None or chunk.pts * chunk.time_base * 48_000 != samples:
                    raise ValueError(f"Unexpected audio timestamp at sample {samples}")
                samples += chunk.samples
            if abs(samples - 2_000 * frames) >= 2_000:
                raise ValueError("Avatar audio and video durations differ by at least one frame")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Vidu S3 snapshot")
    parser.add_argument("--assets", type=Path, required=True, help="Official Vidu S3 assets directory")
    parser.add_argument("--task", choices=["avatar", "editing"], required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--pro-tp4-32gb", action="store_true")
    parser.add_argument("--output", type=Path, help="Save the last MP4 after timing")
    args = parser.parse_args()
    lengths = (49, 241) if args.task == "avatar" else (48, 240)
    if args.frames not in lengths:
        parser.error(f"Use one of {lengths} for the {args.task} benchmark")
    if args.output and args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    prompt, extra = inputs(args.assets.resolve(), args.task)
    warmups, repeats = (1, 3) if args.frames == lengths[0] else (2, 4)
    config: dict[str, str | bool] = {"model_variant": f"{args.task}-pro"}
    if args.pro_tp4_32gb:
        config["pro_tp4_32gb"] = True
    elapsed = []
    clips = []
    start = time.perf_counter()
    omni = Omni(model=args.model, model_config=config, tensor_parallel_size=4, task_type=args.task, enforce_eager=True)
    init = time.perf_counter() - start
    try:
        for _ in range(warmups + repeats):
            sp = OmniDiffusionSamplingParams(seed=42)
            sp.extra_args = extra.copy()
            sp.num_frames = args.frames
            start = time.perf_counter()
            result = omni.generate(prompt, sp, use_tqdm=False)
            elapsed.append(time.perf_counter() - start)
            clips.append(bytes(result[0].images[0]))
            del result
    finally:
        omni.close()

    for clip in clips:
        validate_clip(clip, args.task, args.frames)
    if args.output:
        with args.output.open("xb") as f:
            f.write(clips[-1])
    timed = elapsed[warmups:]
    print(
        json.dumps(
            {
                "model_config": config,
                "frames": args.frames,
                "init_s": init,
                "warmup_s": elapsed[:warmups],
                "timed_s": timed,
                "mean_s": statistics.mean(timed),
                "median_s": statistics.median(timed),
                "width_height": OUTPUT_SIZES[args.task],
                "mp4_sha256": [hashlib.sha256(clip).hexdigest() for clip in clips],
            }
        )
    )


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepare one frozen MAGI-2 workload for comparing serial and parallel reference encoders.

Use the assets described in the MAGI-2 B300 guide.
https://github.com/vllm-project/vllm-omni/blob/main/recipes/SandAI/MAGI-2/MAGI-2-B300.md

Paths in cases.json and manifest.json are relative to the output directory.
Reuse this directory for all runs so FFmpeg version differences cannot change the inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path

_SOURCES = ("sample_000.txt", "sample_000.jpeg", "sample_001.jpeg", "motion.mp4", "tones.wav")
_PROMPTS = {
    "mixed": (
        "Use the visual style of ref_1, the movement and soundtrack of ref_2, and the separate sound of ref_3. "
        "A small light travels across the scene."
    ),
    "pair": (
        "Blend the environment of ref_1 with the palette of ref_2. "
        "A light moves slowly across the foreground. Soft footsteps and ambient wind."
    ),
    "images": "Frame ref_1 and ref_2 against the sky of ref_3. Follow the colors of ref_4. Soft wind in the distance.",
    "videos": "A bright shape moves as in ref_1, turns like ref_2 and fades into ref_3. A low hum.",
    "audios": "Lights pulse in three stages, first to ref_1, then to ref_2, then to ref_3. Fixed camera.",
    "reordered": (
        "Play ref_1 as ref_2 moves over ref_3. Follow the motion of ref_4, add ref_5, "
        "then blend the movement and soundtrack of ref_6 with the colors of ref_7."
    ),
    "long": "Repeat the motion from the end of ref_1, keeping the background still. A gentle chime.",
}


def _fixtures(ffmpeg: str, directory: Path) -> None:
    def generate(filename: str, source: str, *options: str) -> None:
        subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-n",
                "-filter_threads",
                "1",
                "-f",
                "lavfi",
                "-i",
                source,
                *options,
                "-map_metadata",
                "-1",
                str(directory / filename),
            ],
            check=True,
        )

    generate("grid.png", "testsrc=size=640x384", "-frames:v", "1", "-threads:v", "1")
    generate("bars.png", "smptebars=size=288x496", "-frames:v", "1", "-threads:v", "1")
    video = ("-c:v", "libx264", "-threads:v", "1", "-pix_fmt", "yuv420p")
    generate("wide.mp4", "testsrc2=size=672x416:rate=24:duration=4,hue=h=120", *video)
    generate("tall.mp4", "testsrc=size=416x704:rate=30:duration=5", *video)
    generate("long.mp4", "testsrc2=size=896x512:rate=25:duration=12", *video)
    for name, left, right, rate, seconds in (("pulse", 220, 330, 48000, 4), ("high", 990, 1100, 44100, 2)):
        generate(
            f"{name}.wav",
            f"aevalsrc=0.08*sin(2*PI*{left}*t)|0.08*sin(2*PI*{right}*t):s={rate}:d={seconds}",
            "-c:a",
            "pcm_s16le",
        )


def cases() -> list[dict]:
    """Return one request per case, with media indices local to each modality."""
    images = ["sample_000.jpeg", "sample_001.jpeg", "grid.png", "bars.png"]
    videos = ["motion.mp4", "wide.mp4", "tall.mp4"]
    audios = ["tones.wav", "pulse.wav", "high.wav"]

    def case(
        name: str,
        prompt: str,
        media: dict[str, list[str]],
        groups: list[dict] | None = None,
        *,
        first_frame: int | None = None,
        seconds: int = 3,
        parents: tuple[int, ...] = (),
    ) -> dict:
        paths = {kind: [f"assets/{file}" for file in files] for kind, files in media.items()}
        extra: dict[str, object] = {"aspect_ratio": "16:9"}
        if groups is not None:
            extra["reference_groups"] = groups
        if first_frame is not None:
            extra["first_frame"] = first_frame
        frames = 2 + 4 * math.ceil((25 * seconds - 2) / 4)
        return {
            "id": name,
            "seconds": seconds,
            "width": 1280,
            "height": 720,
            "seed": 42,
            "frames": frames,
            "samples_per_channel": 1024 * math.ceil(frames * 1764 / 1024),
            "decoder": "turbo",
            "prompt_file": f"assets/{prompt}.txt",
            "multi_modal_data": paths,
            "files": [file for files in paths.values() for file in files],
            "extra_params": extra,
            "expected_audio_parents": list(parents),
        }

    mixed = {"image": images[:1], "video": videos[:1], "audio": audios[:1]}
    track = {"video": 0, "audio": "track"}
    return [
        case("A07", "mixed", mixed, [{"image": 0}, track, {"audio": 0}], seconds=10, parents=(0, -1)),
        case(
            "A08",
            "mixed",
            {**mixed, "image": images[:2]},
            [{"image": 1}, track, {"audio": 0}],
            first_frame=0,
            seconds=10,
            parents=(0, -1),
        ),
        case("A17", "sample_000", {"image": images[:1]}, seconds=4),
        case("A18", "pair", {"image": images[:2]}, [{"image": 0}, {"image": 1}]),
        case("R01", "images", {"image": images}, [{"image": i} for i in (2, 0, 3, 1)]),
        case("R02", "videos", {"video": videos}, [{"video": i} for i in (2, 0, 1)]),
        case("R03", "audios", {"audio": audios}, [{"audio": i} for i in (1, 2, 0)], parents=(-1, -1, -1)),
        case(
            "R04",
            "reordered",
            {"image": images[:3], "video": videos, "audio": audios},
            [{"audio": 2}, {"video": 1, "audio": 1}, {"image": 2}, {"video": 2}, {"audio": 0}, track, {"image": 0}],
            first_frame=1,
            parents=(-1, 0, -1, 2),
        ),
        case("R05", "long", {"video": ["long.mp4"]}, [{"video": 0}]),
    ]


def prepare(assets: Path, out: Path, ffmpeg: str) -> None:
    """Copy the existing A-series assets and generate additional calibration media once."""
    for name in _SOURCES:
        if not (assets / name).is_file():
            raise FileNotFoundError(assets / name)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("Choose a new or empty output directory")
    version = subprocess.check_output([ffmpeg, "-version"], text=True).splitlines()[0]
    directory = out / "assets"
    directory.mkdir(parents=True)
    for name in _SOURCES:
        shutil.copyfile(assets / name, directory / name)
    for name, text in _PROMPTS.items():
        (directory / f"{name}.txt").write_text(text + "\n", encoding="utf-8")
    _fixtures(ffmpeg, directory)
    (out / "cases.json").write_text(json.dumps(cases(), indent=2) + "\n", encoding="utf-8")
    sha256 = {
        path.relative_to(out).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(out.rglob("*"))
        if path.is_file()
    }
    (out / "manifest.json").write_text(
        json.dumps({"ffmpeg": version, "sha256": sha256}, indent=2) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", default=os.getenv("FFMPEG", "ffmpeg"))
    args = parser.parse_args()
    prepare(args.assets, args.out, args.ffmpeg)


if __name__ == "__main__":
    main()

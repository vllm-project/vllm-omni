# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Produce an Avatar Pro benchmark result and validate the paired media."""

import argparse
import filecmp
import hashlib
import json
import os
import subprocess
from pathlib import Path
from statistics import median

RUNNER = Path(__file__).with_name("benchmark_pro.sh")
MEDIA = ("first-playable.mp4", "avatar.mp4")


def exact(left: Path, right: Path) -> bool:
    return all(filecmp.cmp(left / name, right / name, shallow=False) for name in MEDIA)


def hashes(directory: Path) -> dict[str, str]:
    result = {}
    for name in MEDIA:
        with (directory / name).open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def measure(
    path: Path, frames: int, resolution: str, flags: list[str], repeats: int, reference: Path | None
) -> None:
    media = path.resolve().parent / "media"
    run_env = {
        **os.environ,
        "VIDU_RUN_TIMEOUT": os.environ.get("VIDU_RUN_TIMEOUT", "230s"),
        "VIDU_REQUEST_TIMEOUT": os.environ.get("VIDU_REQUEST_TIMEOUT", "170"),
        "HCCL_DETERMINISTIC": "strict",
    }
    subprocess.run(
        ["bash", str(RUNNER), "official-full", str(media), str(repeats),
         "--frames", str(frames), "--resolution", resolution, *flags],
        env=run_env, check=True,
    )
    raw = json.loads((media / "results.json").read_text())
    requests = raw["requests"]
    if raw["num_frames"] != frames or raw["resolution_preset"] != resolution or len(requests) != repeats:
        raise ValueError("Incomplete media measurements")
    hot = requests[1:]
    expected = (576, 1024) if resolution == "384" else (768, 1376)
    media_hashes = {}
    for index, req in enumerate(requests, 1):
        streams = req["streams"]
        video = next(stream for stream in streams if stream["codec_type"] == "video")
        audio = next(stream for stream in streams if stream["codec_type"] == "audio")
        if (video["width"], video["height"]) != expected or video["avg_frame_rate"] != "24/1":
            raise ValueError(f"Unexpected output geometry for request {index}")
        if int(video["nb_read_frames"]) != frames or int(audio["sample_rate"]) != 48000:
            raise ValueError(f"Unexpected track metadata for request {index}")
        name = f"r{index:02}"
        media_hashes[name] = hashes(media / name)
    reference_hashes = hashes(reference) if reference else None
    path.write_text(json.dumps({
        "frames": frames,
        "resolution_preset": resolution,
        "request_count": len(requests),
        "media": str(media),
        "media_p95_ms": median(req["media_gap_p95_s"] for req in hot) * 1000,
        "e2e_s": median(req["e2e_s"] for req in hot),
        "first_playable_s": median(req["first_playable_s"] for req in hot),
        "rtf": median(req["rtf"] for req in hot),
        "media_sha256": media_hashes,
        "reference_sha256": reference_hashes,
        "check": {
            "repeatable": all(value == media_hashes["r02"] for value in media_hashes.values()),
            "reference": all(value == reference_hashes for value in media_hashes.values()) if reference else None,
            "realtime": all(req["e2e_s"] <= frames / 24 and req["media_gap_p95_s"] <= 0.5 for req in hot),
        },
    }, indent=2) + "\n")


def validate() -> None:
    run = Path(os.environ["INFERRSI_RESULT_PATH"]).resolve().parents[1]
    controls = sorted((run / "baseline").glob("trial-*/result.json"))
    candidates = sorted((run / "candidate").glob("trial-*/result.json"))
    if not controls or len(controls) != len(candidates):
        raise ValueError("Incomplete trial pair")
    refs = [json.loads(path.read_text()) for path in (*controls, *candidates)]
    reference = Path(refs[0]["media"]) / "r02"
    for row in refs:
        if (
            row["frames"] != refs[0]["frames"]
            or row["resolution_preset"] != refs[0]["resolution_preset"]
            or not exact(reference, Path(row["media"]) / "r02")
        ):
            raise ValueError(f"Paired media differs from the baseline: {row['media']}")
    print(f"All {len(refs)} trials match the reference media.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trial = commands.add_parser("trial")
    trial.add_argument("result", type=Path)
    trial.add_argument("--frames", type=int, choices=range(37, 722, 12), default=49)
    trial.add_argument("--resolution", choices=("384", "512"), default="512")
    trial.add_argument("--repeats", type=int, default=2)
    trial.add_argument("--reference", type=Path, help="Directory containing both frozen MP4s for this clip")
    commands.add_parser("validate")
    args, flags = parser.parse_known_args()
    if args.command == "validate":
        if flags:
            parser.error("validate takes no additional arguments")
        validate()
    else:
        if args.repeats < 2:
            parser.error("At least one cold and one hot request is required")
        if args.frames == 721 and args.resolution == "512" and args.reference is None:
            parser.error("--reference is required for the official 721-frame 768x1376 trial")
        measure(args.result, args.frames, args.resolution, flags, args.repeats, args.reference)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure and qualify a single-card Avatar variant for InferRSI."""

import argparse
import filecmp
import json
import os
import subprocess
import sys
from pathlib import Path

RUNNER = Path(__file__).with_name("benchmark_single_card.sh")
MEDIA_NAMES = ("first-playable.mp4", "avatar.mp4")
REALTIME = {
    "realtime-576": ["--dynamic-video-int8", "backbone", "--history-frames", "7",
                     "--pixel-upscale", "--pixel-filter", "bicubic", "--precompute-caption-kv",
                     "--dac-batch-size", "16", "--fast-conditioning-transfer"],
    "realtime-768": ["--dynamic-video-int8", "backbone", "--history-frames", "4",
                     "--pixel-upscale", "--precompute-caption-kv", "--backbone-steps", "2",
                     "--pack-history", "--reuse-sink-context", "--dac-batch-size", "16",
                     "--fast-conditioning-transfer"],
}


def exact_media(media: Path, reference: Path, count: int) -> bool:
    return all(
        filecmp.cmp(media / f"r{i:02d}" / name, reference / name, shallow=False)
        for i in range(1, count + 1)
        for name in MEDIA_NAMES
    )


def media_screen(reference: Path, output: Path, frames: int, audit: Path) -> bool:
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", PYTHONPATH=os.environ["VIDU_SYNCNET_DEPS"])
    env.pop("LD_LIBRARY_PATH", None)
    script = RUNNER.with_name("audit_avatar_media.py")
    raw = subprocess.check_output([
        sys.executable, str(script), "--source", os.environ["VIDU_SYNCNET_SOURCE"],
        "--weights", os.environ["VIDU_SYNCNET_WEIGHTS"], str(reference), str(output),
    ], env=env, text=True, timeout=95)
    audit.write_text(raw, encoding="utf-8")
    base, candidate = map(json.loads, raw.splitlines())
    src, out = base["clock"], candidate["clock"]
    ref_sync, sync = base["syncnet"], candidate["syncnet"]
    return (
        out["video"] == src["video"] and out["video"]["constant_24fps"]
        and out["video"]["packet_count"] == frames and out["audio"] == src["audio"]
        and out["audio"]["constant_aac_pts"] and abs(out["end_skew_ms"]) <= 1000 / 24
        and sync["face_detection_coverage"] >= 0.9 and sync["global"]["confidence"] >= 4
        and abs(sync["global"]["offset_ms"]) <= 80
        and abs(sync["global"]["offset_ms"] - ref_sync["global"]["offset_ms"]) <= 40
        and all(w["confidence"] >= 4 and abs(w["offset_ms"]) <= 80 for w in sync["windows"])
    )


def trial(args: argparse.Namespace) -> None:
    result = args.result.resolve()
    media = result.parent / "media"
    profile = "balanced" if args.profile in REALTIME else args.profile
    benchmark_env = dict(os.environ, VIDU_SINGLE_PROFILE=profile, VIDU_RUN_TIMEOUT=args.timeout)
    options = ["--refiner-bsnd"] if args.bsnd else []
    options.extend(REALTIME.get(args.profile, ()))
    if args.reuse_history:
        options.append("--reuse-history")
    if args.fc2:
        options.append("--refiner-predequant-fc2")
    if args.trim_final:
        options.append("--refiner-trim-final")
    if args.stage_timings:
        options.append("--stage-timings")
    subprocess.run(
        ["bash", str(RUNNER), args.case, str(media), "1", "--frames", str(args.frames),
         "--warmup-frames", "25", "--request-timeout", str(args.request_timeout),
         "--resolution", args.resolution, *options],
        env=benchmark_env, check=True,
    )
    record = json.loads((media / "results.json").read_text(encoding="utf-8"))
    requests = record["requests"]
    if record["num_frames"] != args.frames or record["ulysses_degree"] != 1 or len(requests) != 1:
        raise ValueError("Unexpected single-card benchmark result")
    row = requests[0]
    checks = {"exact": exact_media(media, args.reference, len(requests))}
    if args.quality_screen:
        checks["quality_screen"] = media_screen(
            args.reference / "avatar.mp4", media / "r01" / "avatar.mp4", args.frames,
            result.with_name("audio_lipsync.jsonl"),
        )
    result.write_text(json.dumps({
        "e2e_s": row["e2e_s"],
        "first_playable_s": row["first_playable_s"],
        "media_p95_ms": 1e3 * row["media_gap_p95_s"],
        "rtf": row["rtf"],
        "check": checks,
        "visual_review": "pending" if args.quality_screen else None,
        "media": str(media),
        "frames": args.frames,
        "case": args.case,
        "resolution": args.resolution,
        "request_count": len(requests),
    }, indent=2) + "\n", encoding="utf-8")


def validate(args: argparse.Namespace) -> None:
    root = Path(os.environ["INFERRSI_RESULT_PATH"]).resolve().parents[1]
    for side in ("baseline", "candidate"):
        records = sorted((root / side).glob("trial-*/result.json"))
        if not records:
            raise ValueError(f"No results for {side}")
        for path in records:
            record = json.loads(path.read_text(encoding="utf-8"))
            if args.quality_screen:
                audit = path.with_name("audio_lipsync.jsonl")
                if not record["check"].get("quality_screen") or not audit.is_file():
                    raise ValueError(f"Media clock or lip-sync screen failed: {path}")
            elif not exact_media(Path(record["media"]), args.reference, record["request_count"]):
                raise ValueError(f"Media differs from the frozen single-card baseline: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("trial")
    measure.add_argument("result", type=Path)
    measure.add_argument("reference", type=Path)
    measure.add_argument("--profile", choices=("baseline", "balanced", "portable", *REALTIME), default="baseline")
    measure.add_argument("--frames", type=int, choices=range(37, 722, 12), default=61)
    measure.add_argument("--case", choices=("smoke", "long", "official-full"), default="smoke")
    measure.add_argument("--resolution", choices=("384", "512"), default="512")
    measure.add_argument("--timeout", default="220s")
    measure.add_argument("--request-timeout", type=float, default=90.0)
    measure.add_argument("--bsnd", action="store_true")
    measure.add_argument("--reuse-history", action="store_true")
    measure.add_argument("--fc2", action="store_true")
    measure.add_argument("--trim-final", action="store_true")
    measure.add_argument("--stage-timings", action="store_true")
    measure.add_argument("--quality-screen", action="store_true")
    verify = commands.add_parser("validate")
    verify.add_argument("reference", type=Path)
    verify.add_argument("--quality-screen", action="store_true")
    args = parser.parse_args()
    if args.command == "trial":
        trial(args)
    else:
        validate(args)


if __name__ == "__main__":
    main()

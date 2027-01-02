# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Run the three MAGI-2 sample requests against a running video API."""

import argparse
import filecmp
import json
import shutil
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from urllib.parse import quote

import requests

INPUTS = Path(__file__).resolve().parent / "inputs"
CASES = {
    "D01": ("sample_000.txt", "sample_000.jpeg"),
    "D02": ("sample_001.txt", "sample_001.jpeg"),
    "D05": ("sample_enhanced_t2v.json", None),
}
HTTP_TIMEOUT = 30


def submit(session: requests.Session, url: str, model: str, case: str) -> str:
    prompt, image = CASES[case]
    extra: dict[str, str | int] = {"resolution": "720p", "aspect_ratio": "16:9"}
    fields: dict[str, tuple[None, str | bytes] | tuple[str, bytes, str]] = {
        # Match Bash command substitution in the original sample recipe.
        "prompt": (None, (INPUTS / prompt).read_bytes().rstrip(b"\n")),
        "model": (None, model),
        "size": (None, "1280x720"),
        "seconds": (None, "10"),
        "fps": (None, "25"),
        "seed": (None, "42"),
        "num_inference_steps": (None, "16"),
    }
    if image:
        extra["first_frame"] = 0
        fields["input_reference"] = (image, (INPUTS / image).read_bytes(), "image/jpeg")
    fields["extra_params"] = (None, json.dumps(extra))
    response = session.post(url, files=fields, timeout=HTTP_TIMEOUT)
    response.raise_for_status()
    job_id = response.json().get("id")
    if not isinstance(job_id, str) or not job_id.strip():
        raise ValueError("Video API returned no job ID")
    return f"{url}/{quote(job_id, safe='')}"


def wait_for_video(session: requests.Session, job_url: str, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        response = session.get(job_url, timeout=min(HTTP_TIMEOUT, remaining))
        response.raise_for_status()
        job = response.json()
        status = job.get("status")
        if status == "completed":
            return
        if status not in {"queued", "in_progress"}:
            raise ValueError(f"{job_url} returned status {status!r}: {job.get('error')}")
        time.sleep(max(0, min(3, deadline - time.monotonic())))
    raise TimeoutError(f"{job_url} did not complete within {timeout} seconds")


def check_video(path: Path) -> None:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_frames",
            "-show_entries",
            "stream=codec_type,width,height,avg_frame_rate,sample_rate,channels:frame=media_type,nb_samples",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode or result.stderr:
        raise ValueError(f"ffprobe could not decode the MP4: {result.stderr.strip()}")
    probe = json.loads(result.stdout)
    streams = probe["streams"]
    video = [stream for stream in streams if stream["codec_type"] == "video"]
    audio = [stream for stream in streams if stream["codec_type"] == "audio"]
    if len(video) != 1 or len(audio) != 1:
        raise ValueError("Expected one video stream and one audio stream")
    frames = probe.get("frames", [])
    video_frames = sum(frame["media_type"] == "video" for frame in frames)
    width, height, fps = (video[0].get(key) for key in ("width", "height", "avg_frame_rate"))
    if (width, height, video_frames) != (1280, 720, 250) or Fraction(fps or "0") != 25:
        raise ValueError(f"Expected 250 frames at 1280x720 and 25 fps, got {video_frames} frames with {video[0]}")
    if audio[0].get("sample_rate") != "44100" or audio[0].get("channels") != 2:
        raise ValueError(f"Expected 44.1 kHz stereo audio, got {audio[0]}")

    audio_samples = sum(int(frame["nb_samples"]) for frame in frames if frame["media_type"] == "audio")
    # Allow 100 ms for encoder padding and muxer trimming.
    if abs(audio_samples - 441_000) > 4_410:
        raise ValueError(f"Expected about 10 seconds of decoded audio, got {audio_samples / 44_100:.3f} seconds")


def run_case(session: requests.Session, args: argparse.Namespace, case: str) -> None:
    job_url = submit(session, f"{args.server_url.rstrip('/')}/v1/videos", args.model, case)
    wait_for_video(session, job_url, args.timeout)
    output = args.output_dir / f"{case}.mp4"
    partial = output.with_suffix(".mp4.part")
    try:
        with session.get(f"{job_url}/content", stream=True, timeout=HTTP_TIMEOUT) as response:
            response.raise_for_status()
            with partial.open("wb") as dest:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    dest.write(chunk)
        check_video(partial)
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    if args.reference_dir and not filecmp.cmp(args.reference_dir / output.name, output, shallow=False):
        raise ValueError(f"MP4 differs from the reference. Candidate saved to {output}")
    print(f"{case}: passed ({output})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="New directory for candidate MP4s")
    parser.add_argument("--server-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="auto")
    parser.add_argument("--case", choices=CASES, action="append", help="Run a case. Repeat to select several.")
    parser.add_argument("--reference-dir", type=Path, help="Compare MP4 bytes against a matching baseline")
    parser.add_argument("--timeout", type=int, default=1800, help="Seconds to wait for each video job")
    args = parser.parse_args()
    cases = list(dict.fromkeys(args.case or CASES))
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    if not shutil.which("ffprobe"):
        parser.error("ffprobe is required")
    if args.reference_dir:
        for case in cases:
            reference = args.reference_dir / f"{case}.mp4"
            if not reference.is_file():
                parser.error(f"missing reference: {reference}")
            with reference.open("rb") as source:
                if source.read(8) == b"version ":
                    parser.error(f"Git LFS pointer instead of an MP4: {reference}")
    try:
        args.output_dir.mkdir(parents=True)
    except OSError as exc:
        parser.error(f"could not create a new output directory: {exc}")
    with requests.Session() as session:
        for case in cases:
            try:
                run_case(session, args, case)
            except (OSError, ValueError, KeyError, TypeError, ArithmeticError, subprocess.TimeoutExpired) as exc:
                print(f"{case}: {exc}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

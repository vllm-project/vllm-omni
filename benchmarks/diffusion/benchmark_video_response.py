# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Measure synchronous video response latency and exact decoded-media hashes."""

import argparse
import hashlib
import json
import mimetypes
import statistics
import time
from pathlib import Path

import av
import requests


def decoded_signature(path: Path) -> dict:
    """Hash RGB frames and each audio channel in presentation order."""
    video_hash = hashlib.sha256()
    video_times = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        video_info = {"width": stream.width, "height": stream.height, "fps": str(stream.average_rate)}
        for frame in container.decode(video=0):
            video_hash.update(frame.to_ndarray(format="rgb24").tobytes())
            video_times.append([frame.pts, str(frame.time_base)])
    audio_info = None
    audio_hashes = []
    audio_times = []
    with av.open(str(path)) as container:
        if container.streams.audio:
            stream = container.streams.audio[0]
            audio_info = {"sample_rate": stream.sample_rate, "layout": stream.layout.name}
            audio_hashes = [hashlib.sha256() for _ in stream.layout.channels]
            for frame in container.decode(audio=0):
                samples = frame.to_ndarray()
                channels = len(frame.layout.channels)
                if not frame.format.is_planar:
                    samples = samples.reshape(-1, channels).T
                for digest, channel in zip(audio_hashes, samples, strict=True):
                    digest.update(channel.tobytes())
                audio_times.append([frame.pts, str(frame.time_base), frame.samples, frame.format.name])
    if not video_times or (audio_info is not None and not audio_times):
        raise ValueError("The response contains an empty media stream")
    return {
        "video": video_info,
        "video_frames": len(video_times),
        "video_times": video_times,
        "video_sha256": video_hash.hexdigest(),
        "audio": audio_info,
        "audio_times": audio_times,
        "audio_samples": sum(item[2] for item in audio_times),
        "audio_channel_sha256": [digest.hexdigest() for digest in audio_hashes],
    }


def run_request(
    fields: dict,
    references: list[Path],
    output: Path,
    endpoint: str,
    timeout: float,
) -> dict:
    """Time submission through complete MP4 bytes, excluding local I/O and decoding."""
    if output.exists():
        raise FileExistsError(output)
    data = {key: json.dumps(value) if isinstance(value, (dict, list)) else str(value) for key, value in fields.items()}
    files = [
        (
            "input_references",
            (path.name, path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream"),
        )
        for path in references
    ]
    started = time.time()
    begin = time.perf_counter()
    response = requests.post(endpoint.rstrip("/") + "/v1/videos/sync", data=data, files=files, timeout=(15, timeout))
    payload = response.content
    elapsed_ms = (time.perf_counter() - begin) * 1000
    ended = time.time()
    response.raise_for_status()
    if "video" not in response.headers.get("content-type", "") or not payload:
        raise ValueError("Expected a non-empty video response")
    output.write_bytes(payload)
    return {
        "e2e_latency_ms": elapsed_ms,
        "start_epoch": started,
        "end_epoch": ended,
        "http_status": response.status_code,
        "bytes": len(payload),
        "mp4_sha256": hashlib.sha256(payload).hexdigest(),
        "output": output.name,
        "decoded": decoded_signature(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--request-file", required=True, type=Path, help="JSON object containing multipart request fields"
    )
    parser.add_argument("--reference", action="append", type=Path, default=[])
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--oracle", type=Path, help="Baseline signature.json; exact decoded bytes and metadata must match"
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=2400)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeat < 1 or args.timeout <= 0:
        parser.error("warmup, repeat and timeout must be positive")
    fields = json.loads(args.request_file.read_text())
    if not isinstance(fields, dict):
        parser.error("request-file must contain a JSON object")
    oracle = json.loads(args.oracle.read_text()) if args.oracle else None
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results = []
    for index in range(args.warmup + args.repeat):
        result = run_request(
            fields, args.reference, args.output_dir / f"request-{index}.mp4", args.base_url, args.timeout
        )
        result["phase"] = "warmup" if index < args.warmup else "measure"
        if oracle is None:
            oracle = result["decoded"]
        result["exact_match"] = result["decoded"] == oracle
        results.append(result)
        (args.output_dir / "requests.json").write_text(json.dumps(results, indent=2))
        print(json.dumps({key: value for key, value in result.items() if key != "decoded"}), flush=True)
        if not result["exact_match"]:
            raise RuntimeError("Decoded video/audio differs from the baseline; see requests.json")
    (args.output_dir / "signature.json").write_text(json.dumps(oracle, indent=2))
    measured = [result["e2e_latency_ms"] for result in results[args.warmup :]]
    summary = {
        "first_request_ms": results[0]["e2e_latency_ms"],
        "warmup_count": args.warmup,
        "measure_count": args.repeat,
        "median_ms": statistics.median(measured),
        "max_ms": max(measured),
        "exact_match": True,
        "request_sha256": hashlib.sha256(args.request_file.read_bytes()).hexdigest(),
        "reference_sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in args.reference],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

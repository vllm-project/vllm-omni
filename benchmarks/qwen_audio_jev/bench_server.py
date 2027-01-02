# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Benchmark Qwen-Audio-3.1-Jev-Tiny through the structured decisions API."""

from __future__ import annotations

import argparse
import base64
import json
import statistics
import time
from pathlib import Path
from typing import Any

import requests

DEFAULT_QUESTIONS: dict[str, dict[str, Any]] = {
    "speech_present": {
        "type": "noul",
        "instructions": "Does the audio contain human speech?",
    },
    "top_sound": {
        "type": "choice",
        "instructions": "Is the main sound in audio_0 human speech or music?",
        "criteria": {"speech": "spoken language", "music": "music"},
    },
    "clarity": {
        "type": "score",
        "instructions": "Rate the clarity of the speech in audio_0.",
        "criteria": ["unintelligible", "partly intelligible", "clearly intelligible"],
    },
}


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--questions", help="JSON mapping of question id to question spec")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--response-out", help="write the last raw response JSON to this path")
    args = parser.parse_args()

    audio = base64.b64encode(Path(args.audio).read_bytes()).decode()
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8")) if args.questions else DEFAULT_QUESTIONS
    body = {
        "model": args.model,
        "state": {},
        "audio": [f"data:audio/wav;base64,{audio}"],
        "questions": questions,
    }
    endpoint = f"{args.url.rstrip('/')}/v1/systemone"
    last_response: dict[str, Any] = {}
    for _ in range(args.warmup):
        response = requests.post(endpoint, json=body, timeout=args.timeout)
        response.raise_for_status()
        last_response = response.json()

    timings: list[float] = []
    for _ in range(args.repeat):
        start = time.perf_counter()
        response = requests.post(endpoint, json=body, timeout=args.timeout)
        elapsed = time.perf_counter() - start
        response.raise_for_status()
        last_response = response.json()
        timings.append(elapsed)

    if args.response_out:
        Path(args.response_out).write_text(json.dumps(last_response, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "warmup": args.warmup,
                "repeat": args.repeat,
                "median_s": statistics.median(timings),
                "mean_s": statistics.mean(timings),
                "min_s": min(timings),
                "max_s": max(timings),
                "p95_s": percentile(timings, 0.95),
                "usage": last_response.get("usage"),
                "answers": last_response.get("answers"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

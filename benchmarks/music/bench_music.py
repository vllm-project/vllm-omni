# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""WildSongBench wrapper over ``vllm bench serve --omni``."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--dataset-revision")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-prompts", type=int)
    parser.add_argument("--num-warmups", type=int, default=0)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--candidates-per-prompt", type=int, default=1)
    parser.add_argument("--asr-repeats", type=int, default=1)
    parser.add_argument("--asr-timeout", type=float, help="ASR HTTP timeout in seconds per operation (default: 300)")
    parser.add_argument("--asr-url", help="Full ASR transcription endpoint URL")
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--request-seed", type=int)
    parser.add_argument("--extra-params", type=json.loads, default={})
    parser.add_argument("--extra-body", type=json.loads, default={})
    parser.add_argument("--per-eval", action="store_true")
    parser.add_argument("extra", nargs=argparse.REMAINDER, help="Extra args passed directly to vllm bench serve")
    args = parser.parse_args()

    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    if args.num_prompts is not None and args.num_prompts < 1:
        parser.error("--num-prompts must be positive")
    if args.num_warmups < 0 or args.max_concurrency < 1 or args.candidates_per_prompt < 1:
        parser.error("invalid warmup, concurrency or candidate count")
    if args.asr_timeout is not None and (not math.isfinite(args.asr_timeout) or args.asr_timeout <= 0):
        parser.error("--asr-timeout must be a finite positive number")
    if args.asr_repeats < 1 or args.request_timeout <= 0:
        parser.error("invalid ASR repeat count or request timeout")
    if not isinstance(args.extra_params, dict):
        parser.error("--extra-params must be a JSON object")
    if not isinstance(args.extra_body, dict):
        parser.error("--extra-body must be a JSON object")
    if args.asr_repeats != 1 and not args.per_eval:
        parser.error("--asr-repeats requires --per-eval")

    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "bench",
        "serve",
        "--omni",
        "--backend",
        "music",
        "--endpoint",
        "/v1/audio/speech",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--model",
        args.model,
        "--dataset-name",
        "wildsongbench",
        "--num-warmups",
        str(args.num_warmups),
        "--max-concurrency",
        str(args.max_concurrency),
        "--candidates-per-prompt",
        str(args.candidates_per_prompt),
        "--asr-repeats",
        str(args.asr_repeats),
        "--save-result",
        "--result-dir",
        str(args.output_dir),
        "--result-filename",
        "benchmark.json",
        "--percentile-metrics",
        "e2el,audio_duration,audio_rtf",
        "--metric-percentiles",
        "50,95",
        "--omni-request-timeout-s",
        str(args.request_timeout),
    ]
    if args.num_prompts is not None:
        command += ["--num-prompts", str(args.num_prompts)]
    if args.dataset_path is not None:
        command += ["--dataset-path", str(args.dataset_path)]
    if args.dataset_revision:
        command += ["--wildsong-dataset-revision", args.dataset_revision]
    extra_body = {"extra_params": args.extra_params}
    if args.request_seed is not None:
        extra_body["seed"] = args.request_seed
    extra_body.update(args.extra_body)
    command += ["--extra-body", json.dumps(extra_body)]
    if args.per_eval:
        command.append("--per-eval")
    if args.asr_timeout is not None:
        command += ["--asr-timeout", str(args.asr_timeout)]
    if args.asr_url is not None:
        command += ["--asr-url", args.asr_url]
    passthrough = args.extra[1:] if args.extra[:1] == ["--"] else args.extra
    command += passthrough

    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

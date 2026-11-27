# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""WildSongBench wrapper over ``vllm bench serve --omni``."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--dataset-revision")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-prompts", type=int)
    parser.add_argument("--num-warmups", type=int, default=0)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--candidates-per-prompt", type=int, default=1)
    parser.add_argument("--asr-repeats", type=int, default=1)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--request-seed", type=int)
    parser.add_argument("--extra-params", type=json.loads, default={})
    parser.add_argument("--per-eval", action="store_true")
    args, passthrough = parser.parse_known_args()

    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    if args.num_prompts is not None and args.num_prompts < 1:
        parser.error("--num-prompts must be positive")
    if args.num_warmups < 0 or args.max_concurrency < 1 or args.candidates_per_prompt < 1:
        parser.error("invalid warmup, concurrency or candidate count")
    if args.asr_repeats < 1 or args.request_timeout <= 0:
        parser.error("invalid ASR repeat count or request timeout")
    if not isinstance(args.extra_params, dict):
        parser.error("--extra-params must be a JSON object")
    if args.asr_repeats != 1 and not args.per_eval:
        parser.error("--asr-repeats requires --per-eval")

    base_url = args.base_url.rstrip("/")
    parsed = urlparse(base_url if "://" in base_url else f"http://{base_url}")
    host = parsed.hostname or "localhost"
    port = parsed.port or (443 if parsed.scheme == "https" else 8000)
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "bench",
        "serve",
        "--omni",
        "--backend",
        "openai-audio-speech",
        "--endpoint",
        "/v1/audio/speech",
        "--host",
        host,
        "--port",
        str(port),
        "--model",
        args.model,
        "--dataset-name",
        "wildsongbench",
        "--num-warmups",
        str(args.num_warmups),
        "--max-concurrency",
        str(args.max_concurrency),
        "--wildsong-candidates-per-prompt",
        str(args.candidates_per_prompt),
        "--wildsong-asr-repeats",
        str(args.asr_repeats),
        "--wildsong-output-dir",
        str(args.output_dir),
        "--wildsong-extra-params",
        json.dumps(args.extra_params, separators=(",", ":")),
        "--omni-request-timeout-s",
        str(args.request_timeout),
    ]
    if args.num_prompts is not None:
        command += ["--num-prompts", str(args.num_prompts)]
    if args.dataset_path is not None:
        command += ["--dataset-path", str(args.dataset_path)]
    if args.dataset_revision:
        command += ["--wildsong-dataset-revision", args.dataset_revision]
    if args.request_seed is not None:
        command += ["--extra-body", json.dumps({"seed": args.request_seed})]
    if args.per_eval:
        command.append("--wildsong-per-eval")
    if passthrough:
        command += passthrough

    env = os.environ.copy()
    if args.per_eval:
        env["SEED_TTS_EVAL_DEVICE"] = env.get("SEED_TTS_EVAL_DEVICE", "cpu")
    return subprocess.run(command, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

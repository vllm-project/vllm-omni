# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Full-Duplex-Bench arguments shared by the bench CLI and standalone modules."""

import argparse
from pathlib import Path

SPLITS = ("Daily", "Correction", "EntityTracking", "Safety")
PROMPTS = "prompts_staged_200.json"
BARGE_IN_REQUEST_LIMIT = 5


def add_evaluate_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--root", required=True, type=Path, help="The fdb-v1.0 or fdb-v1.5 directory written by --fdb-export-eval."
    )
    parser.add_argument("--official-dir", type=Path, help="Trusted Full-Duplex-Bench v1_v1.5 checkout.")
    parser.add_argument(
        "--asr", action="store_true", help="Run official NeMo ASR on evaluation tracks (requires CUDA)."
    )
    parser.add_argument(
        "--judge-base-url", help="Opt in to sending aligned transcripts to this OpenAI-compatible endpoint."
    )
    parser.add_argument("--judge-model", default="gpt-4o-2024-08-06")


def add_run_v2_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--official-dir", required=True, type=Path, help="Full-Duplex-Bench/v2 directory")
    parser.add_argument("--root", required=True, type=Path, help="New output directory")
    parser.add_argument("--url", required=True, help="vLLM-Omni /v1/realtime URL")
    parser.add_argument("--model", required=True)
    parser.add_argument("--ref-audio", type=Path)
    parser.add_argument("--instructions", default="Streaming Omni Conversation.")
    parser.add_argument("--examiner-url", required=True, help="Authorized Realtime WebSocket receiving model audio")
    parser.add_argument(
        "--examiner-mode",
        choices=("fast", "slow", "barge-in"),
        default="fast",
        help=f"barge-in allows up to {BARGE_IN_REQUEST_LIMIT} examiner requests per task, including the opening prompt",
    )
    parser.add_argument("--barge-in-ms", type=int, default=1000)
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=["Correction", "EntityTracking"])
    parser.add_argument("--limit-per-split", type=int, default=1)


def add_evaluate_v2_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--official-dir", type=Path, help="Trusted Full-Duplex-Bench/v2 checkout")
    parser.add_argument("--asr", action="store_true", help="Run upstream NeMo ASR on both channels (requires CUDA)")
    scores = parser.add_mutually_exclusive_group()
    scores.add_argument("--judge-model", help="Send transcripts to the official Gemini judge with this model")
    scores.add_argument("--judge-results", type=Path, help="Reuse upstream *_processed.json files by split/task")

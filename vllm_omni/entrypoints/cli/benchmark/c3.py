# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CLI subcommand for ``vllm bench c3 --omni {prepare,evaluate,summarize}``."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from vllm_omni.entrypoints.cli.benchmark.base import OmniBenchmarkSubcommandBase
from vllm_omni.entrypoints.cli.benchmark.cli_args import (
    _add_c3_scoring_cli_args,
    _positive_int,
    _validate_c3_scoring_cli_args,
)


def _add_subset_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset-path",
        default=None,
        help="Local C3 dataset directory, Hugging Face cache snapshot, or 'org/repo[@revision]'.",
    )
    parser.add_argument(
        "--language",
        choices=("all", "english", "chinese"),
        default=None,
        help="Optional language filter ('all', 'english', or 'chinese'); defaults to the saved run selection.",
    )
    parser.add_argument(
        "--scope",
        choices=("automatic", "single_turn", "full", "partial"),
        default=None,
        help="Optional scope filter ('automatic', 'single_turn', 'full', or 'partial'); defaults to the saved run.",
    )
    parser.add_argument(
        "--mini",
        action="store_true",
        help="Restrict scoring to the official C3 mini subset (2 instances per subtask).",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Restrict scoring to specific C3 subtask category paths (space- or comma-separated).",
    )
    parser.add_argument(
        "--max-instances-per-subtask",
        type=_positive_int,
        default=None,
        help="Cap the number of instances per subtask.",
    )
    parser.add_argument(
        "--no-strict-checksums",
        action="store_true",
        help="Allow custom or synthetic local C3 fixtures that do not match the pinned SHA256SUMS digest.",
    )


def add_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register ``prepare``, ``evaluate``, and ``summarize`` actions for ``vllm bench c3 --omni``."""
    from vllm_omni.benchmarks.c3.dataset import C3_DATASET_REVISION

    actions = parser.add_subparsers(dest="action", required=True)

    prepare = actions.add_parser(
        "prepare",
        help="Download and verify the pinned C3 spoken-dialogue dataset snapshot.",
    )
    prepare.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Target directory where the C3 dataset snapshot will be downloaded.",
    )
    prepare.add_argument(
        "--language",
        choices=("all", "english", "chinese"),
        default="all",
        help="Language split to download ('all', 'english', or 'chinese').",
    )
    prepare.add_argument(
        "--revision",
        default=C3_DATASET_REVISION,
        help="Hugging Face dataset Git revision (defaults to the pinned C3 commit).",
    )
    prepare.add_argument(
        "--no-strict-checksums",
        action="store_true",
        help="Skip pinned SHA256SUMS digest verification (only for non-default revisions).",
    )

    evaluate = actions.add_parser(
        "evaluate",
        help="Score saved C3 predictions with one or more OpenAI-compatible LLM judges and/or manual annotations.",
    )
    evaluate.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Existing C3 artifact directory produced by `vllm bench serve --omni --dataset-name c3 --c3-output-dir`.",
    )
    _add_subset_args(evaluate)
    _add_c3_scoring_cli_args(evaluate, flag_prefix="--", include_live_judge_args=True)

    summarize = actions.add_parser(
        "summarize",
        help="Recompute C3 accuracy tables from cached judgments and predictions without issuing judge HTTP calls.",
    )
    summarize.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Existing C3 artifact directory containing predictions.json and cached judgments.",
    )
    _add_subset_args(summarize)
    _add_c3_scoring_cli_args(summarize, flag_prefix="--", include_live_judge_args=False)


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Execute ``vllm bench c3 --omni {prepare,evaluate,summarize}``."""
    from vllm_omni.benchmarks.c3.dataset import download_c3_dataset
    from vllm_omni.benchmarks.c3.io import c3_output_lock
    from vllm_omni.benchmarks.c3.serving import (
        build_judge_configs_from_args,
        evaluate_saved_c3_output_dir_async,
        parse_c3_categories_arg,
    )

    if args.action == "prepare":
        root = download_c3_dataset(
            args.output_dir,
            language=args.language,
            revision=args.revision,
            strict_checksums=not bool(args.no_strict_checksums),
        )
        payload: dict[str, Any] = {
            "dataset_root": str(root),
            "revision": args.revision,
            "language": args.language,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return payload

    _validate_c3_scoring_cli_args(
        args,
        flag_prefix="--",
        require_scorer=(args.action == "evaluate"),
        caller_label="`vllm bench c3 --omni evaluate`",
    )

    judge_configs = build_judge_configs_from_args(args)
    manual_raw = getattr(args, "c3_manual_annotations", None)
    manual_path: Path | None = None
    if manual_raw:
        manual_candidate = Path(manual_raw).expanduser()
        if manual_candidate.is_symlink():
            raise ValueError(f"--manual-annotations must not be a symlink: {manual_candidate}")
        manual_path = manual_candidate
    categories_filter = parse_c3_categories_arg(getattr(args, "categories", None))
    run_judges = bool(args.action == "evaluate" and judge_configs)

    output_dir = Path(args.output_dir).expanduser()
    with c3_output_lock(output_dir):
        summary = asyncio.run(
            evaluate_saved_c3_output_dir_async(
                output_dir=output_dir,
                dataset_path=args.dataset_path,
                language=args.language,
                scope=args.scope,
                mini=bool(args.mini),
                max_instances_per_subtask=args.max_instances_per_subtask,
                categories_filter=categories_filter,
                strict_checksums=not bool(args.no_strict_checksums),
                judge_configs=judge_configs,
                manual_annotations_path=manual_path,
                judge_timeout_s=float(getattr(args, "c3_judge_timeout_s", 180.0)),
                run_judges=run_judges,
            )
        )
    if (markdown := summary.get("markdown_table")) is not None:
        print(markdown)
    return summary


class OmniC3BenchmarkSubcommand(OmniBenchmarkSubcommandBase):
    """Run C3 spoken-dialogue dataset preparation, offline evaluation, or summary generation."""

    name = "c3"
    help = "Prepare, evaluate, or summarize C3 spoken-dialogue benchmark artifacts."

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        add_cli_args(parser)

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        run(args)

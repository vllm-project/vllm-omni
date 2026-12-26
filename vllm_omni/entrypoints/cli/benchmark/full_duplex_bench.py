# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CLI for Full-Duplex-Bench replay scoring and live conversations."""

import argparse

from vllm_omni.benchmarks.duplex.full_duplex_bench_args import add_evaluate_args, add_evaluate_v2_args, add_run_v2_args
from vllm_omni.entrypoints.cli.benchmark.base import OmniBenchmarkSubcommandBase


class FullDuplexBenchSubcommand(OmniBenchmarkSubcommandBase):
    name = "full-duplex-bench"
    help = "Score Full-Duplex-Bench replays or run and score v2 conversations."

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        actions = parser.add_subparsers(dest="action", required=True)
        add_evaluate_args(actions.add_parser("evaluate", help="Score v1.0 or v1.5 exports from bench serve."))
        add_run_v2_args(actions.add_parser("run-v2", help="Run live v2 conversations with a Realtime examiner."))
        add_evaluate_v2_args(actions.add_parser("evaluate-v2", help="Score recorded v2 conversations."))

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        if args.action == "evaluate":
            from vllm_omni.benchmarks.duplex.full_duplex_bench_eval import run
        elif args.action == "run-v2":
            from vllm_omni.benchmarks.duplex.full_duplex_bench_v2 import run
        else:
            from vllm_omni.benchmarks.duplex.full_duplex_bench_v2_eval import run

        run(args)

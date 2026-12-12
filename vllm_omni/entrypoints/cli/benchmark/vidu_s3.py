# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import argparse

from vllm_omni.benchmarks import vidu_s3
from vllm_omni.entrypoints.cli.benchmark.base import OmniBenchmarkSubcommandBase


class OmniBenchmarkViduS3Subcommand(OmniBenchmarkSubcommandBase):
    name = "vidu-s3"
    help = "Benchmark offline Vidu S3 Avatar and Editing generation."

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        vidu_s3.add_cli_args(parser)

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        vidu_s3.run(args)

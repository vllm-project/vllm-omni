# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CLI helpers for vLLM-Omni entrypoints."""

# To ensure patch imports work properly, disable unused import checks
# ruff: noqa: E402, F401
# isort: off
from vllm_omni.benchmarks.patch import patch
# isort: on

from vllm_omni.entrypoints.cli.benchmark.omni_duplex_eval import OmniDuplexEvalSubcommand
from vllm_omni.entrypoints.cli.benchmark.serve import OmniBenchmarkServingSubcommand
from vllm_omni.entrypoints.cli.benchmark.startup import OmniBenchmarkStartupSubcommand
from vllm_omni.entrypoints.cli.benchmark.vidu_s3 import OmniBenchmarkViduS3Subcommand

from .serve import OmniServeCommand

__all__ = [
    "OmniServeCommand",
    "OmniBenchmarkServingSubcommand",
    "OmniBenchmarkStartupSubcommand",
    "OmniDuplexEvalSubcommand",
    "OmniBenchmarkViduS3Subcommand",
]

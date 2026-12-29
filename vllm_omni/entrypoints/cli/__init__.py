# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CLI helpers for vLLM-Omni entrypoints."""

# To ensure patch imports work properly, disable unused import checks
# ruff: noqa: E402, F401
# isort: off
from vllm_omni.benchmarks.patch import patch
# isort: on

from vllm_omni.entrypoints.cli.benchmark.c3 import OmniC3BenchmarkSubcommand
from vllm_omni.entrypoints.cli.benchmark.full_duplex_bench import FullDuplexBenchSubcommand
from vllm_omni.entrypoints.cli.benchmark.omni_duplex_eval import OmniDuplexEvalSubcommand
from vllm_omni.entrypoints.cli.benchmark.serve import OmniBenchmarkServingSubcommand
from vllm_omni.entrypoints.cli.benchmark.startup import OmniBenchmarkStartupSubcommand

from .serve import OmniServeCommand

__all__ = [
    "OmniServeCommand",
    "OmniBenchmarkServingSubcommand",
    "OmniBenchmarkStartupSubcommand",
    "FullDuplexBenchSubcommand",
    "OmniDuplexEvalSubcommand",
    "OmniC3BenchmarkSubcommand",
]

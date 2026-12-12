# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Portions derived from https://github.com/step-out/C3
# (Copyright (c) 2025-2026 C3 Benchmark Authors, MIT License; see benchmarks/c3/LICENSE).
"""C3 bilingual spoken dialogue benchmark integration for vLLM-Omni."""

from __future__ import annotations

from benchmarks.c3.dataset import C3_DATASET_ID, C3_DATASET_REVISION, C3InstanceRecord
from benchmarks.c3.evaluate import C3EvalConfig, main, run_c3_evaluation

__all__ = [
    "C3_DATASET_ID",
    "C3_DATASET_REVISION",
    "C3EvalConfig",
    "C3InstanceRecord",
    "main",
    "run_c3_evaluation",
]

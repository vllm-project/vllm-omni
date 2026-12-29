# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""C3 bilingual spoken-dialogue benchmark integration for ``vllm bench``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm_omni.benchmarks.c3.dataset import (
        C3_DATASET_ID,
        C3_DATASET_REVISION,
        C3_PINNED_SHA256SUMS_DIGEST,
        C3_SUBTASK_SPECS,
        load_c3_instances,
        resolve_c3_dataset_root,
        verify_c3_dataset_against_inventory,
    )

__all__ = [
    "C3_DATASET_ID",
    "C3_DATASET_REVISION",
    "C3_PINNED_SHA256SUMS_DIGEST",
    "C3_SUBTASK_SPECS",
    "load_c3_instances",
    "resolve_c3_dataset_root",
    "verify_c3_dataset_against_inventory",
]

_DATASET_EXPORTS = frozenset(__all__)


def __getattr__(name: str) -> Any:
    if name in _DATASET_EXPORTS:
        from vllm_omni.benchmarks.c3 import dataset

        return getattr(dataset, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

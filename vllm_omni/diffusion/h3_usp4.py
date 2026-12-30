# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-forward state for the optional MiniMax H3 Image NPU fast path."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from torch.distributed import ProcessGroup


@dataclass
class _State:
    comm: dict[ProcessGroup, str] = field(default_factory=dict)
    weight: torch.Tensor | None = None
    rows: int = 0
    fused: bool = False


ACTIVE: ContextVar[_State | None] = ContextVar("h3_usp4_state", default=None)


def enabled(config) -> bool:
    if (config.additional_config or {}).get("npu_h3_fused_output") is not True:
        return False
    parallel = config.parallel_config
    return (
        config.model_class_name == "MiniMaxH3ImagePipeline"
        and config.num_gpus == 4
        and parallel.tensor_parallel_size == 1
        and parallel.ulysses_degree == 4
        and parallel.sequence_parallel_size == 4
        and parallel.ulysses_overlap_chunks == 0
        and parallel.ulysses_mode == "strict"
        and parallel.ulysses_a2a_backend in ("auto", "nccl")
    )


def scoped(fn):
    @wraps(fn)
    def run(self, *args, **kwargs):
        if not getattr(self, "_h3_fused_output", False):
            return fn(self, *args, **kwargs)
        token = ACTIVE.set(_State())
        try:
            return fn(self, *args, **kwargs)
        finally:
            ACTIVE.reset(token)

    return run

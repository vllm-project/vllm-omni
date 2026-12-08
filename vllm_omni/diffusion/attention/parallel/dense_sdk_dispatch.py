# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MindIE-SD adapter for single-document dense sequence-parallel attention."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

    from vllm_omni.diffusion.distributed.group_coordinator import SequenceParallelGroupCoordinator


def dense_head_config(options: dict) -> tuple[tuple[int, ...], bool] | None:
    """Read the stage-wide opt-in once when the H3 attention layer is built."""
    config = options.get("mindiesd_dense_attention")
    if config is None:
        return None
    if not isinstance(config, dict) or config.keys() - {"head_splits", "overlap_comm"}:
        raise ValueError("mindiesd_dense_attention accepts head_splits and overlap_comm")
    splits = config.get("head_splits")
    if not isinstance(splits, list) or not splits or any(type(n) is not int or n <= 0 for n in splits):
        raise ValueError("head_splits must be a nonempty list of positive integers")
    overlap = config.get("overlap_comm", False)
    if type(overlap) is not bool:
        raise ValueError("overlap_comm must be a boolean")
    return tuple(splits), overlap


def distributed_dense_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    group: SequenceParallelGroupCoordinator,
    config: tuple[tuple[int, ...], bool],
    used_len: int,
    scale: float,
    laser_input_scale: float,
) -> torch.Tensor:
    from mindiesd.parallel import ParallelState, distributed_attention

    splits, overlap = config
    if q.shape[2] != group.ulysses_world_size * sum(splits):
        raise ValueError(f"head_splits={splits} must cover the heads owned by each Ulysses rank")
    state = group.dense_attention_state
    if state is None or (state.head_splits, state.overlap_comm) != config:
        state = ParallelState(
            group=group.ulysses_group,
            cp_group=group.allgather_group if group.allgather_world_size > 1 else None,
            head_splits=splits,
            overlap_comm=overlap,
        )
        group.dense_attention_state = state

    if os.environ.get("MINDIE_SD_FA_TYPE") == "ascend_laser_attention" and laser_input_scale > 1:
        s = laser_input_scale
        out = distributed_attention(q / s, k / s, v / s, state=state, used_len=used_len, scale=scale * s**2)
        return out * s
    return distributed_attention(q, k, v, state=state, used_len=used_len, scale=scale)

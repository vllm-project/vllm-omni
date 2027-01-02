# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-owned Cache-DiT state for the fixed six-step MiniMax H3 Image pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from cache_dit import DBCacheConfig
from cache_dit.caching.cache_contexts import CachedContext, CachedContextManager

from vllm_omni.diffusion.cache.cachedit.backend import CacheDiTEnableResult
from vllm_omni.diffusion.data import DiffusionCacheConfig


@dataclass(slots=True, eq=False)
class MiniMaxH3ImageResidual:
    """Hold one gated, packed activation difference for a single image request.

    The reusable blocks are (front_end, middle_end], indexed from zero.
    All TP ranks must use the same boundaries and zero-based reuse steps.
    """

    reuse_steps: tuple[int, ...]
    tp_cpu_group: torch.distributed.ProcessGroup | None = None
    front_end: int = 2
    middle_end: int = 46
    _step: int = field(default=-1, init=False)
    _context: CachedContext = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Construct a fresh Cache-DiT context per denoise, never shared by TP ranks or requests."""
        config = DBCacheConfig(
            num_inference_steps=6,
            Fn_compute_blocks=self.front_end + 1,
            Bn_compute_blocks=49 - self.middle_end,
            steps_computation_mask=[int(i not in self.reuse_steps) for i in range(6)],
        )
        self._context = CachedContextManager().new_context(name="h3_image", cache_config=config)

    def clear(self) -> None:
        """Drop the residual and invalidate its source step, including on request failure."""
        self._step = -1
        self._context.remove_buffer("Bn_residual")

    def record(self, step: int, before: torch.Tensor, after: torch.Tensor, used_rows: int) -> None:
        """Save after minus before from a full step, excluding rows beyond used_rows."""
        delta = after - before
        delta[used_rows:].zero_()
        self._context.set_buffer("Bn_residual", delta)
        self._step = step

    def consume(self, step: int, hidden: torch.Tensor) -> torch.Tensor | None:
        """Return updated hidden states or None if any TP rank cannot use the preceding step.

        Calling this consumes the stored delta even on a miss. All TP ranks
        enter the CPU collective before skipping any model collectives.
        """
        delta, previous = self._context.get_buffer("Bn_residual"), self._step
        self.clear()
        hit = (
            delta is not None
            and step == previous + 1
            and step in self.reuse_steps
            and delta.shape == hidden.shape
            and delta.device == hidden.device
            and delta.dtype == hidden.dtype
        )
        if self.tp_cpu_group is not None:
            vote = torch.tensor([int(hit)], dtype=torch.int32, device="cpu")
            torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group)
            hit = bool(vote.item())
        if not hit or delta is None:
            return None
        return hidden + delta


def image_cache_window(config: DiffusionCacheConfig) -> tuple[tuple[int, ...], int]:
    """Validate explicit six-entry compute mask and equal H3 edge sizes before enabling reuse."""
    mask = config.steps_computation_mask
    if (
        not isinstance(mask, list)
        or len(mask) != 6
        or any(type(bit) is not int or bit not in (0, 1) for bit in mask)
        or mask[0] != 1
        or 0 not in mask
        or any(a == b == 0 for a, b in zip(mask, mask[1:]))
    ):
        raise ValueError("steps_computation_mask needs six 0/1 entries, starting with 1 and non-adjacent reuse zeros")
    front, back = config.Fn_compute_blocks, config.Bn_compute_blocks
    if type(front) is not int or type(back) is not int or front != back or not 1 <= front <= 24:
        raise ValueError("H3 Image needs equal Fn_compute_blocks and Bn_compute_blocks from 1 to 24")
    if (
        config.enable_taylorseer
        or config.scm_steps_mask_policy is not None
        or config.force_refresh_step_hint is not None
    ):
        raise ValueError("H3 Image supports only explicit step masks without TaylorSeer or forced refresh")
    return tuple(i for i, compute in enumerate(mask) if not compute), front


def enable_cache_for_h3_image(pipeline: Any, config: DiffusionCacheConfig) -> CacheDiTEnableResult:
    """Install a fixed policy, leaving all 50 blocks intact and every PDD head outside reuse."""
    if not pipeline.supports_cache_dit:
        raise ValueError("H3 Image needs a compatible NPU setup and explicit cache mask")
    steps, edge = image_cache_window(config)
    pipeline._residual_steps, pipeline._residual_edge_blocks = steps, edge
    pipeline._reuse_image_residual = True

    def refresh(pipe: Any, num_inference_steps: int, verbose: bool = True) -> None:
        """Re-arm only a complete run; the denoise call owns and releases the actual context."""
        pipe._reuse_image_residual = num_inference_steps == 6

    def disable(pipe: Any) -> None:
        """Stop all future reuse without mutating the transformer's block list."""
        pipe._reuse_image_residual = False

    return CacheDiTEnableResult(refresh=refresh, targets=(), disable=disable)

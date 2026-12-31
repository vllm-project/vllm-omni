# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""AITER varlen attention with its log-sum-exp for released MAGI-2 on ROCm."""

from __future__ import annotations

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)


def _aiter_unsupported() -> str | None:
    from vllm._aiter_ops import is_aiter_found_and_supported
    from vllm.platforms.rocm import on_gfx942

    if not is_aiter_found_and_supported():
        return "AITER is not installed or does not support this GPU"
    if not on_gfx942():
        return "AITER varlen attention is validated on gfx942 only"
    return None


def attention_with_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``(out [S, H, D], lse [H, S])`` of one non-causal block, or ``None`` if AITER cannot run it."""

    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
        return None
    unsupported = _aiter_unsupported()
    if unsupported is not None:
        logger.warning_once("MAGI-2 AITER attention is unavailable; using reference attention: %s", unsupported)
        return None
    try:
        from aiter import flash_attn_varlen_func
    except ImportError as error:
        logger.warning_once("MAGI-2 AITER attention is unavailable; using reference attention: %s", error)
        return None

    bounds = torch.tensor([0, q.shape[0]], device=q.device, dtype=torch.int32)
    kv_bounds = bounds
    if k.shape[0] != q.shape[0]:
        kv_bounds = torch.tensor([0, k.shape[0]], device=k.device, dtype=torch.int32)
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=bounds,
        cu_seqlens_k=kv_bounds,
        max_seqlen_q=q.shape[0],
        max_seqlen_k=k.shape[0],
        softmax_scale=q.shape[-1] ** -0.5,
        return_lse=True,
    )[:2]

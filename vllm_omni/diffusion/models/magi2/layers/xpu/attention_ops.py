# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""XPU FlashAttention with the log normalization MAGI-2 needs for its sinks."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist


def attention_with_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unsunk attention ``[rows, heads, dim]`` and the natural-log FP32 LSE ``[heads, rows]``.

    The aten SDPA ops cannot serve here: on XPU they return an all-zero LSE or
    are not built, which would silently turn every sink weight into a constant.
    """
    from vllm_xpu_kernels.flash_attn_interface import flash_attn_varlen_func

    q_bounds = torch.tensor([0, q.shape[0]], device=q.device, dtype=torch.int32)
    k_bounds = torch.tensor([0, k.shape[0]], device=k.device, dtype=torch.int32)
    return flash_attn_varlen_func(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        max_seqlen_q=q.shape[0],
        cu_seqlens_q=q_bounds,
        max_seqlen_k=k.shape[0],
        cu_seqlens_k=k_bounds,
        softmax_scale=q.shape[-1] ** -0.5,
        return_softmax_lse=True,
    )


def ring_attention_with_lse(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, kv_lens: list[int], group: dist.ProcessGroup
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attend to every rank's keys through DeepSymm.

    Every rank passes equally sized blocks and ``kv_lens`` holds the valid rows
    of each. DeepSymm returns the LSE as ``[batch, rows, heads]`` in base 2; this
    converts it to the layout and base of :func:`attention_with_lse`.
    """
    try:
        from deep_symm.ring_attn import ring_attn_ipc_forward
    except ImportError as error:
        raise ImportError("MAGI-2 Ring on XPU needs https://github.com/intel/DeepSymm") from error
    out, lse = ring_attn_ipc_forward(
        group,
        q[None].contiguous(),
        k[None].contiguous(),
        v[None].contiguous(),
        softmax_scale=q.shape[-1] ** -0.5,
        valid_kv_lens=kv_lens,
        precision="bf16",
    )
    return out[0], lse[0].float().T * math.log(2)


__all__ = ["attention_with_lse", "ring_attention_with_lse"]

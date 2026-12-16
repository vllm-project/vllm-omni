# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact partial RoPE with token-wise table broadcast on Ascend 910B."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms.npu.layers.utils import MAX_LAUNCH_ELEMENTS, VECTOR_CORES, is_910b

# H3 geometry: 96 of 128 head channels rotate, the remaining 32 pass through.
_HEAD_DIM = 128
_ROTARY_DIM = 96
_ROTARY_HALF = _ROTARY_DIM // 2
_TAIL_DIM = _HEAD_DIM - _ROTARY_DIM
_CHANNEL_BLOCK = 64  # next power of two of _ROTARY_HALF
_MAX_HEADS = 64


def _supported(query: torch.Tensor, key: torch.Tensor, table: torch.Tensor, rotary_dim: int) -> bool:
    """Whether the fused kernel covers this exact H3 geometry and device."""
    return (
        rotary_dim == _ROTARY_DIM
        and query.ndim == 3
        and query.shape == key.shape
        and query.shape[-1] == _HEAD_DIM
        and query.shape[1] <= _MAX_HEADS
        and query.dtype == torch.bfloat16
        and key.dtype == query.dtype
        and table.dtype == query.dtype
        and query.device.type == "npu"
        and key.device == query.device
        and table.device == query.device
        and table.shape == (query.shape[0], _ROTARY_DIM)
        and query.is_contiguous()
        and key.is_contiguous()
        and table.is_contiguous()
        and not query.requires_grad
        and not key.requires_grad
        and not table.requires_grad
        and min(query.shape) > 0
        and query.numel() < MAX_LAUNCH_ELEMENTS
    )


if HAS_TRITON:

    @triton.jit
    def _rope_token_kernel(
        q,
        k,
        table,
        oq,
        ok,
        tokens: tl.constexpr,
        heads: tl.constexpr,
        head_tile: tl.constexpr,
        cores: tl.constexpr,
        head_dim: tl.constexpr,
        rotary_dim: tl.constexpr,
        rotary_half: tl.constexpr,
        tail_dim: tl.constexpr,
        channel_block: tl.constexpr,
    ):
        for token in range(tl.program_id(0), tokens, cores):
            head = tl.arange(0, head_tile)
            channel = tl.arange(0, channel_block)
            offset = (token * heads + head[:, None]) * head_dim + channel[None, :]
            mask = (head[:, None] < heads) & (channel[None, :] < rotary_half)
            cos = tl.load(table + token * rotary_dim + channel, channel < rotary_half, 0).to(tl.float32)
            sin = tl.load(table + token * rotary_dim + channel + rotary_half, channel < rotary_half, 0).to(tl.float32)
            q0 = tl.load(q + offset, mask, 0).to(tl.float32)
            q1 = tl.load(q + offset + rotary_half, mask, 0).to(tl.float32)
            k0 = tl.load(k + offset, mask, 0).to(tl.float32)
            k1 = tl.load(k + offset + rotary_half, mask, 0).to(tl.float32)
            tl.store(oq + offset, q0 * cos[None, :] + (-q1) * sin[None, :], mask)
            tl.store(oq + offset + rotary_half, q1 * cos[None, :] + q0 * sin[None, :], mask)
            tl.store(ok + offset, k0 * cos[None, :] + (-k1) * sin[None, :], mask)
            tl.store(ok + offset + rotary_half, k1 * cos[None, :] + k0 * sin[None, :], mask)
            tail_mask = (head[:, None] < heads) & (channel[None, :] < tail_dim)
            qt = tl.load(q + offset + rotary_dim, tail_mask, 0)
            kt = tl.load(k + offset + rotary_dim, tail_mask, 0)
            tl.store(oq + offset + rotary_dim, qt, tail_mask)
            tl.store(ok + offset + rotary_dim, kt, tail_mask)


def try_fused_partial_rope(
    query: torch.Tensor, key: torch.Tensor, table: torch.Tensor, rotary_dim: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse native H3 rotation with its 32 passthrough channels, or decline.

    RMSNorm remains the native NPU operator. The rotation computes both products of BF16 inputs
    and their sum in FP32 before the final BF16 conversion, matching
    the native npu_rotary_mul path on Ascend 910B.
    """
    if not HAS_TRITON or not _supported(query, key, table, rotary_dim):
        return None
    if not is_910b(query.device):
        return None
    tokens, heads, _ = query.shape
    output_q, output_k = torch.empty_like(query), torch.empty_like(key)
    _rope_token_kernel[(VECTOR_CORES,)](
        query,
        key,
        table,
        output_q,
        output_k,
        tokens,
        heads,
        triton.next_power_of_2(heads),
        VECTOR_CORES,
        _HEAD_DIM,
        _ROTARY_DIM,
        _ROTARY_HALF,
        _TAIL_DIM,
        _CHANNEL_BLOCK,
        enable_fp_fusion=False,
    )
    return output_q, output_k

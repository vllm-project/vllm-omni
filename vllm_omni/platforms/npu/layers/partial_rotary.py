# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact partial RoPE with token-wise table broadcast on Ascend 910B."""

import torch
from vllm.triton_utils import tl, triton

from vllm_omni.platforms.npu.layers.utils import is_910b


@triton.jit
def _rope_token_kernel(
    q, k, table, oq, ok, tokens: tl.constexpr, heads: tl.constexpr, head_tile: tl.constexpr, cores: tl.constexpr
):
    for token in range(tl.program_id(0), tokens, cores):
        head = tl.arange(0, head_tile)
        channel = tl.arange(0, 64)
        offset = (token * heads + head[:, None]) * 128 + channel[None, :]
        mask = (head[:, None] < heads) & (channel[None, :] < 48)
        cos = tl.load(table + token * 96 + channel, channel < 48, 0).to(tl.float32)
        sin = tl.load(table + token * 96 + channel + 48, channel < 48, 0).to(tl.float32)
        q0 = tl.load(q + offset, mask, 0).to(tl.float32)
        q1 = tl.load(q + offset + 48, mask, 0).to(tl.float32)
        k0 = tl.load(k + offset, mask, 0).to(tl.float32)
        k1 = tl.load(k + offset + 48, mask, 0).to(tl.float32)
        tl.store(oq + offset, q0 * cos[None, :] + (-q1) * sin[None, :], mask)
        tl.store(oq + offset + 48, q1 * cos[None, :] + q0 * sin[None, :], mask)
        tl.store(ok + offset, k0 * cos[None, :] + (-k1) * sin[None, :], mask)
        tl.store(ok + offset + 48, k1 * cos[None, :] + k0 * sin[None, :], mask)
        tail_mask = (head[:, None] < heads) & (channel[None, :] < 32)
        qt = tl.load(q + offset + 96, tail_mask, 0)
        kt = tl.load(k + offset + 96, tail_mask, 0)
        tl.store(oq + offset + 96, qt, tail_mask)
        tl.store(ok + offset + 96, kt, tail_mask)


def try_fused_partial_rope(
    query: torch.Tensor, key: torch.Tensor, table: torch.Tensor, rotary_dim: int
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse native H3 rotation with its 32 passthrough channels, or decline.

    RMSNorm remains the native NPU operator. The rotation computes both products of BF16 inputs
    and their sum in FP32 before the final BF16 conversion, matching
    the native npu_rotary_mul path on Ascend 910B.
    """
    if (
        rotary_dim != 96
        or query.ndim != 3
        or query.shape != key.shape
        or query.shape[-1] != 128
        or query.dtype != torch.bfloat16
        or key.dtype != query.dtype
        or table.dtype != query.dtype
        or query.device.type != "npu"
        or key.device != query.device
        or table.device != query.device
        or table.shape != (query.shape[0], 96)
        or any(not x.is_contiguous() for x in (query, key, table))
        or min(query.shape) <= 0
        or query.numel() >= 2**31
        or query.shape[1] > 64
        or any(x.requires_grad for x in (query, key, table))
    ):
        return None
    if not is_910b(query.device):
        return None
    tokens, heads, _ = query.shape
    output_q, output_k = torch.empty_like(query), torch.empty_like(key)
    _rope_token_kernel[(40,)](
        query,
        key,
        table,
        output_q,
        output_k,
        tokens,
        heads,
        triton.next_power_of_2(heads),
        40,
        enable_fp_fusion=False,
    )
    return output_q, output_k

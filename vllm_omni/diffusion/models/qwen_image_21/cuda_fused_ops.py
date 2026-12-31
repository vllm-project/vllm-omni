# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepare packed QKV for compiled Qwen-Image-2.1 decode."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _decode_qkv_kernel(
        qkv,
        q_weight,
        k_weight,
        freqs,
        prefix_k,
        prefix_v,
        q,
        k,
        v,
        target_rows,
        prefix_rows,
        eps,
        heads: tl.constexpr,
        block: tl.constexpr,
    ):
        start = tl.program_id(0) * block
        rows = start + tl.arange(0, block)
        dims = tl.arange(0, 128)
        output = rows[:, None] * 128 + dims[None, :]
        if start < target_rows:
            token = rows // heads
            base = token * (3 * heads) + rows % heads
            offsets = base[:, None] * 128 + dims[None, :]
            pairs = tl.load(freqs + token[:, None] * 128 + dims[None, :])
            cos, sin = tl.split(tl.reshape(pairs, (block, 64, 2)))
            for plane in tl.static_range(2):
                x = tl.load(qkv + offsets + plane * heads * 128).to(tl.float32)
                weight = tl.load((q_weight if plane == 0 else k_weight) + dims).to(tl.float32)
                inv_rms = tl.rsqrt(tl.sum(x * x, 1) / 128 + eps.to(tl.float32))
                norm = x * inv_rms[:, None] * weight[None, :]
                a, b = tl.split(tl.reshape(norm, (block, 64, 2)))
                rotated = tl.reshape(tl.join(a * cos - b * sin, a * sin + b * cos), (block, 128))
                if plane == 0:
                    tl.store(q + output, rotated)
                else:
                    tl.store(k + prefix_rows * 128 + output, rotated)
            tl.store(v + prefix_rows * 128 + output, tl.load(qkv + offsets + 2 * heads * 128))
        else:
            prefix = output - target_rows * 128
            tl.store(k + prefix, tl.load(prefix_k + prefix))
            tl.store(v + prefix, tl.load(prefix_v + prefix))


def prepare_decode_qkv(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    freqs: torch.Tensor,
    prefix_k: torch.Tensor,
    prefix_v: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Write rotated Q and prefixed K/V directly, keeping compiled RMSNorm and RoPE in FP32."""
    if not HAS_TRITON or qkv.device.type != "cuda" or torch.version.hip is not None or torch.is_grad_enabled():
        return None
    batch, tokens, width = qkv.shape
    _, prefix, heads, dim = prefix_k.shape
    block = 8
    if (
        batch != 1
        or dim != 128
        or heads % block != 0
        or qkv.numel() >= 2**31
        or (tokens + prefix) * heads * dim >= 2**31
        or width != 3 * heads * dim
        or prefix_k.shape[0] != 1
        or prefix_v.shape != prefix_k.shape
        or q_weight.shape != (dim,)
        or k_weight.shape != (dim,)
        or freqs.shape != (tokens, dim // 2)
        or freqs.dtype != torch.complex64
        or freqs.device != qkv.device
        or not freqs.is_contiguous()
    ):
        return None
    for tensor in (qkv, prefix_k, prefix_v, q_weight, k_weight):
        if tensor.dtype != torch.bfloat16 or tensor.device != qkv.device or not tensor.is_contiguous():
            return None
    q = qkv.new_empty((1, tokens, heads, dim))
    k = qkv.new_empty((1, tokens + prefix, heads, dim))
    v = torch.empty_like(k)
    _decode_qkv_kernel[((tokens + prefix) * heads // block,)](
        qkv,
        q_weight,
        k_weight,
        torch.view_as_real(freqs),
        prefix_k,
        prefix_v,
        q,
        k,
        v,
        tokens * heads,
        prefix * heads,
        eps,
        heads,
        block,
        num_warps=2,
    )
    return q, k, v

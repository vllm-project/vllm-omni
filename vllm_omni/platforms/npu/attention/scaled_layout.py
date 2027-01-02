# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused BF16 scaling and layout conversion for Ascend 950 prefix attention."""

from collections.abc import Callable

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms.npu import is_a5


@triton.jit
def _scale_transpose_kernel(
    x,
    y,
    length,
    heads: tl.constexpr,
    width: tl.constexpr,
    src_s,
    src_h,
    src_d,
    dst_s,
    dst_h,
    factor: tl.constexpr,
    rows: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tile % heads
    token = (tile // heads) * rows + tl.arange(0, rows)
    col = tl.arange(0, width)
    mask = token[:, None] < length
    src = token[:, None] * src_s + head * src_h + col[None, :] * src_d
    dst = token[:, None] * dst_s + head * dst_h + col[None, :]
    value = tl.load(x + src, mask=mask, other=0)
    fp32 = (value.to(tl.uint16, bitcast=True).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    bits = (fp32 * factor).to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    high = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC0, rounded)
    tl.store(y + dst, high.to(tl.uint16).to(tl.bfloat16, bitcast=True), mask=mask)


def _scale_transpose(x: torch.Tensor, *, to_bnsd: bool) -> torch.Tensor:
    """Swap sequence and head axes and round the rescaled values to nearest-even BF16."""
    seq, head = (1, 2) if to_bnsd else (2, 1)
    length, heads, width = x.size(seq), x.size(head), x.size(3)
    out = torch.empty(x.transpose(1, 2).shape, dtype=x.dtype, device=x.device)
    rows = 32
    _scale_transpose_kernel[(triton.cdiv(length, rows) * heads,)](
        x,
        out,
        length,
        heads,
        width,
        x.stride(seq),
        x.stride(head),
        x.stride(3),
        out.stride(head),
        out.stride(seq),
        1 / 256.0 if to_bnsd else 256.0,
        rows,
    )
    return out


def try_scaled_attention(
    forward: Callable[..., torch.Tensor],
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor | None:
    """Run the existing BNSD attention with head-first inputs, or decline before dispatch."""
    if (
        not HAS_TRITON
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or query.ndim != 4
        or key.ndim != 4
        or query.shape[0] != 1
        or query.shape[-1] != 128
        or key.shape[0] != 1
        or key.shape[2:] != query.shape[2:]
        or value.shape != key.shape
        or not 0 < key.shape[1] <= query.shape[1]
        or not query.shape[2]
        or query.numel() > 2**31 - 1
        or any(
            x.dtype != torch.bfloat16 or x.device != query.device or not x.is_contiguous() for x in (query, key, value)
        )
        or not is_a5(query.device)
    ):
        return None
    out = forward(
        _scale_transpose(query, to_bnsd=True),
        _scale_transpose(key, to_bnsd=True),
        _scale_transpose(value, to_bnsd=True),
        attn_mask=None,
        opt_mode="manual",
        op_type="fused_attn_score",
        layout="BNSD",
        head_first=True,
        scale=softmax_scale * 256.0**2,
    )
    return _scale_transpose(out, to_bnsd=False)

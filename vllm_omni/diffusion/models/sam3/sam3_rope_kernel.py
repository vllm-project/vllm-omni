# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

_ROWS_PER_PROGRAM = 8

if HAS_TRITON:

    @triton.jit
    def _rope_pairs_kernel(
        x_ptr,
        cos_ptr,
        sin_ptr,
        out_ptr,
        seq_len,
        heads,
        x_sb,
        x_sh,
        x_ss,
        o_sb,
        o_sh,
        o_ss,
        dim: tl.constexpr,
        rows: tl.constexpr,
    ):
        block, batch_head = tl.program_id(0), tl.program_id(1)
        b, h = batch_head // heads, batch_head % heads
        t = block * rows + tl.arange(0, rows)[:, None]
        j = tl.arange(0, dim)[None, :]
        mask = t < seq_len
        x = tl.load(x_ptr + b * x_sb + h * x_sh + t * x_ss + j, mask=mask).to(tl.float32)
        partner = tl.load(x_ptr + b * x_sb + h * x_sh + t * x_ss + (j ^ 1), mask=mask).to(tl.float32)
        cos = tl.load(cos_ptr + t * dim + j, mask=mask)
        sin = tl.load(sin_ptr + t * dim + j, mask=mask)
        rotated = tl.where(j % 2 == 0, -partner, partner)
        tl.store(
            out_ptr + b * o_sb + h * o_sh + t * o_ss + j,
            (x * cos + rotated * sin).to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def can_use_rope_kernel(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> bool:
    if not HAS_TRITON or torch.version.hip is None or not x.is_cuda or x.dim() != 4 or x.stride(-1) != 1:
        return False
    _, _, tokens, dim = x.shape
    shape_ok = cos.shape == (1, tokens, dim) == sin.shape and dim % 2 == 0 and dim & (dim - 1) == 0
    return shape_ok and cos.dtype == sin.dtype == torch.float32


def rope_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    batch, heads, tokens, dim = x.shape
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    grid = (triton.cdiv(tokens, _ROWS_PER_PROGRAM), batch * heads)
    _rope_pairs_kernel[grid](
        x, cos[0].contiguous(), sin[0].contiguous(), out, tokens, heads,
        *x.stride()[:3], *out.stride()[:3], dim=dim, rows=_ROWS_PER_PROGRAM, num_warps=1,
    )  # fmt: skip
    return out

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused FP32 accumulator updates for maskless multiview attention."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, tldevice, triton

if HAS_TRITON:

    @triton.jit
    def _indexed_merge_kernel(
        acc_ptr,
        acc_lse_ptr,
        out_ptr,
        lse_ptr,
        indices_ptr,
        rows,
        stride_acc_row,
        stride_acc_head,
        stride_acc_dim,
        stride_acc_lse_row,
        stride_acc_lse_head,
        stride_out_row,
        stride_out_head,
        stride_out_dim,
        stride_lse_row,
        stride_lse_head,
        stride_indices,
        heads: tl.constexpr,
        head_dim: tl.constexpr,
        block_rows: tl.constexpr,
        block_dim: tl.constexpr,
        initialize: tl.constexpr,
        identity: tl.constexpr,
    ):
        source_row = tl.program_id(0).to(tl.int64) * block_rows + tl.arange(0, block_rows).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        dim = tl.arange(0, block_dim).to(tl.int64)
        valid_row = source_row < rows
        if identity:
            destination_row = source_row
        else:
            destination_row = tl.load(indices_ptr + source_row * stride_indices, mask=valid_row, other=0).to(tl.int64)

        out_offset = source_row[:, None] * stride_out_row + head * stride_out_head + dim[None, :] * stride_out_dim
        valid = valid_row[:, None] & (dim[None, :] < head_dim)
        branch_out = tl.load(out_ptr + out_offset, mask=valid, other=0.0).to(tl.float32)
        branch_lse = tl.load(
            lse_ptr + source_row * stride_lse_row + head * stride_lse_head,
            mask=valid_row,
            other=0.0,
        ).to(tl.float32)
        acc_offset = destination_row[:, None] * stride_acc_row + head * stride_acc_head + dim[None, :] * stride_acc_dim
        acc_lse_offset = destination_row * stride_acc_lse_row + head * stride_acc_lse_head

        if initialize:
            merged_out = branch_out
            merged_lse = branch_lse
        else:
            old_out = tl.load(acc_ptr + acc_offset, mask=valid, other=0.0).to(tl.float32)
            old_lse = tl.load(acc_lse_ptr + acc_lse_offset, mask=valid_row, other=0.0).to(tl.float32)

            # Match merge_step's sigmoid/logsigmoid recurrence in FP32. The
            # explicit -inf branch guard also drops a backend's undefined/NaN
            # output when that branch contributes no keys.
            branch_absent = branch_lse == -float("inf")
            # Match the actual torch.compile lowering of merge_step. Inductor
            # uses Triton's fast sigmoid and permits contraction of the
            # multiply/subtract below; eager PyTorch has different rounding.
            weight = tl.sigmoid(branch_lse - old_lse)
            candidate_out = old_out - weight[:, None] * (old_out - branch_out)
            merged_out = tl.where(branch_absent[:, None], old_out, candidate_out)

            delta = old_lse - branch_lse
            log_sigmoid = tl.minimum(delta, 0.0) - tldevice.log1p(tldevice.exp(-tl.abs(delta)))
            candidate_lse = old_lse - log_sigmoid
            merged_lse = tl.where(branch_absent, old_lse, candidate_lse)

        tl.store(acc_ptr + acc_offset, merged_out, mask=valid)
        tl.store(acc_lse_ptr + acc_lse_offset, merged_lse, mask=valid_row)


def try_fused_indexed_merge_(
    acc: torch.Tensor,
    acc_lse: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    indices: torch.Tensor,
    *,
    initialize: bool,
    identity: bool,
    block_rows: int = 16,
) -> bool:
    """Update unique accumulator rows from one pass, or request fallback.

    ``lse`` follows the pass-kernel ``[rows, heads]`` contract and may be a
    noncontiguous transposed view of FlashAttention's native result. The planner
    guarantees that ``indices`` contains unique rows within a pass, so every
    program owns its destination and the in-place stores are race-free.
    """
    tensors = (acc, acc_lse, out, lse, indices)
    if out.ndim != 3:
        return False
    rows, heads, head_dim = out.shape
    if (
        not HAS_TRITON
        or not all(t.is_cuda and t.device == acc.device and t.layout == torch.strided for t in tensors)
        or acc.device.index != torch.accelerator.current_device_index()
        or acc.dtype != torch.float32
        or acc_lse.dtype != torch.float32
        or out.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or lse.dtype != torch.float32
        or indices.dtype not in (torch.int32, torch.int64)
        or acc.ndim != 3
        or acc_lse.shape != acc.shape[:2]
        or out.shape[1:] != acc.shape[1:]
        or lse.shape != (rows, heads)
        or indices.ndim != 1
        or indices.numel() != rows
        or rows == 0
        or not 0 < head_dim <= 256
        or block_rows not in (4, 8, 16, 32)
        or any(stride < 0 for tensor in tensors for stride in tensor.stride())
    ):
        return False

    _indexed_merge_kernel[(triton.cdiv(rows, block_rows), heads)](
        acc,
        acc_lse,
        out,
        lse,
        indices,
        rows,
        *acc.stride(),
        *acc_lse.stride(),
        *out.stride(),
        *lse.stride(),
        indices.stride(0),
        heads=heads,
        head_dim=head_dim,
        block_rows=block_rows,
        block_dim=triton.next_power_of_2(head_dim),
        initialize=initialize,
        identity=identity,
        num_warps=8 if block_rows >= 16 else 4,
        enable_fp_fusion=True,
    )
    return True

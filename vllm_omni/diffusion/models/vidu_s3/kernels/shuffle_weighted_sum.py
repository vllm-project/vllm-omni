# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from SGLang's kernels/ops/moe/shuffle_weighted_sum.py.
# ruff: noqa: N803  # Triton kernel arguments keep the math names X, M, K, BLOCK_*
"""Reduce routed rows while skipping inactive permutation entries."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

from vllm_omni.platforms import current_omni_platform


@triton.jit(do_not_specialize=["rows", "weight_stride0", "weight_stride1"])
def _shuffle_weighted_sum_kernel(
    inputs,
    output,
    permutation,
    weights,
    width: tl.constexpr,
    rows,
    topk: tl.constexpr,
    input_stride: tl.constexpr,
    output_stride: tl.constexpr,
    weight_stride0,
    weight_stride1,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.full((BLOCK,), 0, tl.float32)
    for slot in range(topk):
        row = tl.load(permutation + token * topk + slot).to(tl.int64)
        active = (row >= 0) & (row < rows)
        values = tl.load(
            inputs + row * input_stride + columns,
            mask=active & (columns < width),
            other=0,
        ).to(tl.float32)
        factor = tl.load(
            weights + token * weight_stride0 + slot * weight_stride1,
            mask=active,
            other=0,
        ).to(tl.float32)
        total += values * factor
    tl.store(
        output + token.to(tl.int64) * output_stride + columns,
        total,
        mask=columns < width,
    )


def shuffle_weighted_sum(
    inputs: torch.Tensor,
    output: torch.Tensor,
    permutation: torch.Tensor,
    weights: torch.Tensor,
) -> None:
    """Sum mapped rows with per-slot weights, skipping inactive permutation entries.

    ``inputs``: [dispatched_rows, hidden]
    ``output``: [tokens, hidden]
    ``permutation``: [tokens, top_k] int32 reverse_indices from dispatch
    ``weights``: [tokens, top_k] float32
    """
    assert inputs.ndim == output.ndim == weights.ndim == 2
    assert inputs.shape[1] == output.shape[1]
    assert permutation.shape == weights.shape
    assert permutation.shape[0] == output.shape[0]
    if output.numel() == 0:
        return
    if inputs.device.type == "npu":
        if inputs.shape[0] == 0:
            output.zero_()
            return
        active = (permutation >= 0) & (permutation < inputs.shape[0])
        indices = torch.where(active, permutation, 0).long()
        result = output.new_zeros(output.shape, dtype=torch.float32)
        for slot in range(permutation.shape[1]):
            factor = torch.where(active[:, slot], weights[:, slot], 0)
            values = torch.where(active[:, slot, None], inputs[indices[:, slot]].float(), 0)
            result += values * factor[:, None]
        output.copy_(result)
        return
    tokens, hidden = output.shape
    topk = permutation.shape[1]
    rows = inputs.shape[0]
    block = max(16, triton.next_power_of_2(hidden) if hidden <= 1024 else 128)
    n_col_blocks = triton.cdiv(hidden, block)
    with current_omni_platform.device(inputs.device):
        _shuffle_weighted_sum_kernel[(tokens, n_col_blocks)](
            inputs,
            output,
            permutation.contiguous(),
            weights.contiguous(),
            hidden,
            rows,
            topk,
            inputs.stride(0),
            output.stride(0),
            weights.stride(0),
            weights.stride(1),
            block,
            num_warps=4,
            enable_fp_fusion=False,
        )

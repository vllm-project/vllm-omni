# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Released MAGI-2, CUDA SM80. Project video rows straight into BF16 residuals."""

import torch
from torch import nn
from vllm.triton_utils import tl, triton

from vllm_omni.platforms import current_omni_platform


@triton.jit
def _project_video(
    X, Indices, Weight, Bias, Out, rows, stride: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr
):
    pid = tl.program_id(0)
    m = (pid // (N // BN)) * BM + tl.arange(0, BM)
    n = (pid % (N // BN)) * BN + tl.arange(0, BN)
    src = tl.load(Indices + m, mask=m < rows, other=0)
    bias = tl.load(Bias + n)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for start in tl.static_range(0, 48, 16):
        k = start + tl.arange(0, 16)
        x = tl.load(X + src[:, None] * stride + k[None, :])
        w = tl.load(Weight + n[:, None] * 48 + k[None, :])
        acc = tl.dot(x, tl.trans(w), acc, input_precision="ieee")
    dst = Out + m[:, None].to(tl.int64) * N + n[None, :]
    tl.store(dst, acc + bias[None, :], mask=m[:, None] < rows)


def try_project_video(x: torch.Tensor, index: torch.Tensor, linear: nn.Linear, out: torch.Tensor) -> bool:
    """Return False before launch for unsupported layouts, modules or precision policies."""
    if (
        type(linear) is not nn.Linear
        or linear.training
        or linear._forward_pre_hooks
        or linear._forward_hooks
        or torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.get_float32_matmul_precision() != "highest"
        or not x.is_cuda
        or x.dtype != torch.float32
        or x.ndim != 2
        or x.size(1) < 48
        or x.stride(1) != 1
        or index.ndim != 1
        or index.dtype != torch.int64
        or not index.is_contiguous()
        or index.numel() == 0
        or out.shape != (index.numel(), 24576)
        or out.dtype != torch.bfloat16
        or not out.is_contiguous()
    ):
        return False
    weight, bias = linear.weight, linear.bias
    if (
        weight.shape != (24576, 48)
        or bias is None
        or bias.shape != (24576,)
        or weight.dtype != torch.float32
        or bias.dtype != torch.float32
        or not weight.is_contiguous()
        or not bias.is_contiguous()
        or not (out.device == index.device == weight.device == bias.device == x.device)
        or torch.accelerator.current_device_index() != x.get_device()
    ):
        return False
    capability = current_omni_platform.get_device_capability(x.get_device())
    if capability is None or (capability.major, capability.minor) != (8, 0):
        return False

    bm, bn = 64, 128
    grid = (triton.cdiv(index.numel(), bm) * (24576 // bn),)
    _project_video[grid](
        x, index, weight, bias, out, index.numel(), x.stride(0), 24576, bm, bn, num_warps=4, num_stages=1
    )
    return True

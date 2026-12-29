# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend 950 mHC kernels for MAGI-2."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms.npu import is_a5

_cann = getattr(getattr(tl, "extra", None), "cann", None) if HAS_TRITON else None
extract_slice = getattr(getattr(_cann, "extension", None), "extract_slice", None)
_FORMAT_ND = 2
# With one program per token, each launch grid must fit in the 16-bit coreDim field.
_MAX_TOKENS_PER_LAUNCH = 65535


@triton.jit
def _pre_mix_kernel(streams, read, output, token_offset, width: tl.constexpr, block: tl.constexpr):
    t = tl.program_id(0).to(tl.int64) + token_offset
    w64 = tl.full((), width, tl.int64)
    # A wider load would read past the last token's gates.
    gates = tl.load(read + 4 * t + tl.arange(0, 4)).to(tl.float32)
    g0 = extract_slice(gates, offsets=(0,), sizes=(1,), strides=(1,))
    g1 = extract_slice(gates, offsets=(1,), sizes=(1,), strides=(1,))
    g2 = extract_slice(gates, offsets=(2,), sizes=(1,), strides=(1,))
    g3 = extract_slice(gates, offsets=(3,), sizes=(1,), strides=(1,))
    for part in tl.static_range(width // block):
        c = part * block + tl.arange(0, block)
        src = streams + t * (4 * w64) + c
        acc = tl.load(src).to(tl.float32) * g0
        acc = acc + tl.load(src + w64).to(tl.float32) * g1
        acc = acc + tl.load(src + 2 * w64).to(tl.float32) * g2
        acc = acc + tl.load(src + 3 * w64).to(tl.float32) * g3
        tl.store(output + t * w64 + c, acc.to(tl.bfloat16))


def mhc_kernels_supported(s: torch.Tensor) -> bool:
    """Check the device and layout required by the fixed-offset pre mix."""
    import torch_npu

    return (
        extract_slice is not None
        and is_a5(s.device)
        and s.ndim == 3
        and s.shape[1:] == (4, 6144)
        and s.shape[0] > 0
        and s.is_contiguous()
        and torch_npu.get_npu_format(s) == _FORMAT_ND
    )


def mhc_pre(
    s: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return read gates, write gates and unnormalized residual logits."""
    import torch_npu

    # MAGI-2 uses unscaled RMSNorm and unit logit scales.
    # Recompute the mix because fused Pre skips the BF16 gate rounding used by MAGI-2.
    _, post, res, _, _, read = torch_npu.npu_mhc_pre(
        s, weight, bias.new_ones(3), bias, gamma=None, norm_eps=1e-6, hc_eps=0.0, out_flag=1
    )
    return read.bfloat16(), post.bfloat16(), res


def mhc_sinkhorn(logits: torch.Tensor, streams: int, eps: float, iterations: int, dtype: torch.dtype) -> torch.Tensor:
    """Balance the residual mixing matrix in FP32."""
    import torch_npu

    # Grouped projections pass a strided slice of the logits.
    logits = logits.view(len(logits), streams, streams).contiguous()
    matrix = torch_npu.npu_mhc_sinkhorn(logits, eps=eps, num_iters=iterations, out_flag=0)
    if isinstance(matrix, (tuple, list)):
        matrix = matrix[0]
    # CANN ends with column normalization. MAGI-2 requires one final row normalization.
    return (matrix / (matrix.sum(dim=-1, keepdim=True) + eps)).to(dtype)


def mhc_pre_mix(s: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
    """Mix four streams into one branch input with FP32 accumulation."""
    rows, _, features = s.shape
    gates = coefficients.contiguous().view(rows, 4)
    mixed = s.new_empty((rows, features))
    for offset in range(0, rows, _MAX_TOKENS_PER_LAUNCH):
        chunk = min(_MAX_TOKENS_PER_LAUNCH, rows - offset)
        _pre_mix_kernel[(chunk,)](s, gates, mixed, offset, features, features)
    return mixed


def mhc_post_mix(s: torch.Tensor, branch: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
    """Apply ``h_res @ s + h_post[..., None] * branch[:, None]``."""
    import torch_npu

    # Post expects [source, destination]. MAGI-2 stores [destination, source].
    return torch_npu.npu_mhc_post(s, h_res.float().transpose(1, 2).contiguous(), branch.contiguous(), h_post.float())


__all__ = ["mhc_kernels_supported", "mhc_post_mix", "mhc_pre", "mhc_pre_mix", "mhc_sinkhorn"]

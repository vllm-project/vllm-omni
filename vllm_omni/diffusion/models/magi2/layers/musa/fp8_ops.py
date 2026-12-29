# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""MUSA W8A8 block-128 grouped projections for MAGI-2.

The released checkpoint stores FP8 E4M3 weights with FP32 block-128 inverse
scales.  MATE's ragged grouped GEMM consumes those weights in place; dynamic
per-token-group activation quantization supplies the A operand.  This module
keeps the platform and MATE checks in one place so the reference path remains
available when the kernel or a tensor layout is unsupported.
"""

from __future__ import annotations

import os

import torch
from vllm.logger import init_logger

from vllm_omni.platforms import current_omni_platform

from ...execution_policy import deterministic
from .offline_fp8 import FP8_BLOCK_SIZE

logger = init_logger(__name__)


def _mate_grouped_gemm():
    try:
        from mate.gemm import ragged_m_moe_gemm_8bit
    except (ImportError, AttributeError, OSError) as exc:
        logger.warning_once("MUSA W8A8 MATE grouped GEMM unavailable: %s", exc)
        return None
    return ragged_m_moe_gemm_8bit


def _mate_grouped_gemm_swiglu():
    try:
        from mate.gemm import ragged_m_moe_gemm_swiglu_8bit
    except (ImportError, AttributeError, OSError) as exc:
        logger.warning_once("MUSA W8A8 MATE fused SwiGLU unavailable: %s", exc)
        return None
    return ragged_m_moe_gemm_swiglu_8bit


def _per_token_group_quant_fp8(x: torch.Tensor):
    from vllm_musa.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8

    return per_token_group_quant_fp8(
        x,
        group_size=FP8_BLOCK_SIZE,
        eps=1e-10,
        column_major_scales=False,
        use_ue8m0=False,
    )


def _group_counts(
    *,
    rows: int,
    num_modality: int,
    device: torch.device,
    group_sizes: torch.Tensor | None,
    modality_dispatcher: object | None,
) -> torch.Tensor | None:
    if num_modality == 1:
        return torch.full((1,), rows, dtype=torch.int32, device=device)
    if group_sizes is not None:
        counts = group_sizes
    else:
        counts = getattr(modality_dispatcher, "group_size", None)
        if counts is None and isinstance(modality_dispatcher, (list, tuple)):
            counts = torch.tensor(modality_dispatcher, dtype=torch.int32, device=device)
    if counts is None:
        return None
    if counts.dtype != torch.int32:
        counts = counts.to(torch.int32)
    if counts.device != device:
        counts = counts.to(device)
    return counts.contiguous()


def musa_w8a8_grouped_linear(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    *,
    num_modality: int,
    group_sizes: torch.Tensor | None = None,
    modality_dispatcher: object | None = None,
) -> torch.Tensor | None:
    """Apply a modality-grouped block-128 FP8 linear with MATE on MUSA.

    ``None`` means the caller must use the portable dequantize-and-matmul
    reference.  The function is deliberately side-effect free and always
    attempts the MATE path on MUSA; callers select which projections are
    allowed to use W8A8.
    """

    if not (
        current_omni_platform.is_musa()
        and tensor.device.type == current_omni_platform.device_type
        and tensor.ndim == 2
        and tensor.dtype == torch.bfloat16
        and weight.dtype == torch.float8_e4m3fn
        and os.environ.get("MAGI2_DETERMINISTIC", "0") != "1"
        and not deterministic()
        and not torch.compiler.is_compiling()
    ):
        return None

    gemm = _mate_grouped_gemm()
    if gemm is None:
        return None

    out_features, in_features = weight.shape
    if out_features % num_modality or out_features % (num_modality * FP8_BLOCK_SIZE) or in_features % FP8_BLOCK_SIZE:
        return None
    local_out = out_features // num_modality
    expected_scales = (num_modality * local_out // FP8_BLOCK_SIZE, in_features // FP8_BLOCK_SIZE)
    if tuple(weight_scale_inv.shape) != expected_scales:
        return None

    rows = tensor.shape[0]
    if rows == 0:
        return torch.empty((0, local_out), dtype=tensor.dtype, device=tensor.device)

    counts = _group_counts(
        rows=rows,
        num_modality=num_modality,
        device=tensor.device,
        group_sizes=group_sizes,
        modality_dispatcher=modality_dispatcher,
    )
    if counts is None:
        return None

    x = tensor if tensor.is_contiguous() else tensor.contiguous()
    try:
        x_q, x_s = _per_token_group_quant_fp8(x)
    except ImportError:
        return None

    weight_3d = weight.view(num_modality, local_out, in_features)
    scales_3d = weight_scale_inv.view(num_modality, local_out // FP8_BLOCK_SIZE, in_features // FP8_BLOCK_SIZE)
    if not weight_3d.is_contiguous():
        weight_3d = weight_3d.contiguous()
    if not scales_3d.is_contiguous():
        scales_3d = scales_3d.contiguous()

    out = torch.empty((rows, local_out), dtype=torch.bfloat16, device=tensor.device)
    gemm(
        (x_q, x_s),
        (weight_3d, scales_3d),
        counts,
        out,
        gemm_mode="per_expert",
        major_a_mode="K",
        major_b_mode="K",
        scale_granularity_mnk=(1, FP8_BLOCK_SIZE, FP8_BLOCK_SIZE),
        backend="mubin",
    )
    return out


def musa_w8a8_grouped_linear_swiglu(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    *,
    num_modality: int,
    group_sizes: torch.Tensor | None = None,
    modality_dispatcher: object | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse gate/up GEMM, SwiGLU7 and activation quantization on MUSA.

    The returned pair is already expert-sorted FP8 activation and block-128
    activation scales, ready for the W2 grouped GEMM.  ``None`` means the
    caller should use the unfused gate/up + SwiGLU + W2 path.
    """

    if not (
        current_omni_platform.is_musa()
        and tensor.device.type == current_omni_platform.device_type
        and tensor.ndim == 2
        and tensor.dtype == torch.bfloat16
        and weight.dtype == torch.float8_e4m3fn
        and os.environ.get("MAGI2_DETERMINISTIC", "0") != "1"
        and not deterministic()
        and not torch.compiler.is_compiling()
    ):
        return None

    kernel = _mate_grouped_gemm_swiglu()
    if kernel is None:
        return None

    out_features, in_features = weight.shape
    if (
        out_features % num_modality
        or (out_features // num_modality) % (2 * FP8_BLOCK_SIZE)
        or in_features % FP8_BLOCK_SIZE
    ):
        return None
    local_out = out_features // num_modality
    expected_scales = (out_features // FP8_BLOCK_SIZE, in_features // FP8_BLOCK_SIZE)
    if tuple(weight_scale_inv.shape) != expected_scales:
        return None

    rows = tensor.shape[0]
    if rows == 0:
        return (
            torch.empty((0, local_out // 2), dtype=torch.float8_e4m3fn, device=tensor.device),
            torch.empty((0, local_out // 2 // FP8_BLOCK_SIZE), dtype=torch.float32, device=tensor.device),
        )

    counts = _group_counts(
        rows=rows,
        num_modality=num_modality,
        device=tensor.device,
        group_sizes=group_sizes,
        modality_dispatcher=modality_dispatcher,
    )
    if counts is None:
        return None

    x = tensor if tensor.is_contiguous() else tensor.contiguous()
    try:
        x_q, x_s = _per_token_group_quant_fp8(x)
    except ImportError:
        return None

    weight_3d = weight.view(num_modality, local_out, in_features)
    scales_3d = weight_scale_inv.view(num_modality, local_out // FP8_BLOCK_SIZE, in_features // FP8_BLOCK_SIZE)
    if not weight_3d.is_contiguous():
        weight_3d = weight_3d.contiguous()
    if not scales_3d.is_contiguous():
        scales_3d = scales_3d.contiguous()

    try:
        fused = kernel(
            (x_q, x_s),
            (weight_3d, scales_3d),
            counts,
            gemm_mode="per_expert",
            scale_granularity_mnk=(1, FP8_BLOCK_SIZE, FP8_BLOCK_SIZE),
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
        )
    except (RuntimeError, NotImplementedError):
        return None
    if fused is None:
        return None
    return fused[0], fused[1]


def musa_w8a8_grouped_linear_quantized_input(
    x_q: torch.Tensor,
    x_s: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    *,
    num_modality: int,
    group_sizes: torch.Tensor | None = None,
    modality_dispatcher: object | None = None,
) -> torch.Tensor | None:
    """Apply a grouped block-128 W8A8 linear to pre-quantized activation."""

    if not (
        current_omni_platform.is_musa()
        and x_q.device.type == current_omni_platform.device_type
        and x_q.ndim == 2
        and x_q.dtype == torch.float8_e4m3fn
        and x_s.dtype == torch.float32
        and weight.dtype == torch.float8_e4m3fn
        and os.environ.get("MAGI2_DETERMINISTIC", "0") != "1"
        and not deterministic()
        and not torch.compiler.is_compiling()
    ):
        return None

    gemm = _mate_grouped_gemm()
    if gemm is None:
        return None

    out_features, in_features = weight.shape
    if out_features % num_modality or out_features % (num_modality * FP8_BLOCK_SIZE) or in_features % FP8_BLOCK_SIZE:
        return None
    local_out = out_features // num_modality
    expected_scales = (
        num_modality * local_out // FP8_BLOCK_SIZE,
        in_features // FP8_BLOCK_SIZE,
    )
    if tuple(weight_scale_inv.shape) != expected_scales:
        return None

    rows = x_q.shape[0]
    if tuple(x_s.shape) != (rows, in_features // FP8_BLOCK_SIZE):
        return None
    if rows == 0:
        return torch.empty((0, local_out), dtype=torch.bfloat16, device=x_q.device)

    counts = _group_counts(
        rows=rows,
        num_modality=num_modality,
        device=x_q.device,
        group_sizes=group_sizes,
        modality_dispatcher=modality_dispatcher,
    )
    if counts is None:
        return None

    weight_3d = weight.view(num_modality, local_out, in_features)
    scales_3d = weight_scale_inv.view(num_modality, local_out // FP8_BLOCK_SIZE, in_features // FP8_BLOCK_SIZE)
    if not weight_3d.is_contiguous():
        weight_3d = weight_3d.contiguous()
    if not scales_3d.is_contiguous():
        scales_3d = scales_3d.contiguous()

    out = torch.empty((rows, local_out), dtype=torch.bfloat16, device=x_q.device)
    gemm(
        (x_q, x_s),
        (weight_3d, scales_3d),
        counts,
        out,
        gemm_mode="per_expert",
        major_a_mode="K",
        major_b_mode="K",
        scale_granularity_mnk=(1, FP8_BLOCK_SIZE, FP8_BLOCK_SIZE),
        backend="mubin",
    )
    return out


__all__ = [
    "musa_w8a8_grouped_linear",
    "musa_w8a8_grouped_linear_quantized_input",
    "musa_w8a8_grouped_linear_swiglu",
]

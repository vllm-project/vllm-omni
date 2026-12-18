# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared NPU MX (microscaling) quantization ops.

Thin, lazily-importing wrappers around the torch_npu MX operators so model
code (e.g. MAGI-2 grouped linears / multi-head MoE experts) can reuse the
exact op calling conventions of the MXFP8/MXFP4 linear methods without
importing torch_npu at module import time (CPU tests must stay importable).
"""

from __future__ import annotations

import torch


def npu_mx_quantize(tensor_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D ``(N, K)`` tensor to MX FP8 with per-32 E8M0 scales.

    Returns ``(fp8 (N, K), scale (N, ceil(K/32/2), 2) uint8)`` — the scale is
    the N-major layout ``npu_dynamic_mx_quant`` emits (paired E8M0 blocks),
    which ``npu_quant_matmul`` consumes as-is. Mirrors the op call in
    ``NPUMxfp8LinearMethod._quantize_activation`` /
    ``NPUMxfp8OnlineLinearMethod.process_weights_after_loading``.
    """
    import torch_npu

    return torch_npu.npu_dynamic_mx_quant(tensor_2d, dst_type=torch_npu.float8_e4m3fn)


def npu_mx_quant_matmul(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    output_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """MX FP8 GEMM with the canonical prepared layouts.

    ``weight`` is ``(N, K)`` float8_e4m3fn and ``weight_scale`` is
    ``(N, K_groups/2, 2)`` uint8 (float8_e8m0fnu bits — exactly what
    ``npu_dynamic_mx_quant`` returns). Both are transposed to the K-major
    GEMM orientation as views, mirroring the validated MXFP4
    ``_quant_matmul`` convention: the op pairs a transposed-view x2 with a
    transposed-view scale.
    """
    import torch_npu

    if bias is not None and bias.dtype != torch.float32:
        bias = bias.to(torch.float32)
    return torch_npu.npu_quant_matmul(
        x_q,
        weight.transpose(0, 1),
        weight_scale.transpose(0, 1),
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale=x_scale,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        bias=bias,
        output_dtype=output_dtype,
        group_sizes=[1, 1, 32],
    )


def npu_w4a8_quantize(tensor_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D ``(M, K)`` activation to MX FP8 for the W4A8 GEMM.

    Returns ``(fp8 (M, K), scale (M, K_groups/2, 2) uint8)`` — the N-major
    paired-E8M0 layout ``npu_dynamic_mx_quant`` emits. Mirrors the
    activation call in ``_npu_w4a8_matmul`` (mxfp4_config), i.e. the W4A8
    step of the W4A4 fallback path.
    """
    import torch_npu

    return torch_npu.npu_dynamic_mx_quant(
        tensor_2d,
        dst_type=torch_npu.float8_e4m3fn,
        axis=-1,
        block_size=32,
        round_mode="rint",
        scale_alg=0,
    )


def npu_w4a8_quant_matmul(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    output_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """MX W4A8 GEMM: FP8 activations against prepared MXFP4 weights (N, K).

    ``weight`` is ``(N, K/2)`` packed FP4 pairs (uint8 storage on current
    runtimes — semantically float4_e2m1fn_x2, one byte per two FP4 values)
    and ``weight_scale`` is ``(N, K_groups/2, 2)`` uint8 (float8_e8m0fnu
    bits) — the same N-major layouts the W4A4 MXFP4 methods store; both are
    transposed to the K-major GEMM orientation as views. The mixed FP8/FP4
    kernel only emits a BF16 output/bias pair, so the result is cast back
    to ``output_dtype``. Mirrors the op call in ``_npu_w4a8_matmul``
    (mxfp4_config).
    """
    import torch_npu

    if bias is not None:
        bias = bias.to(torch.bfloat16).reshape(1, -1)
    if weight.storage_offset() or weight.untyped_storage().nbytes() != weight.numel() * weight.element_size():
        # Same sub-byte-packed hazard as the int4 GEMM (w4a8_ops): the aclnn
        # kernel misreads a packed weight sliced out of a larger storage
        # (per-expert / per-modality stacks), so hand it a compact copy.
        # Scale slices are byte-aligned and unaffected.
        weight = weight.clone()
    output = torch_npu.npu_quant_matmul(
        x_q,
        weight.transpose(0, 1),
        weight_scale.transpose(0, 1),
        scale_dtype=torch_npu.float8_e8m0fnu,
        x2_dtype=torch_npu.float4_e2m1fn_x2,
        pertoken_scale=x_scale,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        bias=bias,
        output_dtype=torch.bfloat16,
        group_sizes=[0, 0, 32],
    )
    return output if output.dtype == output_dtype else output.to(output_dtype)


def npu_w4a8_pack_weight(weight_2d: torch.Tensor, *, scale_alg: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D ``(N, K)`` BF16 weight into N-major MXFP4 GEMM operands.

    Returns ``(fp4 (N, K/2) packed pairs, scale (N, K_groups/2, 2) uint8)`` —
    the canonical layouts ``npu_w4a8_quant_matmul`` (and the W4A4
    ``_quant_matmul``) consume. On current runtimes (validated: torch_npu
    2.10.0.post4 / CANN 9.2.1) the packed FP4 data comes back labeled
    ``uint8`` with one byte holding two FP4 values — byte-identical to
    ``float4_e2m1fn_x2`` storage, which the GEMM selects via ``x2_dtype``;
    per-row E8M0 scales keep independently quantized row blocks (e.g.
    stacked experts) independent. Mirrors the weight prep of
    ``NPUMxfp4OnlineLinearMethod`` / ``_npu_quantize_mxfp4``.
    """
    import torch_npu

    # Universal Optimal Scaling (Qmax=7.25) for scale_alg == 2 — same
    # convention as _npu_quantize_mxfp4 in mxfp4_config.
    scale_kwargs = {"dst_type_max": 7.25} if scale_alg == 2 else {}
    weight_fp4, scale_raw = torch_npu.npu_dynamic_mx_quant(
        weight_2d,
        dst_type=torch_npu.float4_e2m1fn_x2,
        axis=-1,
        block_size=32,
        round_mode="rint",
        scale_alg=scale_alg,
        **scale_kwargs,
    )
    return weight_fp4, scale_raw.reshape(weight_2d.shape[0], -1, 2).contiguous()


__all__ = [
    "npu_mx_quant_matmul",
    "npu_mx_quantize",
    "npu_w4a8_pack_weight",
    "npu_w4a8_quant_matmul",
    "npu_w4a8_quantize",
]

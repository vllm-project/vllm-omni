# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared NPU INT8 (W8A8) quantization ops.

Thin, lazily-importing wrappers around the torch_npu INT8 operators so model
code (e.g. MAGI-2 grouped linears / multi-head MoE experts) can reuse the
exact op calling conventions of the NPU int8 linear methods without importing
torch_npu at module import time (CPU tests must stay importable).

INT8 format: symmetric integer weights with a per-output-channel ``float32``
scale (one scale per row of the ``(N, K)`` checkpoint layout) and dynamic
per-token activation scales — the format produced/consumed by
``torch_npu.npu_dynamic_quant`` + ``torch_npu.npu_quant_matmul`` in
``NPUInt8OnlineLinearMethod``.
"""

from __future__ import annotations

import torch


def npu_int8_quantize(tensor_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize a 2-D ``(M, K)`` tensor to symmetric INT8.

    Returns ``(int8 (M, K), per-token scale float32)``. Mirrors the activation
    call in ``NPUInt8OnlineLinearMethod.apply``; passing a BF16 weight instead
    yields the per-output-channel weight quantization used by its
    ``process_weights_after_loading``.
    """
    import torch_npu

    return torch_npu.npu_dynamic_quant(tensor_2d)


def npu_int8_quant_matmul(
    x_q: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    output_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """INT8 GEMM with the canonical prepared layouts.

    ``weight`` is ``(K, N)`` int8 with a per-output-channel ``weight_scale``
    of shape ``(N,)`` float32 — the layout produced by
    ``NPUInt8OnlineLinearMethod.process_weights_after_loading`` — and
    ``x_scale`` holds the dynamic per-token activation scales. Mirrors
    ``NPUInt8LinearMethod.apply``.
    """
    import torch_npu

    return torch_npu.npu_quant_matmul(
        x_q,
        weight,
        weight_scale,
        bias=bias,
        pertoken_scale=x_scale,
        output_dtype=output_dtype,
    )


__all__ = ["npu_int8_quant_matmul", "npu_int8_quantize"]

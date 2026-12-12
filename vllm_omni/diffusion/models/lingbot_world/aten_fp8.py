# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in native PyTorch FP8 GEMMs for the LingBot SM90 fast path."""

from __future__ import annotations

import torch
from vllm import envs
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8DynamicTokenSym


@torch.library.custom_op("vllm_omni::lingbot_aten_fp8_mm", mutates_args=())
def _mm(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, columns: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    return torch._scaled_mm(x, weight, scale, columns, bias=bias, out_dtype=torch.bfloat16, use_fast_accum=True)


@_mm.register_fake
def _fake_mm(x, weight, scale, columns, bias):
    return x.new_empty((x.shape[0], weight.shape[1]), dtype=torch.bfloat16)


def _apply_scaled_mm(*, A, B, out_dtype, As, Bs, bias, output_shape):  # noqa: N803
    if (
        out_dtype != torch.bfloat16
        or A.dtype != torch.float8_e4m3fn
        or A.shape[0] not in (1170, 2340)
        or A.shape[1] != B.shape[0]
        or As.shape != (A.shape[0], 1)
        or As.dtype != torch.float32
        or bias is None
    ):
        raise ValueError("LingBot ATen FP8 requires SP2 or SP4 BF16 output and dynamic per-token E4M3 input.")
    return _mm(A, B, As, Bs, bias).view(*output_shape)


def install(transformer) -> int:
    """Use immutable per-column scales for all five FP8 linears in each fast-path block."""
    if len(transformer.blocks) != 40 or envs.VLLM_BATCH_INVARIANT:
        raise ValueError("LingBot ATen FP8 requires 40 blocks without batch invariance.")
    kernels = []
    selected = []
    for block in transformer.blocks:
        if block.self_attn.ulysses_world_size not in (2, 4):
            raise ValueError("LingBot ATen FP8 requires Ulysses SP2 or SP4.")
        targets = (
            (block.ffn[0], 5120, 13824),
            (block.ffn[2], 13824, 5120),
            (block.self_attn.o, 5120, 5120),
            (block.cross_attn.q, 5120, 5120),
            (block.cross_attn.o, 5120, 5120),
        )
        for layer, k, n in targets:
            method = layer.quant_method
            kernel = getattr(method, "fp8_linear", None)
            if (
                layer.tp_size != 1
                or type(method).__name__ != "Fp8PerTensorOnlineLinearMethod"
                or type(kernel).__name__ != "CutlassFP8ScaledMMLinearKernel"
                or kernel.config.activation_quant_key != kFp8DynamicTokenSym
                or getattr(layer, "input_scale", None) is not None
                or not layer.weight.is_cuda
                or layer.weight.dtype != torch.float8_e4m3fn
                or layer.weight.shape != (k, n)
                or layer.weight.stride() != (1, k)
                or layer.weight_scale.numel() != 1
                or layer.weight_scale.dtype != torch.float32
                or layer.bias is None
                or layer.bias.dtype != torch.bfloat16
                or layer.bias.shape != (n,)
                or layer.skip_bias_add
            ):
                raise ValueError(
                    f"Ineligible LingBot ATen FP8 linear: {k}x{n} {type(method).__name__}/{type(kernel).__name__}"
                )
            if (
                tuple(kernel.layer_param_names) != ("weight", "weight_scale", "input_scale", "input_scale_ub")
                or hasattr(layer, "_lingbot_fp8_columns")
                or not hasattr(block.self_attn, "_sp2_weight")
            ):
                raise ValueError("LingBot fixed scales require immutable gathered weights and a fresh layer.")
            kernels.append(kernel)
            selected.append(layer)
    if len({id(kernel) for kernel in kernels}) != len(kernels):
        raise ValueError("Expected independent online FP8 linear methods.")
    for layer, kernel in zip(selected, kernels, strict=True):
        columns = layer.weight_scale.detach().reshape(1, 1).expand(1, layer.weight.shape[1]).contiguous()
        layer.register_buffer("_lingbot_fp8_columns", columns, persistent=False)
        w, _, x, upper = kernel.layer_param_names
        kernel.layer_param_names = (w, "_lingbot_fp8_columns", x, upper)
        kernel.apply_scaled_mm = _apply_scaled_mm
    return len(kernels)

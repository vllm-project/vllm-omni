# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Dense ROCm FP8 FlashAttention with independent Q, K and V descales."""

import torch


def _load_ops(device: torch.device):
    if device.type != "cuda" or torch.version.hip is None:
        raise ValueError("AITER FP8 attention requires a ROCm device")
    try:
        from aiter.jit.utils.chip_info import get_gfx
        from aiter.ops.mha import flash_attn_fp8_pertensor_func
        from aiter.ops.mha_v4_quant import quantize_fp8, rotate_activation_hd128
    except ImportError as exc:
        raise RuntimeError(
            "ROCm FP8 attention requires an AITER build with flash_attn_fp8_pertensor_func, "
            "rotate_activation_hd128 and quantize_fp8"
        ) from exc
    arch = get_gfx()
    if arch not in ("gfx942", "gfx950"):
        raise ValueError(f"ROCm FP8 attention requires gfx942 or gfx950, got {arch}")
    return rotate_activation_hd128, quantize_fp8, flash_attn_fp8_pertensor_func


if not hasattr(torch.ops.vllm_omni, "aiter_fp8_attention"):

    @torch.library.custom_op("vllm_omni::aiter_fp8_attention", mutates_args=())
    def _aiter_fp8_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        softmax_scale: float,
        causal: bool,
    ) -> torch.Tensor:
        with torch.accelerator.device_index(query.device.index):
            rotate, quantize, attend = _load_ops(query.device)

            def rotate_quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                rotated = torch.empty_like(x, memory_format=torch.contiguous_format)
                rotate(rotated, x.contiguous())
                return quantize(rotated)

            q, q_descale = rotate_quantize(query)
            k, k_descale = rotate_quantize(key)
            v, v_descale = quantize(value.contiguous())
            output = attend(q, k, v, q_descale, k_descale, v_descale, causal=causal, softmax_scale=softmax_scale)
            return output.to(query.dtype).contiguous()

    @_aiter_fp8_attention.register_fake
    def _aiter_fp8_attention_fake(query, key, value, softmax_scale, causal):
        return torch.empty_like(query, memory_format=torch.contiguous_format)


def dense_fp8_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    softmax_scale: float,
    causal: bool,
) -> torch.Tensor:
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("ROCm FP8 attention requires four-dimensional BSHD inputs")
    if query.dtype not in (torch.bfloat16, torch.float16) or key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError("ROCm FP8 attention requires matching bfloat16 or float16 Q/K/V")
    if query.device != key.device or query.device != value.device:
        raise ValueError("ROCm FP8 attention requires Q/K/V on the same device")
    if query.shape[-1] != 128 or key.shape[-1] != 128 or value.shape[-1] != 128:
        raise ValueError("ROCm FP8 attention requires head_dim=128")
    if query.shape[0] != key.shape[0] or key.shape != value.shape:
        raise ValueError("ROCm FP8 attention requires matching batches and identical K/V shapes")
    if query.shape[0] == 0 or query.shape[1] == 0 or key.shape[1] == 0:
        raise ValueError("ROCm FP8 attention requires nonempty batches and sequences")
    q_heads, kv_heads = query.shape[2], key.shape[2]
    if kv_heads == 0 or q_heads % kv_heads or q_heads // kv_heads not in (1, 2, 4):
        raise ValueError("ROCm FP8 attention requires a Q/KV head ratio of 1, 2 or 4")
    return torch.ops.vllm_omni.aiter_fp8_attention(query, key, value, softmax_scale, causal)

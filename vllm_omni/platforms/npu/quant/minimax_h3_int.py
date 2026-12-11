# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend A3 INT4/INT8 packing, ABI verification, and QMM kernels for MiniMax-H3."""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.models.minimax_h3.offline_quantization import require_native_int_device

logger = init_logger(__name__)
_OUTPUT_CHUNK = 32768
_EXECUTED_BITS: set[int] = set()


def pack_int4(values: torch.Tensor) -> torch.Tensor:
    """Pack signed CPU int8 [-8, 7] matrix [N, K] into int32 (8 nibbles/word, low nibble first)."""
    if values.device.type != "cpu" or values.dtype != torch.int8 or values.ndim != 2 or values.shape[1] % 8:
        raise ValueError("INT4 packing requires CPU int8 [N, K] with K divisible by 8")
    if torch.any(values < -8) or torch.any(values > 7):
        raise ValueError("INT4 values must be in [-8, 7]")
    groups = values.reshape(values.shape[0], -1, 8).to(torch.int64)
    packed = torch.zeros(groups.shape[:2], dtype=torch.int64, device="cpu")
    for nibble in range(8):
        packed |= (groups[..., nibble] & 15) << (4 * nibble)
    return packed.to(torch.int32)


def prepare_integer_weight(
    weight: torch.Tensor, scale: torch.Tensor, bits: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Pad serialized int8 codes and FP32 channel scales on CPU; pack INT4 with power-of-two FP16-safe qmm_scale."""
    if bits not in (4, 8) or weight.ndim != 2 or weight.dtype != torch.int8:
        raise ValueError("serialized integer weight requires int8 codes and bits=4 or 8")
    n, k = weight.shape
    if min(n, k) <= 0 or scale.dtype != torch.float32 or scale.shape not in {(n,), (n, 1)}:
        raise ValueError("integer scale must be FP32 with one value per output channel")
    weight, scale = weight.cpu(), scale.detach().cpu().reshape(-1)
    if not torch.isfinite(scale).all() or torch.any(scale <= 0):
        raise ValueError("integer weight scale must be finite and positive")
    padded_n, padded_k = (n + 31) // 32 * 32, (k + 31) // 32 * 32
    padded = nn.functional.pad(weight, (0, padded_k - k, 0, padded_n - n))
    scales = nn.functional.pad(scale, (0, padded_n - n), value=1)
    if bits == 8:
        return padded, scales, None
    packed = torch.empty((padded_n, padded_k // 8), dtype=torch.int32, device="cpu")
    bound = torch.empty(padded_n, dtype=torch.float32, device="cpu")
    rows = max(1, 8 * 1024 * 1024 // (padded_k * 16))
    for start in range(0, padded_n, rows):
        chunk = padded[start : start + rows]
        packed[start : start + rows] = pack_int4(chunk)
        bound[start : start + rows] = (chunk.to(torch.int32).abs().sum(1) * 8).clamp_min(1).float()
    qmm_scale = torch.exp2(torch.floor(torch.log2(16384.0 / bound)))
    if not torch.isfinite(scales / qmm_scale).all():
        raise ValueError("INT4 scales exceed the FP32 restoration range")
    return packed, scales, qmm_scale


@lru_cache(maxsize=16)
def _verify_pack_abi(device: str) -> None:
    import torch_npu

    codes = (torch.arange(32 * 32, device="cpu").reshape(32, 32) % 16 - 8).to(torch.int8)
    actual = torch_npu.npu_convert_weight_to_int4pack(codes.to(device=device, dtype=torch.int32)).cpu()
    if not torch.equal(actual, pack_int4(codes)):
        raise RuntimeError("NPU INT4 packing ABI differs from H3 checkpoint layout")


def native_int_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bits: int,
    bias: torch.Tensor | None,
    logical_n: int,
    logical_k: int,
    qmm_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dynamic INT4/INT8 activation quant and chunked native QMM on Ascend A3."""
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("native INT activations must be FP16, BF16, or FP32")
    if x.ndim < 1 or x.shape[-1] != logical_k:
        raise ValueError("native INT input does not match logical Linear width")
    if x.device.type != "npu" or weight.device != x.device or scale.device != x.device:
        raise ValueError("native INT inputs, weight, and scale must reside on the same NPU")
    import torch_npu

    require_native_int_device(x.device)
    if bits == 4:
        _verify_pack_abi(str(x.device))
    shape, dtype = x.shape, x.dtype
    if x.numel() == 0:
        return x.new_empty((*shape[:-1], logical_n))
    padded_k = weight.shape[1] * (8 if bits == 4 else 1)
    bridge = nn.functional.pad(x.reshape(-1, logical_k).to(torch.bfloat16), (0, padded_k - logical_k))
    qx, sx = torch_npu.npu_dynamic_quant(bridge, dst_type=torch.quint4x2 if bits == 4 else torch.int8)
    sx = torch.where(sx == 0, torch.ones_like(sx), sx)
    outputs = []
    for start in range(0, logical_n, _OUTPUT_CHUNK):
        end = min(start + _OUTPUT_CHUNK, weight.shape[0])
        w = weight[start:end]
        if w.storage_offset() != 0 or not w.is_contiguous():
            w = w.clone(memory_format=torch.contiguous_format)
        if bits == 4:
            assert qmm_scale is not None
            qs = qmm_scale[start:end]
            y = torch_npu.npu_quant_matmul(qx, w.T, qs, output_dtype=torch.float16).float()
            y = y * sx[:, None] * (scale[start:end] / qs)[None, :]
        else:
            y = torch_npu.npu_quant_matmul(
                qx, w.T, scale[start:end], pertoken_scale=sx, output_dtype=torch.bfloat16
            ).float()
        outputs.append(y)
    output = torch.cat(outputs, -1)[:, :logical_n].to(dtype)
    if bias is not None:
        output = output + bias.to(dtype)
    if bits not in _EXECUTED_BITS:
        logger.info("H3 native INT executed W%dA%d: npu_dynamic_quant + npu_quant_matmul; output=%s", bits, bits, dtype)
        _EXECUTED_BITS.add(bits)
    return output.reshape(*shape[:-1], logical_n)

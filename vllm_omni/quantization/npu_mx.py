# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend A5 native MXFP4/MXFP8 packing, GEMM kernels, and TP linear method."""

from __future__ import annotations

from functools import lru_cache

import torch
from torch import nn
from vllm.model_executor.layers.linear import LinearMethodBase
from vllm.model_executor.utils import replace_parameter

from vllm_omni.quantization.int8_config import LazyWeightMixin

_OUTPUT_CHUNK = 32768


def is_ascend_a5_name(device_name: str) -> bool:
    return device_name.upper().replace("_", "").replace("-", "").startswith("ASCEND950")


def npu_quant_family(device_name: str) -> str:
    """Explicit device allowlist; unknown NPU generations never guess a format."""
    if is_ascend_a5_name(device_name):
        return "mx"
    name = device_name.upper().replace("_", "").replace("-", "")
    if name.startswith(("ASCEND910C", "ASCEND91093")):
        return "int"
    raise ValueError(f"unsupported native quantization NPU: {device_name}")


@lru_cache(maxsize=16)
def _device_quant_family(index: int) -> str:
    import torch_npu

    return npu_quant_family(torch_npu.npu.get_device_name(index))


def resolve_npu_quant_family(device: torch.device | str | None = None) -> str:
    try:
        import torch_npu
    except ImportError as exc:
        raise ValueError("native quantization requires torch_npu; use execution_mode='dequantize' on CPU") from exc
    index = torch.device(device).index if isinstance(device, str) else getattr(device, "index", None)
    return _device_quant_family(torch_npu.npu.current_device() if index is None else index)


def _require_native_family(family: str, device: torch.device | None = None) -> None:
    if device is not None and device.type != "npu":
        raise ValueError(f"native {family} weights require a compatible Ascend NPU")
    if resolve_npu_quant_family(device) != family:
        raise ValueError(f"native {family} weights are incompatible with the selected NPU")


def require_native_mx_device(device: torch.device | None = None) -> None:
    _require_native_family("mx", device)


def require_native_int_device(device: torch.device | None = None) -> None:
    _require_native_family("int", device)


@torch.no_grad()
def quantize_mx_weight(weight: torch.Tensor, bits: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a reconstructed matrix once into plain uint8 MX weight and E8M0 scale."""
    import torch_npu

    require_native_mx_device(device)
    if bits not in (4, 8) or weight.ndim != 2 or min(weight.shape) <= 0:
        raise ValueError("native MX requires a non-empty 2D weight and bits=4 or bits=8")
    padded_k = (weight.shape[1] + 63) // 64 * 64
    dtype = torch_npu.float4_e2m1fn_x2 if bits == 4 else torch_npu.float8_e4m3fn
    weights, scales = [], []
    for chunk in weight.split(_OUTPUT_CHUNK, dim=0):
        chunk = chunk.to(dtype=torch.bfloat16)
        if not torch.isfinite(chunk).all():
            raise ValueError("native MX weight must remain finite after BF16 staging")
        chunk = nn.functional.pad(chunk.to(device=device), (0, padded_k - weight.shape[1]))
        q, scale = torch_npu.npu_dynamic_mx_quant(
            chunk, dst_type=dtype, axis=-1, block_size=32, round_mode="rint", scale_alg=0
        )
        weights.append(q.view(torch.uint8))
        scales.append(scale.reshape(chunk.shape[0], -1, 2))
    return torch.cat(weights).contiguous(), torch.cat(scales).contiguous()


def native_mx_linear(
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, bits: int, bias: torch.Tensor | None
) -> torch.Tensor:
    """Dynamic MX activation quant + chunked native low-bit GEMM on Ascend A5."""
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("native MX activations must be FP16, BF16, or FP32")

    import torch_npu

    if x.device.type != "npu" or weight.device != x.device or scale.device != x.device:
        raise ValueError("native MX inputs, weight, and scale must reside on the same NPU")
    require_native_mx_device(x.device)
    shape, output_dtype = x.shape, x.dtype
    padded_k = weight.shape[1] * (2 if bits == 4 else 1)
    x = nn.functional.pad(x.reshape(-1, shape[-1]).to(torch.bfloat16), (0, padded_k - shape[-1]))
    mx_dtype = torch_npu.float4_e2m1fn_x2 if bits == 4 else torch_npu.float8_e4m3fn
    xq, xs = torch_npu.npu_dynamic_mx_quant(
        x, dst_type=mx_dtype, axis=-1, block_size=32, round_mode="rint", scale_alg=0
    )
    outputs = []
    for offset in range(0, weight.shape[0], _OUTPUT_CHUNK):
        w = weight[offset : offset + _OUTPUT_CHUNK]
        w = w.clone() if bits == 4 and w.storage_offset() != 0 else (w.view(torch.float8_e4m3fn) if bits == 8 else w)
        e8m0 = torch_npu.float8_e8m0fnu
        outputs.append(
            torch_npu.npu_quant_matmul(
                xq,
                w.transpose(0, 1),
                scale[offset : offset + _OUTPUT_CHUNK].transpose(0, 1),
                x1_dtype=mx_dtype,
                x2_dtype=mx_dtype,
                scale_dtype=e8m0,
                pertoken_scale=xs,
                pertoken_scale_dtype=e8m0,
                output_dtype=torch.bfloat16,
                group_sizes=[1, 1, 32],
            )
        )
    output = torch.cat(outputs, dim=-1).to(output_dtype)
    if bias is not None:
        output = output + bias.to(output_dtype)
    return output.reshape(*shape[:-1], weight.shape[0])


class NativeMXLinear(nn.Module):
    """Quantized Linear with packed uint8 MX storage and floating input/output contract."""

    def __init__(self, linear: nn.Linear, bits: int, device: torch.device) -> None:
        super().__init__()
        self.in_features, self.out_features, self.bits = linear.in_features, linear.out_features, bits
        weight, scale = quantize_mx_weight(linear.weight, bits, device)
        storage_device = linear.weight.device
        self.packed_weight = nn.Parameter(weight.to(storage_device), requires_grad=False)
        self.weight_scale = nn.Parameter(scale.to(storage_device), requires_grad=False)
        self.register_parameter("bias", linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError("native MX input does not match logical Linear width")
        return native_mx_linear(x, self.packed_weight, self.weight_scale, self.bits, self.bias)


class NativeMXLinearMethod(LazyWeightMixin, LinearMethodBase):
    """TP-aware lazy loading followed by native MX conversion once per layer."""

    supports_dlo_allgather_plain_bytes = True

    def __init__(self, bits: int) -> None:
        self.bits = bits

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        from vllm_omni.diffusion.distributed.utils import get_local_device

        storage_device = layer.weight.device
        weight, scale = quantize_mx_weight(layer.weight, self.bits, get_local_device())
        replace_parameter(layer, "weight", weight.to(storage_device))
        layer.register_parameter("weight_scale", nn.Parameter(scale.to(storage_device), requires_grad=False))
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != layer.input_size_per_partition:
            raise ValueError("native MX input does not match logical TP width")
        return native_mx_linear(x, layer.weight, layer.weight_scale, self.bits, bias)

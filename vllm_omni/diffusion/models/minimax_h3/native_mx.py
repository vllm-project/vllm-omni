# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend native MX execution for ModelSlim H3 component deliveries."""

from __future__ import annotations

from types import MethodType
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.utils import replace_parameter

from vllm_omni.quantization.int8_config import LazyWeightMixin

from .offline_quantization import MX4_SCHEMES, MX8_SCHEME, require_native_mx_device

if TYPE_CHECKING:
    from .offline_quantization import OfflineComponentCheckpoint

logger = init_logger(__name__)
_OUTPUT_CHUNK = 32768


def _target_bits(scheme: str) -> int | None:
    return 4 if scheme in MX4_SCHEMES else (8 if scheme == MX8_SCHEME else None)


@torch.no_grad()
def quantize_mx_weight(weight: torch.Tensor, bits: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a reconstructed matrix once into plain uint8 MX weight and E8M0 scale."""
    import torch_npu

    require_native_mx_device(device)
    if bits not in (4, 8) or weight.ndim != 2 or min(weight.shape) <= 0:
        raise ValueError("H3 native MX requires a non-empty 2D weight and bits=4 or bits=8")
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
        if bits == 4 and w.storage_offset() != 0:
            w = w.clone()
        elif bits == 8:
            w = w.view(torch.float8_e4m3fn)
        outputs.append(
            torch_npu.npu_quant_matmul(
                xq,
                w.transpose(0, 1),
                scale[offset : offset + _OUTPUT_CHUNK].transpose(0, 1),
                x1_dtype=mx_dtype,
                x2_dtype=mx_dtype,
                scale_dtype=torch_npu.float8_e8m0fnu,
                pertoken_scale=xs,
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                output_dtype=torch.bfloat16,
                group_sizes=[1, 1, 32],
            )
        )
    output = torch.cat(outputs, dim=-1).to(output_dtype)
    if bias is not None:
        output = output + bias.to(output_dtype)
    return output.reshape(*shape[:-1], weight.shape[0])


class NativeMXLinear(nn.Module):
    """VAE Linear with packed uint8 storage and floating input/output contract."""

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


def _native_mx_causal_attention(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Checkpoint audio attention routing QKV through NativeMXLinear with external biases."""
    batch, sequence, _ = x.shape
    qkv = self.qkv(x) + torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)).to(dtype=x.dtype)
    q, k, v = qkv.reshape(batch, sequence, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    x = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
    if self.in_dim > self.out_dim:
        x = torch.mean(x, dim=1)
        if self.in_dim // self.num_heads != self.out_dim:
            x = nn.functional.adaptive_avg_pool1d(x, self.out_dim)
    else:
        x = x.transpose(1, 2).reshape(batch, sequence, -1)
    return self.proj(x)


def _install_native_mx_audio_attention(model: nn.Module) -> None:
    """Bind instance-local forward on patched audio attention modules without mutating globals."""
    for module in model.modules():
        qkv = getattr(module, "qkv", None)
        if not isinstance(qkv, NativeMXLinear) or not hasattr(module, "q_bias"):
            continue
        if qkv.bias is not None or not all(
            hasattr(module, a) for a in ("zero_k_bias", "v_bias", "in_dim", "out_dim", "num_heads", "head_dim", "proj")
        ):
            raise ValueError(
                "unsupported native MX audio attention contract: expected bias-free QKV and external biases"
            )
        module.forward = MethodType(_native_mx_causal_attention, module)


def install_native_mx_vae(model: nn.Module, checkpoint: OfflineComponentCheckpoint, device: torch.device) -> int:
    """Replace only delivery-quantized Linear modules before staging is built."""
    count = 0
    for name in checkpoint.tensors:
        if not name.endswith(".weight"):
            continue
        bits = _target_bits(checkpoint.description.get(name, "FLOAT"))
        if bits is None:
            continue
        path = name.removesuffix(".weight")
        linear = model.get_submodule(path)
        if not isinstance(linear, nn.Linear):
            raise ValueError(f"native MX VAE weight does not target Linear: {path}")
        parent_path, _, child = path.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        try:
            setattr(parent, child, NativeMXLinear(linear, bits, device))
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        count += 1
    if count:
        _install_native_mx_audio_attention(model)
    logger.info("Installed H3 native MX VAE mode=%s matrices=%d", checkpoint.execution_mode, count)
    return count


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


class H3NativeMXConfig(QuantizationConfig):
    """Delivery-driven model-local MX config; no global quantization override."""

    _method_cls: type[LinearMethodBase] = NativeMXLinearMethod

    def __init__(self, targets: dict[str, int]) -> None:
        super().__init__()
        self.targets = targets

    def get_name(self) -> str:
        return "h3_native_mx"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> H3NativeMXConfig:
        raise ValueError(f"{cls.__name__} is selected through offline_quantization.execution_mode")

    def get_quant_method(self, layer: nn.Module, prefix: str) -> LinearMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        bits = self.targets.get(prefix.removeprefix("transformer."))
        return self._method_cls(bits) if bits else UnquantizedLinearMethod()  # type: ignore[call-arg]

    def validate_model_targets(self, model: nn.Module) -> None:
        installed = {
            n: m.quant_method.bits
            for n, m in model.named_modules()
            if isinstance(getattr(m, "quant_method", None), self._method_cls)
        }
        if installed != self.targets:
            diff = {k: p for k in self.targets | installed if (p := (self.targets.get(k), installed.get(k)))[0] != p[1]}
            raise ValueError(f"{self.get_name()} target mismatch: {diff}")

    @classmethod
    def _scheme_bits(cls, scheme: str) -> int | None:
        return _target_bits(scheme)

    @classmethod
    def from_checkpoint(cls, checkpoint: OfflineComponentCheckpoint) -> H3NativeMXConfig:
        from .fasth3 import _resolve_native_target

        schemes: dict[str, set[str]] = {}
        for name in checkpoint.tensors:
            if not name.endswith(".weight"):
                continue
            module = name.removesuffix(".weight")
            if checkpoint.diffusers_weights:
                if (target := _resolve_native_target(module)) is None:
                    raise ValueError(f"unsupported {cls.__name__} H3 projection: {module}")
                module = target[0]
            scheme = checkpoint.description.get(name, "FLOAT")
            if scheme != "FLOAT" and cls._scheme_bits(scheme) is None:
                raise ValueError(f"{cls.__name__} incompatible delivery format: {scheme}")
            schemes.setdefault(module, set()).add(scheme)
        targets = {}
        for name, values in schemes.items():
            if len(values) != 1:
                raise ValueError(f"{cls.__name__} fused projections must share one delivery scheme: {name}")
            if (bits := cls._scheme_bits(next(iter(values)))) is not None:
                targets[name] = bits
        logger.info("%s mode=%s target_modules=%d", cls.__name__, checkpoint.execution_mode, len(targets))
        return cls(targets)

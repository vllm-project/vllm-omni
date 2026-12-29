# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax H3 delivery-driven projection mapping and VAE wiring for Ascend native MX."""

from __future__ import annotations

from types import MethodType
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_omni.quantization.npu_int import NativeIntLinear
from vllm_omni.quantization.npu_mx import NativeMXLinear, NativeMXLinearMethod

from .offline_quantization import MX4_SCHEMES, MX8_SCHEME

if TYPE_CHECKING:
    from .offline_quantization import OfflineComponentCheckpoint

logger = init_logger(__name__)


def _target_bits(scheme: str) -> int | None:
    return 4 if scheme in MX4_SCHEMES else (8 if scheme == MX8_SCHEME else None)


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


def _install_native_audio_attention(model: nn.Module) -> None:
    """Bind instance-local forward on patched audio attention modules without mutating globals."""
    for module in model.modules():
        qkv = getattr(module, "qkv", None)
        if not isinstance(qkv, (NativeMXLinear, NativeIntLinear)):
            continue
        if qkv.bias is not None or not all(
            hasattr(module, a)
            for a in ("q_bias", "zero_k_bias", "v_bias", "in_dim", "out_dim", "num_heads", "head_dim", "proj")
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
        _install_native_audio_attention(model)
    logger.info("Installed H3 native MX VAE mode=%s matrices=%d", checkpoint.execution_mode, count)
    return count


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

        diffusers_weights = checkpoint.diffusers_weights
        schemes: dict[str, set[str]] = {}
        for name in checkpoint.tensors:
            if not name.endswith(".weight"):
                continue
            module = name.removesuffix(".weight")
            if diffusers_weights:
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

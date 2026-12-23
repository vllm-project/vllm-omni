# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax H3 delivery-driven projection mapping for Ascend native MX."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_omni.quantization.npu_mx import NativeMXLinearMethod

from .offline_quantization import MX4_SCHEMES, MX8_SCHEME

if TYPE_CHECKING:
    from .offline_quantization import OfflineComponentCheckpoint

logger = init_logger(__name__)


def _target_bits(scheme: str) -> int | None:
    return 4 if scheme in MX4_SCHEMES else (8 if scheme == MX8_SCHEME else None)


class H3NativeMXConfig(QuantizationConfig):
    """Delivery-driven model-local MX config; no global quantization override."""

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
        raise ValueError("H3 native MX is selected through offline_quantization.execution_mode")

    def get_quant_method(self, layer: nn.Module, prefix: str) -> LinearMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        bits = self.targets.get(prefix.removeprefix("transformer."))
        return NativeMXLinearMethod(bits) if bits else UnquantizedLinearMethod()

    def validate_model_targets(self, model: nn.Module) -> None:
        installed = {
            n: m.quant_method.bits
            for n, m in model.named_modules()
            if isinstance(getattr(m, "quant_method", None), NativeMXLinearMethod)
        }
        if installed != self.targets:
            diff = {k: (self.targets.get(k), installed.get(k)) for k in self.targets | installed}
            raise ValueError(f"native MX target mismatch: { {k: v for k, v in diff.items() if v[0] != v[1]} }")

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
                    raise ValueError(f"unsupported native MX H3 projection: {module}")
                module = target[0]
            scheme = checkpoint.description.get(name, "FLOAT")
            if scheme != "FLOAT" and _target_bits(scheme) is None:
                raise ValueError(f"{cls.__name__} incompatible delivery format: {scheme}")
            schemes.setdefault(module, set()).add(scheme)
        targets = {}
        for name, values in schemes.items():
            if len(values) != 1:
                raise ValueError(f"native MX fused projections must share one delivery scheme: {name}")
            if (bits := _target_bits(next(iter(values)))) is not None:
                targets[name] = bits
        logger.info("H3 native MX mode=%s target_modules=%d", checkpoint.execution_mode, len(targets))
        return cls(targets)

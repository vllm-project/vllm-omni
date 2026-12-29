# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax H3 delivery-driven projection mapping and VAE wiring for Ascend A3 INT4/INT8."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from vllm_omni.quantization.npu_int import NativeIntLinear, NativeIntLinearMethod
from vllm_omni.quantization.npu_mx import require_native_int_device

from .native_mx import H3NativeMXConfig, _install_native_audio_attention, logger
from .offline_quantization import INT4_SCHEME, INT8_SCHEME, INT_SCHEMES

if TYPE_CHECKING:
    from .offline_quantization import OfflineComponentCheckpoint


def install_native_int_vae(model: nn.Module, checkpoint: OfflineComponentCheckpoint, device: torch.device) -> int:
    """Replace delivery-quantized VAE Linear modules before transfer or staging."""
    require_native_int_device(device)
    count = 0
    for name in checkpoint.tensors:
        scheme = checkpoint.description.get(name, "FLOAT")
        if not name.endswith(".weight") or scheme not in INT_SCHEMES:
            continue
        path = name.removesuffix(".weight")
        linear = model.get_submodule(path)
        if not isinstance(linear, nn.Linear):
            raise ValueError(f"native INT VAE weight does not target Linear: {path}")
        parent_path, _, child = path.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        w, s = checkpoint.integer_weight(name)
        setattr(parent, child, NativeIntLinear(linear, 4 if scheme == INT4_SCHEME else 8, w, s))
        count += 1
    if count:
        _install_native_audio_attention(model)
    logger.info("Installed H3 native INT VAE mode=%s matrices=%d", checkpoint.execution_mode, count)
    return count


class H3NativeIntConfig(H3NativeMXConfig):
    """Delivery-driven model-local dynamic INT4/INT8 config for Ascend A3."""

    _method_cls = NativeIntLinearMethod

    @classmethod
    def _scheme_bits(cls, scheme: str) -> int | None:
        return 4 if scheme == INT4_SCHEME else (8 if scheme == INT8_SCHEME else None)

    def get_name(self) -> str:
        return "h3_native_int"

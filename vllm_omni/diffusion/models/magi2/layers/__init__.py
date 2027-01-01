# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 native defaults with explicit hardware-optimized layer overrides."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from vllm_omni.platforms import current_omni_platform

from .native import (
    Magi2MultiHeadMoE,
    Magi2MultiHeadMoEConfig,
    MHCHandler,
    MultiModalityRMSNorm,
    apply_rotary_emb,
    varlen_attention_with_sink,
)

if TYPE_CHECKING:
    from ..modeling import Magi2GroupedLinear
    from ..parallel import Magi2ParallelGroup

if current_omni_platform.is_cuda():
    from .cuda import Magi2MultiHeadMoE, varlen_attention_with_sink
elif current_omni_platform.is_musa():
    from .musa import Magi2MultiHeadMoE, MHCHandler, varlen_attention_with_sink
elif current_omni_platform.is_npu():
    from .npu import Magi2MultiHeadMoE, MultiModalityRMSNorm, apply_rotary_emb, varlen_attention_with_sink
elif current_omni_platform.is_rocm():
    from .cuda import Magi2MultiHeadMoE
    from .rocm import varlen_attention_with_sink

if current_omni_platform.is_npu() and os.environ.get("MAGI2_NORM_ROPE") == "1":
    from .npu.norm_rope import try_fused_qkv
else:
    try_fused_qkv = None

if current_omni_platform.is_npu() and os.environ.get("MAGI2_MHC_FUSION") == "1":
    from .npu.mhc import PreviewMHC

    mhc_ops = PreviewMHC()
else:
    mhc_ops = None


def make_base_grouped_linear(
    in_features: int,
    out_features: int,
    num_modality: int = 1,
    dtype: torch.dtype = torch.bfloat16,
    *,
    tp_group: Magi2ParallelGroup | None = None,
    parallel_mode: str | None = None,
    splits: tuple[int, ...] | None = None,
    w8a8: bool = True,
) -> Magi2GroupedLinear:
    """Construct the platform grouped projection, with MUSA-only execution hints."""
    kwargs = {
        "tp_group": tp_group,
        "parallel_mode": parallel_mode,
        "splits": splits,
    }
    if current_omni_platform.is_musa():
        from .musa.grouped_linear import Magi2GroupedLinear as MusaLayer

        return MusaLayer(in_features, out_features, num_modality, dtype, w8a8=w8a8, **kwargs)
    if dtype == torch.float8_e4m3fn:
        raise ValueError("MAGI-2 offline FP8 block-128 projections require the MUSA layer")
    from ..modeling import Magi2GroupedLinear as GenericLayer

    return GenericLayer(in_features, out_features, num_modality, dtype, **kwargs)


__all__ = [
    "MHCHandler",
    "Magi2MultiHeadMoE",
    "Magi2MultiHeadMoEConfig",
    "MultiModalityRMSNorm",
    "apply_rotary_emb",
    "mhc_ops",
    "make_base_grouped_linear",
    "try_fused_qkv",
    "varlen_attention_with_sink",
]

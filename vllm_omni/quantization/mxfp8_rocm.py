# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ROCm diffusion MXFP8 using vLLM's existing online weight and kernel path."""

from __future__ import annotations

import torch
from vllm.platforms import current_platform

from vllm_omni.quantization.mxfp8_config import (
    VllmMxfp8OnlineLinearMethod,
    VllmMxfp8OnlineMoEMethod,
)

_SUPPORTED_ROCM_MXFP8_ARCHS = ("gfx950",)


def _ensure_rocm_mxfp8_supported() -> None:
    """Require an AMD ROCm CDNA4 (gfx950) device for native MXFP8 dispatch.

    Checks the device's GCN architecture name rather than a numeric capability
    comparison because RDNA architectures (e.g. gfx1100 -> (11, 0),
    gfx1200 -> (12, 0)) report higher capability integers than gfx950.
    """
    if not current_platform.is_rocm():
        raise NotImplementedError("ROCm diffusion MXFP8 requires an AMD ROCm CDNA4 (gfx950) device.")
    gcn_arch = (
        getattr(
            torch.cuda.get_device_properties(torch.accelerator.current_device_index()),
            "gcnArchName",
            "",
        )
        or ""
    )
    arch_base = gcn_arch.split(":", 1)[0]
    if arch_base not in _SUPPORTED_ROCM_MXFP8_ARCHS:
        raise NotImplementedError(f"ROCm diffusion MXFP8 requires CDNA4 (gfx950). Detected: {gcn_arch or 'unknown'}")


class ROCmMxfp8OnlineLinearMethod(VllmMxfp8OnlineLinearMethod):
    """Enable native block-32 MXFP8 on AMD ROCm CDNA4 (gfx950 / MI350X).

    vLLM owns lazy checkpoint loading, quantization, scale layout and kernel
    selection. The shared Omni adapter flattens diffusion activations before
    dispatch and restores their leading dimensions afterwards.
    """

    def __init__(self) -> None:
        _ensure_rocm_mxfp8_supported()
        super().__init__()


class ROCmMxfp8OnlineMoEMethod(VllmMxfp8OnlineMoEMethod):
    """Enable native block-32 MXFP8 MoE on AMD ROCm CDNA4 (gfx950 / MI350X).

    Shares the exact same gfx950 eligibility guard as ROCmMxfp8OnlineLinearMethod
    so RoutedExperts cannot silently fall back to gfx942 or emulation backends.
    """

    def __init__(self, *args, **kwargs) -> None:
        _ensure_rocm_mxfp8_supported()
        super().__init__(*args, **kwargs)

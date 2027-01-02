# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""LingBot's opt-in policy for final VAE pixel assembly on the replica primary.

The Wan decoder owns the gather itself. This module keeps what is specific to
LingBot: the deployment option's mode names, the eight-rank requirement, and
the host layout of the assembled bytes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from vllm_omni.diffusion.distributed.autoencoders.wan_final_pixels import (
    FINAL_PIXEL_MODES,
    FinalPixelGather,
    current_final_pixel_gather,
    final_pixel_gather_context,
)

MODES = ("native", *FINAL_PIXEL_MODES)

pixel_output_context = final_pixel_gather_context
current_pixel_output_policy = current_final_pixel_gather


def validate_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"lingbot_npu_pixel_output_mode must be one of {MODES}")
    return mode


@dataclass(frozen=True)
class PixelOutputPolicy(FinalPixelGather):
    """A non-native final pixel gather across LingBot's eight ranks."""

    def __post_init__(self) -> None:
        validate_mode(self.mode)
        if self.mode == "native" or self.world_size != 8:
            raise ValueError("Pixel output policy requires a non-native eight-rank mode")
        super().__post_init__()


def planar_pixels_to_host(pixels: torch.Tensor) -> np.ndarray:
    from .pixels import _interleave_planar

    if pixels.dtype != torch.uint8 or pixels.ndim != 4 or pixels.shape[0] != 3:
        raise ValueError("Pixel assembly returned an invalid planar arena")
    return _interleave_planar(pixels.cpu().numpy())

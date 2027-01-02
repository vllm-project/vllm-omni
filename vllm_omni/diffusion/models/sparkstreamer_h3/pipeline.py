# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
"""SparkStreamer-H3 video sampling schedule."""

import torch

DENOISING_STEPS = 4
VIDEO_SHIFT = 12.0


def shift_sigma(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    if shift <= 0:
        raise ValueError("H3 sigma shift must be positive")
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def stage2_timesteps(device: torch.device | str | None = None) -> torch.Tensor:
    base_sigma = torch.linspace(1.0, 0.0, DENOISING_STEPS + 1, dtype=torch.float32, device=device)
    return 1.0 - shift_sigma(base_sigma, VIDEO_SHIFT)[:-1]

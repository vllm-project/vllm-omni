# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Interpolated time embedding and key mapping for compressed ComfyUI-layout H3 AdaLN weights."""

import torch
from torch import nn


def curve_runtime_key(name: str) -> str | None:
    """Map a single-file DiT key to its runtime name; ``None`` drops the unused dense AdaLN basis."""
    key = name.removeprefix("transformer.")
    if key in {"adaln_basis", "adaln_mean"}:
        return None
    if key == "adaln_t_table":
        return name.replace(key, "time_embedder.table")
    return name


class InterpolatedEmbedding(nn.Module):
    """FP32 embedding table read by linear interpolation at normalized coordinates in [0, 1]."""

    def __init__(self, grid: int, width: int) -> None:
        super().__init__()
        self.table = nn.Parameter(torch.empty(grid, width, dtype=torch.float32), requires_grad=False)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        """Interpolate between the two nearest rows; coordinates outside [0, 1] clamp to the end rows."""
        positions = timesteps.float().clamp(0.0, 1.0) * (self.table.shape[0] - 1)
        lower = positions.long().clamp(max=self.table.shape[0] - 2)
        return torch.lerp(self.table[lower], self.table[lower + 1], (positions - lower).unsqueeze(-1))

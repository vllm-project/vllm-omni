# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frame geometry shared by the planner, vision encoder and Canvas."""

from math import sqrt


def frame_grid(width: int, height: int) -> tuple[int, int]:
    """Return patch rows and columns aligned for two 2x2 merges."""
    if min(width, height) <= 0:
        raise ValueError("Frame dimensions must be positive")
    ratio = width / height
    h = int(448 / sqrt(ratio))
    w = int(h * ratio)
    return max(1, round(h / 56)) * 4, max(1, round(w / 56)) * 4


def merged_grid(grid: tuple[int, int]) -> tuple[int, int]:
    rows, cols = grid
    return rows // 4, cols // 4


def vision_embedding_count(grid: tuple[int, int]) -> int:
    rows, cols = merged_grid(grid)
    return rows * cols

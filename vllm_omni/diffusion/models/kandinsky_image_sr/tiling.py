# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 kandinskylab
# SPDX-FileCopyrightText: Copyright (c) 2026 gen-ai-team
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Boundary-aware Hann tiling for Kandinsky ImageSR, ported 1:1 from the reference ``kandinsky_image_sr.tiling``."""

# Ported from https://github.com/kandinskylab/kandinsky-image-sr (src/kandinsky_image_sr/tiling.py).
# The original portions carry the following MIT license:
# Copyright (c) 2026 kandinskylab
# Copyright (c) 2026 gen-ai-team
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import math

import torch
import torch.nn.functional as F


def tile_positions(length: int, tile: int, stride: int) -> list[int]:
    """Return tile start offsets along one axis; the last tile is snapped to the far edge."""
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def pad_to_min_tile(image: torch.Tensor, tile: int) -> tuple[torch.Tensor, int, int]:
    """Replicate-pad a ``(1, 3, H, W)`` image up to ``tile`` on each short side; return it and the original size."""
    _, _, height, width = image.shape
    pad_h = max(0, tile - height)
    pad_w = max(0, tile - width)
    if pad_h == 0 and pad_w == 0:
        return image, height, width
    return F.pad(image, (0, pad_w, 0, pad_h), mode="replicate"), height, width


def boundary_aware_window(
    height: int,
    width: int,
    *,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
    device: torch.device,
) -> torch.Tensor:
    """Return a separable Hann blending window whose halves at outer frame edges are replaced by ones."""
    wy = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(height, device=device) / height)
    wx = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(width, device=device) / width)
    if top:
        wy[: height // 2] = 1.0
    if bottom:
        wy[height // 2 :] = 1.0
    if left:
        wx[: width // 2] = 1.0
    if right:
        wx[width // 2 :] = 1.0
    return wy[:, None] * wx[None, :]

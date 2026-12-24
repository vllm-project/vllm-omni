# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Deterministic Threefry2x32-20 Gaussian noise matching upstream ACE-Music-V1-Flash.

Reference: ACE-Music-V1-Flash ``acemusic/backend/pytorch/dit_noise.py``.
"""

from __future__ import annotations

import numpy as np
import torch


def seeded_noise(frames: int, seed: int) -> torch.Tensor:
    """Apply Threefry2x32-20 to split counters, then uniform-to-normal transform.

    Returns a float32 CPU tensor of shape ``[frames, 128]``.
    """
    half = frames * 128 // 2
    key_hi = (seed >> 32) & 0xFFFFFFFF
    key_lo = seed & 0xFFFFFFFF
    keys = (key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD11BDA)
    left = np.arange(half, dtype=np.uint32) + np.uint32(key_hi)
    right = np.arange(half, 2 * half, dtype=np.uint32) + np.uint32(key_lo)
    rotations = ((13, 15, 26, 6), (17, 29, 16, 24))
    for block in range(5):
        for shift in rotations[block % 2]:
            left += right
            right = left ^ ((right << shift) | (right >> (32 - shift)))
        left += np.uint32(keys[(block + 1) % 3])
        right += np.uint32((keys[(block + 2) % 3] + block + 1) & 0xFFFFFFFF)

    uniform = np.concatenate((left, right)).astype(np.float32) * np.float32(2.0**-32)
    upper = np.nextafter(np.float32(1.0), np.float32(0.0))
    np.minimum(uniform, upper, out=uniform)
    uniform *= 2
    uniform -= upper
    normal = torch.from_numpy(uniform).erfinv_().mul_(2**0.5)
    return normal.reshape(frames, 128)


__all__ = ["seeded_noise"]

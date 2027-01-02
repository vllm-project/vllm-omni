# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Host RGB layout of one decoded chunk's planar bytes."""

import numpy as np


def _interleave_planar(planar: np.ndarray) -> np.ndarray:
    _, frame_count, height, width = planar.shape
    output = np.empty((frame_count, height, width, 3), dtype=np.uint8)
    for channel in range(3):
        output[..., channel] = planar[channel]
    return output

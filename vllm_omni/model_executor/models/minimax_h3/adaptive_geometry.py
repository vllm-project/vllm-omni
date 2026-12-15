# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shape contract shared by separate encoder and diffusion workers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Canvas:
    output: tuple[int, int]
    high: tuple[int, int]
    low: tuple[int, int] | None


def plan(height: int, width: int) -> Canvas:
    """All pairs are H,W in pixels. Padding is removed after VAE decode."""
    if any(type(x) is not int or x <= 0 or x % 2 for x in (height, width)):
        raise ValueError("adaptive_sr requires explicit positive even height and width")
    output = (height, width)
    short, long = sorted(output)
    if long > 4 * short:
        raise ValueError("adaptive_sr aspect ratio must be in [1:4, 4:1]")
    alignment = 64 if short >= 768 else 32
    high = tuple((x + alignment - 1) // alignment * alignment for x in output)
    if short <= 384:
        return Canvas(output, high, None)
    if short >= 768:
        return Canvas(output, high, (high[0] // 2, high[1] // 2))
    # Preserve the two trained canvases, including the slightly wider 480p bucket.
    small, large = sorted(high)
    lr_long = 672 if (small, large) in ((480, 864), (768, 1344)) else 32 * round(12 * long / short)
    lr_long = min(large, max(384, lr_long, ((large + 63) // 64) * 32))
    return Canvas(output, high, (384, lr_long) if height <= width else (lr_long, 384))

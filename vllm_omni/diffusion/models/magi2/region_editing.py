# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Map one fixed editing rectangle between the output canvas and a MAGI-2 bucket."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from vllm_omni.errors import OmniClientError

from .configuration import MAGI2_GENERATION_CONFIG as CFG
from .configuration import MAGI2_RESOLUTION_BY_SIZE, MAGI2_SIZES, MAGI2_SIZES_BY_RESOLUTION
from .references import _contain_size


@dataclass(frozen=True)
class EditRegion:
    canvas: tuple[int, int]
    x: int
    y: int
    width: int
    height: int
    model_size: tuple[int, int]
    # Inference content rectangle in pixels, aligned to the VAE stride.
    content: tuple[int, int, int, int]

    @classmethod
    def parse(cls, value: object, canvas: tuple[int, int]) -> EditRegion:
        if not isinstance(value, (list, tuple)) or len(value) != 4 or any(type(n) is not int for n in value):
            raise OmniClientError("MAGI-2 edit_region must be [x, y, width, height] in integer output pixels")
        x, y, w, h = value
        if min(x, y) < 0 or min(w, h) < 1 or x + w > canvas[0] or y + h > canvas[1]:
            raise OmniClientError(f"MAGI-2 edit_region must be nonempty and inside the {canvas[0]}x{canvas[1]} canvas")
        resolution = MAGI2_RESOLUTION_BY_SIZE.get(canvas)
        sizes = MAGI2_SIZES_BY_RESOLUTION[resolution] if resolution is not None else MAGI2_SIZES
        size = min(sizes.values(), key=lambda s: abs(math.log(w / h) - math.log(s[0] / s[1])))
        _, sy, sx = CFG.video_vae_stride
        bw, bh = size[0] // sx, size[1] // sy
        cw, ch = _contain_size(w, h, bw, bh)
        cw, ch = max(1, cw), max(1, ch)
        content = (sx * ((bw - cw) // 2), sy * ((bh - ch) // 2), sx * cw, sy * ch)
        return cls(canvas, x, y, w, h, size, content)

    def encode_pixels(self, source: np.ndarray) -> np.ndarray:
        """Restrict expensive VAE work to the chosen area. Pad with clean edge pixels."""
        import cv2

        left, top, w, h = self.content
        mw, mh = self.model_size
        pixels = np.empty((len(source), mh, mw, 3), dtype=np.uint8)
        for frame, dst in zip(source, pixels, strict=True):
            roi = self.view(frame)
            resized = cv2.resize(roi, (w, h), interpolation=cv2.INTER_LANCZOS4)
            cv2.copyMakeBorder(resized, top, mh - h - top, left, mw - w - left, cv2.BORDER_REPLICATE, dst=dst)
        return pixels

    def model_mask(self, mask: torch.Tensor) -> torch.Tensor:
        if self.content[2:] == self.model_size:
            return mask
        _, sy, sx = CFG.video_vae_stride
        left, top, w, h = self.content
        x, y, w, h = left // sx, top // sy, w // sx, h // sy
        padded = torch.zeros_like(mask)
        padded[:, y : y + h, x : x + w] = F.interpolate(mask[None], size=(h, w), mode="area")[0]
        return padded

    def view(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y : self.y + self.height, self.x : self.x + self.width]

    def project(self, frame: np.ndarray) -> np.ndarray:
        import cv2

        x, y, w, h = self.content
        method = cv2.INTER_AREA if w >= self.width and h >= self.height else cv2.INTER_LANCZOS4
        return cv2.resize(frame[y : y + h, x : x + w], (self.width, self.height), interpolation=method)


def _at_frame(mask: np.ndarray, index: int, height: int, width: int) -> np.ndarray:
    """Nearest-neighbor expansion, holding the final slice of a short mask."""
    m = mask[min(index, len(mask) - 1)]
    if m.shape == (height, width):
        return m
    iy = np.arange(height) * m.shape[0] // height
    ix = np.arange(width) * m.shape[1] // width
    return m[iy[:, None], ix]


def _opacity(active: np.ndarray, matte: np.ndarray | None, radius: int) -> np.ndarray:
    # Noise strength and output opacity are independent. A matte never enables
    # changes to a zero-noise pixel.
    if matte is not None:
        active = np.where(active, matte, 0.0)
    if radius and active.any() and not active.all():
        from scipy.ndimage import distance_transform_edt

        radius = min(radius, sum(active.shape))
        d = distance_transform_edt(active > 0)
        w = np.minimum(1, d / (radius + 1)).astype(np.float32)
        active = active * (w * w * (3 - 2 * w))
    return active


def composite(
    video: np.ndarray,
    source: np.ndarray,
    mask: torch.Tensor,
    *,
    region: EditRegion | None,
    matte: torch.Tensor | None,
    feather_px: int,
) -> np.ndarray:
    """Restore into the decoded clip, or reuse the owned source buffer for a crop."""
    masks = mask.numpy()
    mattes = matte.numpy() if matte is not None else None
    h, w = (region.height, region.width) if region else source.shape[1:3]
    # A static mask needs one resize and distance transform per clip.
    static = len(masks) == 1 and (mattes is None or len(mattes) == 1)
    for i, (generated, original) in enumerate(zip(video, source, strict=True)):
        if i == 0 or not static:
            active = _at_frame(masks, i, h, w) > 0
            opacity = _at_frame(mattes, i, h, w) if mattes is not None else None
            alpha = _opacity(active, opacity, feather_px)
            keep = alpha == 0
            y, x = np.nonzero((alpha > 0) & (alpha < 1)) if alpha.dtype != np.bool_ else (None, None)
        if region is not None:
            generated = region.project(generated)
            original = region.view(original)
        if y is not None and len(y):
            src = original[y, x].astype(np.float32)
            generated[y, x] = np.rint(src + alpha[y, x, None] * (generated[y, x] - src)).astype(np.uint8)
        if region is not None:
            np.copyto(original, generated, where=~keep[..., None])
        else:
            np.copyto(generated, original, where=keep[..., None])
    return source if region is not None else video

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded, in-memory action evidence. Pixels can veto a claim, never prove intent."""

import base64
import io
from dataclasses import dataclass
from enum import Enum

from PIL import Image, ImageChops, ImageFilter, ImageStat


def _region(image, point, radius):
    x, y = point
    u, v = image.width * x // 1000, image.height * y // 1000
    return max(0, u - radius), max(0, v - radius), min(image.width, u + radius + 1), min(image.height, v + radius + 1)


def stable(before, after, points):
    """Before dispatch, reject movement near any normalized target."""
    if not points or before == after:
        return True
    with Image.open(io.BytesIO(before)) as a, Image.open(io.BytesIO(after)) as b:
        if a.size != b.size:
            return False
        for point in points:
            box = _region(a, point, 22)
            diff = ImageChops.difference(a.crop(box).convert("L"), b.crop(box).convert("L"))
            if ImageStat.Stat(diff).mean[0] > 8:
                return False
    return True


class Effect(str, Enum):
    UNCHANGED = "unchanged"
    UNRELATED = "unrelated"
    CHANGED = "changed"
    UNREADABLE = "unreadable"
    UNKNOWN = "unknown"
    FRONTMOST = "app_frontmost"
    SPACE = "space_changed"


@dataclass(frozen=True)
class ActionEvidence:
    response: str
    frame: str
    jpeg: str
    name: str
    point: tuple[int, int] | None = None

    def compare(self, after: str) -> Effect:
        if self.jpeg == after:
            return Effect.UNCHANGED
        try:
            a, b = _thumbnail(self.jpeg), _thumbnail(after)
        except (ValueError, OSError, Image.DecompressionBombError):
            return Effect.UNREADABLE
        diff = ImageChops.difference(a, b)
        r, g, blue = diff.split()
        mask = ImageChops.lighter(ImageChops.lighter(r, g), blue).point(lambda v: 255 if v >= 32 else 0)

        count = mask.histogram()[255]
        if count < 24:
            return Effect.UNCHANGED
        if self.point is not None:
            local = mask.crop(_region(mask, self.point, 24))
            if local.histogram()[255] < 12:
                return Effect.UNRELATED
        return Effect.CHANGED


def _thumbnail(jpeg: str) -> Image.Image:
    with Image.open(io.BytesIO(base64.b64decode(jpeg, validate=True)), formats=["JPEG"]) as image:
        if max(image.size) > 2048:
            raise ValueError("oversized desktop frame")
        return image.convert("RGB").resize((384, 256)).filter(ImageFilter.BoxBlur(1))

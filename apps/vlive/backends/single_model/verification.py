# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded, in-memory action evidence. Pixels can veto a claim, never prove intent."""

import base64
import io
from dataclasses import dataclass
from enum import Enum

from PIL import Image, ImageChops, ImageFilter


class Effect(str, Enum):
    UNCHANGED = "unchanged"
    UNRELATED = "unrelated"
    CHANGED = "changed"
    UNREADABLE = "unreadable"
    UNKNOWN = "unknown"
    FRONTMOST = "app_frontmost"
    SPACE = "space_changed"


@dataclass(frozen=True)
class Action:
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
            x, y = self.point
            x, y = x * mask.width // 1000, y * mask.height // 1000
            local = mask.crop((x - 24, y - 24, x + 25, y + 25))
            if local.histogram()[255] < 12:
                return Effect.UNRELATED
        return Effect.CHANGED


def _thumbnail(jpeg: str) -> Image.Image:
    with Image.open(io.BytesIO(base64.b64decode(jpeg, validate=True)), formats=["JPEG"]) as image:
        if max(image.size) > 2048:
            raise ValueError("oversized desktop frame")
        return image.convert("RGB").resize((384, 256)).filter(ImageFilter.BoxBlur(1))

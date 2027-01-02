# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import random
from dataclasses import dataclass
from typing import Literal

from PIL import Image, ImageDraw

CUE_START_MS = 20
FRAME_MS = 10
WIDTHS_MS = (40, 80, 120, 160)
PERIODS_MS = (200, 250)
RADIUS = 14
Point = tuple[int, int]


@dataclass(frozen=True)
class Trial:
    pair: int
    bright: Point
    dim: Point
    symbol: Literal["swap", "parallel", "blank"]
    width_ms: int
    mirrored: bool = False

    def __post_init__(self) -> None:
        if self.symbol not in ("swap", "parallel", "blank") or self.width_ms not in WIDTHS_MS:
            raise ValueError("invalid cue condition")

    def visible(self, offset_ms: int) -> bool:
        return self.symbol != "blank" and CUE_START_MS <= offset_ms < CUE_START_MS + self.width_ms

    def frame(self, offset_ms: int) -> Image.Image:
        image = Image.new("RGB", (192, 112), "#222222")
        draw = ImageDraw.Draw(image)
        for (x, y), fill in ((self.bright, "#eeeeee"), (self.dim, "#808080")):
            draw.rectangle((x - RADIUS, y - RADIUS, x + RADIUS, y + RADIUS), fill=fill)
        if self.visible(offset_ms):
            top = -1 if self.mirrored else 1
            for y, sign in ((14, top), (32, -top if self.symbol == "swap" else top)):
                tip = 96 + sign * 12
                tail = 96 - sign * 12
                wing = tip - sign * 6
                draw.line((tail, y, tip, y), fill="white", width=2)
                draw.line((wing, y - 5, tip, y, wing, y + 5), fill="white", width=2)
        return image


def make_trials(seed: int, pairs: int) -> list[Trial]:
    """Build matched pairs with shuffled trial order and counterbalanced arrow directions."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(pairs) is not int or pairs < 1:
        raise ValueError("pairs must be positive")
    rng = random.Random(seed)
    trials = []
    for i in range(pairs):
        left = (rng.randint(20, 72), rng.randint(60, 93))
        right = (rng.randint(119, 171), rng.randint(60, 93))
        bright, dim = rng.sample([left, right], 2)
        width = WIDTHS_MS[i % len(WIDTHS_MS)]
        block = i // len(WIDTHS_MS)
        parallel = (i + block) % 2
        mirrored = bool((i // 2 + block // 2) % 2)
        trials.append(Trial(i, bright, dim, "swap", width, mirrored))
        trials.append(Trial(i, bright, dim, "parallel" if parallel else "blank", width, mirrored))
    rng.shuffle(trials)
    return trials

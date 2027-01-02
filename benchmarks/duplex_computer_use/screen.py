# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The simulated screen and the parser for the clicks a model writes, in 0-1000 coordinates on every path."""

from __future__ import annotations

import io
import json
import math
import random

import regex as re

WIDTH, HEIGHT = 640, 480
COLOURS = {"blue": (40, 90, 230), "red": (215, 40, 40), "green": (30, 150, 70), "yellow": (240, 200, 30)}
COORDINATE_RANGE = 1000

_CELL = 160
_HALF_SIDE = 44
_JITTER = _CELL // 2 - _HALF_SIDE - 4
_CELLS = [(column, row) for column in range(WIDTH // _CELL) for row in range(HEIGHT // _CELL)]

_NUMBER = r"(-?\d+(?:\.\d+)?)"
_CLICK = re.compile(rf"click\s*\(\s*(?:x\s*=\s*)?{_NUMBER}\s*,\s*(?:y\s*=\s*)?{_NUMBER}\s*\)", re.IGNORECASE)
_CLICK_ATTEMPT = re.compile(r"click\W*(?:(?:at|x|y)\W*)*\d", re.IGNORECASE)


def parse_clicks(text: str) -> list[tuple[float, float]]:
    """Every complete ``click(x, y)`` in ``text``, in pixels."""
    points = [to_pixels(float(x), float(y)) for x, y in _CLICK.findall(text)]
    return [point for point in points if all(map(math.isfinite, point))]


def is_unreadable_click(text: str) -> bool:
    """Whether ``text`` names a click with numbers but not in the requested format."""
    return _CLICK_ATTEMPT.search(text) is not None and not parse_clicks(text)


def parse_click_arguments(arguments: object) -> tuple[float, float] | None:
    """The point of a ``click`` tool call, or None when the arguments do not hold one."""
    try:
        decoded = json.loads(arguments) if isinstance(arguments, str) else arguments
        point = to_pixels(float(decoded["x"]), float(decoded["y"]))
    except (ValueError, KeyError, TypeError, OverflowError):
        return None
    return point if all(map(math.isfinite, point)) else None


def to_pixels(x: float, y: float) -> tuple[float, float]:
    return x * WIDTH / COORDINATE_RANGE, y * HEIGHT / COORDINATE_RANGE


class Screen:
    """Four coloured squares. ``advance`` moves all of them, and none stays where it was."""

    def __init__(self, seed: int) -> None:
        self._random = random.Random(seed)
        self._cells: dict[str, tuple[int, int]] = {}
        self.layout = -1
        self.centres: dict[str, tuple[int, int]] = {}
        self.previous: dict[str, tuple[int, int]] = {}
        self.advance()

    def advance(self) -> None:
        while True:
            cells = dict(zip(COLOURS, self._random.sample(_CELLS, len(COLOURS)), strict=True))
            if all(cells[colour] != self._cells.get(colour) for colour in COLOURS):
                break
        self._cells = cells
        self.previous = self.centres
        self.centres = {
            colour: tuple(index * _CELL + _CELL // 2 + self._random.randint(-_JITTER, _JITTER) for index in cell)
            for colour, cell in cells.items()
        }
        self.layout += 1

    def square_at(self, x: float, y: float, *, previous: bool = False) -> str | None:
        centres = self.previous if previous else self.centres
        for colour, (centre_x, centre_y) in centres.items():
            if abs(x - centre_x) <= _HALF_SIDE and abs(y - centre_y) <= _HALF_SIDE:
                return colour
        return None

    def jpeg(self) -> bytes:
        from PIL import Image, ImageDraw

        image = Image.new("RGB", (WIDTH, HEIGHT), (245, 245, 245))
        draw = ImageDraw.Draw(image)
        for colour, (x, y) in self.centres.items():
            draw.rectangle((x - _HALF_SIDE, y - _HALF_SIDE, x + _HALF_SIDE, y + _HALF_SIDE), fill=COLOURS[colour])
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        return buffer.getvalue()

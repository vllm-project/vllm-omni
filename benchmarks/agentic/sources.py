# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Source images for the built-in edit sample, drawn rather than shipped.

An edit needs an input image. Drawing it keeps binaries out of the repository,
lets an edit-only model run the sample with no text-to-image step, and gives
the exact box the product occupies, so the preservation check is scored on the
product and nothing else.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

COLORS = {
    "red": (200, 40, 40),
    "blue": (40, 90, 200),
    "yellow": (235, 190, 30),
    "green": (40, 150, 70),
    "orange": (235, 120, 30),
    "purple": (130, 60, 170),
}

# How each product is named in an instruction, given its colour.
PRODUCTS = {
    "mug": "{color} ceramic mug",
    "gift_box": "{color} gift box with a white ribbon",
    "vase": "{color} vase",
    "beach_ball": "{color}-and-white beach ball",
    "bottle": "{color} bottle with a white label",
    "potted_plant": "potted plant in a {color} pot",
}

# Relative bounding box (left, top, right, bottom) each drawing fills.
BOXES = {
    "mug": (0.38, 0.40, 0.66, 0.72),
    "gift_box": (0.34, 0.32, 0.66, 0.74),
    "vase": (0.38, 0.32, 0.62, 0.74),
    "beach_ball": (0.36, 0.44, 0.64, 0.72),
    "bottle": (0.43, 0.29, 0.57, 0.74),
    "potted_plant": (0.36, 0.28, 0.64, 0.74),
}

BACKGROUND = ((238, 236, 232), (212, 208, 202))  # plain studio sweep, top to bottom
SOURCE_DIR = Path(tempfile.gettempdir()) / "vllm_omni_agentic_sources"


def _darker(c: tuple[int, int, int], f: float = 0.6) -> tuple[int, int, int]:
    return tuple(int(v * f) for v in c)


def _checker(d: ImageDraw.ImageDraw, xy, box: tuple[float, float, float, float], fill, cell: float = 0.04) -> None:
    """Alternating squares in ``box``: structure in both directions, so a moved product cannot match."""
    left, top, right, bottom = box
    rows, cols = round((bottom - top) / cell), round((right - left) / cell)
    for i in range(rows):
        for j in range(cols):
            if (i + j) % 2 == 0:
                x0, y0 = left + j * (right - left) / cols, top + i * (bottom - top) / rows
                d.rectangle(xy(x0, y0, x0 + (right - left) / cols, y0 + (bottom - top) / rows), fill=fill)


def draw_product(
    product: str,
    color: str,
    size: tuple[int, int] = (1024, 1024),
    background: tuple[tuple[int, int, int], tuple[int, int, int]] = BACKGROUND,
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """A product on a plain background, and the relative box to keep (with a small margin)."""
    w, h = size
    img = Image.new("RGB", size)
    d = ImageDraw.Draw(img)
    top, bottom = background
    for y in range(h):
        t = y / max(h - 1, 1)
        d.line([(0, y), (w, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))

    def xy(*pts: float) -> list[float]:
        return [p * (w if i % 2 == 0 else h) for i, p in enumerate(pts)]

    c = COLORS[color]
    edge = _darker(c)
    line = max(2, w // 200)
    white = (245, 245, 240)
    # Every product carries a pattern. Preservation is a correlation, which a
    # flat-coloured product leaves with nothing to correlate: a model that
    # keeps a plain mug but renders it with photographic shading scored 0.
    if product == "mug":
        d.rounded_rectangle(xy(0.38, 0.42, 0.58, 0.72), radius=w * 0.03, fill=c, outline=edge, width=line)
        _checker(d, xy, (0.38, 0.52, 0.58, 0.60), white)
        d.ellipse(xy(0.54, 0.48, 0.66, 0.64), outline=c, width=int(w * 0.025))
        d.ellipse(xy(0.38, 0.40, 0.58, 0.45), fill=_darker(c, 0.8), outline=edge, width=line)
    elif product == "gift_box":
        d.rectangle(xy(0.36, 0.46, 0.64, 0.74), fill=c, outline=edge, width=line)
        d.rectangle(xy(0.34, 0.40, 0.66, 0.47), fill=c, outline=edge, width=line)
        d.rectangle(xy(0.475, 0.40, 0.525, 0.74), fill=white)
        d.rectangle(xy(0.36, 0.57, 0.64, 0.61), fill=white)
        d.ellipse(xy(0.40, 0.32, 0.50, 0.41), outline=white, width=int(w * 0.015))
        d.ellipse(xy(0.50, 0.32, 0.60, 0.41), outline=white, width=int(w * 0.015))
    elif product == "vase":
        d.rectangle(xy(0.46, 0.34, 0.54, 0.50), fill=c, outline=edge, width=line)
        body = xy(0.38, 0.46, 0.62, 0.74)
        d.ellipse(body, fill=c, outline=edge, width=line)
        band = Image.new("L", size, 0)
        _checker(ImageDraw.Draw(band), xy, (0.38, 0.56, 0.62, 0.64), 255)
        clip = Image.new("L", size, 0)
        ImageDraw.Draw(clip).ellipse(body, fill=255)
        img.paste(white, mask=Image.fromarray(np.minimum(np.asarray(band), np.asarray(clip))))
        d.rectangle(xy(0.46, 0.40, 0.54, 0.43), fill=white)
        d.ellipse(xy(0.43, 0.32, 0.57, 0.36), fill=_darker(c, 0.8), outline=edge, width=line)
    elif product == "beach_ball":
        box = xy(0.36, 0.44, 0.64, 0.72)
        for k in range(6):
            d.pieslice(box, k * 60, (k + 1) * 60, fill=c if k % 2 == 0 else white)
        d.ellipse(box, outline=edge, width=line)
    elif product == "bottle":
        d.rectangle(xy(0.475, 0.32, 0.525, 0.46), fill=c, outline=edge, width=line)
        d.rounded_rectangle(xy(0.43, 0.44, 0.57, 0.74), radius=w * 0.02, fill=c, outline=edge, width=line)
        d.rectangle(xy(0.43, 0.54, 0.57, 0.64), fill=white)
        for x0 in (0.445, 0.47, 0.485, 0.51, 0.54):  # a barcode, so the label has structure across
            d.rectangle(xy(x0, 0.565, x0 + 0.008, 0.615), fill=(40, 40, 40))
        d.rectangle(xy(0.47, 0.29, 0.53, 0.33), fill=(60, 60, 60))
    elif product == "potted_plant":
        leaf, leaf_edge = (60, 140, 60), (30, 90, 30)
        for box in ((0.36, 0.44, 0.48, 0.56), (0.52, 0.44, 0.64, 0.56), (0.40, 0.34, 0.52, 0.50),
                    (0.48, 0.34, 0.60, 0.50), (0.44, 0.28, 0.56, 0.44)):  # fmt: skip
            d.ellipse(xy(*box), fill=leaf, outline=leaf_edge, width=line)
        d.polygon(xy(0.42, 0.56, 0.58, 0.56, 0.55, 0.74, 0.45, 0.74), fill=c, outline=edge)
        d.rectangle(xy(0.42, 0.56, 0.58, 0.60), fill=white, outline=edge, width=line)
        d.rectangle(xy(0.437, 0.65, 0.563, 0.675), fill=white)
    else:
        raise ValueError(f"unknown product {product!r}")

    return img, keep_box(product)


def keep_box(product: str, margin: float = 0.01) -> tuple[float, float, float, float]:
    """The product's relative box, padded slightly so its outline is inside."""
    left, top, right, bottom = BOXES[product]
    return (
        round(max(0.0, left - margin), 3),
        round(max(0.0, top - margin), 3),
        round(min(1.0, right + margin), 3),
        round(min(1.0, bottom + margin), 3),
    )


def product_mask(product: str, color: str, size: tuple[int, int] = (1024, 1024)) -> Image.Image:
    """The product's own pixels (255), found as what stays put when the background changes."""
    black = draw_product(product, color, size, background=((0, 0, 0), (0, 0, 0)))[0]
    white = draw_product(product, color, size, background=((255, 255, 255), (255, 255, 255)))[0]
    same = (np.asarray(black) == np.asarray(white)).all(axis=2)
    return Image.fromarray((same * 255).astype(np.uint8), mode="L")


def _write(stem: str, image: Image.Image) -> Path:
    # Named by content, so a changed drawing never reuses a stale file.
    path = SOURCE_DIR / f"{stem}-{hashlib.sha1(image.tobytes()).hexdigest()[:10]}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{id(path)}.tmp")
        image.save(tmp, format="PNG")
        tmp.replace(path)  # atomic, so two runs starting together never read half a file
    return path


def source_paths(product: str, color: str, size: tuple[int, int]) -> tuple[Path, Path]:
    """The drawing and its mask on disk, for a step to name; identical on every run."""
    stem = f"{product}-{color}-{size[0]}x{size[1]}"
    image = _write(stem, draw_product(product, color, size)[0])
    return image, _write(f"{stem}-mask", product_mask(product, color, size))

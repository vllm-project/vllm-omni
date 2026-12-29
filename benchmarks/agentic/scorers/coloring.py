# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Programmatic checks for a coloring page.

A coloring page is judged by what a child or a printer needs, not by aesthetics:
black outlines on white paper, no color, no gray shading, no solid black fills,
and enough closed regions to color in. Each check is a pure function of the
pixels, so scores are reproducible and need no judge model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image
from scipy import ndimage

# Luminance cut-offs on 0..255. Anti-aliased line edges fall between them, which
# is why shading is measured only away from the lines (see _shading_fraction).
INK_MAX = 96
PAPER_MIN = 200
REGION_SPLIT = 128

# Minimum closed regions by the complexity the prompt asked for.
MIN_REGIONS = {"simple": 5, "medium": 12, "detailed": 25}

# Widest outline, in units of 1/512 of the short side, that is still a line
# rather than a fill. "simple" prompts ask for very thick outlines; at 9 units
# those read as solid fill.
MAX_STROKE = {"simple": 14, "medium": 9, "detailed": 9}

# Smallest closed region counted, as a fraction of the image; smaller pieces
# are line noise. "detailed" prompts ask for many small areas, which the
# default would discard.
MIN_REGION_AREA = {"simple": 0.0005, "medium": 0.0005, "detailed": 0.0001}


@dataclass
class ColoringThresholds:
    max_colored_fraction: float = 0.02
    max_shading_fraction: float = 0.03
    min_ink_fraction: float = 0.02
    max_ink_fraction: float = 0.35
    # A solid blob over ~3% of the page is plainly wrong on a coloring page,
    # while legitimate solid areas (pupils, small accents) stay well under 1%,
    # so the bound sits between them. Still uncalibrated against real model
    # outputs; see README.
    max_fill_fraction: float = 0.02
    max_aspect_error: float = 0.03


@dataclass
class ColoringScore:
    colored_fraction: float
    shading_fraction: float
    ink_fraction: float
    fill_fraction: float
    closed_regions: int
    aspect_error: float
    checks: dict[str, bool]

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    def to_dict(self) -> dict:
        d = asdict(self)
        d["passed"] = self.passed
        return d


def _luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb @ np.array([0.299, 0.587, 0.114])


def _shading_fraction(lum: np.ndarray, ink: np.ndarray, radius: int) -> float:
    gray = (lum >= INK_MAX) & (lum <= PAPER_MIN)
    near_line = ndimage.binary_dilation(ink, iterations=radius)
    return float((gray & ~near_line).mean())


def _fill_fraction(ink: np.ndarray, stroke: int) -> float:
    # Opening with a square wider than any outline stroke removes the lines and
    # keeps only areas that are solid black.
    kept = ndimage.binary_opening(ink, structure=np.ones((stroke, stroke), dtype=bool))
    return float(kept.mean())


def _closed_regions(lum: np.ndarray, min_area: float) -> int:
    paper = lum >= REGION_SPLIT
    labels, n = ndimage.label(paper)  # 4-connectivity: a gap in a line leaks the region
    if n == 0:
        return 0
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    keep = sizes >= min_area * lum.size
    keep[0] = False
    keep[border] = False
    return int(keep.sum())


def score_coloring_page(
    image: Image.Image,
    *,
    target_aspect: float,
    complexity: str = "medium",
    thresholds: ColoringThresholds | None = None,
) -> ColoringScore:
    """Score one image. ``target_aspect`` is width / height as requested.

    Keyword-only and free of ``Step`` so it can be exercised from a drawn
    image in a unit test; ``score()`` below adapts it for the runner.
    """
    t = thresholds or ColoringThresholds()
    if complexity not in MIN_REGIONS:
        complexity = "medium"
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w = rgb.shape[:2]
    lum = _luminance(rgb)
    ink = lum < INK_MAX

    # Scale the morphology to the image so a 2K page is judged like a 1K one.
    unit = max(1, round(min(h, w) / 512))
    colored = float(((rgb.max(axis=2) - rgb.min(axis=2)) > 40).mean())
    shading = _shading_fraction(lum, ink, radius=2 * unit)
    ink_frac = float(ink.mean())
    fill = _fill_fraction(ink, stroke=MAX_STROKE[complexity] * unit)
    regions = _closed_regions(lum, MIN_REGION_AREA[complexity])
    aspect_error = abs((w / h) - target_aspect) / target_aspect

    checks = {
        "no_color": colored <= t.max_colored_fraction,
        "no_shading": shading <= t.max_shading_fraction,
        "ink_amount": t.min_ink_fraction <= ink_frac <= t.max_ink_fraction,
        "no_solid_fill": fill <= t.max_fill_fraction,
        "enough_regions": regions >= MIN_REGIONS[complexity],
        "aspect_ratio": aspect_error <= t.max_aspect_error,
    }
    return ColoringScore(
        colored_fraction=round(colored, 4),
        shading_fraction=round(shading, 4),
        ink_fraction=round(ink_frac, 4),
        fill_fraction=round(fill, 4),
        closed_regions=regions,
        aspect_error=round(aspect_error, 4),
        checks=checks,
    )


def score(image: Image.Image, instance) -> ColoringScore:
    """Registry entry point: the signature every scorer presents to the runner."""
    return score_coloring_page(
        image,
        target_aspect=instance.target_aspect,
        complexity=instance.meta.get("complexity", "medium"),
    )

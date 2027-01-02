# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checks for an edit: change what was asked, keep everything else."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image


@dataclass
class EditThresholds:
    min_local_change: float = 0.04
    max_aspect_error: float = 0.03


@dataclass
class EditScore:
    keep_similarity: float | None
    overall_similarity: float
    local_change: float
    aspect_error: float
    checks: dict[str, bool]

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    def to_dict(self) -> dict:
        return {**asdict(self), "passed": self.passed}


def _grey(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(image.convert("L").resize(size, Image.BILINEAR), dtype=np.float64)


def similarity(
    a: Image.Image,
    b: Image.Image,
    size: tuple[int, int] = (160, 160),
    mask: Image.Image | None = None,
) -> float:
    """Normalised correlation of two images, on 0..1."""
    x, y = _grey(a, size).ravel(), _grey(b, size).ravel()
    if mask is not None:
        keep = np.asarray(mask.convert("L").resize(size, Image.NEAREST)).ravel() > 0
        x, y = x[keep], y[keep]
    if x.size == 0:
        return 0.0
    x -= x.mean()
    y -= y.mean()
    denom = float(np.sqrt((x * x).sum() * (y * y).sum()))
    if denom == 0.0:
        return 0.0
    return float(max(0.0, min(1.0, (x @ y) / denom)))


def local_change(a: Image.Image, b: Image.Image, grid: int = 8, size: tuple[int, int] = (256, 256)) -> float:
    """How much the most-changed region changed, on 0..1."""
    x, y = _grey(a, size), _grey(b, size)
    h, w = x.shape
    ch, cw = h // grid, w // grid
    worst = 0.0
    for i in range(grid):
        for j in range(grid):
            cell_a = x[i * ch : (i + 1) * ch, j * cw : (j + 1) * cw]
            cell_b = y[i * ch : (i + 1) * ch, j * cw : (j + 1) * cw]
            worst = max(worst, float(np.abs(cell_a - cell_b).mean()) / 255.0)
    return min(1.0, worst)


def crop(image: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    """Crop by relative box (left, top, right, bottom) in 0..1."""
    w, h = image.size
    left, top, right, bottom = box
    return image.crop((int(left * w), int(top * h), int(right * w), int(bottom * h)))


def score_photo_edit(
    output: Image.Image,
    source: Image.Image,
    *,
    target_aspect: float,
    keep_box: tuple[float, float, float, float] | None = None,
    keep_mask: Image.Image | None = None,
    thresholds: EditThresholds | None = None,
) -> EditScore:
    """Score one edit against its source."""
    t = thresholds or EditThresholds()
    w, h = output.size
    overall = similarity(output, source)
    changed = local_change(output, source)
    aspect_error = abs((w / h) - target_aspect) / target_aspect
    checks = {
        "edit_applied": changed >= t.min_local_change,
        "aspect_ratio": aspect_error <= t.max_aspect_error,
    }
    keep = None
    if keep_box is not None or keep_mask is not None:
        box = keep_box or (0.0, 0.0, 1.0, 1.0)
        mask = crop(keep_mask, box) if keep_mask is not None else None
        keep = similarity(crop(output, box), crop(source, box), mask=mask)
    return EditScore(
        keep_similarity=None if keep is None else round(keep, 4),
        overall_similarity=round(overall, 4),
        local_change=round(changed, 4),
        aspect_error=round(aspect_error, 4),
        checks=checks,
    )


def score(image: Image.Image, instance) -> EditScore:
    """Registry entry point. The source is the image this edit was given."""
    source = Image.open(instance.meta["source_image"]).convert("RGB")
    box = instance.meta.get("keep_box")
    mask = instance.meta.get("keep_mask")
    return score_photo_edit(
        image,
        source,
        target_aspect=instance.target_aspect,
        keep_box=tuple(box) if box else None,
        keep_mask=Image.open(mask) if mask else None,
    )


score.needs_source = True

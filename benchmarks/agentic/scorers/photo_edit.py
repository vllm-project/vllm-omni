# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checks for an edit: change what was asked, keep everything else.

An edit has two ways to fail and they pull against each other. A model can
ignore the instruction and hand back the original, or it can apply the change
and redraw the subject along with it. Scoring only similarity rewards the first;
scoring only difference rewards the second. Both are measured here, and an edit
has to land between them.

The subject is kept where the request said to keep it. These checks work on the
region the instance names — the area that must survive the edit — and on the
whole frame for the change itself. What they cannot judge is whether the change
is the *right* change; that is the judge's job.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image


@dataclass
class EditThresholds:
    # Below this the subject was redrawn; the edit destroyed what it was told
    # to keep.
    min_keep_similarity: float = 0.55
    # Above this nothing happened: the model returned the source.
    max_overall_similarity: float = 0.985
    # Below this the whole frame was replaced rather than edited.
    min_overall_similarity: float = 0.15
    max_aspect_error: float = 0.03


@dataclass
class EditScore:
    keep_similarity: float
    overall_similarity: float
    aspect_error: float
    checks: dict[str, bool]

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    def to_dict(self) -> dict:
        return {**asdict(self), "passed": self.passed}


def _grey(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(image.convert("L").resize(size, Image.BILINEAR), dtype=np.float64)


def similarity(a: Image.Image, b: Image.Image, size: tuple[int, int] = (160, 160)) -> float:
    """Normalised correlation of two images, on 0..1.

    Both are resampled to one grid first, so an edit that legitimately changes
    the output size is still comparable. Correlation rather than a pixel
    difference because it ignores a uniform shift in brightness or contrast,
    which an edit may change without touching the subject's structure. A
    constant image correlates with nothing, so it scores 0 rather than dividing
    by zero.
    """
    x, y = _grey(a, size).ravel(), _grey(b, size).ravel()
    x -= x.mean()
    y -= y.mean()
    denom = float(np.sqrt((x * x).sum() * (y * y).sum()))
    if denom == 0.0:
        return 0.0
    return float(max(0.0, min(1.0, (x @ y) / denom)))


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
    keep_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    thresholds: EditThresholds | None = None,
) -> EditScore:
    """Score one edit against its source. ``keep_box`` is what must survive."""
    t = thresholds or EditThresholds()
    w, h = output.size
    keep = similarity(crop(output, keep_box), crop(source, keep_box))
    overall = similarity(output, source)
    aspect_error = abs((w / h) - target_aspect) / target_aspect
    return EditScore(
        keep_similarity=round(keep, 4),
        overall_similarity=round(overall, 4),
        aspect_error=round(aspect_error, 4),
        checks={
            "subject_preserved": keep >= t.min_keep_similarity,
            "edit_applied": overall <= t.max_overall_similarity,
            "not_replaced": overall >= t.min_overall_similarity,
            "aspect_ratio": aspect_error <= t.max_aspect_error,
        },
    )


def score(image: Image.Image, instance) -> EditScore:
    """Registry entry point. The source is the image this edit was given."""
    source = Image.open(instance.meta["source_image"]).convert("RGB")
    box = instance.meta.get("keep_box") or (0.0, 0.0, 1.0, 1.0)
    return score_photo_edit(image, source, target_aspect=instance.target_aspect, keep_box=tuple(box))

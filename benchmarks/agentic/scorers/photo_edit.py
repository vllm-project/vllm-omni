# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checks for an edit: change what was asked, keep everything else.

An edit has two ways to fail and they pull against each other. A model can
ignore the instruction and hand back the original, or it can apply the change
and redraw the subject along with it. Scoring only similarity rewards the first;
scoring only difference rewards the second. Both are measured here, and an edit
has to land between them.

The subject is kept where the request said to keep it, so preservation is
checked only on a region the instance names. Applying it to the whole frame
instead looks like a stricter test and is in fact a broken one: a model that
regenerates the image to make the edit scores low everywhere, while a model
that returns its input scores perfectly. Run against Qwen-Image-Edit, which
redraws, and MiniMax-H3-Image, which often does nothing, a whole-frame
preservation check ranked the model that did nothing first — the reverse of
both the published ranking and of what the judge said about the same images.

So a dataset that does not say what must survive gets no preservation score.

Preservation is measured, not gated, as EdiVal and Emu Edit report content
consistency beside the verdict rather than as part of it. A pixel comparison
needs the subject to stay where it was. Qwen-Image-Edit keeps the product
intact but re-composes the scene around it (scaled, moved, in perspective),
and every pixel measure tried failed it on round one while scoring a
different product nearly as high. Whether the subject is the same object is
a judgement for an image-feature model or the judge, not for this check.
What these checks cannot judge at all is whether the change is the *right*
change; that is the judge's job, reported separately.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image


@dataclass
class EditThresholds:
    # Below this no region changed enough to be an edit: the model returned its
    # input. Measured per grid cell, so a small localised edit still counts;
    # a whole-image average cannot see one.
    min_local_change: float = 0.04
    max_aspect_error: float = 0.03


@dataclass
class EditScore:
    # Recorded, never gated on (see the module docstring). None when the
    # dataset named no region to preserve; not 1.0, which would read as
    # "preserved".
    keep_similarity: float | None
    # Recorded, never gated on: how much of the frame moved is the kind of
    # thing EdiVal reports as a separate content-consistency score, and a model
    # that redraws more is not thereby wrong.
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
    """Normalised correlation of two images, on 0..1.

    Both are resampled to one grid first, so an edit that legitimately changes
    the output size is still comparable. Correlation rather than a pixel
    difference because it ignores a uniform shift in brightness or contrast,
    which an edit may change without touching the subject's structure. A
    constant image correlates with nothing, so it scores 0 rather than dividing
    by zero.

    With ``mask``, only its non-zero pixels are compared. A box around a
    subject also holds background, and a background that turns from lighter
    than the subject to darker flips the correlation of an untouched subject
    to zero.
    """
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
    """How much the most-changed region changed, on 0..1.

    Whether an edit happened cannot be read from a whole-image average. An
    instruction like "change the count of the ball to 3" rewrites perhaps 2% of
    the pixels, leaving global correlation at 0.99 whether or not the model
    obeyed — this check marked such an edit "not applied" until a real EdiVal
    run showed the balls plainly added.

    So the image is divided into a grid and each cell compared on its own; the
    score is the largest cell-level change. A localised edit lights up one
    cell, while a model that returned its input lights up none.
    """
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
    """Score one edit against its source.

    ``keep_box`` is the region the request said must survive, relative to the
    frame. ``keep_mask`` (same frame as the source, non-zero = keep) narrows
    that to the subject's own pixels, so a changed background inside the box
    does not count against it. Without either there is no preservation score:
    see the module docstring for why the whole frame is not a usable stand-in,
    and why the score is recorded rather than checked.
    """
    t = thresholds or EditThresholds()
    w, h = output.size
    overall = similarity(output, source)
    changed = local_change(output, source)
    aspect_error = abs((w / h) - target_aspect) / target_aspect
    checks = {
        # Did anything change anywhere, rather than did the average move.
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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Parity cases, deterministic inputs and image metrics for Kandinsky ImageSR reference comparisons."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class ParityCase:
    """One comparison: an input image, an upscale factor and an optional timestep choice."""

    case_id: str
    input_name: str
    upscale_factor: int
    creativity: int | None = None
    one_step_t: float | None = None

    def extra_args(self) -> dict[str, int | float]:
        """Return the request ``extra_args`` that select this case."""
        args: dict[str, int | float] = {"upscale_factor": self.upscale_factor}
        if self.creativity is not None:
            args["creativity"] = self.creativity
        if self.one_step_t is not None:
            args["one_step_t"] = self.one_step_t
        return args


INPUT_SIZES: dict[str, tuple[int, int]] = {
    "photo_1024": (1024, 1024),
    "synthetic_512": (512, 512),
    "small_300x200": (300, 200),
    "large_2048x1536": (2048, 1536),
}
UPSCALE_FACTORS = (1, 2, 4)
CREATIVITY_LEVELS = (0, 4, 8)

CASES: tuple[ParityCase, ...] = tuple(
    ParityCase(f"{name}_x{factor}_c{level}", name, factor, creativity=level)
    for name in INPUT_SIZES
    for factor in UPSCALE_FACTORS
    for level in CREATIVITY_LEVELS
) + (ParityCase("raw_t017_x4_photo_1024", "photo_1024", 4, one_step_t=0.17),)


def _center_crop(image: Image.Image, aspect: float) -> Image.Image:
    """Crop the largest centered region with ``width / height == aspect``."""
    width, height = image.size
    if width / height > aspect:
        new_width = round(height * aspect)
        left = (width - new_width) // 2
        return image.crop((left, 0, left + new_width, height))
    new_height = round(width / aspect)
    top = (height - new_height) // 2
    return image.crop((0, top, width, top + new_height))


def poster_crop(poster: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Center-crop the poster to the aspect of ``size`` (W, H) and resize it bicubically."""
    width, height = size
    return _center_crop(poster, width / height).resize(size, Image.Resampling.BICUBIC)


def _synthetic(size: tuple[int, int]) -> Image.Image:
    """Draw a horizontal gradient with 1-3 px lines, a 1 px checkerboard and text."""
    width, height = size
    ramp = np.linspace(0.0, 255.0, width, dtype=np.float32)[None, :].repeat(height, axis=0)
    pixels = np.stack([ramp, np.full_like(ramp, 128.0), 255.0 - ramp], axis=-1).round().astype(np.uint8)
    checker = ((np.indices((64, 64)).sum(axis=0) % 2) * 255).astype(np.uint8)
    pixels[height - 84 : height - 20, 20:84] = checker[..., None]
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    for index, line_width in enumerate((1, 2, 3)):
        offset = 40 + index * 30
        draw.line([(20, offset), (width - 20, offset)], fill=(0, 0, 0), width=line_width)
        draw.line([(offset, 140), (offset, height - 100)], fill=(255, 255, 255), width=line_width)
    draw.line([(150, 140), (width - 20, height - 20)], fill=(255, 255, 0), width=2)
    font = ImageFont.load_default()
    for row, text in enumerate(("Kandinsky ImageSR 2.0", "vLLM-Omni parity 0123456789", "The quick brown fox jumps")):
        draw.text((150, 160 + row * 24), text, fill=(0, 0, 0), font=font)
    return image


def build_inputs(poster_path: Path) -> dict[str, Image.Image]:
    """Build every parity input deterministically from the poster and a drawn synthetic image."""
    with Image.open(poster_path) as opened:
        poster = opened.convert("RGB")
    images = {
        "photo_1024": poster_crop(poster, INPUT_SIZES["photo_1024"]),
        "synthetic_512": _synthetic(INPUT_SIZES["synthetic_512"]),
        "small_300x200": poster_crop(poster, INPUT_SIZES["small_300x200"]),
        "large_2048x1536": poster_crop(poster, INPUT_SIZES["large_2048x1536"]),
    }
    for name, image in images.items():
        if image.size != INPUT_SIZES[name]:
            raise AssertionError(f"{name}: built {image.size}, expected {INPUT_SIZES[name]}")
    return images


PROFILES: dict[str, dict[str, object]] = {
    "eager_sdpa": {"enforce_eager": True, "diffusion_attention_backend": "TORCH_SDPA"},
    "default": {},
    "tp2": {"tensor_parallel_size": 2},
    "fp8": {"quantization": "fp8"},
}
THRESHOLDS_DB: dict[str, float] = {"eager_sdpa": math.inf, "default": 45.0, "tp2": 45.0}
KERNEL_SPREAD_MARGIN_DB = 3.0


def parity_threshold(profile: str, reference_entry: Mapping[str, Any]) -> float | None:
    """Return the lowest PSNR a profile may reach on one case, or ``None`` for a report-only profile.

    ``eager_sdpa`` runs the reference's kernels and must match it bit for bit (``inf``). A compiled profile may
    move the output as far as the published model moves when only its attention kernel changes: the threshold
    is the lower of ``THRESHOLDS_DB`` and the case's ``cudnn_sdpa_spread`` PSNR minus ``KERNEL_SPREAD_MARGIN_DB``.
    """
    threshold = THRESHOLDS_DB.get(profile)
    if threshold is None or math.isinf(threshold):
        return threshold
    spread = reference_entry.get("cudnn_sdpa_spread", {}).get("psnr", math.inf)
    return min(threshold, spread - KERNEL_SPREAD_MARGIN_DB)


def quantize(image: torch.Tensor) -> torch.Tensor:
    """Convert a float image in [0, 1] to uint8 by truncation, as the reference ``tensor_to_pil`` does."""
    return image.mul(255.0).clamp(0.0, 255.0).to(torch.uint8)


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return the PSNR in dB between two float images in [0, 1]; ``inf`` when they are equal."""
    mse = torch.mean((a.double() - b.double()) ** 2).item()
    return math.inf if mse == 0.0 else 10.0 * math.log10(1.0 / mse)


def max_level_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """Return the largest absolute difference in 8-bit levels after truncating both images."""
    return int((quantize(a).int() - quantize(b).int()).abs().max().item())


def _describe(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return f"a {value.dtype} tensor of shape {tuple(value.shape)}"
    if isinstance(value, Image.Image):
        return f"a {value.mode} image of {value.width}x{value.height}"
    return f"a {type(value).__name__}"


def compare_output(result: Any, expected: torch.Tensor, *, as_uint8: bool) -> dict[str, Any]:
    """Check one engine output against its ``(1, 3, H, W)`` float32 reference, then measure the difference.

    The output must be exactly what was requested: a float32 tensor of the reference's shape, or (``as_uint8``)
    an RGB PIL image of the reference's size, compared with the reference truncated to 8 bits. A wrong type, shape
    or dtype, or a NaN or infinite value, is reported in ``"error"`` and no metric is computed. Otherwise the entry
    holds ``psnr``, ``max_level_diff``, ``identical`` (all values equal) and ``compared``.
    """
    _, _, height, width = expected.shape
    if as_uint8:
        if not isinstance(result, Image.Image) or result.mode != "RGB" or result.size != (width, height):
            return {"error": f"expected an RGB image of {width}x{height}, got {_describe(result)}"}
        candidate = torch.from_numpy(np.asarray(result).copy()).permute(2, 0, 1).unsqueeze(0)
        reference = quantize(expected)
        return {
            "psnr": psnr(candidate.float() / 255.0, reference.float() / 255.0),
            "max_level_diff": int((candidate.int() - reference.int()).abs().max().item()),
            "identical": bool(torch.equal(candidate, reference)),
            "compared": "uint8",
        }
    if not isinstance(result, torch.Tensor) or result.dtype != torch.float32 or result.shape != expected.shape:
        return {"error": f"expected a float32 tensor of shape {tuple(expected.shape)}, got {_describe(result)}"}
    candidate = result.cpu()
    if not bool(torch.isfinite(candidate).all()):
        return {"error": "the output holds NaN or infinite values"}
    return {
        "psnr": psnr(candidate, expected),
        "max_level_diff": max_level_diff(candidate, expected),
        "identical": bool(torch.equal(candidate, expected)),
        "compared": "float",
    }


def case_failure(entry: Mapping[str, Any], threshold: float | None) -> str | None:
    """Return why one compared case fails, or ``None`` when it passes.

    An ``"error"`` fails every profile, report-only ones (threshold ``None``) included. An infinite threshold
    requires identical values; a finite one a PSNR at or above it.
    """
    if "error" in entry:
        return str(entry["error"])
    if threshold is None:
        return None
    if math.isinf(threshold):
        if entry["identical"]:
            return None
        return f"not identical: PSNR {entry['psnr']:.3f} dB, up to {entry['max_level_diff']} levels apart"
    if entry["psnr"] >= threshold:
        return None
    return f"PSNR {entry['psnr']:.3f} dB is below the threshold of {threshold:.3f} dB"

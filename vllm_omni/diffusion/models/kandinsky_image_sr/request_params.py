# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request parameters of Kandinsky ImageSR: bundle configuration, scale, timestep, overlap and output limits.

The scale comes from ``extra_args["upscale_factor"]``, else from an explicit output size, else x4. The timestep
comes from ``extra_args["creativity"]`` (a calibrated preset) or ``extra_args["one_step_t"]``, else from
``strength``, else from the per-scale default; it must be one of the timesteps baked into the checkpoint.
The output pixel limit bounds the output and also the tile grid after padding, which sizes the blend buffers;
one tile is always allowed. ``/v1/images/edits`` hands the server's ``--max-generated-image-size`` over in
``extra_args``, and the lower of the two limits applies. Every rejection is an
:class:`~vllm_omni.errors.OmniClientError`, surfaced to clients as HTTP 400.
"""

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_extras import MAX_GENERATED_IMAGE_SIZE_EXTRA_ARG

CREATIVITY_TIMESTEPS: dict[int, tuple[float, ...]] = {
    1: (0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118),
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
LEGACY_X1_CREATIVITY_TIMESTEPS = (0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.10)
DEFAULT_ONE_STEP_T: dict[str, float] = {str(factor): values[4] for factor, values in CREATIVITY_TIMESTEPS.items()}
SUPPORTED_UPSCALE_FACTORS = (1, 2, 4)
DEFAULT_UPSCALE_FACTOR = 4
MAX_CREATIVITY = 8
MAX_OVERLAP = 0.5
BAKED_TOLERANCE = 1e-6
DEFAULT_MAX_OUTPUT_PIXELS = 8192 * 8192
MAX_OUTPUT_PIXELS_ENV = "VLLM_OMNI_KANDINSKY_IMAGE_SR_MAX_OUTPUT_PIXELS"
OUTPUT_TYPES = ("pil", "np", "pt")


@dataclass(frozen=True)
class KandinskyImageSRBundleConfig:
    """Pipeline settings from ``model_index.json`` plus the baked timesteps of ``transformer/config.json``."""

    upscale_factors: tuple[int, ...]
    one_step_t_by_factor: dict[str, float]
    tile_size: int
    overlap: float
    scale_factor: tuple[float, float, float]
    baked_timesteps: tuple[float, ...]
    baked_latent_size: int

    @classmethod
    def from_bundle(cls, root: str | os.PathLike[str]) -> "KandinskyImageSRBundleConfig":
        """Read a bundle folder; a missing x1 default becomes 0.05, as in the reference pipeline."""
        root = Path(root)
        index = json.loads((root / "model_index.json").read_text())
        transformer = json.loads((root / "transformer" / "config.json").read_text())
        factors = tuple(int(value) for value in index.get("upscale_factors", SUPPORTED_UPSCALE_FACTORS))
        defaults = index.get("one_step_t_by_factor") or DEFAULT_ONE_STEP_T
        one_step_t_by_factor = {str(key): float(value) for key, value in defaults.items()}
        if 1 in factors:
            one_step_t_by_factor.setdefault("1", DEFAULT_ONE_STEP_T["1"])
        return cls(
            upscale_factors=factors,
            one_step_t_by_factor=one_step_t_by_factor,
            tile_size=int(index.get("tile_size", 1024)),
            overlap=float(index.get("overlap", 0.25)),
            scale_factor=tuple(float(value) for value in index.get("scale_factor", (1.0, 1.0, 1.0))),
            baked_timesteps=tuple(float(value) for value in transformer.get("baked_timesteps") or ()),
            baked_latent_size=int(transformer.get("baked_latent_size", 128)),
        )


@dataclass(frozen=True)
class KandinskyImageSRParams:
    """Resolved request: scale, timestep and its baked index, LQ tile overlap and output type."""

    upscale_factor: int
    one_step_t: float
    timestep_index: int
    overlap: float
    output_type: str


def max_output_pixels() -> int:
    """Return the output pixel limit from ``VLLM_OMNI_KANDINSKY_IMAGE_SR_MAX_OUTPUT_PIXELS`` (default 8192x8192).

    Raises:
        ValueError: when the variable is set to anything but a positive integer.
    """
    raw = os.environ.get(MAX_OUTPUT_PIXELS_ENV)
    if raw is None:
        return DEFAULT_MAX_OUTPUT_PIXELS
    if not raw.strip().isdigit() or int(raw) <= 0:
        raise ValueError(f"{MAX_OUTPUT_PIXELS_ENV} must be a positive integer, got {raw!r}")
    return int(raw)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _listing(values: Sequence[float]) -> str:
    return ", ".join(f"{value:g}" for value in values)


def baked_timestep_index(one_step_t: float, baked_timesteps: Sequence[float]) -> int:
    """Return the index of the baked timestep within 1e-6 of ``one_step_t``.

    Raises:
        OmniClientError: when no baked timestep is close enough; the message lists the available values.
        ValueError: when the transformer config lists no baked timesteps (a malformed checkpoint).
    """
    if not baked_timesteps:
        raise ValueError("the transformer config has no baked_timesteps")
    distances = [abs(one_step_t - value) for value in baked_timesteps]
    index = min(range(len(distances)), key=distances.__getitem__)
    if distances[index] > BAKED_TOLERANCE:
        raise OmniClientError(
            f"one_step_t={one_step_t:g} is not baked into this model; available values: {_listing(baked_timesteps)}"
        )
    return index


def _factor_from_size(sampling: OmniDiffusionSamplingParams, height: int, width: int, factors: tuple[int, ...]) -> int:
    out_height, out_width = sampling.height, sampling.width
    factor = out_width // width
    if out_width % width or out_height % height or out_height // height != factor or factor not in factors:
        raise OmniClientError(
            f"requested size {out_width}x{out_height} must be the input size {width}x{height} "
            f"times one of {_listing(factors)}"
        )
    return factor


def _resolve_factor(
    sampling: OmniDiffusionSamplingParams,
    extra: Mapping[str, Any],
    height: int,
    width: int,
    config: KandinskyImageSRBundleConfig,
) -> int:
    requested = extra.get("upscale_factor")
    if requested is not None and (not _is_int(requested) or requested not in config.upscale_factors):
        raise OmniClientError(f"upscale_factor must be one of {_listing(config.upscale_factors)}, got {requested!r}")
    explicit_height = sampling.height is not None and not sampling.height_not_provided
    explicit_width = sampling.width is not None and not sampling.width_not_provided
    if explicit_height != explicit_width:
        raise OmniClientError("set both height and width for an explicit output size, or neither")
    if explicit_height:
        out_height, out_width = sampling.height, sampling.width
        if not (_is_int(out_height) and _is_int(out_width)) or out_height <= 0 or out_width <= 0:
            raise OmniClientError(f"height and width must be positive integers, got {out_height!r} and {out_width!r}")
        factor = _factor_from_size(sampling, height, width, config.upscale_factors)
        if requested is not None and requested != factor:
            raise OmniClientError(
                f"upscale_factor={requested} conflicts with the requested size {sampling.width}x{sampling.height}"
            )
        return factor
    if requested is not None:
        return requested
    if DEFAULT_UPSCALE_FACTOR not in config.upscale_factors:
        raise OmniClientError(f"this model supports upscale_factor {_listing(config.upscale_factors)}; set one")
    return DEFAULT_UPSCALE_FACTOR


def _resolve_timestep(
    sampling: OmniDiffusionSamplingParams,
    extra: Mapping[str, Any],
    factor: int,
    config: KandinskyImageSRBundleConfig,
) -> float:
    creativity = extra.get("creativity")
    one_step_t = extra.get("one_step_t")
    if creativity is not None and one_step_t is not None:
        raise OmniClientError("creativity and one_step_t are mutually exclusive")
    value: float | None = None
    if creativity is not None:
        if not _is_int(creativity) or not 0 <= creativity <= MAX_CREATIVITY:
            raise OmniClientError(f"creativity must be an integer from 0 to {MAX_CREATIVITY}, got {creativity!r}")
        presets = CREATIVITY_TIMESTEPS.get(factor)
        if presets is None:
            raise OmniClientError(f"creativity presets exist for x1, x2 and x4 only, got x{factor}")
        if factor == 1 and config.one_step_t_by_factor.get("1") == LEGACY_X1_CREATIVITY_TIMESTEPS[4]:
            presets = LEGACY_X1_CREATIVITY_TIMESTEPS
        value = presets[creativity]
    elif one_step_t is not None:
        if not _is_number(one_step_t):
            raise OmniClientError(f"one_step_t must be a number, got {one_step_t!r}")
        value = float(one_step_t)
    if sampling.strength is not None:
        if not _is_number(sampling.strength):
            raise OmniClientError(f"strength must be a number, got {sampling.strength!r}")
        strength = float(sampling.strength)
        if value is not None and abs(strength - value) > BAKED_TOLERANCE:
            raise OmniClientError(f"strength={strength:g} conflicts with the timestep {value:g} from extra_args")
        if value is None:
            value = strength
    if value is None:
        default = config.one_step_t_by_factor.get(str(factor))
        if default is None:
            raise OmniClientError(f"no default timestep is configured for x{factor}")
        value = default
    if not 0.0 < value < 1.0:
        raise OmniClientError(f"one_step_t must lie in (0, 1), got {value:g}")
    return value


def _output_limit(extra: Mapping[str, Any], max_pixels: int) -> tuple[int, str]:
    """Return the output pixel limit and what sets it: ours, or a lower server limit handed over in ``extra_args``."""
    server_limit = extra.get(MAX_GENERATED_IMAGE_SIZE_EXTRA_ARG)
    if server_limit is None:
        return max_pixels, MAX_OUTPUT_PIXELS_ENV
    if not _is_int(server_limit) or server_limit <= 0:
        raise OmniClientError(f"{MAX_GENERATED_IMAGE_SIZE_EXTRA_ARG} must be a positive integer, got {server_limit!r}")
    if server_limit < max_pixels:
        return server_limit, "the server's --max-generated-image-size"
    return max_pixels, MAX_OUTPUT_PIXELS_ENV


def _resolve_overlap(extra: Mapping[str, Any], config: KandinskyImageSRBundleConfig) -> float:
    overlap = extra.get("overlap")
    if overlap is None:
        return config.overlap
    if not _is_number(overlap) or not 0.0 < overlap <= MAX_OVERLAP:
        raise OmniClientError(f"overlap must be a number in (0, {MAX_OVERLAP:g}], got {overlap!r}")
    return float(overlap)


def resolve_params(
    sampling: OmniDiffusionSamplingParams,
    input_size: tuple[int, int],
    config: KandinskyImageSRBundleConfig,
    max_pixels: int,
) -> KandinskyImageSRParams:
    """Resolve and validate one request for an input of ``input_size = (height, width)`` pixels.

    Unknown ``extra_args`` keys are ignored, as are prompt, steps, guidance and seed.

    A side shorter than the low-quality tile ``tile_size / f`` is padded to it, and the blend buffers, the padded
    input and the number of tiles follow that padded grid, so the grid must fit ``max_pixels`` as well. One tile
    (``tile_size`` squared) is always allowed, so that a limit below one tile still serves outputs that fit it.

    The chat API routes its standard ``n`` field to ``extra_args["n"]``; it must be 1, like
    ``num_outputs_per_prompt``. ``extra_args["max_generated_image_size"]`` (set by ``/v1/images/edits``) lowers
    ``max_pixels`` when it is smaller.

    Raises:
        OmniClientError: for an empty input, ``n > 1``, an explicit size that is not two positive integers, an
            unsupported or conflicting scale or timestep, an overlap outside (0, 0.5], an unknown output type, an
            output above the limit or a padded tile grid above ``max(limit, tile_size ** 2)``.
    """
    height, width = input_size
    if height <= 0 or width <= 0:
        raise OmniClientError(f"the input image is empty ({width}x{height} pixels)")
    extra = sampling.extra_args or {}
    chat_n = extra.get("n")
    if sampling.num_outputs_per_prompt != 1 or (chat_n is not None and not (_is_int(chat_n) and chat_n == 1)):
        raise OmniClientError("Kandinsky ImageSR returns exactly one image per request; set n=1")
    limit, limit_source = _output_limit(extra, max_pixels)
    factor = _resolve_factor(sampling, extra, height, width, config)
    one_step_t = _resolve_timestep(sampling, extra, factor, config)
    timestep_index = baked_timestep_index(one_step_t, config.baked_timesteps)
    overlap = _resolve_overlap(extra, config)
    output_type = sampling.output_type or "pil"
    if output_type not in OUTPUT_TYPES:
        raise OmniClientError(f"output_type must be one of {', '.join(OUTPUT_TYPES)}, got {output_type!r}")
    pixels = height * factor * width * factor
    if pixels > limit:
        raise OmniClientError(
            f"the output of {width * factor}x{height * factor} = {pixels} pixels exceeds the limit of {limit} "
            f"pixels (set by {limit_source})"
        )
    lq_tile = config.tile_size // factor
    grid_height, grid_width = max(height, lq_tile) * factor, max(width, lq_tile) * factor
    if grid_height * grid_width > max(limit, config.tile_size**2):
        raise OmniClientError(
            f"a {width}x{height} input at x{factor} is padded to {lq_tile}-pixel tiles and processed as "
            f"{grid_width}x{grid_height} = {grid_height * grid_width} pixels, above the limit of {limit} "
            f"pixels (set by {limit_source})"
        )
    return KandinskyImageSRParams(factor, one_step_t, timestep_index, overlap, output_type)

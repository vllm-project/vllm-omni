# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Request fields supported by the MAGI-2 Preview pipeline and by the released MAGI-2 pipeline."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from vllm_omni.model_extras.video_generation import VideoGenerationDefaults

MAGI2_EXTRA_BODY_PARAMS = frozenset(
    {
        "seconds",
        "resolution",
        "image_path",
        "output_width",
        "output_height",
        "deterministic",
    }
)
MAGI2_EXTRA_OUTPUT_PARAMS: frozenset[str] = frozenset()


def magi2_preserves_reference_image_size(
    *,
    model: str | None,
    revision: str | None = None,
) -> bool:
    """MAGI-2 owns checkpoint-aligned reference resize and padding."""
    del model, revision
    return True


def get_magi2_video_generation_defaults(
    extra_body: Mapping[str, Any] | None = None,
) -> VideoGenerationDefaults:
    resolution = str((extra_body or {}).get("resolution", "540p")).lower()
    if resolution == "272p":
        width, height = 448, 256
    elif resolution == "540p":
        width, height = 896, 512
    else:
        raise ValueError("MAGI-2 Preview resolution must be '272p' or '540p'.")
    return VideoGenerationDefaults(
        width=width,
        height=height,
        num_frames=125,
        num_inference_steps=100,
        fps=12.5,
        duration_seconds=10.0,
        output="magi2_output.mp4",
        default_negative_prompt=None,
    )


# The released MAGI-2 (``Magi2VideoPipeline``). ``seconds`` / ``duration`` set
# the clip length, ``aspect_ratio`` the generated size; ``reference_groups``
# orders the request's media into the ``ref_N`` slots of the prompt and
# ``first_frame`` names the image the clip starts from.
MAGI2_VIDEO_EXTRA_BODY_PARAMS = frozenset(
    {
        "seconds",
        "duration",
        "resolution",
        "fps",
        "aspect_ratio",
        "reference_groups",
        "first_frame",
        "deterministic",
    }
)
MAGI2_VIDEO_EXTRA_OUTPUT_PARAMS: frozenset[str] = frozenset()


def _number(extra: Mapping[str, Any], request: Mapping[str, Any], name: str, *aliases: str) -> float | None:
    """Read one explicit value from the API or CLI, including model-specific aliases."""
    result = None
    for source in (extra, request):
        for key in (name, *aliases):
            value = source.get(key)
            if value is None:
                continue
            try:
                number = float(value)
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"MAGI-2 {name} must be numeric") from exc
            if isinstance(value, bool) or not 0 < number < float("inf"):
                raise ValueError(f"MAGI-2 {name} must be positive and finite")
            if result is not None and result != number:
                raise ValueError(f"Conflicting MAGI-2 {name} values")
            result = number
    return result


def get_magi2_request_video_generation_defaults(
    extra_body: Mapping[str, Any] | None = None,
    *,
    request_params: Mapping[str, Any] | None = None,
) -> VideoGenerationDefaults:
    from vllm_omni.diffusion.models.magi2.configuration import (
        MAGI2_GENERATION_CONFIG,
        resolve_base_fps,
        resolve_base_size,
    )

    extra, request = extra_body or {}, request_params or {}

    def integer(name: str) -> int | None:
        value = _number(extra, request, name)
        if value is None:
            return None
        if not value.is_integer():
            raise ValueError(f"MAGI-2 {name} must be an integer")
        return int(value)

    def label(name: str) -> str | None:
        values = {str(x[name]).strip().lower() for x in (extra, request) if x.get(name) is not None}
        if name == "aspect_ratio":
            values = {v.replace("x", ":").replace("/", ":") for v in values}
        if len(values) > 1:
            raise ValueError(f"Conflicting MAGI-2 {name} values")
        return next(iter(values), None)

    _, width, height = resolve_base_size(
        resolution=label("resolution"),
        aspect_ratio=label("aspect_ratio"),
        width=integer("width"),
        height=integer("height"),
    )
    fps = resolve_base_fps(_number(extra, request, "fps", "frame_rate"))
    cfg = replace(MAGI2_GENERATION_CONFIG, fps=fps)
    seconds = _number(extra, request, "seconds", "duration")
    frames = integer("num_frames")
    if seconds is None:
        seconds = frames / fps if frames is not None else cfg.default_seconds
    if not math.isfinite(seconds * fps * cfg.audio_sample_rate):
        raise ValueError("MAGI-2 duration is too large")
    video, _ = cfg.latent_lengths(seconds)
    output_frames = cfg.output_frames(video)
    if frames is not None and cfg.output_frames(cfg.latent_lengths(frames / fps)[0]) != output_frames:
        raise ValueError("Conflicting MAGI-2 seconds and num_frames")
    return VideoGenerationDefaults(
        width=width,
        height=height,
        num_frames=output_frames,
        num_inference_steps=cfg.num_inference_steps,
        fps=fps,
        duration_seconds=None,
        output="magi2_output.mp4",
        default_negative_prompt=None,
    )

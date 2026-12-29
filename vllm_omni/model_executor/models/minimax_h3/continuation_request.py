# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request contract for continuing an earlier H3 video across requests.

A request naming ``extra_args["continue_from"]`` is generated as a window whose
first ``continue_overlap_frames`` frames repeat the end of that video. The
overlap is hidden: every frame-addressed input of the request -- timeline
guides, FL2VA keyframes, latent-edit masks and media, driving audio -- refers
to the returned clip, whose frame 0 is the first new frame. These helpers map
those output coordinates onto the window the model samples.

A request naming ``extra_args["continue_into"]`` regenerates the clip that
video continued and ends with its hidden overlap. Both ids take the same
``continue_overlap_frames`` and resolve through ``resolve_continuation_request``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import regex as re

from vllm_omni.errors import OmniClientError

CONTINUE_FROM = "continue_from"
CONTINUE_INTO = "continue_into"
CONTINUE_OVERLAP_FRAMES = "continue_overlap_frames"
DEFAULT_CONTINUE_OVERLAP_FRAMES = 22
LATENT_CACHE_DIR_CONFIG = "latent_cache_dir"
LATENT_CACHE_TTL_CONFIG = "latent_cache_ttl"
LATENT_CACHE_SWEEP_INTERVAL_CONFIG = "latent_cache_sweep_interval"
LATENT_CACHE_ORPHAN_AGE_CONFIG = "latent_cache_orphan_age"
DEFAULT_LATENT_CACHE_TTL = 86400
DEFAULT_LATENT_CACHE_SWEEP_INTERVAL = 300
DEFAULT_LATENT_CACHE_ORPHAN_AGE = 3600
LATENT_SOURCE_PENDING = ".pending"
LATENT_SOURCE_DONE = ".done"
# The hidden overlap sits on the 17n+5 grid, so the new frames after it come in
# whole 17-frame groups of five latents each.
_NEW_FRAME_GROUP = 17
_PERSISTED_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


@dataclass(frozen=True)
class ContinuationRequest:
    source: str
    overlap_frames: int


@dataclass(frozen=True)
class LatentCacheRetention:
    ttl: float | None
    sweep_interval: float
    orphan_age: float


def resolve_continuation_request(extra: Mapping[str, Any], key: str = CONTINUE_FROM) -> ContinuationRequest | None:
    """The ``extra[key]`` id (``continue_from`` or ``continue_into``) and overlap, or ``None`` without one.

    Raises:
        OmniClientError: the id is not a non-empty string, or
            ``continue_overlap_frames`` is off the 17n+5 grid.
    """
    source = extra.get(key)
    if source is None:
        return None
    if not isinstance(source, str) or not source:
        raise OmniClientError(f"MiniMax H3 {key} must be a non-empty video id")
    overlap = extra.get(CONTINUE_OVERLAP_FRAMES, DEFAULT_CONTINUE_OVERLAP_FRAMES)
    if isinstance(overlap, bool) or not isinstance(overlap, int) or overlap < 5 or overlap % 17 != 5:
        raise OmniClientError("MiniMax H3 continue_overlap_frames must be an integer on the 17n+5 frame grid")
    return ContinuationRequest(source, overlap)


def latent_cache_dir(additional_config: Mapping[str, Any] | None) -> Path | None:
    value = (additional_config or {}).get(LATENT_CACHE_DIR_CONFIG)
    if not value:
        return None
    if not isinstance(value, str) or not os.path.isabs(value):
        raise ValueError(f"{LATENT_CACHE_DIR_CONFIG} must be an absolute path, got {value!r}")
    return Path(value)


def latent_cache_retention(additional_config: Mapping[str, Any] | None) -> LatentCacheRetention:
    options = additional_config or {}
    ttl = options.get(LATENT_CACHE_TTL_CONFIG, DEFAULT_LATENT_CACHE_TTL)
    interval = options.get(LATENT_CACHE_SWEEP_INTERVAL_CONFIG, DEFAULT_LATENT_CACHE_SWEEP_INTERVAL)
    orphan_age = options.get(LATENT_CACHE_ORPHAN_AGE_CONFIG, DEFAULT_LATENT_CACHE_ORPHAN_AGE)
    return LatentCacheRetention(
        None if ttl is None or (ttl == 0 and not isinstance(ttl, bool)) else _seconds(LATENT_CACHE_TTL_CONFIG, ttl),
        _seconds(LATENT_CACHE_SWEEP_INTERVAL_CONFIG, interval),
        _seconds(LATENT_CACHE_ORPHAN_AGE_CONFIG, orphan_age),
    )


def _seconds(key: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < math.inf:
        raise ValueError(f"{key} must be a positive number of seconds, got {value!r}")
    return value


def persisted_clip_path(directory: Path | None, key: object, suffix: str = ".pt") -> Path | None:
    if directory is None or not isinstance(key, str) or not _PERSISTED_KEY.fullmatch(key):
        return None
    root = os.path.realpath(directory)
    path = os.path.realpath(os.path.join(root, key + suffix))
    if not path.startswith(os.path.join(root, "")):
        return None
    return Path(path)


def continuation_output_frames(requested_frames: int) -> int:
    """The returned clip length nearest to the request: whole groups after the hidden overlap."""
    return _NEW_FRAME_GROUP * max(1, round(requested_frames / _NEW_FRAME_GROUP))


def window_frame_index(index: int, overlap_frames: int) -> int:
    """Map an output frame index to the window; negative indices already count from the shared end."""
    return index + overlap_frames if index >= 0 else index

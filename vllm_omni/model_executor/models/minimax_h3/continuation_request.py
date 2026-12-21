# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request contract for continuing an earlier H3 video across requests.

A request naming ``extra_args["continue_from"]`` is generated as a window whose
first ``continue_overlap_frames`` frames repeat the end of that video. The
overlap is hidden: every frame-addressed input of the request -- timeline
guides, FL2VA keyframes, latent-edit masks and media, driving audio -- refers
to the returned clip, whose frame 0 is the first new frame. These helpers map
those output coordinates onto the window the model samples.
"""

from __future__ import annotations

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
CONTINUATION_PINS = ("none", "video", "all")
GUIDE_CACHE_BACKENDS = ("none", "cache_dit")
LATENT_CACHE_CLIPS_CONFIG = "latent_cache_clips"
DEFAULT_LATENT_CACHE_CLIPS = 16
LATENT_CACHE_DIR_CONFIG = "latent_cache_dir"
LATENT_SOURCE_PENDING = ".pending"
LATENT_SOURCE_DONE = ".done"
# The hidden overlap sits on the 17n+5 grid, so the new frames after it come in
# whole 17-frame groups of five latents each.
NEW_FRAME_GROUP = 17
FRAME_GRID_OFFSET = 5
_PERSISTED_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


@dataclass(frozen=True)
class ContinuationRequest:
    source: str
    overlap_frames: int


def resolve_continuation_request(extra: Mapping[str, Any], key: str = CONTINUE_FROM) -> ContinuationRequest | None:
    source = extra.get(key)
    if source is None:
        return None
    if not isinstance(source, str) or not source:
        raise OmniClientError(f"MiniMax H3 {key} must be a non-empty video id")
    overlap = extra.get(CONTINUE_OVERLAP_FRAMES, DEFAULT_CONTINUE_OVERLAP_FRAMES)
    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, int)
        or overlap < FRAME_GRID_OFFSET
        or overlap % NEW_FRAME_GROUP != FRAME_GRID_OFFSET
    ):
        raise OmniClientError("MiniMax H3 continue_overlap_frames must be an integer on the 17n+5 frame grid")
    return ContinuationRequest(source, overlap)


def latent_cache_dir(additional_config: Mapping[str, Any] | None) -> Path | None:
    value = (additional_config or {}).get(LATENT_CACHE_DIR_CONFIG)
    if not value:
        return None
    if not isinstance(value, str) or not os.path.isabs(value):
        raise ValueError(f"{LATENT_CACHE_DIR_CONFIG} must be an absolute path, got {value!r}")
    return Path(value)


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
    return NEW_FRAME_GROUP * max(1, round(requested_frames / NEW_FRAME_GROUP))


def window_frame_index(index: int, overlap_frames: int) -> int:
    """Map an output frame index to the window; negative indices already count from the shared end."""
    return index + overlap_frames if index >= 0 else index

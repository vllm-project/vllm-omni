# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared long-video request validation for encoder and diffusion entry points."""

from collections.abc import Mapping, Sequence
from typing import Any

from vllm_omni.errors import OmniClientError

MINIMAX_H3_MAX_FULL_SECONDS = 30.0
MINIMAX_H3_MAX_CONTINUATION_SECONDS = 300.0
# Ref2VA carries the previous window's tail as a ``latent_guide`` reference; T2VA and FL2VA carry it
# as a frame-0 timeline guide, the layout ``continue_from`` uses across requests.
MINIMAX_H3_CONTINUATION_TASKS = ("ref2va", "t2va", "fl2va")


def resolve_long_video_mode(extra: Mapping[str, Any], task: str) -> str:
    long_video = extra.get("long_video", False)
    if not isinstance(long_video, bool):
        raise OmniClientError("MiniMax H3 long_video must be a boolean")
    mode = extra.get("long_video_mode", "continuation" if long_video and task == "ref2va" else "full")
    if mode not in ("full", "continuation"):
        raise OmniClientError("MiniMax H3 long_video_mode must be full or continuation")
    if mode == "continuation" and task not in MINIMAX_H3_CONTINUATION_TASKS:
        raise OmniClientError(
            f"MiniMax H3 continuation supports {', '.join(MINIMAX_H3_CONTINUATION_TASKS)} requests, got {task!r}"
        )
    return mode


# Later FL2VA windows no longer carry the first frame. With the Turbo 4-step adapter
# its look survives the join for windows up to 209 frames and is lost at 277.
_DEFAULT_WINDOW_FRAMES = {"fl2va": 141}


def resolve_continuation(
    extra: Mapping[str, Any], *, task: str, step_execution: bool = False
) -> tuple[int, int] | None:
    """Validate continuation options before loading or encoding reference media."""
    mode = resolve_long_video_mode(extra, task)
    if mode == "full":
        return None
    if step_execution:
        raise OmniClientError("MiniMax H3 continuation requires request execution (not step execution)")
    window = extra.get("continuation_window_frames", _DEFAULT_WINDOW_FRAMES.get(task, 277))
    overlap = extra.get("continuation_overlap_frames", 22)
    for name, value in (("window", window), ("overlap", overlap)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 5 or value % 17 != 5:
            raise OmniClientError(f"MiniMax H3 continuation {name} must be an integer on the 17n+5 frame grid")
    if not 107 <= window <= 345 or overlap >= window:
        raise OmniClientError("MiniMax H3 continuation window must be 107..345 frames and exceed its overlap")
    return window, overlap


def check_continuation_conditions(task: str, keyframe_frame_indices: Sequence[int]) -> None:
    """Reject request conditions the windowed loop cannot place.

    A T2VA or FL2VA window after the first carries only its predecessor's tail,
    so a keyframe past the first frame would have no window to land in.
    """
    if task != "ref2va" and any(keyframe_frame_indices):
        raise OmniClientError(
            "MiniMax H3 continuation conditions FL2VA on a first frame only; "
            "use long_video_mode=full for other keyframes"
        )


def max_output_seconds(extra: Mapping[str, Any], task: str) -> float:
    mode = resolve_long_video_mode(extra, task)
    if not extra.get("long_video", False):
        return 15.0
    return MINIMAX_H3_MAX_CONTINUATION_SECONDS if mode == "continuation" else MINIMAX_H3_MAX_FULL_SECONDS


def validate_encoded_frame_limit(extra: Mapping[str, Any], task: str, num_frames: int) -> None:
    """Apply the same cap to externally encoded requests, allowing grid rounding."""
    seconds = max_output_seconds(extra, task)
    requested_max = int(seconds * 24)
    aligned_max = ((requested_max - 5 + 16) // 17) * 17 + 5
    if num_frames > aligned_max:
        raise OmniClientError(
            f"MiniMax H3 output duration exceeds the {seconds:g}-second request limit "
            f"({aligned_max} frames after alignment); got {num_frames} frames"
        )

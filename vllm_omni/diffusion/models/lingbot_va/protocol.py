# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Typed values and validation for the OpenPI LingBot-VA LIBERO request."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

CAMERA_HEIGHT = 128
CAMERA_WIDTH = 128
AGENT_CAMERA_KEY = "observation.images.agentview_rgb"
WRIST_CAMERA_KEY = "observation.images.eye_in_hand_rgb"
ACTION_DIM = 7
ACTION_FRAMES = 4
ACTION_STEPS_PER_FRAME = 4


@dataclass(frozen=True)
class LingBotObservation:
    """Two RGB uint8 camera views consumed by the native model."""

    agentview_rgb: np.ndarray
    eye_in_hand_rgb: np.ndarray


@dataclass(frozen=True)
class LingBotContextFeedback:
    key_frames: tuple[LingBotObservation, ...]
    state: np.ndarray


def require_prompt(value: object) -> str:
    """Validate a non-empty LingBot task prompt."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("LingBot prompt must be a non-empty string")
    return value


def parse_camera_pair(value: object) -> LingBotObservation:
    """Extract the two validated RGB views from a mapping, ignoring extra keys."""
    if not isinstance(value, Mapping):
        raise ValueError("LingBot observation must be a mapping")
    missing = {AGENT_CAMERA_KEY, WRIST_CAMERA_KEY} - value.keys()
    if missing:
        raise ValueError(f"LingBot observation is missing camera keys: {sorted(missing)}")
    return LingBotObservation(
        agentview_rgb=_require_camera(value[AGENT_CAMERA_KEY], AGENT_CAMERA_KEY),
        eye_in_hand_rgb=_require_camera(value[WRIST_CAMERA_KEY], WRIST_CAMERA_KEY),
    )


def parse_camera_sequence(value: object) -> tuple[LingBotObservation, ...]:
    """Validate a non-empty list of key-frame camera pairs."""
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("LingBot key frames must be a non-empty list")
    return tuple(parse_camera_pair(frame) for frame in value)


def require_native_state(value: object) -> np.ndarray:
    """Validate the native float32 action state with shape (7, 4, 4)."""
    if not isinstance(value, np.ndarray):
        raise ValueError("LingBot feedback state must be a NumPy array")
    expected_shape = (
        ACTION_DIM,
        ACTION_FRAMES,
        ACTION_STEPS_PER_FRAME,
    )
    if value.shape != expected_shape or value.dtype != np.float32:
        raise ValueError(f"LingBot feedback state must be float32 {expected_shape}, got {value.dtype} {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError("LingBot feedback state must contain only finite values")
    return value


def _require_camera(value: object, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise ValueError(f"LingBot {name} must be a NumPy array")
    expected_shape = (CAMERA_HEIGHT, CAMERA_WIDTH, 3)
    if value.shape != expected_shape or value.dtype != np.uint8:
        raise ValueError(f"LingBot {name} must be uint8 {expected_shape}, got {value.dtype} {value.shape}")
    return value

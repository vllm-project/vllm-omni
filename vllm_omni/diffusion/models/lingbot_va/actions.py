# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Action shape conversion between native LingBot-VA and OpenPI wire formats.

The native model returns one chunk as float32 ``(7, 4, 4)``: action channel,
frame, then sub-step within the frame. OpenPI clients consume ``[H, D]`` and
execute rows in simulator order, so the wire chunk is ``(16, 7)`` with frame
major and sub-step minor. The conversion is a pure permutation of the same
float32 values and is exactly invertible.
"""

from __future__ import annotations

import numpy as np

from vllm_omni.diffusion.models.lingbot_va.protocol import (
    ACTION_DIM,
    ACTION_FRAMES,
    ACTION_STEPS_PER_FRAME,
)

NATIVE_ACTION_SHAPE = (ACTION_DIM, ACTION_FRAMES, ACTION_STEPS_PER_FRAME)
OPENPI_ACTION_HORIZON = ACTION_FRAMES * ACTION_STEPS_PER_FRAME
OPENPI_ACTION_DIM = ACTION_DIM
OPENPI_ACTION_SHAPE = (OPENPI_ACTION_HORIZON, OPENPI_ACTION_DIM)


def validate_native_actions(actions: object) -> np.ndarray:
    """Reject anything other than finite float32 ``(7, 4, 4)`` native actions."""
    if not isinstance(actions, np.ndarray):
        raise ValueError(f"LingBot native actions must be a NumPy array, got {type(actions).__name__}")
    if actions.shape != NATIVE_ACTION_SHAPE or actions.dtype != np.float32:
        raise ValueError(
            f"LingBot native actions must be float32 {NATIVE_ACTION_SHAPE}, got {actions.dtype} {actions.shape}"
        )
    if not np.isfinite(actions).all():
        raise ValueError("LingBot native actions must contain only finite values")
    return actions


def validate_openpi_actions(actions: object) -> np.ndarray:
    """Reject anything other than finite float32 ``(16, 7)`` wire actions."""
    if not isinstance(actions, np.ndarray):
        raise ValueError(f"LingBot OpenPI actions must be a NumPy array, got {type(actions).__name__}")
    if actions.shape != OPENPI_ACTION_SHAPE or actions.dtype != np.float32:
        raise ValueError(
            f"LingBot OpenPI actions must be float32 {OPENPI_ACTION_SHAPE}, got {actions.dtype} {actions.shape}"
        )
    if not np.isfinite(actions).all():
        raise ValueError("LingBot OpenPI actions must contain only finite values")
    return actions


def native_actions_to_openpi(actions: object) -> np.ndarray:
    """Flatten native ``(7, 4, 4)`` actions into execution-ordered ``(16, 7)``."""
    native = validate_native_actions(actions)
    return np.ascontiguousarray(native.transpose(1, 2, 0).reshape(OPENPI_ACTION_SHAPE))


def openpi_actions_to_native(actions: object) -> np.ndarray:
    """Restore execution-ordered ``(16, 7)`` actions to native ``(7, 4, 4)``."""
    wire = validate_openpi_actions(actions)
    return np.ascontiguousarray(wire.reshape(ACTION_FRAMES, ACTION_STEPS_PER_FRAME, ACTION_DIM).transpose(2, 0, 1))

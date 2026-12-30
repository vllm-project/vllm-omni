# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Translate OpenPI robot observations into LingBot-VA native request values."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from vllm_omni.diffusion.models.lingbot_va.actions import (
    NATIVE_ACTION_SHAPE,
    OPENPI_ACTION_SHAPE,
    openpi_actions_to_native,
)
from vllm_omni.diffusion.models.lingbot_va.protocol import (
    LingBotObservation,
    parse_camera_pair,
    parse_camera_sequence,
    require_native_state,
    require_prompt,
)


@dataclass(frozen=True)
class LingBotOpenPIReset:
    """Validated first request of an OpenPI LingBot-VA session."""

    prompt: str
    observation: LingBotObservation
    seed: int | None


@dataclass(frozen=True)
class LingBotOpenPIFeedback:
    """Validated key frames and action state sent before the next chunk."""

    key_frames: tuple[LingBotObservation, ...]
    state: np.ndarray
    prompt: str | None


def parse_openpi_reset(robot_obs: Mapping[str, object], *, seed: int | None = None) -> LingBotOpenPIReset:
    """Parse an OpenPI reset request carrying prompt and two camera views."""
    if not isinstance(robot_obs, Mapping):
        raise ValueError("LingBot robot_obs must be a mapping")
    prompt = require_prompt(robot_obs.get("prompt"))
    observation = parse_camera_pair(robot_obs)
    if seed is not None and type(seed) is not int:
        raise ValueError(f"LingBot reset seed must be an integer or None, got {type(seed).__name__}")
    return LingBotOpenPIReset(prompt=prompt, observation=observation, seed=seed)


def expected_feedback_key_frames(previous_chunk_index: int) -> int:
    """Key frames the LIBERO loop sends after executing a chunk.

    The first chunk skips frame 0 (four action rows), so the client executes 12
    of its 16 rows and sends 12 key frames. Later chunks execute all 16 rows
    and send 16 key frames. The count must match the pending chunk because the
    runtime advances its frame position by the encoded video length.
    """
    if previous_chunk_index < 0:
        raise ValueError("previous_chunk_index must be non-negative")
    return 12 if previous_chunk_index == 0 else 16


def parse_openpi_feedback(
    robot_obs: Mapping[str, object],
    *,
    expected_prompt: str,
    expected_key_frames: int,
) -> LingBotOpenPIFeedback:
    """Parse the key frames and prior action chunk required between generations.

    ``state`` may be the native float32 ``(7, 4, 4)`` chunk or the float32
    ``(16, 7)`` chunk previously returned over OpenPI. Both encode the same
    values and are normalized to the native layout before reaching a backend.
    ``key_frames`` must contain exactly ``expected_key_frames`` observations,
    which is 12 after chunk 0 and 16 after each later full chunk.
    """
    if not isinstance(robot_obs, Mapping):
        raise ValueError("LingBot robot_obs must be a mapping")
    if "key_frames" not in robot_obs:
        raise ValueError("LingBot follow-up requires robot_obs['key_frames']")
    if "state" not in robot_obs:
        raise ValueError("LingBot follow-up requires robot_obs['state']")
    key_frames = parse_camera_sequence(robot_obs["key_frames"])
    if len(key_frames) != expected_key_frames:
        raise ValueError(
            f"LingBot follow-up requires exactly {expected_key_frames} key frames for this chunk, "
            f"got {len(key_frames)}"
        )
    raw_state = robot_obs["state"]
    if not isinstance(raw_state, np.ndarray):
        raise ValueError("LingBot feedback state must be a NumPy array")
    if raw_state.shape == NATIVE_ACTION_SHAPE:
        state = require_native_state(raw_state)
    elif raw_state.shape == OPENPI_ACTION_SHAPE:
        state = openpi_actions_to_native(raw_state)
    else:
        raise ValueError(
            "LingBot feedback state must be float32 with shape "
            f"{NATIVE_ACTION_SHAPE} or {OPENPI_ACTION_SHAPE}, got {raw_state.dtype} {raw_state.shape}"
        )
    prompt_value = robot_obs.get("prompt")
    prompt: str | None = None
    if prompt_value is not None:
        prompt = require_prompt(prompt_value)
        if prompt != expected_prompt:
            raise ValueError("LingBot follow-up prompt differs from the prompt stored at reset")
    return LingBotOpenPIFeedback(key_frames=key_frames, state=state, prompt=prompt)

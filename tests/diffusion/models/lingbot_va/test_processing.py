# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import numpy as np
import pytest

from tests.diffusion.models.lingbot_va.fakes import camera_observation, native_actions
from vllm_omni.diffusion.models.lingbot_va.actions import native_actions_to_openpi
from vllm_omni.diffusion.models.lingbot_va.processing import (
    expected_feedback_key_frames,
    parse_openpi_feedback,
    parse_openpi_reset,
)
from vllm_omni.diffusion.models.lingbot_va.protocol import AGENT_CAMERA_KEY, WRIST_CAMERA_KEY

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

PROMPT = "put both the alphabet soup and the tomato sauce in the basket"


def _reset_obs(**extra: object) -> dict[str, object]:
    return {**camera_observation(), "prompt": PROMPT, "session_id": "ignored-by-parser", **extra}


def _feedback_obs(state: np.ndarray, **extra: object) -> dict[str, object]:
    frames = [camera_observation(i, i + 1) for i in range(12)]
    return {"key_frames": frames, "state": state, **extra}


def test_parse_reset_request() -> None:
    request = parse_openpi_reset(_reset_obs(), seed=100)
    assert request.prompt == PROMPT
    assert request.seed == 100
    assert request.observation.agentview_rgb[0, 0, 0] == 0
    assert request.observation.eye_in_hand_rgb[0, 0, 0] == 1


def test_parse_reset_rejects_missing_prompt_camera_and_bad_seed() -> None:
    with pytest.raises(ValueError, match="prompt"):
        parse_openpi_reset({**camera_observation()})
    with pytest.raises(ValueError, match="missing camera"):
        parse_openpi_reset({"prompt": PROMPT, AGENT_CAMERA_KEY: camera_observation()[AGENT_CAMERA_KEY]})
    with pytest.raises(ValueError, match="seed"):
        parse_openpi_reset(_reset_obs(), seed=True)


def test_parse_reset_rejects_wrong_camera_shape_and_dtype() -> None:
    obs = _reset_obs()
    obs[WRIST_CAMERA_KEY] = np.zeros((128, 128, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="uint8"):
        parse_openpi_reset(obs)
    obs = _reset_obs()
    obs[AGENT_CAMERA_KEY] = np.zeros((127, 128, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="uint8"):
        parse_openpi_reset(obs)


def test_parse_feedback_accepts_native_state() -> None:
    state = native_actions()
    feedback = parse_openpi_feedback(_feedback_obs(state), expected_prompt=PROMPT, expected_key_frames=12)
    assert len(feedback.key_frames) == 12
    assert feedback.key_frames[5].agentview_rgb[0, 0, 0] == 5
    assert feedback.state is state
    assert feedback.prompt is None


def test_parse_feedback_accepts_openpi_wire_state() -> None:
    native = native_actions()
    wire = native_actions_to_openpi(native)
    feedback = parse_openpi_feedback(_feedback_obs(wire), expected_prompt=PROMPT, expected_key_frames=12)
    assert feedback.state.shape == (7, 4, 4)
    assert feedback.state.dtype == np.float32
    assert np.array_equal(feedback.state, native)


def test_parse_feedback_accepts_matching_prompt() -> None:
    feedback = parse_openpi_feedback(
        _feedback_obs(native_actions(), prompt=PROMPT), expected_prompt=PROMPT, expected_key_frames=12
    )
    assert feedback.prompt == PROMPT


def test_parse_feedback_rejects_different_prompt() -> None:
    with pytest.raises(ValueError, match="differs"):
        parse_openpi_feedback(
            _feedback_obs(native_actions(), prompt="another task"), expected_prompt=PROMPT, expected_key_frames=12
        )


def test_parse_feedback_rejects_missing_fields() -> None:
    with pytest.raises(ValueError, match="key_frames"):
        parse_openpi_feedback({"state": native_actions()}, expected_prompt=PROMPT, expected_key_frames=12)
    with pytest.raises(ValueError, match="state"):
        parse_openpi_feedback({"key_frames": [camera_observation()]}, expected_prompt=PROMPT, expected_key_frames=12)


def test_parse_feedback_rejects_empty_or_invalid_key_frames() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        parse_openpi_feedback(
            _feedback_obs(native_actions(), key_frames=[]), expected_prompt=PROMPT, expected_key_frames=12
        )
    with pytest.raises(ValueError, match="missing camera"):
        parse_openpi_feedback(
            _feedback_obs(native_actions(), key_frames=[{}]), expected_prompt=PROMPT, expected_key_frames=12
        )


@pytest.mark.parametrize(
    "state",
    [
        np.zeros((16, 7), dtype=np.float64),
        np.zeros((15, 7), dtype=np.float32),
        np.zeros((7, 4, 4), dtype=np.float64),
        np.zeros((7, 16), dtype=np.float32),
        [[0.0] * 7] * 16,
    ],
)
def test_parse_feedback_rejects_bad_state_layout(state) -> None:
    with pytest.raises(ValueError):
        parse_openpi_feedback(_feedback_obs(state), expected_prompt=PROMPT, expected_key_frames=12)


def test_parse_feedback_rejects_non_finite_state() -> None:
    state = native_actions()
    state[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        parse_openpi_feedback(_feedback_obs(state), expected_prompt=PROMPT, expected_key_frames=12)


def test_expected_feedback_key_frames_follows_the_previous_chunk_index() -> None:
    assert expected_feedback_key_frames(0) == 12
    assert expected_feedback_key_frames(1) == 16
    assert expected_feedback_key_frames(7) == 16
    with pytest.raises(ValueError, match="non-negative"):
        expected_feedback_key_frames(-1)


@pytest.mark.parametrize("frames", [11, 13, 16])
def test_parse_feedback_rejects_wrong_key_frame_count_for_first_feedback(frames: int) -> None:
    obs = _feedback_obs(native_actions())
    obs["key_frames"] = [camera_observation(i, i + 1) for i in range(frames)]
    with pytest.raises(ValueError, match="exactly 12 key frames"):
        parse_openpi_feedback(obs, expected_prompt=PROMPT, expected_key_frames=12)


@pytest.mark.parametrize("frames", [12, 15, 17])
def test_parse_feedback_rejects_wrong_key_frame_count_for_later_feedback(frames: int) -> None:
    obs = _feedback_obs(native_actions())
    obs["key_frames"] = [camera_observation(i, i + 1) for i in range(frames)]
    with pytest.raises(ValueError, match="exactly 16 key frames"):
        parse_openpi_feedback(obs, expected_prompt=PROMPT, expected_key_frames=16)

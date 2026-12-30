# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from vllm_omni.diffusion.models.lingbot_va.actions import native_actions_to_openpi
from vllm_omni.diffusion.models.lingbot_va.processing import parse_openpi_feedback, parse_openpi_reset
from vllm_omni.diffusion.models.lingbot_va.protocol import AGENT_CAMERA_KEY, WRIST_CAMERA_KEY

from tests.diffusion.models.lingbot_va.fakes import camera_observation, native_actions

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
    feedback = parse_openpi_feedback(_feedback_obs(state), expected_prompt=PROMPT)
    assert len(feedback.key_frames) == 12
    assert feedback.key_frames[5].agentview_rgb[0, 0, 0] == 5
    assert feedback.state is state
    assert feedback.prompt is None


def test_parse_feedback_accepts_openpi_wire_state() -> None:
    native = native_actions()
    wire = native_actions_to_openpi(native)
    feedback = parse_openpi_feedback(_feedback_obs(wire), expected_prompt=PROMPT)
    assert feedback.state.shape == (7, 4, 4)
    assert feedback.state.dtype == np.float32
    assert np.array_equal(feedback.state, native)


def test_parse_feedback_accepts_matching_prompt() -> None:
    feedback = parse_openpi_feedback(_feedback_obs(native_actions(), prompt=PROMPT), expected_prompt=PROMPT)
    assert feedback.prompt == PROMPT


def test_parse_feedback_rejects_different_prompt() -> None:
    with pytest.raises(ValueError, match="differs"):
        parse_openpi_feedback(_feedback_obs(native_actions(), prompt="another task"), expected_prompt=PROMPT)


def test_parse_feedback_rejects_missing_fields() -> None:
    with pytest.raises(ValueError, match="key_frames"):
        parse_openpi_feedback({"state": native_actions()}, expected_prompt=PROMPT)
    with pytest.raises(ValueError, match="state"):
        parse_openpi_feedback({"key_frames": [camera_observation()]}, expected_prompt=PROMPT)


def test_parse_feedback_rejects_empty_or_invalid_key_frames() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        parse_openpi_feedback(_feedback_obs(native_actions(), key_frames=[]), expected_prompt=PROMPT)
    with pytest.raises(ValueError, match="missing camera"):
        parse_openpi_feedback(_feedback_obs(native_actions(), key_frames=[{}]), expected_prompt=PROMPT)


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
        parse_openpi_feedback(_feedback_obs(state), expected_prompt=PROMPT)


def test_parse_feedback_rejects_non_finite_state() -> None:
    state = native_actions()
    state[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        parse_openpi_feedback(_feedback_obs(state), expected_prompt=PROMPT)

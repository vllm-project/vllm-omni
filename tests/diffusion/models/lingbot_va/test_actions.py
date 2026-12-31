# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import numpy as np
import pytest

from vllm_omni.diffusion.models.lingbot_va.actions import (
    NATIVE_ACTION_SHAPE,
    OPENPI_ACTION_HORIZON,
    OPENPI_ACTION_SHAPE,
    native_actions_to_openpi,
    openpi_actions_to_native,
    validate_native_actions,
    validate_openpi_actions,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_native_to_openpi_preserves_execution_order() -> None:
    native = np.empty(NATIVE_ACTION_SHAPE, dtype=np.float32)
    for channel in range(7):
        for frame in range(4):
            for substep in range(4):
                native[channel, frame, substep] = channel * 100 + frame * 10 + substep

    wire = native_actions_to_openpi(native)

    assert wire.shape == OPENPI_ACTION_SHAPE
    assert wire.dtype == np.float32
    assert wire.flags["C_CONTIGUOUS"]
    for row in range(OPENPI_ACTION_HORIZON):
        frame, substep = divmod(row, 4)
        expected = [native[channel, frame, substep] for channel in range(7)]
        assert wire[row].tolist() == expected


def test_roundtrip_is_bit_exact() -> None:
    native = np.random.default_rng(7).standard_normal(NATIVE_ACTION_SHAPE).astype(np.float32)
    wire = native_actions_to_openpi(native)
    restored = openpi_actions_to_native(wire)

    assert restored.shape == NATIVE_ACTION_SHAPE
    assert restored.dtype == np.float32
    assert restored.flags["C_CONTIGUOUS"]
    assert np.array_equal(restored, native)
    assert np.array_equal(openpi_actions_to_native(native_actions_to_openpi(restored)), restored)


@pytest.mark.parametrize(
    "actions",
    [
        np.zeros((16, 7), dtype=np.float32),
        np.zeros((7, 16), dtype=np.float32),
        np.zeros((4, 4, 7), dtype=np.float32),
        np.zeros((1, 7, 4, 4), dtype=np.float32),
        np.zeros(NATIVE_ACTION_SHAPE, dtype=np.float64),
        [[0.0] * 7] * 16,
    ],
)
def test_native_validation_rejects_wrong_layout(actions) -> None:
    with pytest.raises(ValueError):
        validate_native_actions(actions)


def test_native_validation_rejects_non_finite() -> None:
    actions = np.zeros(NATIVE_ACTION_SHAPE, dtype=np.float32)
    actions[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        native_actions_to_openpi(actions)


@pytest.mark.parametrize(
    "actions",
    [
        np.zeros(NATIVE_ACTION_SHAPE, dtype=np.float32),
        np.zeros((1, 16, 7), dtype=np.float32),
        np.zeros((16, 7), dtype=np.float64),
        np.zeros((15, 7), dtype=np.float32),
        "actions",
    ],
)
def test_openpi_validation_rejects_wrong_layout(actions) -> None:
    with pytest.raises(ValueError):
        validate_openpi_actions(actions)


def test_openpi_validation_rejects_non_finite() -> None:
    actions = np.zeros(OPENPI_ACTION_SHAPE, dtype=np.float32)
    actions[2, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        openpi_actions_to_native(actions)

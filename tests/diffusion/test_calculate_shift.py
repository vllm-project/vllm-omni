# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pin the shared calculate_shift() linear shift and its per-pipeline defaults."""

import pytest

from vllm_omni.diffusion.models.utils import calculate_shift

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("image_seq_len", "kwargs", "expected"),
    [
        # Base formula: linear interpolation between (256, 0.5) and (4096, 1.15).
        (256, {}, 0.5),
        (4096, {}, 1.15),
        (2176, {}, 0.825),
        # krea2 keeps a longer horizon.
        (6400, {"max_seq_len": 6400, "max_shift": 1.162}, 1.162),
        # sd3 uses a slightly higher ceiling.
        (4096, {"max_shift": 1.16}, 1.16),
    ],
)
def test_calculate_shift_linear_formula(image_seq_len, kwargs, expected):
    assert calculate_shift(image_seq_len, **kwargs) == pytest.approx(expected)


def test_calculate_shift_monotonic_between_anchors():
    shifts = [calculate_shift(n) for n in range(256, 4097, 64)]
    assert shifts == sorted(shifts)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.diffusion.models.mossimage.ops import _supports_matched_reduction

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    "version,expected",
    [
        ("2.12.1", False),
        ("2.13.0.dev20260101+cu130", True),
        ("2.13.0rc1", True),
        ("2.13.0", True),
        ("2.14.0+cu132", True),
        ("2.15.0", True),
        ("unknown", False),
    ],
)
def test_matched_reduction_versions(version, expected):
    assert _supports_matched_reduction(version) is expected

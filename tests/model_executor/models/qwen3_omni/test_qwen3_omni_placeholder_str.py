# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for Qwen3-Omni outer wrapper placeholder forwarding."""

import pytest

from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import (
    Qwen3OmniMoeForConditionalGeneration,
)
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
    Qwen3OmniMoeThinkerForConditionalGeneration,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("modality", ["image", "video", "audio"])
def test_outer_wrapper_forwards_get_placeholder_str(modality: str) -> None:
    expected = Qwen3OmniMoeThinkerForConditionalGeneration.get_placeholder_str(modality, 0)
    actual = Qwen3OmniMoeForConditionalGeneration.get_placeholder_str(modality, 0)
    assert actual is not None
    assert actual == expected

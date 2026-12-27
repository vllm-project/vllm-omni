# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni import (
    Qwen2_5OmniForConditionalGeneration,
)
from vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni_thinker import (
    Qwen2_5OmniThinkerForConditionalGeneration,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("modality", "index", "expected"),
    [
        ("image", 0, "<|vision_start|><|IMAGE|><|vision_end|>"),
        ("video", 0, "<|vision_start|><|VIDEO|><|vision_end|>"),
        ("audio", 3, "Audio 3: <|audio_bos|><|AUDIO|><|audio_eos|>"),
    ],
)
def test_combined_model_exposes_thinker_multimodal_placeholders(modality, index, expected):
    assert Qwen2_5OmniForConditionalGeneration.get_placeholder_str(modality, index) == expected

    assert expected == Qwen2_5OmniThinkerForConditionalGeneration.get_placeholder_str(modality, index)


def test_combined_model_rejects_unknown_multimodal_placeholder():
    with pytest.raises(ValueError, match="Only image, video or audio modality is supported"):
        Qwen2_5OmniForConditionalGeneration.get_placeholder_str("text", 0)

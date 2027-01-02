# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest

from vllm_omni.model_executor.models.ming_flash_omni.ming_flash_omni import (
    MingFlashOmniForConditionalGeneration,
)
from vllm_omni.model_executor.models.ming_flash_omni.ming_flash_omni_thinker import (
    MingFlashOmniThinkerForConditionalGeneration,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("modality", "expected"),
    [
        ("image", "<IMAGE>"),
        ("video", "<VIDEO>"),
        ("audio", "<AUDIO>"),
        ("img2img", None),
    ],
)
def test_combined_model_exposes_thinker_multimodal_placeholders(modality, expected):
    assert MingFlashOmniForConditionalGeneration.get_placeholder_str(modality, 0) == expected

    assert expected == MingFlashOmniThinkerForConditionalGeneration.get_placeholder_str(modality, 0)


def test_combined_model_rejects_unknown_multimodal_placeholder():
    with pytest.raises(ValueError, match="Only image, video, audio, or img2img modality is supported"):
        MingFlashOmniForConditionalGeneration.get_placeholder_str("text", 0)

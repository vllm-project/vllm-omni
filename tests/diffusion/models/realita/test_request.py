# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SenseNova-Realita request validation."""

from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.models.sensenova_realita.pipeline_sensenova_realita import SenseNovaRealitaPipeline
from vllm_omni.errors import OmniClientError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_rejects_multiple_outputs_per_prompt():
    req = SimpleNamespace(
        prompts=[{"prompt": "a person talking", "multi_modal_data": {"image": object(), "audio": "speech.wav"}}],
        sampling_params=SimpleNamespace(num_outputs_per_prompt=2),
    )
    with pytest.raises(OmniClientError, match="one video per prompt"):
        SenseNovaRealitaPipeline._request(None, req)

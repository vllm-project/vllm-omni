# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
E2E offline tests for MiniCPM-o 4.5 model with multimodal input and audio / text output.
"""

import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import pytest
from vllm.platforms import current_platform

from tests.helpers.mark import hardware_test
from tests.helpers.minicpmo_4_5 import TEXT_PROMPT, mix_to_audio_request
from tests.helpers.stage_config import get_deploy_config_path

# CUDA Ready runs the same requests in tests/model_tests/omni.
test_params = [
    pytest.param(
        ("openbmb/MiniCPM-o-4_5", get_deploy_config_path("minicpmo_4_5.yaml"), {"trust_remote_code": True}),
        marks=[] if current_platform.is_cuda() else [pytest.mark.core_model],
    )
]


@pytest.mark.advanced_model
@pytest.mark.omni
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_runner", test_params, indirect=True)
def test_text_to_text(omni_runner, omni_runner_handler) -> None:
    """Test processing text, generating text output."""
    request_config = {"prompts": TEXT_PROMPT, "modalities": ["text"]}
    omni_runner_handler.send_omni_request(request_config)


@pytest.mark.advanced_model
@pytest.mark.omni
@hardware_test(res={"cuda": "H100", "npu": "A3", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_runner", test_params, indirect=True)
def test_mix_to_audio(omni_runner, omni_runner_handler) -> None:
    """Test processing mixed modalities (image + video + audio), generating audio output."""
    omni_runner_handler.send_omni_request(mix_to_audio_request())

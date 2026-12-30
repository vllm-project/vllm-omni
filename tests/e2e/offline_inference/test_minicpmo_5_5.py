# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline MiniCPM-o 5.5 turn inference on two H100s or two Ascend NPUs."""

import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import pytest

from tests.helpers.mark import hardware_test
from tests.helpers.media import generate_synthetic_image
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.platforms import current_omni_platform

pytestmark = pytest.mark.omni
_SKIP_ASCEND_CACHE = pytest.mark.skipif(
    current_omni_platform.is_npu(),
    reason="Pending openbmb/MiniCPM-o-5_5 checkpoint cache on Ascend A3/A5 CI runners.",
)

_RUNNER = (
    "openbmb/MiniCPM-o-5_5",
    get_deploy_config_path("ci/minicpmo_5_5_turn.yaml"),
    {"trust_remote_code": True, "stage_init_timeout": 1800},
)


@pytest.mark.core_model
@pytest.mark.advanced_model
@_SKIP_ASCEND_CACHE
@hardware_test(res={"cuda": "H100", "npu": "A3"}, num_cards=2)
@hardware_test(res={"npu": "A5"}, num_cards=2)
@pytest.mark.parametrize("omni_runner", [_RUNNER], indirect=True)
def test_image_to_text(omni_runner, omni_runner_handler, run_level: str) -> None:
    result = omni_runner_handler.send_omni_request(
        {
            "prompts": "Describe this image in one sentence.",
            "images": generate_synthetic_image(224, 224)["np_array"],
            "modalities": ["text"],
        }
    )
    assert isinstance(result.text_content, str)
    if run_level != "core_model":
        assert result.text_content.strip()

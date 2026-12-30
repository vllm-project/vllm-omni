# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Offline MiniCPM-o 5.5 turn inference on two H100s or two Ascend NPUs."""

import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import pytest

from tests.helpers.mark import hardware_marks
from tests.helpers.media import generate_synthetic_image
from tests.helpers.stage_config import minicpmo_5_5_deploy

pytestmark = pytest.mark.omni

_RUNNER = (
    "openbmb/MiniCPM-o-5_5",
    minicpmo_5_5_deploy("turn"),
    {"trust_remote_code": True, "stage_init_timeout": 1800},
)

_RUNNERS = [
    pytest.param(_RUNNER, marks=hardware_marks(res={"cuda": "H100", "npu": "A3"}, num_cards=2)),
    pytest.param(
        (_RUNNER[0], minicpmo_5_5_deploy("turn", rel_path="minicpmo_5_5_a2.yaml"), _RUNNER[2]),
        marks=hardware_marks(res={"npu": "A2"}, num_cards=4),
        id="A2",
    ),
]


@pytest.mark.core_model
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_runner", _RUNNERS, indirect=True)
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

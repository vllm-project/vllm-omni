# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import sys
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
from pytest_mock import MockerFixture

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import get_cosmos3_post_process_func
from vllm_omni.diffusion.output_formatter import normalize_diffusion_postprocess_output
from vllm_omni.diffusion.utils.guardrail_utils import is_guardrails_enabled
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]
METADATA = {"video": {"fps": 30.0, "frame_counts": [61]}}


@pytest.fixture
def video_guardrail(mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch) -> Any:
    module: Any = ModuleType("vllm_omni.diffusion.models.cosmos3.guardrails")
    module.is_guardrails_enabled = is_guardrails_enabled
    module.check_video_safety = mocker.Mock(side_effect=lambda video: video)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module.check_video_safety


def postprocess(output: Any, *, server: bool, request: bool | None) -> Any:
    func = get_cosmos3_post_process_func(OmniDiffusionConfig(model=None, model_config={"guardrails": server}))
    extra = {} if request is None else {"guardrails": request}
    return func(output, sampling_params=OmniDiffusionSamplingParams(extra_args=extra))


@pytest.mark.parametrize(("server", "request_flag"), [(False, None), (False, True), (True, False)])
def test_encoded_video_passes_through_unchanged(video_guardrail: Any, server: bool, request_flag: bool | None) -> None:
    output = {"payload": {"video": [b"mp4-one", b"mp4-two"]}, "metadata": METADATA}
    result = postprocess(output, server=server, request=request_flag)
    assert result is output
    normalized = normalize_diffusion_postprocess_output(result)
    assert normalized.primary_key == "video"
    assert normalized.outputs == {"video": [b"mp4-one", b"mp4-two"]} and normalized.metadata == METADATA
    video_guardrail.assert_not_called()


@pytest.mark.parametrize(("server", "request_flag"), [(True, None), (True, True)])
def test_encoded_video_is_refused_when_the_video_guardrail_applies(
    video_guardrail: Any, server: bool, request_flag: bool | None
) -> None:
    output = {"payload": {"video": [b"mp4"]}, "metadata": METADATA}
    with pytest.raises(ValueError, match="pre-encoded video cannot pass the video guardrail"):
        postprocess(output, server=server, request=request_flag)
    video_guardrail.assert_not_called()


def test_decoded_video_keeps_the_frame_postprocess(video_guardrail: Any) -> None:
    video = torch.zeros(1, 3, 2, 4, 4)
    output = {"payload": {"video": video}, "metadata": METADATA}
    result = postprocess(output, server=True, request=None)
    assert result is not output and result["metadata"] == METADATA
    assert isinstance(result["payload"]["video"], np.ndarray) and result["payload"]["video"].shape == (1, 2, 4, 4, 3)
    video_guardrail.assert_called_once_with(video)

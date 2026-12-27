# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.models.ideogram46.ideogram46_transformer import IMAGE_POSITION_OFFSET, Ideogram46MRoPE
from vllm_omni.diffusion.models.ideogram46.pipeline_ideogram46 import (
    Ideogram46Pipeline,
    _logit_normal_sigmas,
    _position_ids,
    _validate_dimensions,
)
from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_output_positions_remain_distinct_in_bf16_autocast():
    rope = Ideogram46MRoPE(256, 5_000_000, (24, 20, 20))
    positions = _position_ids(3, 2, 2, torch.device("cpu"))
    assert positions[0, :3].tolist() == [[0, 0, 0], [1, 1, 1], [2, 2, 2]]
    assert positions[0, 3:].sub(IMAGE_POSITION_OFFSET).tolist() == [
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 1],
    ]
    expected = rope(positions)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = rope(positions)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert not torch.equal(actual[0][:, 3], actual[0][:, 4])


def test_sigma_schedule_is_resolution_aware():
    base = _logit_normal_sigmas(12, 512, 512)
    large = _logit_normal_sigmas(12, 1024, 1024)
    assert len(base) == len(large) == 12
    assert 0.99 < base[0] < 1.0
    assert all(left > right > 0.0 for left, right in zip(base, base[1:]))
    assert large[6] > base[6]


@pytest.mark.parametrize("height,width", [(255, 512), (512, 521), (256, 2048), (4096, 4112)])
def test_reject_unsupported_canvas(height, width):
    with pytest.raises(OmniClientError, match="unsupported"):
        _validate_dimensions(height, width, 16)


def test_warmup_accepts_engine_guidance_sentinel():
    pipeline = Mock()
    pipeline.token_side = 16
    pipeline._execution_device = torch.device("cpu")
    pipeline.transformer.input_proj.weight = torch.empty(0)

    class ReachedDenoisePreparationError(RuntimeError):
        pass

    pipeline._encode_prompt.side_effect = ReachedDenoisePreparationError
    params = OmniDiffusionSamplingParams(guidance_scale=0.0, height=512, width=512, num_inference_steps=2)
    request = OmniDiffusionRequest(prompt="warmup", sampling_params=params, request_id=DUMMY_DIFFUSION_REQUEST_ID)
    batch = DiffusionRequestBatch(requests=[request])
    with pytest.raises(ReachedDenoisePreparationError):
        Ideogram46Pipeline.forward(pipeline, batch)

    request.request_id = "user-request"
    with pytest.raises(OmniClientError, match="guidance scale"):
        Ideogram46Pipeline.forward(pipeline, batch)

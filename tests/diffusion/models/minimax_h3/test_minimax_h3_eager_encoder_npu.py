# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from torch.nn import functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3.image_vae import _CausalConv3d
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"npu": "A2"}, num_cards=1)
@pytest.mark.parametrize(("frames", "stride", "padding"), [(1, 1, 1), (1, 2, (1, 0, 0)), (2, 1, 1)])
def test_image_encoder_keeps_single_frame_conv3d_values(frames, stride, padding, mocker):
    if not current_omni_platform.is_npu() or torch.npu.get_device_name() != "Ascend910B1":
        pytest.skip("Requires Ascend 910B1")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(421)
        layer = _CausalConv3d(32, 64, 3, stride=stride, padding=padding).eval().to("npu")
        data = torch.randn(2, 32, frames, 48, 64).to("npu")
    with torch.no_grad():
        _, h, w = layer.padding
        spatial = F.pad(data, (w, w, h, h, 0, 0), mode="reflect")
        padded = F.pad(spatial, (0, 0, 0, 0, 2, 0))
        expected = F.conv3d(padded, layer.weight, layer.bias, stride=stride)
        convolution = mocker.spy(F, "conv3d")
        actual = layer(data)
        assert convolution.call_args.args[1].size(2) == (1 if frames == 1 else 3)
        assert torch.equal(expected.view(torch.int32), actual.view(torch.int32))

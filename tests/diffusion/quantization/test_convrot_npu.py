# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.convrot_config import NPUConvRotInt8OnlineLinearMethod
from vllm_omni.quantization.int8_config import DiffusionInt8Config, NPUInt8OnlineLinearMethod

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"npu": "A2"})
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="Requires an Ascend NPU")
def test_int8_rotation_removes_the_outlier_error_of_plain_int8():
    torch.manual_seed(0)
    x = torch.randn(4, 64, 1024, dtype=torch.bfloat16, device="npu")
    x[..., [3, 500, 777]] *= 80.0
    weight = torch.randn(768, 1024, dtype=torch.bfloat16, device="npu") / 32
    weight[:, 11] *= 30.0
    bias = torch.randn(768, dtype=torch.bfloat16, device="npu")
    ref = torch.nn.functional.linear(x, weight, bias).float()

    def quantized_error(method):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
        layer.logical_widths = [weight.shape[0]]
        layer.input_size_per_partition = weight.shape[1]
        layer.output_size_per_partition = weight.shape[0]
        layer.orig_dtype = weight.dtype
        method.process_weights_after_loading(layer)
        out = method.apply(layer, x, bias)
        assert out.shape == ref.shape and out.dtype == torch.bfloat16
        assert layer.weight.dtype == torch.int8
        return layer, ((out.float() - ref).norm() / ref.norm()).item()

    _, plain = quantized_error(NPUInt8OnlineLinearMethod(DiffusionInt8Config()))
    layer, rotated = quantized_error(NPUConvRotInt8OnlineLinearMethod(build_quant_config("convrot_int8")))
    assert layer.convrot_hadamard.shape == (256, 256)
    assert rotated < 0.02 and rotated < plain / 4

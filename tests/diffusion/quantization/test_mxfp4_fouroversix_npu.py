# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise both FourOverSix operands and the single-scale Wan checkpoint layout on A5."""

import pytest
import torch

from tests.diffusion.quantization.test_mxfp4_c7_packed import unpack
from tests.helpers.mark import hardware_marks
from vllm_omni.quantization import build_quant_config
from vllm_omni.quantization.factory import resolve_quant_config_from_disk
from vllm_omni.quantization.mxfp4_config import NPUMxfp4LinearMethod, NPUMxfp4OnlineLinearMethod

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A5"}, num_cards=1)]


def test_fouroversix_selects_both_scales():
    x = torch.zeros(64, 64, dtype=torch.bfloat16)
    x[:, 32:] = 0.5
    x[:, 0] = x[:, 32] = 8
    method = NPUMxfp4OnlineLinearMethod(build_quant_config("mxfp4_fouroversix"))
    layer = torch.nn.Linear(64, 64, bias=False, dtype=x.dtype, device="npu").requires_grad_(False)
    layer.weight.copy_(x)
    method.process_weights_after_loading(layer)
    assert layer.weight_scale.cpu().tolist() == [[[128, 127]]] * 64
    assert layer.weight.shape == (64, 32)
    expected = torch.full((64, 64), 107.75, dtype=x.dtype)
    torch.testing.assert_close(method.apply(layer, x.npu()).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(5, 96), (2, 3, 128)])
def test_fouroversix_online_and_serialized_matmul(shape):
    online = NPUMxfp4OnlineLinearMethod(build_quant_config("mxfp4_fouroversix"))
    from mindiesd.layers._custom_ops import quant_four_over_six_a5

    torch.manual_seed(42)
    k = shape[-1]
    x = torch.randn(*shape, dtype=torch.bfloat16, device="npu")
    w = torch.randn(64, k, dtype=x.dtype, device=x.device)
    bias = torch.randn(64, dtype=x.dtype, device=x.device)
    layer = torch.nn.Linear(k, 64, bias=False, device=x.device, dtype=x.dtype).requires_grad_(False)
    layer.weight.copy_(w)
    online.process_weights_after_loading(layer)
    online.process_weights_after_loading(layer)
    wq, ws = quant_four_over_six_a5(w)
    xq, xs = quant_four_over_six_a5(x.reshape(-1, k))
    groups = k // 32
    scales = ws.cpu().flatten(1)[:, :groups]
    torch.testing.assert_close(layer.weight.cpu(), wq.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(layer.weight_scale.cpu().flatten(1)[:, :groups], scales, rtol=0, atol=0)
    expected = torch.nn.functional.linear(
        unpack(xq.cpu(), xs.cpu().flatten(1)[:, :groups], torch.float32).reshape(shape),
        unpack(wq.cpu(), scales, torch.float32),
        bias.cpu().float(),
    ).to(x.dtype)
    result = online.apply(layer, x, bias)
    torch.testing.assert_close(result.cpu(), expected, rtol=0.01, atol=0.03125)

    config = resolve_quant_config_from_disk(
        None, {"quant_method": "mxfp4", "mxfp4_recipe": "fouroversix", "is_checkpoint_mxfp4_serialized": True}
    )
    offline = NPUMxfp4LinearMethod(config)
    serialized = torch.nn.Module()
    serialized.orig_dtype = x.dtype
    values = unpack(wq.cpu(), torch.full_like(scales, 127), x.dtype)
    serialized.weight = torch.nn.Parameter(values.npu(), requires_grad=False)
    serialized.weight_scale = torch.nn.Parameter(scales.contiguous().npu(), requires_grad=False)
    serialized.mul_scale = torch.nn.Parameter(torch.ones(k, device=x.device), requires_grad=False)
    offline.process_weights_after_loading(serialized)
    torch.testing.assert_close(offline.apply(serialized, x, bias), result, rtol=0, atol=0)

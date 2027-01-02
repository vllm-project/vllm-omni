# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Numerical test for the HiF8 W8A8 linear method on Ascend NPU."""

from __future__ import annotations

import pytest
import torch
from torch.nn import Module

from tests.helpers.mark import hardware_marks
from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization.hif8_config import DiffusionHif8Config, Hif8OnlineLinearMethod

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A5"}, num_cards=1)]

requires_npu = pytest.mark.skipif(not current_omni_platform.is_npu(), reason="HiFloat8 linear requires Ascend NPU")


@pytest.fixture(autouse=True)
def _tp_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", lambda: 1)


def _device() -> torch.device:
    return torch.device(current_omni_platform.device_type)


def _quantized_layer(weight: torch.Tensor) -> tuple[Hif8OnlineLinearMethod, Module]:
    out_features, in_features = weight.shape
    method = Hif8OnlineLinearMethod(DiffusionHif8Config())
    layer = Module()
    layer.quant_method = method
    method.create_weights(
        layer,
        input_size_per_partition=in_features,
        output_partition_sizes=[out_features],
        input_size=in_features,
        output_size=out_features,
        params_dtype=torch.bfloat16,
        weight_loader=None,
    )
    layer.weight.data = weight.clone()
    layer.weight_scale.data = layer.weight_scale.data.to(weight.device)
    method.process_weights_after_loading(layer)
    return method, layer


@requires_npu
def test_hif8_linear_matches_bf16_reference() -> None:
    torch.manual_seed(0)
    device = _device()
    out_features, in_features = 256, 128
    weight = torch.randn(out_features, in_features, dtype=torch.bfloat16, device=device)
    method, layer = _quantized_layer(weight)

    x = torch.randn(2, 32, in_features, dtype=torch.bfloat16, device=device)
    out = method.apply(layer, x).float().cpu()
    ref = x.float().cpu() @ weight.float().cpu().t()

    assert out.shape == (2, 32, out_features)
    assert torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0) >= 0.99
    assert ((out - ref).abs().max() / ref.abs().max()).item() <= 0.15


@requires_npu
def test_hif8_linear_with_bias_matches_bf16_reference() -> None:
    torch.manual_seed(0)
    device = _device()
    out_features, in_features = 256, 128
    weight = torch.randn(out_features, in_features, dtype=torch.bfloat16, device=device)
    bias = torch.randn(out_features, dtype=torch.bfloat16, device=device)
    method, layer = _quantized_layer(weight)

    x = torch.randn(2, 32, in_features, dtype=torch.bfloat16, device=device)
    out = method.apply(layer, x, bias).float().cpu()
    ref = x.float().cpu() @ weight.float().cpu().t() + bias.float().cpu()

    assert out.shape == (2, 32, out_features)
    assert torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0) >= 0.99
    assert ((out - ref).abs().max() / ref.abs().max()).item() <= 0.15

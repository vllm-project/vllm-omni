# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.diffusion.models.lingbot_world import test_lingbot_world_attention as attention_tests
from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_PROJECTION_WIDTH = 5120
_SUPPORTED_DTYPES = [
    (torch.float16, torch.float16),
    (torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16),
    (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32),
]


@pytest.fixture
def shared_npu_rms_norm(monkeypatch: pytest.MonkeyPatch) -> Mock:
    from vllm_omni.diffusion.layers import norm as diffusion_norm

    shared_kernel = Mock(wraps=diffusion_norm.rms_norm_npu)
    monkeypatch.setattr(diffusion_norm, "rms_norm_npu", shared_kernel)
    return shared_kernel


@pytest.mark.cpu
@pytest.mark.parametrize(("input_dtype", "weight_dtype"), _SUPPORTED_DTYPES)
def test_lingbot_rms_norm_dispatches_to_shared_npu_backend(monkeypatch, shared_npu_rms_norm, input_dtype, weight_dtype):
    module = attention_tests._load_module()
    norm = module._LingBotRMSNorm(_PROJECTION_WIDTH, eps=1e-6).to(dtype=weight_dtype)
    norm.use_npu_kernel = True
    value = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=input_dtype)
    output = torch.empty(1, 1, _PROJECTION_WIDTH, dtype=input_dtype)
    kernel = Mock(return_value=(output, None))
    backend = ModuleType("torch_npu")
    backend.__dict__["npu_rms_norm"] = kernel
    monkeypatch.setitem(sys.modules, "torch_npu", backend)

    assert norm(value) is output
    shared_npu_rms_norm.assert_called_once_with(value, norm.weight, norm.eps)
    kernel.assert_called_once_with(value, gamma=norm.weight, epsilon=norm.eps)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("enabled", "device_type", "tp_size", "input_dtype", "weight_dtype"),
    [
        pytest.param(False, "npu", 1, torch.bfloat16, torch.float32, id="disabled"),
        pytest.param(True, "cpu", 1, torch.bfloat16, torch.float32, id="cpu"),
        pytest.param(True, "npu", 2, torch.bfloat16, torch.float32, id="tp2"),
        pytest.param(True, "npu", 1, torch.float64, torch.float32, id="unsupported-input"),
        pytest.param(True, "npu", 1, torch.bfloat16, torch.float16, id="mismatched-low-precision"),
        pytest.param(True, "npu", 1, torch.float32, torch.bfloat16, id="fp32-with-bf16-weight"),
    ],
)
def test_lingbot_rms_norm_keeps_reference_path(monkeypatch, enabled, device_type, tp_size, input_dtype, weight_dtype):
    module = attention_tests._load_module()
    monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: tp_size)
    reduce = Mock(side_effect=lambda squares: squares * tp_size)
    monkeypatch.setattr(module, "tensor_model_parallel_all_reduce", reduce)
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    norm = module._LingBotRMSNorm(4, eps=1e-6).to(dtype=weight_dtype)
    value = torch.tensor([[[1.0, 2.0, 10.0, 20.0]]], dtype=input_dtype)
    expected = norm(value)
    reduce.reset_mock()
    norm.use_npu_kernel = enabled
    projected = (
        value
        if device_type == "cpu"
        else SimpleNamespace(
            device=SimpleNamespace(type=device_type), dtype=value.dtype, shape=value.shape, float=value.float
        )
    )

    torch.testing.assert_close(norm(projected), expected, rtol=0, atol=0)
    assert reduce.call_count == int(tp_size > 1)


@pytest.mark.cpu
def test_lingbot_rms_norm_enables_only_self_and_cross_attention_qk():
    module = attention_tests._load_module()
    model = module.CausalLingBotWorldTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=2,
        num_layers=2,
        text_dim=6,
        freq_dim=4,
        ffn_dim=8,
        rope_max_seq_len=16,
    )
    norms = [
        norm
        for block in model.blocks
        for attn in (block.self_attn, block.cross_attn)
        for norm in (attn.norm_q, attn.norm_k)
    ]

    model.non_qk_norm = module._LingBotRMSNorm(4, eps=1e-6)
    assert all(not norm.use_npu_kernel for norm in norms)
    model.enable_npu_qk_rmsnorm()
    assert all(norm.use_npu_kernel for norm in norms)
    assert not model.non_qk_norm.use_npu_kernel


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.parametrize(("input_dtype", "weight_dtype"), _SUPPORTED_DTYPES)
def test_lingbot_rms_norm_matches_reference_on_a5(shared_npu_rms_norm, input_dtype, weight_dtype):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("An Ascend NPU is required")
    module = attention_tests._load_module()
    norm = module._LingBotRMSNorm(_PROJECTION_WIDTH, eps=1e-6).to(device="npu", dtype=weight_dtype)
    qkv = torch.linspace(-2, 3, steps=9 * _PROJECTION_WIDTH).reshape(1, 3, 3 * _PROJECTION_WIDTH)
    query = qkv.to(device="npu", dtype=input_dtype).split(_PROJECTION_WIDTH, dim=-1)[0]

    with torch.inference_mode():
        reference = norm(query)
        shared_npu_rms_norm.assert_not_called()
        norm.use_npu_kernel = True
        output = norm(query)

    shared_npu_rms_norm.assert_called_once_with(query, norm.weight, norm.eps)
    assert output.dtype == input_dtype
    tolerance = max(1e-5, 2 * torch.finfo(input_dtype).eps)
    torch.testing.assert_close(output, reference, rtol=tolerance, atol=tolerance)

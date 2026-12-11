# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.diffusion.models.lingbot_world import test_lingbot_world_attention as attention_tests
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.layers import custom_op
from vllm_omni.diffusion.layers import norm as diffusion_norm

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_PROJECTION_WIDTH = 5120
_SUPPORTED_DTYPES = [
    (torch.float16, torch.float16),
    (torch.float16, torch.float32),
    (torch.bfloat16, torch.bfloat16),
    (torch.bfloat16, torch.float32),
    (torch.float32, torch.float32),
]


def _select_platform(monkeypatch, device_type):
    platform = SimpleNamespace(
        is_rocm=lambda: device_type == "rocm",
        is_cuda=lambda: device_type == "cuda",
        is_npu=lambda: device_type == "npu",
        is_xpu=lambda: device_type == "xpu",
        is_musa=lambda: device_type == "musa",
        is_out_of_tree=lambda: device_type == "oot",
    )
    monkeypatch.setattr(custom_op, "current_omni_platform", platform)


@pytest.mark.cpu
@pytest.mark.parametrize(("input_dtype", "weight_dtype"), _SUPPORTED_DTYPES)
def test_lingbot_rms_norm_dispatches_to_shared_npu_backend(monkeypatch, input_dtype, weight_dtype):
    _select_platform(monkeypatch, "npu")
    module = attention_tests._load_module()
    norm = module._projection_rmsnorm(_PROJECTION_WIDTH, eps=1e-6, tp_size=1, use_fused_kernel=True)
    norm.to(dtype=weight_dtype)
    value = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=input_dtype)
    output = torch.empty(1, 1, _PROJECTION_WIDTH, dtype=input_dtype)
    kernel = Mock(return_value=(output, None))
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_rms_norm=kernel))

    assert type(norm) is diffusion_norm.RMSNorm
    assert norm(value) is output
    kernel.assert_called_once_with(value, gamma=norm.weight, epsilon=norm.variance_epsilon)


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("enabled", "device_type", "tp_size", "input_dtype", "weight_dtype"),
    [
        pytest.param(False, "npu", 1, torch.bfloat16, torch.float32, id="disabled"),
        pytest.param(True, "cpu", 1, torch.bfloat16, torch.float32, id="cpu"),
        pytest.param(True, "cuda", 1, torch.float16, torch.float16, id="cuda-reference"),
        pytest.param(True, "npu", 2, torch.bfloat16, torch.float32, id="tp2"),
        pytest.param(True, "npu", 1, torch.float64, torch.float32, id="unsupported-input"),
        pytest.param(True, "npu", 1, torch.bfloat16, torch.float16, id="mismatched-low-precision"),
        pytest.param(True, "npu", 1, torch.float32, torch.bfloat16, id="fp32-with-bf16-weight"),
    ],
)
def test_lingbot_rms_norm_keeps_reference_path(monkeypatch, enabled, device_type, tp_size, input_dtype, weight_dtype):
    _select_platform(monkeypatch, device_type)
    module = attention_tests._load_module()
    peer_square_sum = 73.0
    reduce = Mock(side_effect=lambda squares: squares + peer_square_sum)
    monkeypatch.setattr(module, "get_tp_group", lambda: SimpleNamespace(world_size=tp_size, all_reduce=reduce))
    monkeypatch.setattr(diffusion_norm, "_is_npu_tensor", lambda x: device_type == "npu")
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    cuda_fused = Mock(side_effect=AssertionError("LingBot must use projection arithmetic on CUDA"))
    monkeypatch.setattr(diffusion_norm.RMSNorm, "_forward_fused", cuda_fused)

    norm = module._projection_rmsnorm(4, eps=1e-6, tp_size=tp_size, use_fused_kernel=enabled)
    norm.to(dtype=weight_dtype)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([0.5, 1.0, 2.0, 0.25]))
    value = torch.tensor([[[1.0, 2.0, 10.0, 20.0]]], dtype=input_dtype)
    squares = value.float().pow(2).sum(dim=-1, keepdim=True)
    global_squares = squares + peer_square_sum if tp_size > 1 else squares
    rms = torch.sqrt(global_squares / (value.shape[-1] * tp_size) + norm.variance_epsilon)
    expected = (value.float() / rms * norm.weight.float()).to(input_dtype)

    torch.testing.assert_close(norm(value), expected, rtol=0, atol=0)
    assert reduce.call_count == int(tp_size > 1)
    if tp_size > 1:
        torch.testing.assert_close(reduce.call_args.args[0], squares, rtol=0, atol=0)
    cuda_fused.assert_not_called()


@pytest.mark.cpu
def test_projection_rmsnorm_keeps_builtin_arithmetic_with_legacy_oot_registration(monkeypatch):
    _select_platform(monkeypatch, "oot")

    class LegacyRMSNorm(diffusion_norm.RMSNorm):
        def __init__(self, hidden_size, eps=1e-6, dtype=None):
            super().__init__(hidden_size, eps, dtype)

        def forward_native(self, x, residual=None):
            return torch.zeros_like(x)

    monkeypatch.setitem(custom_op.CustomOp._oot_registry, diffusion_norm.RMSNorm, LegacyRMSNorm)
    module = attention_tests._load_module()
    norm = module._projection_rmsnorm(2, eps=0.0, tp_size=1, use_fused_kernel=False)
    value = torch.tensor([[3.0, 4.0]])
    expected = value / torch.sqrt(value.square().mean(-1, keepdim=True))

    assert type(norm) is diffusion_norm.RMSNorm
    torch.testing.assert_close(norm(value), expected, rtol=0, atol=0)
    assert type(diffusion_norm.RMSNorm(2)) is LegacyRMSNorm


@pytest.mark.cpu
@pytest.mark.parametrize("enabled", [False, True])
def test_lingbot_uses_shared_rmsnorm_only_for_self_and_cross_attention_qk(enabled):
    module = attention_tests._load_module()
    model = module.CausalLingBotWorldTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=2,
        num_layers=2,
        text_dim=6,
        freq_dim=4,
        ffn_dim=8,
        rope_max_seq_len=16,
        npu_fused_rmsnorm=enabled,
    )

    qk_modules = {
        f"blocks.{index}.{attention}.{norm}"
        for index in range(len(model.blocks))
        for attention in ("self_attn", "cross_attn")
        for norm in ("norm_q", "norm_k")
    }
    shared_norms = {name: child for name, child in model.named_modules() if type(child) is diffusion_norm.RMSNorm}
    assert shared_norms.keys() == qk_modules
    state_dict = model.state_dict()
    for name, norm in shared_norms.items():
        assert norm.use_fused_kernel is enabled
        assert norm.native_mode == "projection"
        assert f"{name}.weight" in state_dict
        assert callable(norm.weight.weight_loader)


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.parametrize(("input_dtype", "weight_dtype"), _SUPPORTED_DTYPES)
def test_lingbot_rms_norm_matches_reference_on_a5(monkeypatch, input_dtype, weight_dtype):
    torch_npu = pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("An Ascend NPU is required")
    module = attention_tests._load_module()
    native = module._projection_rmsnorm(_PROJECTION_WIDTH, eps=1e-6, tp_size=1, use_fused_kernel=False)
    fused = module._projection_rmsnorm(_PROJECTION_WIDTH, eps=1e-6, tp_size=1, use_fused_kernel=True)
    native.to(device="npu", dtype=weight_dtype)
    fused.to(device="npu", dtype=weight_dtype)
    qkv = torch.linspace(-2, 3, steps=9 * _PROJECTION_WIDTH).reshape(1, 3, 3 * _PROJECTION_WIDTH)
    query = qkv.to(device="npu", dtype=input_dtype).split(_PROJECTION_WIDTH, dim=-1)[0]
    kernel = Mock(wraps=torch_npu.npu_rms_norm)
    monkeypatch.setattr(torch_npu, "npu_rms_norm", kernel)

    with torch.inference_mode():
        reference = native(query)
        kernel.assert_not_called()
        output = fused(query)

    kernel.assert_called_once_with(query, gamma=fused.weight, epsilon=fused.variance_epsilon)
    assert output.dtype == input_dtype
    tolerance = max(1e-5, 2 * torch.finfo(input_dtype).eps)
    torch.testing.assert_close(output, reference, rtol=tolerance, atol=tolerance)

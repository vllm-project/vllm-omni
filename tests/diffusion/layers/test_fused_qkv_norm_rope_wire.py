# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Local support and compiler contract of the prepared QKV send buffer."""

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from vllm.platforms.interface import DeviceCapability

from vllm_omni.diffusion.layers import fused_qkv_norm_rope_wire as fw
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def rocm(monkeypatch, mocker):
    platform = mocker.Mock(spec=OmniPlatform)
    platform.is_rocm.return_value = True
    platform.get_device_capability.return_value = DeviceCapability(9, 5)
    monkeypatch.setattr(fw, "current_omni_platform", platform)
    monkeypatch.setattr(fw, "HAS_TRITON", True)
    monkeypatch.setattr(fw.inductor_config, "emulate_precision_casts", False)
    return platform


def _inputs(
    tokens: int = 4720, heads: int = 56, device: str = "cuda"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bf = {"device": device, "dtype": torch.bfloat16}
    return (
        torch.empty(tokens, 3 * heads * 128, **bf),
        torch.empty(128, **bf),
        torch.empty(128, **bf),
        torch.empty(tokens, 96, device=device, dtype=torch.bfloat16),
    )


def test_supported_geometry_and_fake_wire_contract(rocm):
    world_size = 8
    with FakeTensorMode():
        qkv, qw, kw, table = _inputs()
        assert fw.fused_qkv_norm_rope_wire_supported(qkv, qw, kw, table, 1e-5, world_size)
        wire = fw.fused_qkv_norm_rope_wire(qkv, qw, kw, table, 1e-5, world_size)
        assert wire.shape == (world_size, 1, 4720, 7, 3, 128)
        assert wire.is_contiguous()
        assert wire.dtype == qkv.dtype and wire.device == qkv.device
        assert wire._base is None


@pytest.mark.parametrize(
    "case",
    [
        "empty",
        "tokens",
        "incomplete_head",
        "indivisible_heads",
        "weight_shape",
        "table_shape",
        "activation_dtype",
        "weight_dtype",
        "table_dtype",
        "fp32_table",
        "device",
        "qkv_stride",
        "weight_stride",
        "table_stride",
        "lazy_negative",
        "grad",
    ],
)
def test_rejects_unsupported_inputs_before_transport_selection(rocm, case):
    with FakeTensorMode():
        qkv, qw, kw, table = _inputs()
        if case == "empty":
            qkv, qw, kw, table = _inputs(tokens=0)
        elif case == "tokens":
            qkv, qw, kw, table = _inputs(tokens=17)
        elif case == "incomplete_head":
            qkv = qkv[:, :-1].contiguous()
        elif case == "indivisible_heads":
            qkv, qw, kw, table = _inputs(heads=55)
        elif case == "weight_shape":
            kw = kw[:64]
        elif case == "table_shape":
            table = table[:, :64].contiguous()
        elif case == "activation_dtype":
            qkv = qkv.float()
        elif case == "weight_dtype":
            qw = qw.float()
        elif case == "table_dtype":
            table = table.to(torch.float16)
        elif case == "fp32_table":
            table = table.float()
        elif case == "device":
            kw = kw.to("cpu")
        elif case == "qkv_stride":
            qkv = torch.empty_strided(qkv.shape, (qkv.shape[1] + 1, 1), device="cuda", dtype=torch.bfloat16)
        elif case == "weight_stride":
            qw = torch.empty(256, device="cuda", dtype=torch.bfloat16)[::2]
        elif case == "table_stride":
            table = torch.empty(4720, 192, device="cuda", dtype=torch.bfloat16)[:, ::2]
        elif case == "lazy_negative":
            qkv = torch._neg_view(qkv)
        else:
            kw.requires_grad_()
        assert not fw.fused_qkv_norm_rope_wire_supported(qkv, qw, kw, table, 1e-5, 8)


@pytest.mark.parametrize("world_size", [0, 1, -1, 2, 3, 4, 7, 9, True])
def test_rejects_invalid_world_size(rocm, world_size):
    with FakeTensorMode():
        assert not fw.fused_qkv_norm_rope_wire_supported(*_inputs(), 1e-5, world_size)


@pytest.mark.parametrize("eps", [0.0, -1e-5, 1e-6, 1e-4, float("nan"), float("inf")])
def test_rejects_invalid_epsilon(rocm, eps):
    with FakeTensorMode():
        assert not fw.fused_qkv_norm_rope_wire_supported(*_inputs(), eps, 8)


def test_rejects_cpu_non_rocm_and_missing_triton(rocm, monkeypatch):
    assert not fw.fused_qkv_norm_rope_wire_supported(*_inputs(device="cpu"), 1e-5, 8)
    rocm.get_device_capability.assert_not_called()
    with FakeTensorMode():
        args = _inputs()
        rocm.is_rocm.return_value = False
        assert not fw.fused_qkv_norm_rope_wire_supported(*args, 1e-5, 8)
        rocm.is_rocm.return_value = True
        monkeypatch.setattr(fw, "HAS_TRITON", False)
        assert not fw.fused_qkv_norm_rope_wire_supported(*args, 1e-5, 8)


@pytest.mark.parametrize("capability", [None, DeviceCapability(9, 4), DeviceCapability(9, 0)])
def test_rejects_unqualified_architectures(rocm, capability):
    rocm.get_device_capability.return_value = capability
    with FakeTensorMode():
        assert not fw.fused_qkv_norm_rope_wire_supported(*_inputs(), 1e-5, 8)


def test_qualification_queries_the_projection_device(rocm):
    with FakeTensorMode():
        assert fw.fused_qkv_norm_rope_wire_supported(*_inputs(device="cuda:5"), 1e-5, 8)
    rocm.get_device_capability.assert_called_once_with(device_id=5)


def test_materialized_bf16_compile_policy_retains_original_path(rocm, monkeypatch):
    monkeypatch.setattr(fw.inductor_config, "emulate_precision_casts", True)
    with FakeTensorMode():
        assert not fw.fused_qkv_norm_rope_wire_supported(*_inputs(), 1e-5, 8)
    rocm.get_device_capability.assert_not_called()


def test_inference_accepts_norm_parameters_without_building_autograd(rocm):
    with FakeTensorMode(), torch.no_grad():
        qkv, qw, kw, table = _inputs()
        qw.requires_grad_()
        kw.requires_grad_()
        assert fw.fused_qkv_norm_rope_wire_supported(qkv, qw, kw, table, 1e-5, 8)


def test_unsupported_direct_call_never_launches(monkeypatch):
    monkeypatch.setattr(fw, "HAS_TRITON", False)
    with pytest.raises(ValueError, match="select the original attention path"):
        fw._fused_qkv_norm_rope_wire_impl(*_inputs(device="cpu"), 1e-5, 8)

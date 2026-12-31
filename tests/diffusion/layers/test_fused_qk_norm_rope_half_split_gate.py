# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.layers import fused_qk_norm_rope as m

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

# (platform name, device type, is_cuda(), is_rocm(), is_xpu()); "rocm" is a
# non-RDNA4 ROCm architecture, "rdna4" is ROCm gfx1200/gfx1201.
_PLATFORMS = {
    "cuda": ("cuda", True, False, False),
    "xpu": ("xpu", False, False, True),
    "maca": ("cuda", False, False, False),
    "rdna4": ("cuda", False, True, False),
    "rocm": ("cuda", False, True, False),
    "musa": ("musa", False, False, False),
    "npu": ("npu", False, False, False),
    "cpu": ("cpu", False, False, False),
}


def _tensor(device_type: str, dtype: torch.dtype = torch.bfloat16):
    return SimpleNamespace(device=SimpleNamespace(type=device_type), dtype=dtype, is_cuda=device_type == "cuda")


def _use_platform(monkeypatch, name: str) -> str:
    device_type, is_cuda, is_rocm, is_xpu = _PLATFORMS[name]
    platform = SimpleNamespace(
        device_name=name,
        device_type=device_type,
        is_cuda=lambda: is_cuda,
        is_rocm=lambda: is_rocm,
        is_xpu=lambda: is_xpu,
    )
    monkeypatch.setattr(m, "HAS_TRITON", True)
    monkeypatch.setattr(m, "current_platform", platform)
    monkeypatch.setattr(m, "_on_rocm_rdna4", lambda: name == "rdna4")
    return device_type


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("cuda", True),
        ("xpu", True),
        ("maca", True),
        ("rdna4", True),
        ("rocm", False),
        ("musa", False),
        ("npu", False),
        ("cpu", False),
    ],
)
def test_half_split_gate_by_platform(monkeypatch, name, expected):
    device_type = _use_platform(monkeypatch, name)
    q, k = _tensor(device_type), _tensor(device_type)
    assert m._fused_cuda_supported(q, k, 128, 96, interleaved=False) is expected
    # The public availability helper (used to gate rope-table packing) agrees with the dispatch gate.
    assert m.fused_qk_norm_rope_available(q.device, q.dtype, 128, 96, interleaved=False) is expected


@pytest.mark.parametrize("name", ["cuda", "xpu", "rdna4"])
@pytest.mark.parametrize(("head_dim", "rotary_dim"), [(128, 64), (64, 32)])
def test_half_split_gate_needs_h3_geometry(monkeypatch, name, head_dim, rotary_dim):
    device_type = _use_platform(monkeypatch, name)
    q, k = _tensor(device_type), _tensor(device_type)
    assert not m._fused_cuda_supported(q, k, head_dim, rotary_dim, interleaved=False)


@pytest.mark.parametrize("name", ["cuda", "xpu"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_half_split_gate_needs_bf16(monkeypatch, name, dtype):
    device_type = _use_platform(monkeypatch, name)
    q, k = _tensor(device_type, dtype), _tensor(device_type, dtype)
    assert not m._fused_cuda_supported(q, k, 128, 96, interleaved=False)


@pytest.mark.parametrize("name", ["cuda", "xpu"])
def test_half_split_gate_needs_platform_device(monkeypatch, name):
    _use_platform(monkeypatch, name)
    q, k = _tensor("cpu"), _tensor("cpu")
    assert not m._fused_cuda_supported(q, k, 128, 96, interleaved=False)


def test_interleaved_stays_off_on_xpu(monkeypatch):
    device_type = _use_platform(monkeypatch, "xpu")
    q, k = _tensor(device_type), _tensor(device_type)
    assert not m._fused_cuda_supported(q, k, 128, 96, interleaved=True)
    assert not m.fused_qk_norm_rope_available(q.device, q.dtype, 128, 96, interleaved=True)


def test_half_split_dispatches_to_token_kernel(monkeypatch):
    heads, head_dim, rotary_dim, tokens = 56, 128, 96, 4
    qkv = torch.randn(tokens, 3 * heads * head_dim, dtype=torch.bfloat16)
    q, k, _ = qkv.split([heads * head_dim] * 3, dim=-1)
    q, k = q.view(tokens, heads, head_dim), k.view(tokens, heads, head_dim)
    weight = torch.ones(head_dim, dtype=torch.bfloat16)
    rope = torch.zeros(tokens, rotary_dim)
    sentinel = (torch.empty(0), torch.empty(0))
    monkeypatch.setattr(m, "_fused_npu_supported", lambda *args, **kwargs: False)
    monkeypatch.setattr(m, "_fused_half_split_supported", lambda *args: True)
    monkeypatch.setattr(m, "_launch_token_qk_norm_rope", lambda *args: sentinel)
    out = m._fused_qk_norm_rope_impl(q, k, weight, weight, rope, 1e-6, head_dim, rotary_dim, False)
    assert out is sentinel

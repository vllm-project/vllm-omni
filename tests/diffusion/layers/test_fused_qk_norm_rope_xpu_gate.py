# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.layers import fused_qk_norm_rope as m

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _tensor(device_type: str, dtype: torch.dtype = torch.bfloat16):
    return SimpleNamespace(device=SimpleNamespace(type=device_type), dtype=dtype, is_cuda=device_type == "cuda")


@pytest.fixture
def xpu_platform(monkeypatch):
    monkeypatch.setattr(m, "HAS_TRITON", True)
    monkeypatch.setattr(m.current_omni_platform, "is_xpu", lambda: True)


@pytest.mark.parametrize(
    ("head_dim", "rotary_dim", "interleaved", "expected"),
    [
        (128, 96, False, True),
        (128, 64, False, False),
        (64, 32, False, False),
        (128, 96, True, False),
    ],
)
def test_xpu_half_split_routes_to_triton(xpu_platform, head_dim, rotary_dim, interleaved, expected):
    q, k = _tensor("xpu"), _tensor("xpu")
    assert m._fused_cuda_supported(q, k, head_dim, rotary_dim, interleaved) is expected


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_xpu_non_bf16_keeps_eager(xpu_platform, dtype):
    q, k = _tensor("xpu", dtype), _tensor("xpu", dtype)
    assert not m._fused_xpu_half_split_supported(q, k)


def test_xpu_gate_needs_xpu_platform(monkeypatch):
    monkeypatch.setattr(m, "HAS_TRITON", True)
    monkeypatch.setattr(m.current_omni_platform, "is_xpu", lambda: False)
    assert not m._fused_xpu_half_split_supported(_tensor("xpu"), _tensor("xpu"))


def test_xpu_half_split_dispatches_to_token_kernel(monkeypatch):
    heads, head_dim, rotary_dim, tokens = 56, 128, 96, 4
    qkv = torch.randn(tokens, 3 * heads * head_dim, dtype=torch.bfloat16)
    q, k, _ = qkv.split([heads * head_dim] * 3, dim=-1)
    q, k = q.view(tokens, heads, head_dim), k.view(tokens, heads, head_dim)
    weight = torch.ones(head_dim, dtype=torch.bfloat16)
    rope = torch.zeros(tokens, rotary_dim)
    sentinel = (torch.empty(0), torch.empty(0))
    monkeypatch.setattr(m, "_fused_npu_supported", lambda *args, **kwargs: False)
    monkeypatch.setattr(m, "_fused_xpu_half_split_supported", lambda q, k: True)
    monkeypatch.setattr(m, "_launch_token_qk_norm_rope", lambda *args: sentinel)
    out = m._fused_qk_norm_rope_impl(q, k, weight, weight, rope, 1e-6, head_dim, rotary_dim, False)
    assert out is sentinel

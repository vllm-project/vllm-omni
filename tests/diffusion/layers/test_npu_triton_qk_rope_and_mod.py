# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for NPU QK-RoPE cos/sin cache, Ulysses wire fallback, and maskless modulation gate."""

from __future__ import annotations

import sys
import types

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused
from vllm_omni.diffusion.layers import indexed_modulation as idx_mod
from vllm_omni.diffusion.layers.indexed_modulation import _npu_maskless_enabled

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_npu_expanded_cos_sin_cache_handles_inference_mode_and_mutation() -> None:
    rotary_dim = 96
    with torch.inference_mode():
        rope_inf = torch.randn(16, rotary_dim, dtype=torch.bfloat16)
        cos1, sin1 = fused._npu_get_expanded_cos_sin(rope_inf, rotary_dim)
        cos2, sin2 = fused._npu_get_expanded_cos_sin(rope_inf, rotary_dim)
        assert cos1 is cos2 and sin1 is sin2
        assert cos1.shape == (1, 16, 1, rotary_dim)
        assert torch.equal(cos1[..., :48], cos1[..., 48:])
        assert torch.equal(sin1[..., :48], sin1[..., 48:])

    rope = torch.randn(8, rotary_dim, dtype=torch.bfloat16)
    c1, s1 = fused._npu_get_expanded_cos_sin(rope, rotary_dim)
    c2, s2 = fused._npu_get_expanded_cos_sin(rope, rotary_dim)
    assert c1 is c2 and s1 is s2
    rope.add_(1.0)
    c3, s3 = fused._npu_get_expanded_cos_sin(rope, rotary_dim)
    assert c3 is not c1 and s3 is not s1


@pytest.mark.parametrize("wire_ndim", [4, 5])
def test_npu_fused_rms_norm_rope_single_direct_wire_layout(
    monkeypatch: pytest.MonkeyPatch,
    wire_ndim: int,
) -> None:
    tokens, heads, head_dim, rotary_dim, n_shards = 12, 8, 128, 96, 2
    half = rotary_dim // 2

    def fake_rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float):
        return (F.rms_norm(x, (head_dim,), gamma, epsilon),)

    def fake_rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        return torch.cat(
            (
                x[..., :half] * cos[..., :half] - x[..., half:] * sin[..., :half],
                x[..., half:] * cos[..., half:] + x[..., :half] * sin[..., half:],
            ),
            dim=-1,
        )

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        types.SimpleNamespace(npu_rms_norm=fake_rms_norm, npu_rotary_mul=fake_rotary_mul),
    )

    torch.manual_seed(0)
    x = torch.randn(tokens, heads, head_dim, dtype=torch.bfloat16)
    w = torch.randn(head_dim, dtype=torch.bfloat16)
    rope = torch.randn(tokens, rotary_dim, dtype=torch.bfloat16)

    ref = fused.npu_fused_rms_norm_rope_single(x, w, rope, 1e-5, rotary_dim=rotary_dim)
    h_shard = heads // n_shards
    wire_shape = (n_shards, tokens, 1, h_shard, head_dim) if wire_ndim == 5 else (n_shards, tokens, h_shard, head_dim)
    wire = torch.empty(wire_shape, dtype=torch.bfloat16)
    out = fused.npu_fused_rms_norm_rope_single(x, w, rope, 1e-5, rotary_dim=rotary_dim, out_ulysses=wire)

    assert out is wire
    expected_wire = (
        ref.view(tokens, n_shards, h_shard, head_dim).unsqueeze(0).permute(2, 1, 0, 3, 4)
        if wire_ndim == 5
        else ref.view(tokens, n_shards, h_shard, head_dim).permute(1, 0, 2, 3)
    )
    assert torch.equal(wire, expected_wire)


def test_npu_maskless_modulation_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_OMNI_NPU_MOD_MASKLESS", raising=False)
    t_ok = torch.empty(4, 3584, dtype=torch.bfloat16)
    t_strided = t_ok.transpose(0, 1)

    assert _npu_maskless_enabled("cpu", 3584, t_ok) is False
    assert _npu_maskless_enabled("cuda", 3584, t_ok) is False
    assert _npu_maskless_enabled("npu", 3584, t_ok) is True
    assert _npu_maskless_enabled("npu", 3584, t_ok, t_strided) is False
    assert _npu_maskless_enabled("npu", 3585, t_ok) is False
    assert _npu_maskless_enabled("npu", 8208, t_ok) is False

    monkeypatch.setenv("VLLM_OMNI_NPU_MOD_MASKLESS", "0")
    assert _npu_maskless_enabled("npu", 3584, t_ok) is False


def test_npu_maskless_non_pow2_compile_error_falls_back_to_masked_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify strict-pow2 Triton compile errors cache the width and fall back to the masked kernel."""
    monkeypatch.delenv("VLLM_OMNI_NPU_MOD_MASKLESS", raising=False)
    monkeypatch.setattr(idx_mod, "_NPU_MASKLESS_UNSUPPORTED_SIZES", set())

    class _FakeNpuTensor:
        is_cpu = False
        device = types.SimpleNamespace(type="npu")

        def __init__(self, t: torch.Tensor) -> None:
            self._t = t

        def __getattr__(self, name: str):
            return getattr(self._t, name)

    rows, hidden_size = 4, 3072
    x = _FakeNpuTensor(torch.zeros(rows, hidden_size, dtype=torch.bfloat16))
    w = _FakeNpuTensor(torch.ones(hidden_size, dtype=torch.bfloat16))
    shift = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16))
    scale = _FakeNpuTensor(torch.zeros(2, hidden_size, dtype=torch.bfloat16))
    indices = _FakeNpuTensor(torch.zeros(rows, dtype=torch.int64))
    out_buf = _FakeNpuTensor(torch.empty(rows, hidden_size, dtype=torch.bfloat16))

    monkeypatch.setattr(torch, "empty_like", lambda _t: out_buf)

    launched: list[object] = []

    def fake_launch_row_chunks(kernel, *args, **kwargs):
        launched.append(kernel)
        if kernel is idx_mod._rms_norm_indexed_scale_shift_maskless_kernel:
            raise ValueError("arange2 must be a power of 2")

    monkeypatch.setattr(idx_mod, "_launch_row_chunks", fake_launch_row_chunks)

    # First call: maskless kernel raises -> width 3072 is cached and masked kernel runs immediately.
    res1 = idx_mod._rms_norm_indexed_scale_shift_impl(x, w, shift, scale, indices, 1e-6)
    assert res1 is out_buf
    assert 3072 in idx_mod._NPU_MASKLESS_UNSUPPORTED_SIZES
    assert launched == [
        idx_mod._rms_norm_indexed_scale_shift_maskless_kernel,
        idx_mod._rms_norm_indexed_scale_shift_kernel,
    ]

    # Second call: bypasses maskless directly to the masked kernel with zero exception overhead.
    launched.clear()
    res2 = idx_mod._rms_norm_indexed_scale_shift_impl(x, w, shift, scale, indices, 1e-6)
    assert res2 is out_buf
    assert launched == [idx_mod._rms_norm_indexed_scale_shift_kernel]

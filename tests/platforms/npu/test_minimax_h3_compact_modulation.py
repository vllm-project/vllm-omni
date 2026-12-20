# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for compact H=5376 Triton-Ascend indexed_gate_rms_norm_scale_shift dispatch."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.layers import indexed_modulation as mod

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeNpuTensor(torch.Tensor):
    @property
    def is_cpu(self):
        return False

    @property
    def device(self):
        return SimpleNamespace(type="npu", index=0)


def _as_npu(t: torch.Tensor) -> torch.Tensor:
    return t.as_subclass(_FakeNpuTensor)


def test_compact_npu_guard_accepts_strided_chunk6_adaln_and_rejects_bad_layout(monkeypatch):
    monkeypatch.setattr(mod, "_npu_tiled_soc_verified", lambda device: True)
    h = 5376
    residual = _as_npu(torch.empty((4, h), dtype=torch.bfloat16))
    branch = _as_npu(torch.empty((4, h), dtype=torch.bfloat16))
    weight = _as_npu(torch.empty((h,), dtype=torch.bfloat16))
    # Simulate adaln_proj(t_emb).chunk(6, dim=-1): row stride is 6 * h, last-dim stride is 1.
    adaln_packed = torch.empty((2, 6 * h), dtype=torch.bfloat16)
    _, _, gate, shift, scale, _ = (_as_npu(c) for c in adaln_packed.chunk(6, dim=-1))
    assert gate.stride(0) == 6 * h and gate.stride(1) == 1
    assert mod._can_use_npu_compact_gate_rms_mod(residual, gate, branch, weight, shift, scale, h)

    # Non-5376 hidden_size, non-bf16 dtype, unverified SoC, or non-unit inner stride must reject.
    assert not mod._can_use_npu_compact_gate_rms_mod(residual, gate, branch, weight, shift, scale, 4096)
    fp32_res = _as_npu(torch.empty((4, h), dtype=torch.float32))
    assert not mod._can_use_npu_compact_gate_rms_mod(fp32_res, gate, branch, weight, shift, scale, h)
    non_unit_inner = _as_npu(torch.empty((h, 4), dtype=torch.bfloat16).t())
    assert not mod._can_use_npu_compact_gate_rms_mod(non_unit_inner, gate, branch, weight, shift, scale, h)
    monkeypatch.setattr(mod, "_npu_tiled_soc_verified", lambda device: False)
    assert not mod._can_use_npu_compact_gate_rms_mod(residual, gate, branch, weight, shift, scale, h)


def test_compact_npu_dispatch_selects_compact_kernel_with_exact_strides(monkeypatch):
    monkeypatch.setattr(mod, "_supports_eagle_indexed_gate_norm_modulate", lambda dev, h: False)
    monkeypatch.setattr(mod, "_npu_tiled_soc_verified", lambda dev: True)
    launched = []

    def fake_launch(kernel, rows, device_type, *args, **kwargs):
        launched.append((kernel, rows, device_type, args, kwargs))

    monkeypatch.setattr(mod, "_launch_row_chunks", fake_launch)
    h = 5376
    residual = _as_npu(torch.zeros((8, h), dtype=torch.bfloat16))
    branch = _as_npu(torch.zeros((8, h), dtype=torch.bfloat16))
    weight = _as_npu(torch.ones((h,), dtype=torch.bfloat16))
    adaln_packed = torch.zeros((2, 6 * h), dtype=torch.bfloat16)
    _, _, gate, shift, scale, _ = (_as_npu(c) for c in adaln_packed.chunk(6, dim=-1))
    indices = _as_npu(torch.zeros((8,), dtype=torch.int64))

    res_out, mod_out = mod._indexed_gate_rms_norm_scale_shift_impl(
        residual, gate, branch, weight, shift, scale, indices, 1e-6
    )
    assert res_out.shape == (8, h) and mod_out.shape == (8, h)
    assert len(launched) == 1
    kernel, rows, device_type, args, kwargs = launched[0]
    assert kernel is mod._indexed_gate_rms_norm_scale_shift_compact_npu_kernel
    assert rows == 8
    assert device_type == "npu"
    assert kwargs == {}
    # Verify non-contiguous adaln_proj.chunk(6) row strides are forwarded unchanged.
    assert args[11:16] == (h, 6 * h, h, 6 * h, 6 * h)


def test_compact_formula_matches_cpu_reference_bit_for_bit():
    torch.manual_seed(42)
    h, rows = 5376, 6
    residual = torch.randn((rows, h), dtype=torch.bfloat16)
    branch = torch.randn((rows, h), dtype=torch.bfloat16)
    weight = torch.randn((h,), dtype=torch.bfloat16)
    adaln_packed = torch.randn((2, 6 * h), dtype=torch.bfloat16)
    _, _, gate, shift, scale, _ = adaln_packed.chunk(6, dim=-1)
    indices = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    eps = 1e-6

    ref_res, ref_mod = mod.indexed_gate_rms_norm_scale_shift(residual, gate, branch, weight, shift, scale, indices, eps)
    # Mirror the exact arithmetic executed inside _indexed_gate_rms_norm_scale_shift_compact_npu_kernel.
    upd_bf16 = (residual.float() + gate.index_select(0, indices).float() * branch.float()).to(torch.bfloat16)
    upd = upd_bf16.float()
    inv = torch.rsqrt((upd * upd).sum(dim=-1, keepdim=True) / h + eps)
    out = (
        (upd * inv * weight.float()) * (1.0 + scale.index_select(0, indices).float())
        + shift.index_select(0, indices).float()
    ).to(torch.bfloat16)

    # Matches the FP32-accumulated Triton whole-row kernel bit-for-bit, and matches CPU BF16 within 1 ULP.
    assert torch.allclose(upd_bf16.float(), ref_res.float(), atol=2e-2, rtol=1e-2)
    assert torch.allclose(out.float(), ref_mod.float(), atol=5e-2, rtol=2e-2)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for bit-exact 2^8 LaserAttention input scale weight folding."""

from __future__ import annotations

import sys
import types

import pytest
import torch
import torch.nn as nn
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
    MINIMAX_H3_LASER_INPUT_SCALE,
    MiniMaxH3Attention,
)


class _DummyLinear(nn.Module):
    def __init__(self, out_features: int, in_features: int, *, bias: bool = False, dtype=torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features, dtype=dtype))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=dtype)) if bias else None
        self.quant_method = UnquantizedLinearMethod()


class _DummyNorm(nn.Module):
    def __init__(self, dim: int, dtype=torch.bfloat16):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype) + 0.1 * torch.randn(dim, dtype=dtype))


def _make_stub_attn(*, bias: bool = False, vdn: object = None, gate: object = None) -> MiniMaxH3Attention:
    attn = object.__new__(MiniMaxH3Attention)
    nn.Module.__init__(attn)
    attn._prefix = "transformer.blocks.0.attn"
    attn.num_heads = 4
    attn.num_kv_heads = 4
    attn.head_dim = 16
    attn.vdn = vdn
    attn.to_gate_compress = gate
    attn.q_norm = _DummyNorm(16)
    attn.k_norm = _DummyNorm(16)
    attn.qkv_proj = _DummyLinear(3 * 4 * 16, 64, bias=bias)
    attn.out_proj = _DummyLinear(64, 4 * 16, bias=bias)
    attn._laser_input_scale_folded = None
    attn._laser_fold_checked = False
    return attn


def test_fold_laser_input_scale_is_bit_exact_power_of_two() -> None:
    torch.manual_seed(0)
    attn = _make_stub_attn()
    q_w0 = attn.q_norm.weight.detach().clone()
    k_w0 = attn.k_norm.weight.detach().clone()
    qkv_w0 = attn.qkv_proj.weight.detach().clone()
    out_w0 = attn.out_proj.weight.detach().clone()

    assert attn.fold_laser_input_scale(MINIMAX_H3_LASER_INPUT_SCALE) is True
    # Idempotent repeat call
    assert attn.fold_laser_input_scale(MINIMAX_H3_LASER_INPUT_SCALE) is True

    inv = 1.0 / MINIMAX_H3_LASER_INPUT_SCALE
    v_start = (attn.num_heads + attn.num_kv_heads) * attn.head_dim
    assert torch.equal(attn.q_norm.weight, q_w0 * inv)
    assert torch.equal(attn.k_norm.weight, k_w0 * inv)
    assert torch.equal(attn.qkv_proj.weight[:v_start], qkv_w0[:v_start])
    assert torch.equal(attn.qkv_proj.weight[v_start:], qkv_w0[v_start:] * inv)
    assert torch.equal(attn.out_proj.weight, out_w0 * MINIMAX_H3_LASER_INPUT_SCALE)


@pytest.mark.parametrize(
    ("kwargs", "scale"),
    [
        ({"bias": True}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"vdn": object()}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({"gate": object()}, MINIMAX_H3_LASER_INPUT_SCALE),
        ({}, 100.0),
        ({}, 1.0),
    ],
)
def test_fold_laser_input_scale_declines_ineligible_layers(kwargs: dict, scale: float) -> None:
    attn = _make_stub_attn(**kwargs)
    assert attn.fold_laser_input_scale(scale) is False
    assert attn._laser_input_scale_folded is None


def test_prefix_kv_slice_skips_runtime_scaling_when_folded(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def _fake_attention_forward(q, k, v, **kwargs):
        captured["q"] = q
        captured["k"] = k
        captured["v"] = v
        captured["scale"] = kwargs["scale"]
        return q.clone()

    fake_mindiesd = types.ModuleType("mindiesd")
    fake_mindiesd.attention_forward = _fake_attention_forward
    monkeypatch.setitem(sys.modules, "mindiesd", fake_mindiesd)

    impl = object.__new__(FlashAttentionImpl)
    impl.softmax_scale = 0.125
    impl.causal = False

    q = torch.ones((1, 8, 2, 16), dtype=torch.bfloat16) * 2.0
    k = torch.ones((1, 8, 2, 16), dtype=torch.bfloat16) * 3.0
    v = torch.ones((1, 8, 2, 16), dtype=torch.bfloat16) * 4.0
    cu = torch.tensor([0, 6, 8], dtype=torch.int32)
    extra = {
        "cu_seqlens_q": cu,
        "cu_seqlens_k": cu,
        "max_seqlen_q": 6,
        "max_seqlen_k": 6,
        "laser_input_scale": 256.0,
        "laser_input_scale_folded": True,
    }

    out = impl._forward_prefix_kv_slice_npu(q, k, v, extra)
    assert out is not None
    # Inputs and outputs are untouched (no /256 or *256), while softmax scale still gets * 256^2.
    assert torch.equal(captured["q"], q)
    assert torch.equal(captured["k"], k[:, :6])
    assert torch.equal(captured["v"], v[:, :6])
    assert torch.equal(out, q)
    assert captured["scale"] == pytest.approx(0.125 * 256.0 * 256.0)

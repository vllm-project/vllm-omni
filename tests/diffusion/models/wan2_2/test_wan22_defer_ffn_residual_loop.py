# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Wan2.2 T2V: the deferred FFN residual block loop matches the eager block loop.

Real ``WanTransformerBlock.forward`` code with small deterministic attention / FFN
stand-ins, several blocks with distinct ``gate_msa`` / ``c_gate_msa`` modulation, and the
same loop and final flush as ``WanTransformer3DModel.forward``.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

import vllm_omni.diffusion.models.wan2_2.wan2_2_transformer as wan
from tests.helpers.mxfp8_real_linear import ref_add_layer_norm_quant
from vllm_omni.diffusion.layers import fused_add_norm_quant as fan

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_DIM = 128
_TOKENS = 16
_BLOCKS = 3


class _Linear(nn.Module):
    """A linear that also takes a QuantizedActivation (dequantized), like an MXFP8 consumer."""

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim_out, dim_in) / dim_in**0.5)
        self._input_quant_key = None

    def forward(self, x):
        if not isinstance(x, torch.Tensor):
            data, scale = x.data.float(), x.scale.float()
            deq = (data.view(data.shape[0], -1, 32) * scale.reshape(data.shape[0], -1, 1)).view(data.shape)
            x = deq.reshape(x.orig_shape).to(x.orig_dtype)
        return x @ self.weight.t().to(x.dtype)


class _AdaLayerNorm(nn.Module):
    """``AdaLayerNorm.forward_native`` without the CustomOp dispatch."""

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x, scale, shift):
        out = torch.nn.functional.layer_norm(x.float(), (x.shape[-1],), eps=self.eps)
        return (out * (1 + scale.float()) + shift.float()).to(x.dtype)


class _SelfAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_gate_compress = None
        self.to_qkv = _Linear(_DIM, _DIM)

    def forward(self, x, rotary_emb, attn_metadata):
        return torch.tanh(self.to_qkv(x))


class _CrossAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = _Linear(_DIM, _DIM)

    def forward(self, x, encoder_hidden_states, attn_metadata):
        return 0.5 * torch.tanh(self.to_q(x))


class _FFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net_0 = SimpleNamespace(proj=_Linear(_DIM, 2 * _DIM))
        self.proj = self.net_0.proj
        self.out = _Linear(2 * _DIM, _DIM)

    def forward(self, x):
        return self.out(torch.nn.functional.gelu(self.proj(x), approximate="tanh"))


def _block() -> wan.WanTransformerBlock:
    block = object.__new__(wan.WanTransformerBlock)
    nn.Module.__init__(block)
    block.norm1 = _AdaLayerNorm()
    block.norm3 = _AdaLayerNorm()
    block.norm2 = nn.LayerNorm(_DIM, 1e-6, elementwise_affine=True)  # cross_attn_norm=True
    with torch.no_grad():
        block.norm2.weight.uniform_(0.5, 1.5)
        block.norm2.bias.uniform_(-0.2, 0.2)
    block.attn1 = _SelfAttn()
    block.attn2 = _CrossAttn()
    block.ffn = _FFN()
    # Distinct per-block modulation, so a residual applied with the wrong block's gate shows up.
    block.scale_shift_table = nn.Parameter(0.3 * torch.randn(1, 6, _DIM))
    return block


def _blocks(dtype, device, quant_key=None) -> nn.ModuleList:
    torch.manual_seed(0)
    blocks = nn.ModuleList(_block() for _ in range(_BLOCKS)).to(device=device, dtype=dtype)
    for block in blocks:
        for lin in (block.attn1.to_qkv, block.attn2.to_q, block.ffn.net_0.proj):
            lin._input_quant_key = quant_key
    return blocks


def _inputs(dtype, device):
    torch.manual_seed(1)
    x = torch.randn(1, _TOKENS, _DIM, device=device, dtype=dtype)
    temb = 0.2 * torch.randn(1, 6, _DIM, device=device, dtype=dtype)
    return x, temb


def _eager_loop(blocks, x, temb):
    for block in blocks:
        x = block(x, None, temb, None)
    return x


def _deferred_loop(blocks, x, temb, flush: bool = True):
    # Same loop as WanTransformer3DModel.forward when _defer_ffn_residual() is true.
    pending = None
    for block in blocks:
        x, pending = block(x, None, temb, None, ffn_residual=pending, defer_ffn_residual=True)
    if flush:
        assert pending is not None
        ff_output, c_gate_msa = pending
        x = (x + ff_output * c_gate_msa).type_as(x)
    return x


def test_deferred_loop_matches_eager_loop():
    blocks = _blocks(torch.float32, "cpu")
    x, temb = _inputs(torch.float32, "cpu")
    with torch.no_grad():
        eager = _eager_loop(blocks, x.clone(), temb)
        deferred = _deferred_loop(blocks, x.clone(), temb)
    torch.testing.assert_close(deferred, eager, rtol=1e-5, atol=1e-5)


def test_dropping_the_final_flush_is_detected():
    blocks = _blocks(torch.float32, "cpu")
    x, temb = _inputs(torch.float32, "cpu")
    with torch.no_grad():
        eager = _eager_loop(blocks, x.clone(), temb)
        unflushed = _deferred_loop(blocks, x.clone(), temb, flush=False)
    assert not torch.allclose(unflushed, eager, rtol=1e-3, atol=1e-3)


def test_block_returns_pending_residual_without_adding_it():
    block = _blocks(torch.float32, "cpu")[0]
    x, temb = _inputs(torch.float32, "cpu")
    with torch.no_grad():
        eager = block(x.clone(), None, temb, None)
        deferred, (ff_output, c_gate_msa) = block(x.clone(), None, temb, None, defer_ffn_residual=True)
    torch.testing.assert_close(deferred + ff_output * c_gate_msa, eager, rtol=1e-5, atol=1e-5)
    assert not torch.allclose(deferred, eager, rtol=1e-3, atol=1e-3)


def test_fused_kernel_loop_matches_unfused(monkeypatch):
    if fan._FUSED_ADD_LN_MXFP8:
        dev = "xpu"
    else:
        dev = "cpu"
        monkeypatch.setattr(fan, "_KERNEL", ref_add_layer_norm_quant)
        monkeypatch.setattr(fan, "_FUSED_ADD_LN_MXFP8", True)
        monkeypatch.setattr(fan, "_ADD_LN_PROBED", False)
        monkeypatch.setattr(fan, "_PROBE_DEVICE", "cpu")
    x, temb = _inputs(torch.bfloat16, dev)
    with torch.no_grad():
        ref = _eager_loop(_blocks(torch.bfloat16, dev), x.clone(), temb)
        got = _deferred_loop(_blocks(torch.bfloat16, dev, quant_key=fan.kMxfp8Dynamic), x.clone(), temb)
    assert fan._FUSED_ADD_LN_MXFP8
    torch.testing.assert_close(got.float(), ref.float(), rtol=0.15, atol=0.15)


def test_mismatched_kernel_probe_falls_back_to_unfused_loop(monkeypatch):
    def out_of_place_kernel(x, y, gate, weight, bias, eps=1e-6):
        return ref_add_layer_norm_quant(x.clone(), y, gate, weight, bias, eps)

    monkeypatch.setattr(fan, "_KERNEL", out_of_place_kernel)
    monkeypatch.setattr(fan, "_FUSED_ADD_LN_MXFP8", True)
    monkeypatch.setattr(fan, "_ADD_LN_PROBED", False)
    monkeypatch.setattr(fan, "_PROBE_DEVICE", "cpu")
    x, temb = _inputs(torch.bfloat16, "cpu")
    with torch.no_grad():
        ref = _eager_loop(_blocks(torch.bfloat16, "cpu"), x.clone(), temb)
        got = _deferred_loop(_blocks(torch.bfloat16, "cpu", quant_key=fan.kMxfp8Dynamic), x.clone(), temb)
    assert not fan._FUSED_ADD_LN_MXFP8
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

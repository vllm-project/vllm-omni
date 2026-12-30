# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Wan2.2 S2V: the deferred FFN residual loop matches the eager block loop.

Real ``WanS2VTransformerBlock.forward`` code with small deterministic attention / FFN
stand-ins, several blocks, distinct per-segment gates, an audio injection after an
intermediate block (which updates ``x`` in place) and the final flush after the last block.
"""

from types import SimpleNamespace

import pytest
import torch
from diffusers.models.normalization import FP32LayerNorm
from torch import nn

import vllm_omni.diffusion.models.wan2_2.wan2_2_s2v_transformer as s2v
from tests.helpers.mxfp8_real_linear import ref_add_layer_norm_quant
from vllm_omni.diffusion.layers import fused_add_norm_quant as fan

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_DIM = 128
_TOKENS = 16
_BLOCKS = 4
_INJECTED = {1: 0}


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


class _SelfAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_qkv = _Linear(_DIM, _DIM)

    def forward(self, x, seq_lens, grid_sizes, freqs):
        return torch.tanh(self.to_qkv(x))


class _CrossAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = _Linear(_DIM, _DIM)

    def forward(self, x, context, context_lens):
        return 0.5 * torch.tanh(self.to_q(x))


class _FFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net_0 = SimpleNamespace(proj=_Linear(_DIM, 2 * _DIM))
        self.proj = self.net_0.proj
        self.out = _Linear(2 * _DIM, _DIM)

    def forward(self, x):
        return self.out(torch.nn.functional.gelu(self.proj(x), approximate="tanh"))


def _block() -> s2v.WanS2VTransformerBlock:
    block = object.__new__(s2v.WanS2VTransformerBlock)
    nn.Module.__init__(block)
    block.norm1 = FP32LayerNorm(_DIM, 1e-6, elementwise_affine=False)
    block.norm2 = FP32LayerNorm(_DIM, 1e-6, elementwise_affine=False)
    block.norm3 = FP32LayerNorm(_DIM, 1e-6, elementwise_affine=True)
    with torch.no_grad():
        block.norm3.weight.uniform_(0.5, 1.5)
        block.norm3.bias.uniform_(-0.2, 0.2)
    block.self_attn = _SelfAttn()
    block.cross_attn = _CrossAttn()
    block.ffn = _FFN()
    block.modulation = nn.Parameter(0.1 * torch.randn(1, 6, _DIM))
    return block


class _Model(nn.Module):
    """The pieces of WanS2VTransformer3DModel that ``_forward_blocks`` uses."""

    _forward_blocks = s2v.WanS2VTransformer3DModel._forward_blocks

    def __init__(self, injected_inputs: list):
        super().__init__()
        self.blocks = nn.ModuleList(_block() for _ in range(_BLOCKS))
        self.audio_injector = SimpleNamespace(injected_block_id=dict(_INJECTED))
        self.original_seq_len = _TOKENS - 3  # the injection only touches the noisy prefix, as in S2V
        self.injected_inputs = injected_inputs

    def after_transformer_block(self, block_idx, hidden_states):
        if block_idx in self.audio_injector.injected_block_id:
            self.injected_inputs.append(hidden_states.clone())
            prefix = hidden_states[:, : self.original_seq_len]
            prefix.add_(0.3 * torch.tanh(prefix))  # in place and input-dependent, as the audio injector
        return hidden_states


def _run(seg_boundary: int, defer: bool, dtype, device, quant_key=None):
    torch.manual_seed(0)
    injected: list = []
    model = _Model(injected).to(device=device, dtype=dtype)
    for block in model.blocks:
        for lin in (block.self_attn.to_qkv, block.cross_attn.to_q, block.ffn.proj):
            lin._input_quant_key = quant_key
    x = torch.randn(1, _TOKENS, _DIM, device=device, dtype=dtype)
    # Distinct modulation per segment: [B, 6, 2 segments, C].
    e = 0.2 * torch.randn(1, 6, 2, _DIM, device=device, dtype=dtype)
    kwargs = dict(e=[e, seg_boundary], seq_lens=None, grid_sizes=None, freqs=None, context=None, context_lens=None)
    with torch.no_grad():
        out = model._forward_blocks(x, kwargs, defer_ffn_residual=defer)
    return out, injected


@pytest.mark.parametrize("seg_boundary", [0, 5, _TOKENS], ids=["zero", "interior", "local-seq-len"])
def test_deferred_loop_matches_eager_loop(seg_boundary):
    eager, eager_injected = _run(seg_boundary, False, torch.float32, "cpu")
    deferred, deferred_injected = _run(seg_boundary, True, torch.float32, "cpu")
    assert len(eager_injected) == len(deferred_injected) == len(_INJECTED)
    for want, got in zip(eager_injected, deferred_injected):
        # The pending residual is added before the injection sees x, exactly once.
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    # ... and the last block's residual is flushed after the loop.
    torch.testing.assert_close(deferred, eager, rtol=1e-5, atol=1e-5)


def test_dropping_or_doubling_a_residual_is_detected():
    eager, _ = _run(5, False, torch.float32, "cpu")
    ref, _ = _run(5, True, torch.float32, "cpu")
    torch.manual_seed(0)
    # A loop that forgot the final flush differs from the eager loop by the last FFN residual.
    model = _Model([])
    x = torch.randn(1, _TOKENS, _DIM)
    e = 0.2 * torch.randn(1, 6, 2, _DIM)
    kwargs = dict(e=[e, 5], seq_lens=None, grid_sizes=None, freqs=None, context=None, context_lens=None)
    with torch.no_grad():
        pending = None
        for idx, block in enumerate(model.blocks):
            x, pending = block(x, ffn_residual=pending, defer_ffn_residual=True, **kwargs)
            x = model.after_transformer_block(idx, x)
    assert not torch.allclose(x, eager, rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(ref, eager, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("seg_boundary", [0, 5, _TOKENS], ids=["zero", "interior", "local-seq-len"])
def test_two_segment_kernel_path_matches_unfused(monkeypatch, seg_boundary):
    if fan._FUSED_ADD_LN_MXFP8:
        dev = "xpu"
    else:
        dev = "cpu"
        monkeypatch.setattr(fan, "_KERNEL", ref_add_layer_norm_quant)
        monkeypatch.setattr(fan, "_FUSED_ADD_LN_MXFP8", True)
        monkeypatch.setattr(fan, "_ADD_LN_PROBED", False)
        monkeypatch.setattr(fan, "_PROBE_DEVICE", "cpu")
    ref, ref_injected = _run(seg_boundary, False, torch.bfloat16, dev)
    got, got_injected = _run(seg_boundary, True, torch.bfloat16, dev, quant_key=fan.kMxfp8Dynamic)
    assert fan._FUSED_ADD_LN_MXFP8
    for want, have in zip(ref_injected, got_injected):
        torch.testing.assert_close(have.float(), want.float(), rtol=0.15, atol=0.15)
    torch.testing.assert_close(got.float(), ref.float(), rtol=0.15, atol=0.15)


def test_two_segment_mismatched_kernel_falls_back_to_unfused(monkeypatch):
    def out_of_place_kernel(x, y, gate, weight, bias, eps=1e-6):
        return ref_add_layer_norm_quant(x.clone(), y, gate, weight, bias, eps)

    monkeypatch.setattr(fan, "_KERNEL", out_of_place_kernel)
    monkeypatch.setattr(fan, "_FUSED_ADD_LN_MXFP8", True)
    monkeypatch.setattr(fan, "_ADD_LN_PROBED", False)
    monkeypatch.setattr(fan, "_PROBE_DEVICE", "cpu")
    ref, ref_injected = _run(5, False, torch.bfloat16, "cpu")
    got, got_injected = _run(5, True, torch.bfloat16, "cpu", quant_key=fan.kMxfp8Dynamic)
    assert not fan._FUSED_ADD_LN_MXFP8
    for want, have in zip(ref_injected, got_injected):
        torch.testing.assert_close(have, want, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for shared RotaryEmbedding dispatch in IndexTTS-2.5 S2Mel gpt_fast."""

from __future__ import annotations

import sys

import pytest
import torch
import torch.nn as nn

from vllm_omni.diffusion.layers.rope import RotaryEmbedding
from vllm_omni.model_executor.models.indextts2.s2mel.modules.gpt_fast import (
    model as gpt_fast_model,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _RecordingDiffusionAttention(nn.Module):
    """Minimal stand-in for DiffusionAttention that records rotated q/k and returns v."""

    def __init__(self, **_kwargs) -> None:
        super().__init__()
        self.recorded: list[tuple[torch.Tensor, torch.Tensor]] = []

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_metadata=None,
    ) -> torch.Tensor:
        del attn_metadata
        self.recorded.append((q.clone(), k.clone()))
        return v


def _use_native_rotary(module: nn.Module) -> None:
    for sub in module.modules():
        if isinstance(sub, RotaryEmbedding):
            sub._forward_method = sub.forward_native


def _make_attention(monkeypatch, *, is_cross_attention: bool = False) -> gpt_fast_model.Attention:
    monkeypatch.setattr(gpt_fast_model, "DiffusionAttention", _RecordingDiffusionAttention)
    monkeypatch.setattr(gpt_fast_model, "_use_full_dim_rope", lambda: False)
    cfg = gpt_fast_model.ModelArgs(
        block_size=64,
        n_layer=2,
        n_head=4,
        dim=64,
        head_dim=16,
        has_cross_attention=is_cross_attention,
        context_dim=64 if is_cross_attention else 0,
    )
    attn = gpt_fast_model.Attention(cfg, is_cross_attention=is_cross_attention)
    _use_native_rotary(attn)
    return attn


def test_rotary_emb_matches_legacy_apply_rotary_emb_fp32_exact(monkeypatch) -> None:
    """Shared RotaryEmbedding tuple path is bit-exact with legacy apply_rotary_emb in fp32."""
    attn = _make_attention(monkeypatch)
    torch.manual_seed(12251)

    bsz, seqlen = 2, 12
    x = torch.randn(bsz, seqlen, attn.dim, dtype=torch.float32)
    freqs_cis = gpt_fast_model.precompute_freqs_cis(seqlen, attn.head_dim, dtype=torch.float32)
    cos_sin = (freqs_cis[..., 0].contiguous(), freqs_cis[..., 1].contiguous())
    mask = torch.ones(bsz, 1, seqlen, seqlen, dtype=torch.bool)

    out_legacy = attn(x, freqs_cis, mask)
    q_legacy, k_legacy = attn.diff_attn.recorded[-1]

    out_shared = attn(x, cos_sin, mask)
    q_shared, k_shared = attn.diff_attn.recorded[-1]

    assert torch.equal(q_shared, q_legacy)
    assert torch.equal(k_shared, k_legacy)
    assert torch.equal(out_shared, out_legacy)


def test_cross_attention_context_freqs_tuple_matches_legacy(monkeypatch) -> None:
    """Cross-attention routes q and k through their respective (cos, sin) tuples."""
    attn = _make_attention(monkeypatch, is_cross_attention=True)
    torch.manual_seed(12252)

    bsz, q_len, ctx_len = 2, 10, 14
    x = torch.randn(bsz, q_len, attn.dim, dtype=torch.float32)
    ctx = torch.randn(bsz, ctx_len, attn.dim, dtype=torch.float32)
    q_freqs = gpt_fast_model.precompute_freqs_cis(q_len, attn.head_dim, dtype=torch.float32)
    k_freqs = gpt_fast_model.precompute_freqs_cis(ctx_len, attn.head_dim, dtype=torch.float32)
    q_cos_sin = (q_freqs[..., 0].contiguous(), q_freqs[..., 1].contiguous())
    k_cos_sin = (k_freqs[..., 0].contiguous(), k_freqs[..., 1].contiguous())
    mask = torch.ones(bsz, 1, q_len, ctx_len, dtype=torch.bool)

    attn(x, q_freqs, mask, context=ctx, context_freqs_cis=k_freqs)
    q_legacy, k_legacy = attn.diff_attn.recorded[-1]

    attn(x, q_cos_sin, mask, context=ctx, context_freqs_cis=k_cos_sin)
    q_shared, k_shared = attn.diff_attn.recorded[-1]

    assert torch.equal(q_shared, q_legacy)
    assert torch.equal(k_shared, k_legacy)

    attn(x, q_freqs, mask, context=ctx, context_freqs_cis=k_cos_sin)
    q_mixed_tk, k_mixed_tk = attn.diff_attn.recorded[-1]
    assert torch.equal(q_mixed_tk, q_legacy)
    assert torch.equal(k_mixed_tk, k_legacy)

    attn(x, q_cos_sin, mask, context=ctx, context_freqs_cis=k_freqs)
    q_mixed_kt, k_mixed_kt = attn.diff_attn.recorded[-1]
    assert torch.equal(q_mixed_kt, q_legacy)
    assert torch.equal(k_mixed_kt, k_legacy)


@pytest.mark.parametrize("act_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("freqs_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_mixed_dtype_cos_sin_preserves_activation_dtype(
    monkeypatch,
    act_dtype: torch.dtype,
    freqs_dtype: torch.dtype,
) -> None:
    """Call-site dtype cast prevents native fp32 promotion when freqs_cis and q/k dtypes differ."""
    attn = _make_attention(monkeypatch).to(dtype=act_dtype)
    torch.manual_seed(12253)

    bsz, seqlen = 2, 8
    x = torch.randn(bsz, seqlen, attn.dim, dtype=act_dtype)
    freqs_cis = gpt_fast_model.precompute_freqs_cis(seqlen, attn.head_dim, dtype=freqs_dtype)
    cos_sin = (freqs_cis[..., 0].contiguous(), freqs_cis[..., 1].contiguous())
    mask = torch.ones(bsz, 1, seqlen, seqlen, dtype=torch.bool)

    out_legacy = attn(x, freqs_cis, mask)
    out_shared = attn(x, cos_sin, mask)
    q_shared, k_shared = attn.diff_attn.recorded[-1]

    assert q_shared.dtype == act_dtype
    assert k_shared.dtype == act_dtype
    assert out_shared.dtype == act_dtype
    torch.testing.assert_close(out_shared, out_legacy, atol=2e-2, rtol=2e-2)


def test_transformer_hoists_contiguous_cos_sin_once_across_layers(monkeypatch) -> None:
    """Transformer.forward shares one contiguous (cos, sin) tuple across layers and refreshes on freqs_cis reset."""
    monkeypatch.setattr(gpt_fast_model, "DiffusionAttention", _RecordingDiffusionAttention)
    monkeypatch.setattr(gpt_fast_model, "_use_full_dim_rope", lambda: False)
    cfg = gpt_fast_model.ModelArgs(
        block_size=32,
        n_layer=3,
        n_head=4,
        dim=64,
        head_dim=16,
        uvit_skip_connection=True,
    )
    transformer = gpt_fast_model.Transformer(cfg)
    _use_native_rotary(transformer)
    transformer.setup_caches(max_batch_size=2, max_seq_length=16, use_kv_cache=False)

    assert not any("rotary_emb" in key for key in transformer.state_dict())

    seen_tuples: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer in transformer.layers:
        orig_forward = layer.attention.forward

        def _wrapped(x, freqs_cis, mask, *args, _orig=orig_forward, **kwargs):
            assert isinstance(freqs_cis, tuple) and len(freqs_cis) == 2
            assert freqs_cis[0].shape == (10, cfg.head_dim // 2)
            assert freqs_cis[0].is_contiguous() and freqs_cis[1].is_contiguous()
            seen_tuples.append(freqs_cis)
            return _orig(x, freqs_cis, mask, *args, **kwargs)

        monkeypatch.setattr(layer.attention, "forward", _wrapped)

    x = torch.randn(2, 10, cfg.dim)
    c = torch.randn(2, 1, cfg.dim)
    input_pos = torch.arange(10)
    mask = torch.ones(2, 1, 10, 10, dtype=torch.bool)

    out = transformer(x, c, input_pos, mask)
    assert out.shape == x.shape
    assert len(seen_tuples) == cfg.n_layer
    assert all(pair is seen_tuples[0] for pair in seen_tuples)

    replacement_freqs = torch.zeros_like(transformer.freqs_cis)
    transformer.freqs_cis = replacement_freqs
    seen_tuples.clear()
    transformer(x, c, input_pos, mask)
    assert torch.equal(seen_tuples[0][0], torch.zeros(10, cfg.head_dim // 2))
    assert torch.equal(seen_tuples[0][1], torch.zeros(10, cfg.head_dim // 2))


def test_npu_dispatch_invokes_interleaved_npu_rotary_mul_with_preexpanded_4d_table(monkeypatch) -> None:
    """On NPU, Transformer pre-expands 4D full-dim cos/sin once and dispatches forward_npu -> npu_rotary_mul."""
    calls: list[tuple[tuple[int, ...], tuple[int, ...], torch.dtype, torch.dtype, str]] = []

    def _fake_npu_rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mode: str = "half") -> torch.Tensor:
        assert cos.is_contiguous() and sin.is_contiguous()
        assert torch.equal(cos[..., ::2], cos[..., 1::2])
        assert torch.equal(sin[..., ::2], sin[..., 1::2])
        calls.append((tuple(x.shape), tuple(cos.shape), x.dtype, cos.dtype, mode))
        x1, x2 = x[..., ::2], x[..., 1::2]
        c_half, s_half = cos[..., ::2], sin[..., ::2]
        out = torch.stack([x1 * c_half - x2 * s_half, x2 * c_half + x1 * s_half], dim=-1)
        return out.flatten(-2)

    class _FakeTorchNpu:
        @staticmethod
        def npu_rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mode: str = "half") -> torch.Tensor:
            return _fake_npu_rotary_mul(x, cos, sin, mode)

    monkeypatch.setitem(sys.modules, "torch_npu", _FakeTorchNpu)
    monkeypatch.setattr(gpt_fast_model, "DiffusionAttention", _RecordingDiffusionAttention)
    monkeypatch.setattr(gpt_fast_model, "_use_full_dim_rope", lambda: True)

    cfg = gpt_fast_model.ModelArgs(
        block_size=32,
        n_layer=3,
        n_head=4,
        dim=64,
        head_dim=16,
        uvit_skip_connection=True,
    )
    transformer = gpt_fast_model.Transformer(cfg).to(dtype=torch.bfloat16)
    for layer in transformer.layers:
        assert layer.attention.rotary_emb.half_head_dim is False
        assert layer.attention.rotary_emb.is_neox_style is False
        monkeypatch.setattr(
            layer.attention.rotary_emb,
            "_forward_method",
            layer.attention.rotary_emb.forward_npu,
        )
    transformer.setup_caches(max_batch_size=2, max_seq_length=16, use_kv_cache=False)
    transformer.freqs_cis = gpt_fast_model.precompute_freqs_cis(cfg.block_size, cfg.head_dim, dtype=torch.float32)

    torch.manual_seed(12254)
    bsz, seqlen = 2, 12
    x = torch.randn(bsz, seqlen, cfg.dim, dtype=torch.bfloat16)
    c = torch.randn(bsz, 1, cfg.dim, dtype=torch.bfloat16)
    input_pos = torch.arange(seqlen)
    mask = torch.ones(bsz, 1, seqlen, seqlen, dtype=torch.bool)

    out_npu = transformer(x, c, input_pos, mask)

    assert len(calls) == 2 * cfg.n_layer
    for x_shape, cos_shape, x_dtype, cos_dtype, mode in calls:
        assert x_shape == (bsz, seqlen, cfg.n_head, cfg.head_dim)
        assert cos_shape == (1, seqlen, 1, cfg.head_dim)
        assert x_dtype == torch.bfloat16
        assert cos_dtype == torch.bfloat16
        assert mode == "interleave"

    q_npu, k_npu = transformer.layers[0].attention.diff_attn.recorded[-1]
    raw_freqs = transformer.freqs_cis[input_pos]
    layer0_attn = transformer.layers[0].attention
    x_norm = transformer.layers[0].attention_norm(x, c)
    layer0_attn(x_norm, raw_freqs, mask)
    q_legacy, k_legacy = layer0_attn.diff_attn.recorded[-1]

    assert out_npu.dtype == torch.bfloat16
    torch.testing.assert_close(q_npu, q_legacy, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_npu, k_legacy, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("full_dim_rope", [False, True])
def test_transformer_scalar_input_pos_produces_expected_shape(monkeypatch, full_dim_rope: bool) -> None:
    """0-D scalar input_pos is normalized to length 1 before slicing rotary tables."""
    monkeypatch.setattr(gpt_fast_model, "DiffusionAttention", _RecordingDiffusionAttention)
    monkeypatch.setattr(gpt_fast_model, "_use_full_dim_rope", lambda: full_dim_rope)

    cfg = gpt_fast_model.ModelArgs(block_size=32, n_layer=1, n_head=4, dim=64, head_dim=16)
    transformer = gpt_fast_model.Transformer(cfg).eval()
    transformer.setup_caches(max_batch_size=2, max_seq_length=16, use_kv_cache=False)

    cos, sin = transformer._slice_rope_cos_sin(torch.tensor(3))
    expected_shape = (1, 1, 1, cfg.head_dim) if full_dim_rope else (1, cfg.head_dim // 2)
    assert cos.shape == expected_shape
    assert sin.shape == expected_shape


@pytest.mark.parametrize("full_dim_rope", [False, True])
def test_transformer_torch_compile_fullgraph_dynamic(monkeypatch, full_dim_rope: bool) -> None:
    """Transformer.forward bypasses _forward_method and traces with zero graph breaks under torch.compile."""
    monkeypatch.setattr(gpt_fast_model, "DiffusionAttention", _RecordingDiffusionAttention)

    cfg = gpt_fast_model.ModelArgs(
        block_size=32,
        n_layer=3,
        n_head=4,
        dim=64,
        head_dim=16,
        uvit_skip_connection=True,
    )
    monkeypatch.setattr(gpt_fast_model, "_use_full_dim_rope", lambda: False)
    torch.manual_seed(12255)
    ref_transformer = gpt_fast_model.Transformer(cfg).eval()
    _use_native_rotary(ref_transformer)
    ref_transformer.setup_caches(max_batch_size=2, max_seq_length=16, use_kv_cache=False)

    monkeypatch.setattr(gpt_fast_model, "_use_full_dim_rope", lambda: full_dim_rope)
    torch.manual_seed(12255)
    transformer = gpt_fast_model.Transformer(cfg).eval()

    def _fail_if_eager_dispatch(*_args, **_kwargs) -> torch.Tensor:
        raise AssertionError("torch.compile must bypass RotaryEmbedding._forward_method")

    for sub in transformer.modules():
        if isinstance(sub, RotaryEmbedding):
            sub._forward_method = _fail_if_eager_dispatch
    transformer.setup_caches(max_batch_size=2, max_seq_length=16, use_kv_cache=False)

    compiled = torch.compile(transformer, backend="eager", fullgraph=True, dynamic=True)
    for seqlen in (8, 12):
        x = torch.randn(2, seqlen, cfg.dim)
        c = torch.randn(2, 1, cfg.dim)
        input_pos = torch.arange(seqlen)
        mask = torch.ones(2, 1, seqlen, seqlen, dtype=torch.bool)
        with torch.inference_mode():
            out_compiled = compiled(x, c, input_pos, mask)
            out_ref = ref_transformer(x, c, input_pos, mask)
        torch.testing.assert_close(out_compiled, out_ref)

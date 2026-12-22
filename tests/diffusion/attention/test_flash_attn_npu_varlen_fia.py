# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU-only unit tests for the opt-in NPU slice-first BNSD FIA varlen path."""

import sys
import types

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, QueryRange
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl


def _sdpa_bnsd_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_heads: int,
    num_key_value_heads: int,
    input_layout: str,
    scale: float,
    inner_precise: int,
) -> tuple[torch.Tensor]:
    assert input_layout == "BNSD"
    assert q.shape[1] == num_heads
    assert k.shape[1] == num_key_value_heads
    assert v.shape[1] == num_key_value_heads
    enable_gqa = num_heads != num_key_value_heads
    out = F.scaled_dot_product_attention(
        q.float(),
        k.float(),
        v.float(),
        scale=scale,
        enable_gqa=enable_gqa,
    ).to(q.dtype)
    return (out,)


def _make_impl(num_heads: int = 4, num_kv_heads: int = 4, head_dim: int = 32) -> FlashAttentionImpl:
    return FlashAttentionImpl(
        num_heads=num_heads,
        head_size=head_dim,
        softmax_scale=head_dim**-0.5,
        causal=False,
        num_kv_heads=num_kv_heads,
    )


def _install_fake_npu_modules(monkeypatch, fia_fn=None, varlen_calls=None):
    fake_torch_npu = types.ModuleType("torch_npu")
    if fia_fn is not None:
        fake_torch_npu.npu_fused_infer_attention_score = fia_fn
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)

    fake_mindiesd = types.ModuleType("mindiesd")

    def fake_attention_forward(*args, **kwargs):
        raise AssertionError("attention_forward should not be called in this test")

    def fake_attention_forward_varlen(q, k, v, cu_q, cu_k, softmax_scale=None):
        if varlen_calls is not None:
            varlen_calls.append((tuple(q.shape), tuple(k.shape), list(cu_q), list(cu_k), softmax_scale))
        return torch.full_like(q, 42.0)

    fake_mindiesd.attention_forward = fake_attention_forward
    fake_mindiesd.attention_forward_varlen = fake_attention_forward_varlen
    monkeypatch.setitem(sys.modules, "mindiesd", fake_mindiesd)


def _packed_meta(total: int, used: int | None = None) -> AttentionMetadata:
    if used is None or used == total:
        cu = torch.tensor([0, total], dtype=torch.int32)
        max_len = total
    else:
        cu = torch.tensor([0, used, total], dtype=torch.int32)
        max_len = used
    return AttentionMetadata(
        extra={
            "npu_attn_varlen": True,
            "cu_seqlens_q": cu,
            "cu_seqlens_k": cu,
            "max_seqlen_q": max_len,
            "max_seqlen_k": max_len,
        }
    )


def test_varlen_fia_bnsd_single_doc_matches_reference(monkeypatch):
    torch.manual_seed(0)
    seq_len, num_heads, head_dim = 16, 4, 32
    calls = []

    def fia_spy(q, k, v, **kwargs):
        calls.append((tuple(q.shape), tuple(k.shape), tuple(v.shape), q.is_contiguous(), kwargs))
        return _sdpa_bnsd_ref(q, k, v, **kwargs)

    monkeypatch.setenv("VLLM_OMNI_NPU_VARLEN_FIA_BNSD", "1")
    monkeypatch.setenv("VLLM_OMNI_NPU_VARLEN_FIA_MIN_SEQLEN", "16")
    monkeypatch.delenv("VLLM_OMNI_NPU_FIA_INNER_PRECISE", raising=False)
    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    _install_fake_npu_modules(monkeypatch, fia_fn=fia_spy)

    q = torch.randn(1, seq_len, num_heads, head_dim, dtype=torch.bfloat16)
    k = torch.randn(1, seq_len, num_heads, head_dim, dtype=torch.bfloat16)
    v = torch.randn(1, seq_len, num_heads, head_dim, dtype=torch.bfloat16)
    impl = _make_impl(num_heads=num_heads, num_kv_heads=num_heads, head_dim=head_dim)

    out = impl.forward_fa_npu(q, k, v, _packed_meta(seq_len))
    expected = _sdpa_bnsd_ref(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        num_heads=num_heads,
        num_key_value_heads=num_heads,
        input_layout="BNSD",
        scale=impl.softmax_scale,
        inner_precise=1,
    )[0].transpose(1, 2)

    assert len(calls) == 1
    assert calls[0][:4] == ((1, num_heads, seq_len, head_dim),) * 3 + (True,)
    assert calls[0][4]["inner_precise"] == 1
    assert calls[0][4]["input_layout"] == "BNSD"
    assert calls[0][4]["scale"] == pytest.approx(impl.softmax_scale)
    assert out.shape == (1, seq_len, num_heads, head_dim)
    assert out.is_contiguous()
    torch.testing.assert_close(out.float(), expected.float(), atol=0.0, rtol=0.0)


def test_varlen_fia_bnsd_multi_doc_slices_first_and_matches_gqa(monkeypatch):
    torch.manual_seed(1)
    total, used, num_heads, num_kv_heads, head_dim = 24, 18, 4, 2, 32
    calls = []

    def fia_spy(q, k, v, **kwargs):
        calls.append((tuple(q.shape), tuple(k.shape), q.is_contiguous(), kwargs["num_key_value_heads"]))
        return _sdpa_bnsd_ref(q, k, v, **kwargs)

    monkeypatch.setenv("VLLM_OMNI_NPU_VARLEN_FIA_BNSD", "1")
    monkeypatch.setenv("VLLM_OMNI_NPU_VARLEN_FIA_MIN_SEQLEN", "8")
    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    _install_fake_npu_modules(monkeypatch, fia_fn=fia_spy)

    q = torch.randn(1, total, num_heads, head_dim, dtype=torch.bfloat16)
    k = torch.randn(1, total, num_kv_heads, head_dim, dtype=torch.bfloat16)
    v = torch.randn(1, total, num_kv_heads, head_dim, dtype=torch.bfloat16)
    impl = _make_impl(num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim)

    out = impl.forward_fa_npu(q, k, v, _packed_meta(total, used))

    ref_docs = []
    for s, e in ((0, used), (used, total)):
        ref_docs.append(
            _sdpa_bnsd_ref(
                q[:, s:e].transpose(1, 2),
                k[:, s:e].transpose(1, 2),
                v[:, s:e].transpose(1, 2),
                num_heads=num_heads,
                num_key_value_heads=num_kv_heads,
                input_layout="BNSD",
                scale=impl.softmax_scale,
                inner_precise=1,
            )[0].transpose(1, 2)
        )
    expected = torch.cat(ref_docs, dim=1)

    assert calls == [
        ((1, num_heads, used, head_dim), (1, num_kv_heads, used, head_dim), True, num_kv_heads),
        ((1, num_heads, total - used, head_dim), (1, num_kv_heads, total - used, head_dim), True, num_kv_heads),
    ]
    torch.testing.assert_close(out.float(), expected.float(), atol=0.0, rtol=0.0)


def test_varlen_fia_bnsd_disabled_by_default_uses_varlen(monkeypatch):
    varlen_calls = []
    fia_calls = []

    monkeypatch.delenv("VLLM_OMNI_NPU_VARLEN_FIA_BNSD", raising=False)
    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    _install_fake_npu_modules(monkeypatch, fia_fn=lambda *a, **kw: fia_calls.append(a), varlen_calls=varlen_calls)

    seq_len = 4096
    q = torch.randn(1, seq_len, 2, 16, dtype=torch.bfloat16)
    impl = _make_impl(num_heads=2, num_kv_heads=2, head_dim=16)
    out = impl.forward_fa_npu(q, q, q, _packed_meta(seq_len))

    assert not fia_calls
    assert len(varlen_calls) == 1
    assert torch.all(out == 42.0)


def test_varlen_fia_bnsd_short_seq_and_mismatched_seq_fallback(monkeypatch):
    varlen_calls = []
    fia_calls = []

    monkeypatch.setenv("VLLM_OMNI_NPU_VARLEN_FIA_BNSD", "1")
    monkeypatch.setenv("VLLM_OMNI_NPU_VARLEN_FIA_MIN_SEQLEN", "1024")
    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    _install_fake_npu_modules(monkeypatch, fia_fn=lambda *a, **kw: fia_calls.append(a), varlen_calls=varlen_calls)

    impl = _make_impl(num_heads=2, num_kv_heads=2, head_dim=16)

    # Short sequence (< min_seqlen) falls back to attention_forward_varlen
    q_short = torch.randn(1, 32, 2, 16, dtype=torch.bfloat16)
    out_short = impl.forward_fa_npu(q_short, q_short, q_short, _packed_meta(32))
    assert not fia_calls
    assert len(varlen_calls) == 1
    assert torch.all(out_short == 42.0)

    # SP query shard (local Q != global K) falls back to attention_forward_varlen
    q_shard = torch.randn(1, 1024, 2, 16, dtype=torch.bfloat16)
    kv_full = torch.randn(1, 2048, 2, 16, dtype=torch.bfloat16)
    meta_sp = _packed_meta(2048, 1800)
    meta_sp.query_ranges = (QueryRange(local_start=0, local_end=1024, global_start=0),)
    out_sp = impl.forward_fa_npu(q_shard, kv_full, kv_full, meta_sp)
    assert not fia_calls
    assert len(varlen_calls) == 2
    assert torch.all(out_sp == 42.0)


def test_varlen_fia_bnsd_missing_op_fallback(monkeypatch):
    varlen_calls = []
    monkeypatch.setenv("VLLM_OMNI_NPU_VARLEN_FIA_BNSD", "1")
    monkeypatch.setenv("VLLM_OMNI_NPU_VARLEN_FIA_MIN_SEQLEN", "8")
    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    # torch_npu present, but missing npu_fused_infer_attention_score
    _install_fake_npu_modules(monkeypatch, fia_fn=None, varlen_calls=varlen_calls)

    q = torch.randn(1, 16, 2, 16, dtype=torch.bfloat16)
    impl = _make_impl(num_heads=2, num_kv_heads=2, head_dim=16)
    out = impl.forward_fa_npu(q, q, q, _packed_meta(16))

    assert len(varlen_calls) == 1
    assert torch.all(out == 42.0)


@pytest.mark.parametrize("raw_val,expected_val", [("0", 0), ("2", 2), ("99", 1), ("invalid", 1)])
def test_varlen_fia_bnsd_inner_precise_env(monkeypatch, raw_val, expected_val):
    seen = []

    def fia_spy(q, k, v, **kwargs):
        seen.append(kwargs["inner_precise"])
        return _sdpa_bnsd_ref(q, k, v, **kwargs)

    monkeypatch.setenv("VLLM_OMNI_NPU_VARLEN_FIA_BNSD", "1")
    monkeypatch.setenv("VLLM_OMNI_NPU_VARLEN_FIA_MIN_SEQLEN", "8")
    monkeypatch.setenv("VLLM_OMNI_NPU_FIA_INNER_PRECISE", raw_val)
    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    _install_fake_npu_modules(monkeypatch, fia_fn=fia_spy)

    q = torch.randn(1, 16, 2, 16, dtype=torch.bfloat16)
    impl = _make_impl(num_heads=2, num_kv_heads=2, head_dim=16)
    impl.forward_fa_npu(q, q, q, _packed_meta(16))

    assert seen == [expected_val]

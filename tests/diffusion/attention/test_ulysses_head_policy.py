# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Selection and fallback on supported diffusion layouts."""

from dataclasses import replace
from types import MethodType, SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.parallel.head_overlap.head_candidates import eligible

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_dense_video_eligibility():
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, VideoTokenLayout
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend

    owner = SimpleNamespace(causal=False, effective_attention=lambda: (None, FlashAttentionBackend, None))
    kernel = MethodType(lambda self: None, owner)
    grid = (9, 30, 52)
    rows = 14040
    layout = VideoTokenLayout(prefix_len=0, latent_grid=grid, used_len=rows)
    md = AttentionMetadata(video_layout=layout, extra={"vsa_dit_seq_shape": grid})
    assert eligible(kernel, md, rows)
    assert eligible(kernel, AttentionMetadata(), rows)
    assert not eligible(kernel, md, rows + 4)
    for unsupported in (
        replace(md, attn_mask=torch.ones(1, rows, dtype=torch.bool)),
        replace(md, extra={**md.extra, "kv_cache_dtype": "fp8"}),
        replace(md, extra={"vsa_dit_seq_shape": (9, 30, 51)}),
        replace(md, video_layout=replace(layout, prefix_len=1)),
        replace(md, video_layout=replace(layout, used_len=rows - 1)),
    ):
        assert not eligible(kernel, unsupported, rows)
    owner.causal = True
    assert not eligible(kernel, md, rows)
    owner.causal = False
    owner.effective_attention = lambda: (None, None, None)
    assert not eligible(kernel, md, rows)


def test_packed_padding_preserves_document_contract():
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend

    owner = SimpleNamespace(causal=False, effective_attention=lambda: (None, FlashAttentionBackend, None))
    kernel = MethodType(lambda self: None, owner)
    cu = torch.tensor([0, 239, 256], dtype=torch.int32)
    padding = PackedPaddingMetadata(239, 239, cu[:2], cu[:2])
    extra = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=239, max_seqlen_k=239)
    md = AttentionMetadata(packed_padding=padding, extra=extra)
    assert eligible(kernel, md, 256)
    assert eligible(kernel, replace(md, extra={**extra, "laser_input_scale": 8}), 256)
    assert eligible(kernel, replace(md, extra={**extra, "protected_kv_prefix": 0}), 256)
    for wrong in (
        replace(md, packed_padding=replace(padding, kv_length=238)),
        replace(md, packed_padding=replace(padding, cu_seqlens_q=cu[:2].clone())),
        replace(md, extra={**extra, "max_seqlen_q": 256}),
        replace(md, extra={**extra, "cu_seqlens_k": cu.to(torch.int64)}),
        replace(md, extra={**extra, "cu_seqlens_q": torch.tensor([0, 100, 239, 256], dtype=torch.int32)}),
        replace(md, extra={**extra, "minimax_h3_reference_kv_post_parallel": object()}),
        replace(md, extra={**extra, "gate_compress": torch.ones(1)}),
        replace(md, extra={**extra, "kv_cache_dtype": "fp8"}),
        replace(md, extra={**extra, "protected_kv_prefix": 1}),
        replace(md, extra={**extra, "protected_kv_prefix": False}),
        replace(md, extra={**extra, "protected_kv_prefix": torch.tensor(0)}),
        replace(md, attn_mask=torch.ones(1, 256, dtype=torch.bool)),
        replace(md, joint_key=torch.ones(1, 4, 2, 128)),
    ):
        assert not eligible(kernel, wrong, 256)


def test_joint_prefill_keeps_piecewise_semantics_in_eligibility():
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend

    owner = SimpleNamespace(causal=False, effective_attention=lambda: (None, FlashAttentionBackend, None))
    kernel = MethodType(lambda self: None, owner)
    joint = torch.ones(1, 3, 8, 16)
    md = AttentionMetadata(joint_query=joint, joint_key=joint, joint_value=joint, full_attn_spans=[[(0, 3), (3, 11)]])
    assert eligible(kernel, md, 8)
    assert eligible(kernel, replace(md, attn_mask=torch.ones(1, 1, 11, 11, dtype=torch.bool)), 8)
    for spans in ([[(0, 12)]], [[(0, 4), (3, 11)]], [[(-1, 3)]], [[(0, 3)], [(0, 3)]]):
        assert not eligible(kernel, replace(md, full_attn_spans=spans), 8)
    assert not eligible(kernel, replace(md, joint_query=None), 8)


class MetadataTensor:
    """Tensor-shaped metadata; any numerical/device operation fails the test."""

    def __init__(self, rows=1024, heads=32, pitch=None):
        self.shape = (1, rows, heads, 128)
        self.ndim, self.dtype, self.is_cuda = 4, torch.bfloat16, True
        self.device = torch.device("cuda", 0)
        self.pitch = pitch or heads * 128

    def stride(self, dim=None):
        strides = (self.shape[1] * self.pitch, self.pitch, 128, 1)
        return strides if dim is None else strides[dim]


def setup_static(monkeypatch):
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, {})
    layer = SimpleNamespace(
        _with_kv_cache_dtype=lambda md: md,
        softmax_scale=128**-0.5,
        borrow_ulysses_output=True,
        _run_local_attention=lambda *args: None,
    )
    strategy = SimpleNamespace(_sp_group=SimpleNamespace(ulysses_world_size=2, ulysses_rank=0), _ulysses_pg=None)
    monkeypatch.setattr(hp, "eligible", lambda *args: True)
    monkeypatch.setattr(hp.torch.cuda, "is_current_stream_capturing", lambda: False)
    prepared = []

    def prepare(key, widths, *args):
        prepared.append((key, widths))
        return SimpleNamespace(
            widths=widths, prefix=key[2][1][0][1] if key[2] else 0, query_prefix=0, run=lambda *args, **kwargs: widths
        )

    monkeypatch.setattr(hp, "prepare_plan", prepare)
    q = MetadataTensor()
    return hp, policy, layer, strategy, q, prepared, AttentionMetadata


def test_unsplit_uses_common_executor_and_reuses_plan(monkeypatch):
    hp, policy, layer, strategy, q, prepared, _ = setup_static(monkeypatch)
    assert policy.try_run(strategy, layer, q, q, q, None) == (16,)
    assert policy.try_run(strategy, layer, q, q, q, None) == (16,)
    assert len(prepared) == 1
    assert not hasattr(policy, "pending") and not hasattr(policy, "sample_group")
    monkeypatch.setattr(hp.torch.cuda, "is_current_stream_capturing", lambda: True)
    assert policy.try_run(strategy, layer, q, q, q, None) == (16,)


def test_actual_kv_and_stride_change_prepare_distinct_frozen_plans(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap.head_select import HeadPlan

    hp, policy, layer, strategy, q, prepared, Metadata = setup_static(monkeypatch)
    facts = []

    def choose(f):
        facts.append(f)
        return HeadPlan((4, 12) if f.prefix_rows < 100 else (8, 8), "synthetic")

    monkeypatch.setattr(policy, "choose", choose)
    for prefix in (64, 256, 64):
        md = Metadata(
            joint_query=MetadataTensor(0),
            joint_key=MetadataTensor(prefix),
            joint_value=MetadataTensor(prefix),
            joint_strategy="front",
        )
        policy.try_run(strategy, layer, q, q, q, md)
    assert [f.nkv for f in facts] == [2112, 2304]
    assert [parts for _, parts in prepared] == [(4, 12), (8, 8)]
    value = MetadataTensor(pitch=3 * 32 * 128)
    policy.try_run(strategy, layer, q, q, value, md)
    assert len(prepared) == 3


def test_unprepared_capture_is_rejected_without_collectives(monkeypatch):
    hp, policy, layer, strategy, q, prepared, _ = setup_static(monkeypatch)
    monkeypatch.setattr(hp.torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError, match="not prepared"):
        policy.try_run(strategy, layer, q, q, q, None)
    assert not prepared


def test_preparation_failure_is_cached_without_trials(monkeypatch):
    hp, policy, layer, strategy, q, _, _ = setup_static(monkeypatch)
    calls = []

    def failed(*args):
        calls.append(True)
        raise hp.PreparationError("agreed OOM")

    monkeypatch.setattr(hp, "prepare_plan", failed)
    assert policy.try_run(strategy, layer, q, q, q, None) is None
    assert policy.try_run(strategy, layer, q, q, q, None) is None
    assert len(calls) == 1


def test_capacity_retires_graphs_then_prepares_new_shape(monkeypatch):
    from vllm_omni.diffusion import graph

    hp, policy, layer, strategy, q, prepared, _ = setup_static(monkeypatch)
    events = []
    monkeypatch.setattr(hp, "_MAX_LAYOUTS", 1)
    monkeypatch.setattr(graph, "invalidate_denoise_graphs", lambda reason: events.append("denoise"))
    monkeypatch.setattr(hp.torch.accelerator, "synchronize", lambda: events.append("sync"))
    policy.invalidate_graphs = lambda: events.append("decode")
    policy.try_run(strategy, layer, q, q, q, None)
    q2 = MetadataTensor(2048)
    assert policy.try_run(strategy, layer, q2, q2, q2, None) == (16,)
    assert len(prepared) == 2 and len(policy.layouts) == 1
    assert events == ["denoise", "decode", "sync"]

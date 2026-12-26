# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.parallel import factory, ulysses
from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as pipeline
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3Attention

pytestmark = [pytest.mark.cpu, pytest.mark.core_model, pytest.mark.diffusion]


def _strategy(monkeypatch, degree, *, packed=False, **settings):
    group = SimpleNamespace(
        ulysses_group=object(), ulysses_world_size=degree, ring_world_size=settings.get("ring_degree", 1)
    )
    config = SimpleNamespace(parallel_config=SimpleNamespace(ulysses_degree=degree, **settings))
    monkeypatch.setattr(factory, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(factory, "get_forward_context", lambda: SimpleNamespace(omni_diffusion_config=config))
    monkeypatch.setattr(factory, "get_sequence_parallel_world_size", lambda: degree)
    monkeypatch.setattr(factory, "get_sp_group", lambda: group)
    monkeypatch.setattr(factory, "select_transport", lambda *args, **kwargs: "hccl")
    monkeypatch.setattr(factory.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(ulysses.envs, "VLLM_OMNI_PACKED_QKV", packed)
    return factory.build_parallel_attention_strategy(scatter_idx=2, gather_idx=1, use_sync=False)


@pytest.mark.parametrize(
    "settings",
    [{"ulysses_mode": "advanced_uaa"}, {"ring_degree": 2}, {"packed": True}],
)
def test_other_exchanges_keep_bsnd(monkeypatch, settings):
    assert _strategy(monkeypatch, 4, **settings).qkv_head_partitions == 1


def _attention(strategy):
    layer = MiniMaxH3Attention.__new__(MiniMaxH3Attention)
    torch.nn.Module.__init__(layer)
    layer.num_heads = layer.num_kv_heads = 56
    layer.attention = Mock(parallel_strategy=strategy, use_ring=False)
    layer.attention.attn_backend.get_name.return_value = "FLASH_ATTN"
    layer.attention.attn_backend.supports_packed_mask_free.return_value = False
    layer.attention.effective_attention.return_value = (None, layer.attention.attn_backend, None)
    layer.attention._effective_kv_cache_dtype.return_value = None
    return layer


@pytest.mark.parametrize("case", ["dense", "old_sdk", "quant", "fp16", "schedule", "sparse", "kv_quant", "uneven"])
def test_only_dense_main_dit_opts_in(monkeypatch, case):
    layer = _attention(_strategy(monkeypatch, 4))
    refiner = _attention(layer.attention.parallel_strategy)
    if case == "sparse":
        layer.attention.attn_backend.get_name.return_value = "SLA_ATTN"
    if case == "kv_quant":
        layer.attention._effective_kv_cache_dtype.return_value = "fp8"
    if case == "uneven":
        layer.num_kv_heads = 7
    model = pipeline.MiniMaxH3Pipeline.__new__(pipeline.MiniMaxH3Pipeline)
    torch.nn.Module.__init__(model)
    model.transformer = SimpleNamespace(
        blocks=[SimpleNamespace(attn=layer)], token_refiner=SimpleNamespace(blocks=[SimpleNamespace(attn=refiner)])
    )
    config = SimpleNamespace(
        dtype=torch.float16 if case == "fp16" else torch.bfloat16,
        diffusion_attention_schedule=object() if case == "schedule" else None,
    )
    monkeypatch.setattr(fused, "supports_eagle_head_partitions", lambda: case != "old_sdk")
    model._configure_enrc_partitions(config, object() if case == "quant" else None)
    assert layer.enrc_partitions == (4 if case == "dense" else 1)
    assert refiner.enrc_partitions == 1
    layer.attention._get_active_parallel_strategy.assert_not_called()


@pytest.mark.parametrize("degree", [4, 8])
def test_grouped_qkv_bypass_packing_and_preserve_rank_order(monkeypatch, degree):
    strategy = _strategy(monkeypatch, degree)
    layer = _attention(strategy)
    layer.configure_enrc_partitions()
    tokens, heads, dim = 5, 56, 8
    rows = tokens * degree
    per_rank = heads // degree
    dense = torch.arange(3 * rows * heads * dim).view(3, degree, tokens, heads, dim)
    rank = 2
    sends = [x[rank].view(tokens, degree, per_rank, dim).transpose(0, 1).contiguous() for x in dense]
    expected = dense.flatten(1, 2)[:, :, rank * per_rank : (rank + 1) * per_rank]
    layer.head_dim = dim
    layer.vdn = None
    layer.q_norm = layer.k_norm = SimpleNamespace(weight=torch.ones(dim), variance_epsilon=1e-5)
    layer.qkv_proj = Mock(return_value=(torch.cat(tuple(dense[:, rank]), dim=1).flatten(1), None))

    def split(qkv, q_weight, k_weight, rope_table, eps, *, num_heads, num_kv_heads, head_dim, num_head_partitions=1):
        assert (num_heads, num_kv_heads, head_dim) == (heads, heads, dim)
        assert num_head_partitions == degree
        return (*sends, None, None)

    monkeypatch.setattr(blocks, "fused_qkv_split_norm_rope", split)
    q, k, v, _, _ = layer._project_qkv(torch.empty(tokens, heads * dim), torch.ones(tokens, dim))
    layer.attention._get_active_parallel_strategy.assert_not_called()
    pending = iter(zip(sends, expected, strict=True))

    def exchange(output, send, *, group):
        original, receive = next(pending)
        assert group is strategy._ulysses_pg
        assert send.data_ptr() == original.data_ptr()
        output.copy_(receive.reshape_as(output))

    def attend(q, k, v, metadata):
        assert metadata.extra["qkv_head_partitions"] == degree
        *qkv, metadata, ctx = strategy.pre_attention(q, k, v, metadata)
        assert not ctx.use_packed_qkv and "qkv_head_partitions" not in metadata.extra
        for received, reference in zip(qkv, expected, strict=True):
            assert received.is_contiguous()
            assert torch.equal(received, reference.unsqueeze(0))
        return qkv[0]

    layer.attention.side_effect = attend
    monkeypatch.setattr(ulysses.dist, "all_to_all_single", exchange)
    monkeypatch.setattr(ulysses.SeqAllToAll4D, "apply", Mock(side_effect=AssertionError("unexpected repack")))
    output = layer._run_packed_attention(
        q, k, v, cu_seqlens=torch.tensor([0, rows]), max_seqlen=rows, packed_total=rows
    )
    assert torch.equal(output, expected[0])
    assert next(pending, None) is None


@pytest.mark.parametrize(("degree", "chunks", "expected"), [(4, 2, 8), (8, 2, 1), (4, 1, 4)])
def test_overlap_uses_one_group_per_chunk_and_rank(monkeypatch, degree, chunks, expected):
    layer = _attention(_strategy(monkeypatch, degree, ulysses_overlap_chunks=chunks))
    layer.configure_enrc_partitions()
    assert layer.enrc_partitions == expected


def test_chunked_qkv_standard_exchange_preserves_original_rank_order(monkeypatch):
    strategy = _strategy(monkeypatch, 4, ulysses_overlap_chunks=2)
    dense = torch.arange(3 * 4 * 5 * 56 * 8).view(3, 4, 5, 56, 8)
    rank = 2
    sends = [x[rank].view(5, 8, 7, 8).transpose(0, 1).contiguous() for x in dense]
    tensors = iter(dense)

    def exchange(output, send, *, group):
        x = next(tensors)
        assert send.is_contiguous()
        assert torch.equal(send, x[rank].view(5, 4, 14, 8).transpose(0, 1))
        output.copy_(x[:, :, 28:42])

    monkeypatch.setattr(ulysses.dist, "all_to_all_single", exchange)
    metadata = AttentionMetadata(extra={"qkv_head_partitions": 8})
    *received, _, _ = strategy.pre_attention(*sends, metadata)
    for x, original in zip(received, dense, strict=True):
        assert torch.equal(x, original[:, :, 28:42].reshape(1, 20, 14, 8))


def test_wrong_partition_count_rejected_before_collective(monkeypatch):
    strategy = _strategy(monkeypatch, 4)
    x = torch.empty(8, 5, 7, 128)
    metadata = AttentionMetadata(extra={"qkv_head_partitions": 8})
    with pytest.raises(ValueError, match="destination rank"):
        strategy.pre_attention(x, x, x, metadata)

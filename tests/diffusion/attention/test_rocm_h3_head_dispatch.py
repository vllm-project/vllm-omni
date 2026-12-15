# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNAttentionImpl
from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3 import head_overlap
from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3Attention
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _allow_rocm_head_overlap
from vllm_omni.diffusion.models.taomate_h3.attention import TaoMateH3StreamingAttention

pytestmark = [pytest.mark.cpu, pytest.mark.core_model, pytest.mark.diffusion]

# Overlap is opt-in until a four-GPU end-to-end comparison qualifies it.
_OPT_IN = {"rocm_h3_head_overlap": True}


def _config(parallel: DiffusionParallelConfig, extra: dict[str, bool] | None = None) -> OmniDiffusionConfig:
    config = object.__new__(OmniDiffusionConfig)
    config.parallel_config = parallel
    config.additional_config = {} if extra is None else extra
    return config


@pytest.mark.parametrize(
    ("hip", "degrees", "extra", "expected"),
    [
        ("rocm", (4, 1, 1), {}, False),
        ("rocm", (4, 1, 1), {"rocm_h3_head_overlap": False}, False),
        ("rocm", (4, 1, 1), _OPT_IN, True),
        ("rocm", (1, 1, 1), _OPT_IN, False),
        ("rocm", (2, 1, 1), _OPT_IN, False),
        ("rocm", (4, 2, 1), _OPT_IN, False),
        ("rocm", (4, 1, 2), _OPT_IN, False),
        (None, (4, 1, 1), _OPT_IN, False),
    ],
)
def test_auto_selection_depends_on_backend_and_topology(monkeypatch, hip, degrees, extra, expected):
    monkeypatch.setattr(torch.version, "hip", hip)
    usp, ring, gather = degrees
    parallel = DiffusionParallelConfig(ulysses_degree=usp, ring_degree=ring, allgather_degree=gather)
    assert _allow_rocm_head_overlap(_config(parallel, extra)) is expected


@pytest.mark.parametrize(
    ("backend", "chunks", "expected"), [("nccl", 0, True), ("copy_engine", 0, False), ("auto", 2, False)]
)
def test_overlap_respects_explicit_transport_and_chunking(monkeypatch, backend, chunks, expected):
    monkeypatch.setattr(torch.version, "hip", "rocm")
    parallel = DiffusionParallelConfig(ulysses_degree=4, ulysses_a2a_backend=backend, ulysses_overlap_chunks=chunks)
    assert _allow_rocm_head_overlap(_config(parallel, _OPT_IN)) is expected


@pytest.mark.parametrize("attention_cls", [MiniMaxH3Attention, TaoMateH3StreamingAttention])
def test_constructor_excludes_streaming_attention_from_automatic_overlap(monkeypatch, attention_cls):
    class SelectionCompleteError(Exception):
        pass

    def stop_before_weights(**kwargs):
        raise SelectionCompleteError

    monkeypatch.setattr(torch.version, "hip", "rocm")
    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(h3.MiniMaxH3DiTModel, "_validate_tp_config", staticmethod(stop_before_weights))
    config = _config(DiffusionParallelConfig(ulysses_degree=4, data_parallel_size=1), _OPT_IN)
    config.tf_model_config = {}
    model = object.__new__(h3.MiniMaxH3DiTModel)
    with pytest.raises(SelectionCompleteError):
        h3.MiniMaxH3DiTModel.__init__(model, config, attention_cls=attention_cls)
    assert model._rocm_head_overlap is (attention_cls is MiniMaxH3Attention)


@pytest.fixture
def collective(monkeypatch):
    group = object()
    strategy = UlyssesParallelAttention(
        SimpleNamespace(ulysses_group=group), scatter_idx=2, gather_idx=1, use_sync=False
    )
    impl = object.__new__(head_overlap.FlashAttentionImpl)
    impl._kernel_variant = "aiter"
    impl.causal = impl.is_cross_attn = impl.fa_deterministic = False
    impl.softmax_scale = 128**-0.5
    layer = SimpleNamespace(
        effective_attention=lambda: (impl, None, None),
        _get_active_parallel_strategy=lambda: strategy,
        _effective_kv_cache_dtype=lambda: None,
    )
    owner = SimpleNamespace(
        attention=layer, num_heads=56, num_kv_heads=56, head_dim=128, to_gate_compress=None, vsa_sparsity=None, vdn=None
    )
    blocks = [SimpleNamespace(attn=owner)]
    monkeypatch.setattr(head_overlap, "get_sp_group", lambda: SimpleNamespace(ulysses_group=group))
    monkeypatch.setattr(head_overlap.dist, "get_world_size", lambda _: 4)
    monkeypatch.setattr(head_overlap, "get_ulysses_mode", lambda *, default: "strict")
    monkeypatch.setattr(head_overlap, "prepare_head_fmha", lambda device: object())
    monkeypatch.setattr(head_overlap, "has_native_transport", lambda: True)
    monkeypatch.setattr(torch.cpu, "is_current_stream_capturing", lambda: False, raising=False)

    def prepare(*, bounds=(0, 37749, 37760), cut=37749, peer_cut=37749, expected_vote=37749, grad=False):
        votes = []

        def all_reduce(vote, *, op, group):
            assert op == head_overlap.dist.ReduceOp.MIN and group is strategy._ulysses_pg
            votes.append(vote.tolist())
            # These two entries are the MIN of the other three ranks. A rank
            # that cannot participate sets the first entry to zero.
            vote.copy_(torch.minimum(vote, vote.new_tensor([peer_cut, -max(peer_cut, 0)])))

        monkeypatch.setattr(head_overlap.dist, "all_reduce", all_reduce)
        hidden = torch.empty((9440, 1), dtype=torch.bfloat16)
        with torch.set_grad_enabled(grad):
            accepted = head_overlap.prepare_overlap(blocks, hidden, torch.tensor(bounds, dtype=torch.int32), cut)
        assert votes == [[expected_vote, -max(expected_vote, 0)]]
        return accepted

    return SimpleNamespace(prepare=prepare, layer=layer, strategy=strategy, impl=impl, blocks=blocks)


@pytest.mark.parametrize(("peer_cut", "accepted"), [(37749, True), (0, False), (37746, False), (37757, False)])
def test_all_four_ranks_must_agree_on_the_same_cut(collective, peer_cut, accepted):
    assert collective.prepare(peer_cut=peer_cut) is accepted


@pytest.mark.parametrize(
    ("bounds", "cut"), [((1, 37749, 37760), 37749), ((0, 37750, 37760), 37749), ((0, 37752, 37760), 37752)]
)
def test_unqualified_packed_bounds_veto_the_exchange(collective, bounds, cut):
    assert not collective.prepare(bounds=bounds, cut=cut, expected_vote=0)


def test_gradients_veto_the_exchange_even_with_detached_hidden(collective):
    assert not collective.prepare(grad=True, expected_vote=0)


def test_missing_native_fmha_disables_future_probes_on_all_ranks(collective, monkeypatch):
    monkeypatch.setattr(head_overlap, "prepare_head_fmha", lambda device: None)
    assert collective.prepare(expected_vote=-1) is None


def test_missing_native_transport_disables_future_probes_on_all_ranks(collective, monkeypatch):
    monkeypatch.setattr(head_overlap, "has_native_transport", lambda: False)
    assert collective.prepare(expected_vote=-1) is None


def test_remote_missing_kernel_disables_future_probes_on_local_rank(collective):
    assert collective.prepare(peer_cut=-1) is None


def test_only_strict_ulysses_can_use_split_head_packets(collective, monkeypatch):
    monkeypatch.setattr(head_overlap, "get_ulysses_mode", lambda *, default: "advanced_uaa")
    assert not collective.prepare(expected_vote=0)


def test_sync_ulysses_vetoes_the_exchange(collective):
    collective.strategy._use_sync = True
    assert not collective.prepare(expected_vote=0)


def test_resolved_copy_engine_vetoes_the_exchange(collective):
    collective.strategy._ulysses_a2a_permute = True
    assert not collective.prepare(expected_vote=0)


def test_other_flash_kernel_vetoes_the_exchange(collective):
    collective.impl._kernel_variant = "fa4"
    assert not collective.prepare(expected_vote=0)


def test_scheduled_vdn_implementation_keeps_its_window_attention(collective):
    vdn = object.__new__(VDNAttentionImpl)
    collective.layer.effective_attention = lambda: (vdn, None, None)
    assert not collective.prepare(expected_vote=0)


def test_kv_quantized_attention_keeps_the_configured_backend(collective):
    collective.layer._effective_kv_cache_dtype = lambda: "fp8"
    assert not collective.prepare(expected_vote=0)


def test_cached_block_wrapper_keeps_its_own_forward(collective):
    collective.blocks[:] = [SimpleNamespace(transformer_blocks=list(collective.blocks))]
    assert not collective.prepare(expected_vote=0)

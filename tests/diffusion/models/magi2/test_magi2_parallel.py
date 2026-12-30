# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 sharding, partial KV blocks and request-scoped metadata on CPU."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.diffusion.models.magi2.test_magi2_model import _initialize, _inputs, _tiny_config
from vllm_omni.diffusion.models.magi2 import attention_parallel, modeling
from vllm_omni.diffusion.models.magi2.attention_parallel import (
    BaseParallel,
    _checked_overlap,
    agree_enabled,
    distributed_attention,
    validate_parallel,
)
from vllm_omni.diffusion.models.magi2.configuration import MAGI2_CONFIG
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


def _config(tp=1, ulysses=1, ring=1, ag=1, mode="strict", backend="auto", chunks=0):
    return SimpleNamespace(
        tensor_parallel_size=tp,
        sequence_parallel_size=ulysses * ring * ag,
        ulysses_degree=ulysses,
        ring_degree=ring,
        allgather_degree=ag,
        ulysses_mode=mode,
        ulysses_a2a_backend=backend,
        ulysses_overlap_chunks=chunks,
    )


@pytest.mark.parametrize(
    "parallel",
    [
        _config(tp=8),
        _config(tp=2, ulysses=4),
        _config(ulysses=3, mode="advanced_uaa"),
        _config(ulysses=16, mode="advanced_uaa"),
        _config(ulysses=8, backend="copy_engine", chunks=4),
        _config(ulysses=4, ring=2),
        _config(ulysses=2, ag=4),
    ],
)
def test_base_parallel_degrees(parallel):
    assert validate_parallel(parallel, MAGI2_CONFIG) == parallel.sequence_parallel_size


@pytest.mark.parametrize(
    ("parallel", "match"),
    [
        (_config(tp=4, ulysses=4), "key / value heads"),
        (_config(ring=2, ag=2), "Ring and AllGather-KV"),
        (_config(ulysses=4, backend="copy_engine", mode="advanced_uaa"), "strict"),
        (_config(ulysses=4, ag=2, chunks=2), "pure Ulysses"),
        (_config(ulysses=8, chunks=3), "dividing local query"),
    ],
)
def test_base_parallel_invalid_combinations(parallel, match):
    with pytest.raises(ValueError, match=match):
        validate_parallel(parallel, MAGI2_CONFIG)


@pytest.fixture
def transport_selector(monkeypatch):
    from vllm_omni.diffusion.distributed import ulysses_transport

    monkeypatch.setattr(attention_parallel.current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(attention_parallel, "get_magi2_tp_group", lambda: Magi2ParallelGroup(None, 1, 0))
    monkeypatch.setattr(attention_parallel, "_copy_engine_ready", lambda: True)
    selector = Mock(return_value="copy_engine")
    monkeypatch.setattr(ulysses_transport, "select_transport", selector)
    return selector


@pytest.mark.parametrize(
    ("degree", "backend", "chunks", "selected"),
    [
        (4, "auto", 0, "copy_engine"),
        (8, "copy_engine", 0, "copy_engine"),
        (8, "auto", 0, "nccl"),
        (4, "nccl", 0, "nccl"),
        (8, "auto", 2, "copy_engine"),
    ],
)
def test_ulysses_transport(transport_selector, degree, backend, chunks, selected):
    transport_selector.return_value = selected
    group = Magi2ParallelGroup(object(), degree, 0)
    cfg = _config(ulysses=degree, backend=backend, chunks=chunks)
    layout = BaseParallel.resolve(group, cfg)
    assert layout.copy_engine == (selected == "copy_engine")
    assert layout.overlap == chunks
    if backend == "nccl":
        transport_selector.assert_not_called()
    else:
        transport_selector.assert_called_once_with(
            "copy_engine" if chunks else backend, group.group, degree, cuda_graphs=False, strict_pure=True
        )


@pytest.mark.parametrize(("degree", "rank"), [(4, 0), (4, 2), (4, 3), (8, 0), (8, 4), (8, 7)])
def test_copy_engine_preserves_padding_and_sink_ownership(monkeypatch, degree, rank):
    from vllm_omni.diffusion.distributed import a2a_permute as ce

    gen = torch.Generator().manual_seed(90)
    valid = 9
    rows = (valid + degree - 1) // degree
    q, k, v = [torch.randn(rows * degree, h, 128, generator=gen).bfloat16() for h in (64, 8, 8)]
    sinks = torch.randn(64, generator=gen)
    meta = SimpleNamespace(extra={"magi2_valid": valid, "magi2_sinks": sinks})
    owner = Magi2ParallelGroup(SimpleNamespace(group_name="test"), degree, rank)
    layout = BaseParallel(owner, owner, copy_engine=True)
    local = slice(rank * rows, (rank + 1) * rows)
    heads = slice(rank * 64 // degree, (rank + 1) * 64 // degree)
    kv = slice(rank * 8 // degree, (rank + 1) * 8 // degree)
    expected = modeling.attention_with_sinks(q[:, heads], k[:, kv], v[:, kv], sinks[heads], valid)

    def forward(query, key, value, name, size, zero_copy):
        assert name == "test" and size == degree and zero_copy
        for source, full in zip((query, key, value), (q, k, v), strict=True):
            assert torch.equal(source[0], full[local])
        return q[None, :, heads], k[None, :, kv], v[None, :, kv]

    reverse = Mock(side_effect=lambda result, name, size: result)
    monkeypatch.setattr(ce, "ulysses_qkv_fwd_group", forward)
    monkeypatch.setattr(ce, "ulysses_o_rev", reverse)
    kernel = modeling.Magi2AttentionKernel(layout)
    out = kernel(q[local], k[local], v[local], meta)
    reverse.assert_called_once()
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    assert not out[valid:].count_nonzero()


@pytest.mark.parametrize("reason", ["advanced_uaa", "cpu", "tensor_parallel"])
def test_auto_transport_respects_other_layouts(monkeypatch, transport_selector, reason):
    tp = 2 if reason == "tensor_parallel" else 1
    monkeypatch.setattr(attention_parallel, "get_magi2_tp_group", lambda: Magi2ParallelGroup(None, tp, 0))
    monkeypatch.setattr(attention_parallel.current_omni_platform, "is_cuda", lambda: reason != "cpu")
    cfg = _config(ulysses=4, tp=tp, mode="advanced_uaa" if reason == "advanced_uaa" else "strict")
    layout = BaseParallel.resolve(Magi2ParallelGroup(object(), 4, 0), cfg)
    transport_selector.assert_not_called()
    assert not layout.copy_engine


@pytest.mark.parametrize("data_parallel", [False, True])
def test_standalone_hsdp_uses_single_rank_layout(data_parallel):
    parallel = _config()
    parallel.use_hsdp = True
    parallel.hsdp_data_parallel = data_parallel
    parallel.hsdp_shard_size = 4
    parallel.hsdp_replicate_size = 2
    with patch.object(dist, "is_initialized", return_value=True), patch.object(dist, "get_world_size", return_value=8):
        assert validate_parallel(parallel, MAGI2_CONFIG) == 1
        parallel.hsdp_replicate_size = 1
        with pytest.raises(ValueError, match="HSDP shards"):
            validate_parallel(parallel, MAGI2_CONFIG)


@torch.no_grad()
def test_cached_layout_is_request_local():
    model = modeling.Magi2Transformer(_tiny_config()).eval()
    _initialize(model)
    first, other = _inputs(padding=3), _inputs(padding=7)
    prepared = model.prepare_metadata(first[2], first[3], first[5], video_rows=20)
    expected = model(*first)
    model(*other)
    actual = model(*first, packed_metadata=prepared)
    assert prepared[0].video_rows == 20
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _groups(rank: int, ranks: tuple[tuple[int, ...], ...]) -> Magi2ParallelGroup:
    for members in ranks:
        group = dist.new_group(list(members), backend="gloo")
        if rank in members:
            local = Magi2ParallelGroup(group, len(members), members.index(rank))
    return local


def _check_attention(rank: int, layout: BaseParallel, *, valid: int, kv_heads: int) -> None:
    generator = torch.Generator().manual_seed(191)
    q, k, v = [torch.randn(20, h, 8, generator=generator) for h in (kv_heads * 4, kv_heads, kv_heads)]
    sinks = torch.randn(q.shape[1], generator=generator)
    logits = torch.einsum("qhd,khd->qhk", q, k[:valid].repeat_interleave(4, dim=1)) / 8**0.5
    weights = torch.cat((logits, sinks[None, :, None].expand(20, -1, -1)), dim=-1).softmax(-1)
    expected = torch.einsum("qhk,khd->qhd", weights[..., :-1], v[:valid].repeat_interleave(4, dim=1))
    expected[valid:] = 0
    rows = slice(rank * 5, rank * 5 + 5)
    actual = distributed_attention(
        q[rows], k[rows], v[rows], sinks, valid, layout, modeling.attention_with_sinks, modeling._attention_block
    )
    torch.testing.assert_close(actual, expected[rows], rtol=1e-5, atol=2e-6)


@torch.no_grad()
def _check_model(layout: BaseParallel, state: dict[str, torch.Tensor], expected: torch.Tensor) -> None:
    with patch.object(BaseParallel, "resolve", return_value=layout):
        model = modeling.Magi2Transformer(_tiny_config()).eval()
    assert model.load_weights(state.items()) == set(state)
    attn = model.layers[0].attention
    assert (
        attn.linear_qkv.weight.numel() * layout.tp.world_size
        == state["block.layers.0.attention.linear_qkv.weight"].numel()
    )
    moe = model.layers[1].mlp.moe_mlp
    assert moe.W_down.shape[0] == 6
    assert torch.equal(moe.W_down, state["block.layers.1.mlp.moe_mlp.W_down"][slice(*moe.checkpoint_rows("W_down"))])
    actual = model(*_inputs(padding=7))
    assert torch.isfinite(actual).all()
    rel = ((actual - expected).norm() / expected.norm()).item()
    assert rel < 0.03, rel
    if layout.tp.world_size > 1:
        name = "block.layers.0.attention.linear_qkv.weight"
        with pytest.raises(ValueError, match="global projection"):
            model.load_weights([(name, torch.empty_like(attn.linear_qkv.weight))])
        copies = [torch.empty_like(actual) for _ in range(layout.tp.world_size)]
        dist.all_gather(copies, actual, group=layout.tp.group)
        assert all(torch.equal(actual, value) for value in copies)


@torch.no_grad()
def _check_uaa_model(world: Magi2ParallelGroup):
    config = _tiny_config()
    config = replace(config, num_heads_q=6, num_heads_kv=3, moe=replace(config.moe, num_heads=3))
    oracle = modeling.Magi2Transformer(config).eval()
    _initialize(oracle)
    with patch.object(BaseParallel, "resolve", return_value=BaseParallel(world, world, advanced=True)):
        model = modeling.Magi2Transformer(config).eval()
    state = oracle.state_dict()
    assert model.load_weights(state.items()) == set(state)
    if world.rank == 3:
        assert model.layers[1].mlp.moe_mlp.W_down.count_nonzero() == 0
    args = _inputs(padding=7)
    torch.testing.assert_close(model(*args), oracle(*args), atol=2e-5, rtol=2e-4)


def _check_overlap_verdict(rank: int):
    for veto in (True, False):
        key = ("test", veto)
        plain = Mock(return_value=torch.ones(3))
        overlap = Mock(return_value=torch.zeros(3) if veto and rank == 3 else torch.ones(3))
        for _ in range(2):
            result = _checked_overlap(dist.group.WORLD, key, plain, overlap)
            torch.testing.assert_close(result, torch.ones(3))
        assert plain.call_count == (2 if veto else 1)
        assert overlap.call_count == (1 if veto else 2)


def _distributed_worker(rank: int, rendezvous: str):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4)
    try:
        _check_overlap_verdict(rank)
        world = Magi2ParallelGroup(dist.group.WORLD, 4, rank)
        with torch.inference_mode():
            assert agree_enabled(world, True)
            assert not agree_enabled(world, rank != 3)
        local = Magi2ParallelGroup(None, 1, 0)
        contiguous = _groups(rank, ((0, 1), (2, 3)))
        strided = _groups(rank, ((0, 2), (1, 3)))
        for ring in (False, True):
            for u, outer in ((contiguous, strided), (local, world)):
                layout = BaseParallel(world, u, outer=outer, ring=ring)
                for valid in (6, 17, 20):
                    _check_attention(rank, layout, valid=valid, kv_heads=4)
        _check_attention(rank, BaseParallel(world, world, advanced=True), valid=17, kv_heads=3)
        with patch.object(modeling, "get_magi2_ulysses_group", return_value=local):
            _check_uaa_model(world)
            with torch.no_grad():
                oracle = modeling.Magi2Transformer(_tiny_config()).eval()
                _initialize(oracle)
                expected = oracle(*_inputs(padding=7))
            for layout in (
                BaseParallel(local, local, tp=world),
                BaseParallel(strided, strided, tp=contiguous),
                BaseParallel(world, contiguous, outer=strided, ring=False),
                BaseParallel(world, contiguous, outer=strided, ring=True),
            ):
                _check_model(layout, oracle.state_dict(), expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_magi2_tp_sp_and_hybrid_groups(tmp_path):
    mp.spawn(_distributed_worker, args=((tmp_path / "init").as_uri(),), nprocs=4, join=True)


@pytest.mark.parametrize("local", [True, False])
def test_automatic_ce_requires_runtime_on_every_rank(monkeypatch, transport_selector, local):
    group = Magi2ParallelGroup(object(), 4, 0)
    monkeypatch.setattr(attention_parallel, "_copy_engine_ready", lambda: local)
    vote = Mock(return_value=False)
    monkeypatch.setattr(attention_parallel, "agree_enabled", vote)
    layout = BaseParallel.resolve(group, _config(ulysses=4))
    vote.assert_called_once_with(group, local)
    assert not layout.copy_engine


def test_ce_auto_tolerates_missing_runtime(monkeypatch):
    from vllm_omni.diffusion.distributed import a2a_permute

    monkeypatch.setattr(a2a_permute, "ensure_a2a_permute_available", Mock(side_effect=OSError("missing runtime")))
    assert not attention_parallel._copy_engine_ready()


def _chunked_collectives_worker(rank: int, rendezvous: str):
    from vllm_omni.diffusion.models.magi2 import parallel as magi2_par

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        world = Magi2ParallelGroup(dist.group.WORLD, 2, rank)
        gen = torch.Generator().manual_seed(100 + rank)

        for split_sizes in ([3, 5], [0, 5]):
            local_rows = split_sizes[rank]
            in_splits = split_sizes
            out_splits = [local_rows, local_rows]
            inp = torch.randn(sum(in_splits), 4, 8, generator=gen, dtype=torch.bfloat16)
            expected = torch.empty(sum(out_splits), 4, 8, dtype=torch.bfloat16)
            dist.all_to_all_single(expected, inp, output_split_sizes=out_splits, input_split_sizes=in_splits)
            actual = torch.empty_like(expected)
            with patch.object(magi2_par, "_npu_a2a_limit", return_value=64):
                work = magi2_par.npu_safe_all_to_all_single(
                    actual,
                    inp,
                    output_split_sizes=out_splits,
                    input_split_sizes=in_splits,
                    async_op=True,
                    shared_split_sizes=split_sizes,
                )
            assert work is not None
            work.wait()
            assert torch.equal(actual, expected)

            q_local = torch.randn(local_rows, 4, 8, generator=gen, dtype=torch.bfloat16)
            k_local = torch.randn(local_rows, 2, 8, generator=gen, dtype=torch.bfloat16)
            q_ref, k_ref = magi2_par.scatter_heads_gather_seqlen([q_local, k_local], split_sizes, world)
            q_back_ref = magi2_par.scatter_seqlen_gather_heads(q_ref.contiguous(), split_sizes, world)
            ep_in = torch.randn(local_rows, 4, 8, generator=gen, dtype=torch.bfloat16)
            ep_ref = magi2_par.ep_dispatch(ep_in, world, split_sizes)
            ep_back_ref = magi2_par.ep_undispatch(ep_ref, world, split_sizes)

            shards = [
                torch.randn(s, 5, 7, generator=torch.Generator().manual_seed(500 + r), dtype=torch.bfloat16)
                for r, s in enumerate(split_sizes)
            ]
            expected_gather = torch.cat(shards, dim=0)

            with (
                patch.object(magi2_par, "_npu_a2a_limit", return_value=64),
                patch.object(magi2_par, "_use_npu_safe_allgather", return_value=True),
            ):
                q_act, k_act = magi2_par.scatter_heads_gather_seqlen([q_local, k_local], split_sizes, world)
                q_back_act = magi2_par.scatter_seqlen_gather_heads(q_act.contiguous(), split_sizes, world)
                ep_act = magi2_par.ep_dispatch(ep_in, world, split_sizes)
                ep_back_act = magi2_par.ep_undispatch(ep_act, world, split_sizes)
                actual_gather = magi2_par.gather_sequence(shards[rank], split_sizes, world)
            assert torch.equal(q_act, q_ref) and torch.equal(k_act, k_ref)
            assert torch.equal(q_back_act, q_back_ref)
            assert torch.equal(ep_act, ep_ref) and torch.equal(ep_back_act, ep_back_ref)
            assert torch.equal(actual_gather, expected_gather)

        local_t = torch.randn(3, 17, generator=gen, dtype=torch.bfloat16)
        expected_ag = torch.empty(6, 17, dtype=torch.bfloat16)
        dist.all_gather_into_tensor(expected_ag, local_t)
        actual_ag = torch.empty_like(expected_ag)
        with (
            patch.object(magi2_par, "_npu_a2a_limit", return_value=64),
            patch.object(magi2_par, "_use_npu_safe_allgather", return_value=True),
        ):
            magi2_par.npu_safe_all_gather_into_tensor(actual_ag, local_t)
        assert torch.equal(actual_ag, expected_ag)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_magi2_npu_safe_chunked_collectives_parity(tmp_path):
    mp.spawn(_chunked_collectives_worker, args=((tmp_path / "a2a_init").as_uri(),), nprocs=2, join=True)


def test_magi2_npu_safe_collectives_passthrough_validation_and_tile_bound(monkeypatch):
    from vllm_omni.diffusion.models.magi2 import parallel as magi2_par

    monkeypatch.setenv("MAGI2_NPU_A2A_CHUNK_MIB", "invalid-int")
    monkeypatch.setenv("MAGI2_NPU_SAFE_ALLGATHER", "1")
    out = torch.empty(4, 8)
    inp = torch.zeros(4, 8)
    sentinel = object()
    a2a_mock = Mock(return_value=sentinel)
    ag_mock = Mock(return_value=sentinel)
    all_gather_mock = Mock()
    monkeypatch.setattr(magi2_par.dist, "all_to_all_single", a2a_mock)
    monkeypatch.setattr(magi2_par.dist, "all_gather_into_tensor", ag_mock)
    monkeypatch.setattr(magi2_par.dist, "all_gather", all_gather_mock)

    assert magi2_par.npu_safe_all_to_all_single(out, inp, async_op=True) is sentinel
    a2a_mock.assert_called_once_with(
        out, inp, output_split_sizes=None, input_split_sizes=None, group=None, async_op=True
    )
    assert magi2_par.npu_safe_all_gather_into_tensor(out, inp, async_op=True) is sentinel
    ag_mock.assert_called_once_with(out, inp, group=None, async_op=True)
    magi2_par.gather_sequence(inp, [4, 4], Magi2ParallelGroup(None, 2, 0))
    all_gather_mock.assert_called_once()

    with patch.object(magi2_par, "_npu_a2a_limit", return_value=0):
        a2a_mock.reset_mock()
        assert magi2_par.npu_safe_all_to_all_single(out, inp) is sentinel
        a2a_mock.assert_called_once()

    with patch.object(magi2_par, "_npu_a2a_limit", return_value=16):
        with pytest.raises(ValueError, match="shared_split_sizes"):
            magi2_par.npu_safe_all_to_all_single(
                torch.empty(5, 8),
                torch.zeros(5, 8),
                output_split_sizes=[2, 3],
                input_split_sizes=[2, 3],
            )
        for in_splits, out_splits in (([2, 2], [2, 2]), ([2, 3], [2, 3])):
            with pytest.raises(ValueError, match="uniform"):
                magi2_par.npu_safe_all_to_all_single(
                    torch.empty(sum(out_splits), 8),
                    torch.zeros(sum(in_splits), 8),
                    output_split_sizes=out_splits,
                    input_split_sizes=in_splits,
                    shared_split_sizes=[2, 3],
                )

    tile_bytes = []

    def record_tile(rc, sc, **_kwargs):
        tile_bytes.append((sc.numel() * sc.element_size(), rc.numel() * rc.element_size()))
        rc.zero_()

    monkeypatch.setattr(magi2_par.dist, "all_to_all_single", record_tile)
    big_in = torch.zeros(2, 256, dtype=torch.bfloat16)
    with (
        patch.object(magi2_par, "_use_npu_safe_allgather", return_value=True),
        patch.object(magi2_par, "_npu_a2a_limit", return_value=512),
    ):
        magi2_par.gather_sequence(big_in, [2] * 8, Magi2ParallelGroup(None, 8, 0))
    assert len(tile_bytes) > 1
    assert max(max(s, r) for s, r in tile_bytes) <= 512
    assert max(s for s, _ in tile_bytes) < 8 * big_in.numel() * big_in.element_size()

    a2a_fail = Mock()
    monkeypatch.setattr(magi2_par.dist, "all_to_all_single", a2a_fail)
    with (
        patch.object(magi2_par, "_use_npu_safe_allgather", return_value=True),
        patch.object(magi2_par, "_npu_a2a_limit", return_value=512),
    ):
        with pytest.raises(ValueError, match="smaller than one column"):
            magi2_par.gather_sequence(
                torch.zeros(150, 4, dtype=torch.bfloat16), [150, 150], Magi2ParallelGroup(None, 2, 0)
            )
        with pytest.raises(ValueError, match="smaller than one column"):
            magi2_par.npu_safe_all_to_all_single(
                torch.empty(300, 4, dtype=torch.bfloat16),
                torch.zeros(300, 4, dtype=torch.bfloat16),
            )
    a2a_fail.assert_not_called()

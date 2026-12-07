# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import sys
from itertools import permutations
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.npu.row_parallel import (
    _ORDER_WITNESSES,
    RowParallelResidual,
    _peer_order,
    _sum_order,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_witnesses_distinguish_all_four_rank_trees():
    values = torch.tensor(_ORDER_WITNESSES, dtype=torch.bfloat16).T
    signatures = [_sum_order(values, order).tolist() for order in permutations(range(4)) if order[0] < order[1]]
    for second in (1, 2, 3):
        third, fourth = [i for i in (1, 2, 3) if i != second]
        signatures.append(((values[0] + values[second]) + (values[third] + values[fourth])).tolist())
    signatures.append(values.float().sum(0).bfloat16().tolist())
    assert len(set(map(tuple, signatures))) == 16


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("flip_one_element", [False, True])
def test_mesh_layout_checks_every_address(rank, flip_one_element, mocker):
    group = SimpleNamespace(rank_in_group=rank, cpu_group=None)
    sample = torch.empty(4, 512, dtype=torch.bfloat16)
    layout = RowParallelResidual(group, rows=4, width=512)
    assert layout.bands == (192, 192, 128)
    calls = iter(_ORDER_WITNESSES)

    def collective(full):
        values = torch.tensor(next(calls), dtype=full.dtype)
        assert torch.all(full == values[rank])
        output = torch.empty_like(full)
        for group_rank, row in enumerate(output):
            for index, band in enumerate(row.split(layout.bands)):
                band.fill_(_sum_order(values, _peer_order(group_rank, index)))
        if flip_one_element:
            output[rank, 192] = 33
        return output

    group.all_reduce = collective
    agreement = mocker.patch("torch.distributed.all_reduce")
    assert layout.verify(sample) == (not flip_one_element)
    assert agreement.call_count == (2 if flip_one_element else 4)


def test_gather_projection_reads_current_weights(mocker):
    group = SimpleNamespace(rank_in_group=0, world_size=4, device_group=mocker.Mock())
    group.device_group._get_backend.return_value.get_hccl_comm_name.return_value = "tp"
    layer = torch.nn.Linear(4, 5, bias=False)
    x = torch.randn(2, 4)
    layout = RowParallelResidual(group, rows=64, width=64)

    mocker.patch.object(layout, "_column_matches", return_value=True)

    def fused(local, rhs, name, size, *, gather_output):
        assert (name, size, gather_output) == ("tp", 4, False)
        assert rhs.t().is_contiguous()
        assert rhs.untyped_storage().data_ptr() == layer.weight.untyped_storage().data_ptr()
        return local.repeat(size, 1) @ rhs, None

    mocker.patch.dict(sys.modules, {"torch_npu": SimpleNamespace(npu_all_gather_base_mm=fused)})
    with torch.no_grad():
        for scale in (1, 2):
            layer.weight.mul_(scale)
            torch.testing.assert_close(layout.column(layer, x), layer(x.repeat(4, 1)))
    group.device_group._get_backend.assert_called_once()


@pytest.mark.parametrize("remote_allocation_failed", [False, True])
def test_request_replication_obeys_group_budget_and_reads_new_weights(mocker, remote_allocation_failed):
    from vllm_omni.diffusion.layers.activation import SiluAndMul
    from vllm_omni.diffusion.models.minimax_h3.npu.row_parallel import RequestProjectionReplicas

    blocks = []
    for _ in range(2):
        mlp = torch.nn.Module()
        mlp.fc1 = torch.nn.Linear(4, 6, bias=False)
        mlp.fc2 = torch.nn.Linear(3, 4, bias=False)
        mlp.act_fn = SiluAndMul()
        attn = torch.nn.Module()
        attn.out_proj = torch.nn.Linear(4, 4, bias=False)
        blocks.append(SimpleNamespace(mlp=mlp, attn=attn))
    first = blocks[0].mlp
    group = SimpleNamespace(world_size=4, rank_in_group=0, device_group=object(), cpu_group=object())
    cost = group.world_size * (
        first.fc1.weight.nbytes + first.fc2.weight.nbytes + sum(b.attn.out_proj.weight.nbytes for b in blocks)
    )
    model = SimpleNamespace(blocks=blocks)
    layout = RowParallelResidual(group, rows=64, width=64)
    mocker.patch.object(layout, "verified_grouped_shapes", side_effect=lambda shapes, sample: shapes)
    device = SimpleNamespace(mem_get_info=lambda _: (cost * 2, cost * 8))
    mocker.patch.object(torch, "npu", device, create=True)
    mocker.patch.dict(sys.modules, {"torch_npu": SimpleNamespace(npu_grouped_matmul=lambda *args: None)})

    def agree(value, **kwargs):
        if remote_allocation_failed and value.dtype == torch.int32:
            value.zero_()

    def gather(target, source, **kwargs):
        target.view(-1, *source.shape).copy_(source.expand(4, *source.shape))

    mocker.patch("torch.distributed.all_reduce", side_effect=agree)
    copy = mocker.patch("torch.distributed.all_gather_into_tensor", side_effect=gather)
    with torch.no_grad():
        for value in (3, 17):
            first.fc1.weight.fill_(value)
            request = RequestProjectionReplicas()
            request.prepare(model, layout, first.fc1.weight)
            request.prepare(model, layout, first.fc1.weight)
            if remote_allocation_failed:
                assert request.weights == {}
            else:
                assert list(request.weights) == [blocks[0].attn, blocks[1].attn, first]
                assert torch.all(request.weights[first][0] == value)
    assert copy.call_count == (0 if remote_allocation_failed else 6)


@pytest.mark.parametrize("length,offset", [(63, 0), (64, 0), (64, 1)])
def test_snapshot_checks_both_halves_nan_payload_and_unaligned_storage(length, offset):
    from vllm_omni.diffusion.models.minimax_h3.npu.row_parallel import _same_weight_bits

    source = torch.zeros(length + offset, dtype=torch.bfloat16)[offset:]
    words = source.view(torch.int16)
    words[0], words[1] = 0x7FC1, -32768
    snapshot = source.clone()
    assert _same_weight_bits(source, snapshot)
    for index in (0, 1, length - 1):
        words[index].bitwise_xor_(1)
        assert not _same_weight_bits(source, snapshot)
        words[index].bitwise_xor_(1)
    assert not _same_weight_bits(source, snapshot[:-1])


def test_replica_requests_pin_validated_weights_and_observe_peer_mutations(mocker):
    from vllm_omni.diffusion.layers.activation import SiluAndMul
    from vllm_omni.diffusion.models.minimax_h3.npu.row_parallel import RequestProjectionReplicas

    mlp = torch.nn.Module()
    mlp.fc1 = torch.nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
    mlp.fc2 = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    mlp.act_fn = SiluAndMul()
    attn = torch.nn.Module()
    attn.out_proj = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    model = SimpleNamespace(blocks=[SimpleNamespace(mlp=mlp, attn=attn)])
    group = SimpleNamespace(world_size=4, rank_in_group=2, device_group=object(), cpu_group=object())
    layout = RowParallelResidual(group, rows=64, width=64)
    mocker.patch.object(layout, "verified_grouped_shapes", side_effect=lambda shapes, sample: shapes)
    free_bytes = 4096
    mocker.patch.object(torch, "npu", SimpleNamespace(mem_get_info=lambda _: (free_bytes, 8192)), create=True)
    mocker.patch.dict(sys.modules, {"torch_npu": SimpleNamespace(npu_grouped_matmul=lambda *args: None)})
    remote_change = False

    def agree(value, **kwargs):
        if remote_change and value.ndim == 1:
            value.zero_()

    def gather(target, source, **kwargs):
        target.view(-1, *source.shape).copy_(source.expand(4, *source.shape))

    mocker.patch("torch.distributed.all_reduce", side_effect=agree)
    gather_mock = mocker.patch("torch.distributed.all_gather_into_tensor", side_effect=gather)

    def request():
        req = RequestProjectionReplicas()
        req.prepare(model, layout, mlp.fc1.weight)
        return req.weights[mlp]

    with torch.inference_mode():
        original = request()
        assert request()[0] is original[0]
        assert gather_mock.call_count == 3
        old = original[0].clone()
        mlp.fc1.weight.data.view(torch.int16)[-1, -1].bitwise_xor_(1)
        changed = request()
        assert torch.equal(original[0].view(torch.int16), old.view(torch.int16))
        assert changed[0] is not original[0] and gather_mock.call_count == 5
        remote_change = True
        assert request()[0] is not changed[0] and gather_mock.call_count == 8

        # All layers were invalidated on a peer. The old snapshots are
        # pinned by active requests and cannot pay for the new allocations.
        free_bytes = 128
        constrained = RequestProjectionReplicas()
        constrained.prepare(model, layout, mlp.fc1.weight)
        assert not constrained.weights
        assert gather_mock.call_count == 8
        assert torch.equal(original[0].view(torch.int16), old.view(torch.int16))


@pytest.mark.parametrize("rank", range(4))
def test_exchange_attention_heads_before_ordinary_projection(rank, mocker):
    torch.manual_seed(104)
    group = SimpleNamespace(rank_in_group=rank, world_size=4, device_group=object())
    layout = RowParallelResidual(group, rows=16, width=256)
    heads = torch.randn(4, 16, 32, dtype=torch.bfloat16)
    weights = torch.randn(4, 256, 32, dtype=torch.bfloat16)

    def exchange(received, source, *, group):
        assert torch.equal(source, heads[rank])
        received.copy_(torch.cat([h.chunk(4)[rank] for h in heads]))

    def grouped(inputs, rhs, **kwargs):
        return [x @ y for x, y in zip(inputs, rhs, strict=True)]

    mocker.patch("torch.distributed.all_to_all_single", side_effect=exchange)
    mocker.patch.dict(sys.modules, {"torch_npu": SimpleNamespace(npu_grouped_matmul=grouped)})
    expected = [(h @ w.t()).chunk(4)[rank] for h, w in zip(heads, weights, strict=True)]
    assert torch.equal(layout.project_attention(heads[rank], weights), layout.fold_partials(expected))


def test_grouped_projection_qualification_checks_all_peers_and_preserves_rng(mocker):
    layout = RowParallelResidual(SimpleNamespace(world_size=4, rank_in_group=0, cpu_group=object()), rows=128, width=32)

    def grouped(xs, weights, **kwargs):
        values = [x @ w for x, w in zip(xs, weights, strict=True)]
        if values[0].size(1) == 48:
            values[-1].view(torch.int16)[-1, -1].bitwise_xor_(1)
        return values

    mocker.patch.dict(sys.modules, {"torch_npu": SimpleNamespace(npu_grouped_matmul=grouped)})

    def agree(flags, **kwargs):
        assert flags.tolist() == [1, 0, 1]
        flags[0] = 0

    vote = mocker.patch("torch.distributed.all_reduce", side_effect=agree)
    sample = torch.empty(128, 32, dtype=torch.bfloat16)
    state = torch.get_rng_state().clone()
    shapes = {(32, 32), (48, 32), (64, 32)}
    assert layout.verified_grouped_shapes(shapes, sample) == {(64, 32)}
    assert layout.verified_grouped_shapes(shapes, sample) == {(64, 32)}
    assert torch.equal(torch.get_rng_state(), state)
    vote.assert_called_once()


@pytest.mark.parametrize("remote_veto", [False, True])
def test_column_witness_checks_full_result_and_uses_native_fallback(remote_veto, mocker):
    group = SimpleNamespace(world_size=4, rank_in_group=0, cpu_group=None)
    layout = RowParallelResidual(group, rows=256, width=32)
    layer = torch.nn.Linear(32, 48, dtype=torch.bfloat16, bias=False)
    layer.quant_method = SimpleNamespace(apply=lambda layer, x, bias: layer(x))

    def collective(x, rhs):
        value = x.repeat(4, 1) @ rhs
        if not remote_veto:
            value.view(torch.int16)[-1, -1].bitwise_xor_(1)
        return value

    fused = mocker.patch.object(layout, "_gather_mm", side_effect=collective)
    gather = mocker.patch.object(layout, "gather", side_effect=lambda x: x.repeat(4, 1))
    votes = []

    def vote(value, **kwargs):
        votes.append(value.item())
        if remote_veto and len(votes) == 2:
            value.zero_()

    mocker.patch("torch.distributed.all_reduce", side_effect=vote)
    x = torch.randn(64, 32, dtype=torch.bfloat16)
    state = torch.get_rng_state().clone()
    with torch.no_grad():
        expected = layer(x.repeat(4, 1))
        assert torch.equal(layout.column(layer, x), expected)
        assert torch.equal(layout.column(layer, x), expected)
    assert torch.equal(torch.get_rng_state(), state)
    assert votes == [1, int(remote_veto)]
    fused.assert_called_once()
    assert gather.call_count == 2


def test_active_request_requalifies_replicas_after_token_layout_changes(mocker):
    from vllm_omni.diffusion.layers.activation import SiluAndMul
    from vllm_omni.diffusion.models.minimax_h3.npu.row_parallel import RequestProjectionReplicas

    mlp = torch.nn.Module()
    mlp.fc1 = torch.nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    mlp.fc2 = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
    mlp.act_fn = SiluAndMul()
    attn = torch.nn.Module()
    attn.out_proj = torch.nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    model = SimpleNamespace(blocks=[SimpleNamespace(attn=attn, mlp=mlp)])
    group = SimpleNamespace(world_size=4, rank_in_group=0, cpu_group=None, device_group=None)
    large = RowParallelResidual(group, rows=256, width=32)
    small = RowParallelResidual(group, rows=64, width=32)
    mocker.patch.object(large, "verified_grouped_shapes", side_effect=lambda shapes, x: shapes)
    mocker.patch.object(small, "verified_grouped_shapes", return_value={tuple(attn.out_proj.weight.shape)})
    vote = mocker.patch("torch.distributed.all_reduce")
    mocker.patch.dict(sys.modules, {"torch_npu": SimpleNamespace(npu_grouped_matmul=lambda *args: None)})
    mocker.patch.object(torch, "npu", SimpleNamespace(mem_get_info=lambda _: (2**28, 2**29)), create=True)

    def gather(target, source, **kwargs):
        target.view(-1, *source.shape).copy_(source.expand(4, *source.shape))

    mocker.patch("torch.distributed.all_gather_into_tensor", side_effect=gather)
    request = RequestProjectionReplicas()
    with torch.no_grad():
        request.prepare(model, large, torch.empty(256, 32, dtype=torch.bfloat16))
        assert set(request.weights) == {attn, mlp}
        held = request.weights
        request.prepare(model, small, torch.empty(64, 32, dtype=torch.bfloat16))
        assert set(request.weights) == {attn}
        assert held[attn][0] is request.weights[attn][0]
        assert mlp in held

        # The local request is ready, but a peer discarded its layout. All
        # ranks must recheck their live weights before using gathered copies.
        def remote_needs_prepare(value, **kwargs):
            vote.side_effect = None
            assert value.item() == 1
            value.zero_()

        attn.out_proj.weight.fill_(71)
        vote.side_effect = remote_needs_prepare
        request.prepare(model, small, torch.empty(64, 32, dtype=torch.bfloat16))
        assert torch.all(request.weights[attn][0] == 71)
        assert held[attn][0] is not request.weights[attn][0]


def test_replicated_mlp_preserves_activation_and_rank_order(mocker):
    group = SimpleNamespace(rank_in_group=0)
    layout = RowParallelResidual(group, rows=4, width=192)
    x = torch.tensor([[1, -1]], dtype=torch.bfloat16)
    up = torch.stack([torch.eye(2, dtype=x.dtype) * scale for scale in (1, 2, 4, 8)])
    witness = torch.tensor(_ORDER_WITNESSES, dtype=x.dtype).repeat(96, 1).T
    down = torch.ones(4, 192, 2, dtype=x.dtype)
    for rank in range(4):
        down[rank, :, 0] = witness[rank] / (2**rank)

    def grouped(inputs, weights, *, split_item, group_type):
        assert (split_item, group_type, len(inputs), len(weights)) == (0, -1, 4, 4)
        return [a @ b for a, b in zip(inputs, weights, strict=True)]

    mocker.patch.dict(sys.modules, {"torch_npu": SimpleNamespace(npu_grouped_matmul=grouped)})
    actual = layout.replicated_mlp(SimpleNamespace(act_fn=torch.relu), x, (up, down))
    expected = []
    for band, (a, b, c, d) in zip(witness.split(64, dim=1), [(0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2)], strict=True):
        expected.append(((band[a] + band[b]) + band[c]) + band[d])
    assert torch.equal(actual, torch.cat(expected).unsqueeze(0))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from tests.diffusion.models.minimax_h3.vae_decode_helpers import _NativeAdapter, make_native_plan
from vllm_omni.diffusion.models.minimax_h3 import vae_reshape as module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


_TILE_COUNTS = (1, 7, 8, 9, 15, 16, 28, 32)


@pytest.mark.parametrize("tiles,limit", [(tiles, 1) for tiles in _TILE_COUNTS] + [(28, 2), (32, 2), (28, 3), (32, 3)])
def test_native_group_packing_requires_capacity(tiles, limit):
    pool = make_native_plan(tiles, chunks=1, limit=limit)
    assert pool.native_fallback
    assert pool.stats["status"] == "native-group-fallback"


@pytest.mark.parametrize(
    "tiles,limit", [(tiles, limit) for tiles in _TILE_COUNTS for limit in (2, 3, 4, 8) if tiles <= 8 * limit]
)
@pytest.mark.parametrize("chunks", [1, 2, 3, 5, 17, 21])
def test_plan_preserves_every_native_group_and_member_order(tiles, chunks, limit):
    pool = make_native_plan(tiles, chunks, limit)
    actual = [group for wave in pool.wave_plans for rank in wave for group in rank]
    expected = [
        tuple(chunk * tiles + tile for tile in range(rank, tiles, 8))
        for chunk in range(chunks)
        for rank in range(8)
        if rank < tiles
    ]
    assert sorted(actual) == sorted(expected)
    assert all(sum(map(len, rank)) <= limit for wave in pool.wave_plans for rank in wave)


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
@pytest.mark.parametrize("sizes", [(1, 1), (2, 2), (2, 1, 1), (3, 1), (4,)])
def test_projection_outputs_preserve_reference_values_and_restore(batch, sizes):
    torch.manual_seed(91)
    linear = nn.Linear(5, 7)
    model = types.SimpleNamespace(
        decoder=types.SimpleNamespace(transformer_blocks=[types.SimpleNamespace(ff=types.SimpleNamespace(w1=linear))])
    )
    groups = tuple(size * batch for size in sizes)
    value = torch.randn(sum(groups), 3, 5)
    with torch.inference_mode():
        expected = torch.cat([linear(part) for part in value.split(groups, dim=0)])
        with module._reference_ffn_projection_outputs(model, lambda: groups) as (_, activity):
            actual = linear(value)
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
            assert activity["fast_calls"] == 1
            assert activity["fallback_calls"] == 0
    assert "forward" not in linear.__dict__
    assert "_h3_projection_out_activity" not in model.__dict__


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
def test_attention_output_projection_also_keeps_native_groups(batch):
    torch.manual_seed(191)
    w1, to_out = nn.Linear(5, 7), nn.Linear(5, 7)
    model = types.SimpleNamespace(
        decoder=types.SimpleNamespace(
            transformer_blocks=[
                types.SimpleNamespace(ff=types.SimpleNamespace(w1=w1), attn=types.SimpleNamespace(to_out=to_out))
            ]
        )
    )
    groups = (2 * batch, batch, batch)
    value = torch.randn(sum(groups), 3, 5)
    with torch.inference_mode():
        references = [torch.cat([linear(part) for part in value.split(groups, dim=0)]) for linear in (w1, to_out)]
        with module._reference_ffn_projection_outputs(model, lambda: groups) as (count, activity):
            assert count == 2
            for linear, expected in zip((w1, to_out), references):
                assert torch.equal(linear(value).view(torch.uint8), expected.view(torch.uint8))
            assert activity["fast_calls"] == 2
    assert "forward" not in w1.__dict__ and "forward" not in to_out.__dict__


@pytest.mark.parametrize("tiles,chunks", [(15, 1), (28, 3), (32, 3)])
def test_native_schedule_without_a_load_or_wave_reduction_is_retained(tiles, chunks):
    pool = make_native_plan(tiles, chunks, limit=4)
    assert pool.native_fallback and not pool.stats["active"]
    assert pool.stats["status"] == "native-group-no-gain"


class _BatchSensitiveLinear(nn.Linear):
    def __init__(self):
        super().__init__(1, 1)
        self.calls = []

    def forward(self, value):
        self.calls.append(value.shape[0])
        return value + value.shape[0] * 0.125


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
def test_final_projection_retains_original_calls_and_restores_forward(batch):
    linear = _BatchSensitiveLinear()
    model = types.SimpleNamespace(decoder=types.SimpleNamespace(transformer_blocks=[], proj_out=linear))
    groups = (2 * batch, batch)
    value = torch.arange(sum(groups), dtype=torch.float32).view(-1, 1, 1)
    expected = torch.cat([linear(part) for part in value.split(groups, dim=0)])
    linear.calls.clear()
    with torch.inference_mode(), module._reference_ffn_projection_outputs(model, lambda: groups) as (_, activity):
        actual = linear(value)
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        assert linear.calls == list(groups)
        assert activity["native_output_calls"] == 1
        assert activity["fast_calls"] == 0
    assert "forward" not in linear.__dict__


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
def test_unstacked_mode_preserves_qkv_and_ffn_contraction(batch):
    linears = [_BatchSensitiveLinear() for _ in range(5)]
    model = types.SimpleNamespace(
        stack_tiling=False,
        decoder=types.SimpleNamespace(
            transformer_blocks=[
                types.SimpleNamespace(
                    ff=types.SimpleNamespace(w1=linears[0], w2=linears[1]),
                    attn=types.SimpleNamespace(to_qkv=linears[2], to_out=linears[3]),
                )
            ],
            proj_out=linears[4],
        ),
    )
    value = torch.arange(4 * batch, dtype=torch.float32).view(-1, 1, 1)
    expected = value + batch * 0.125
    with module._reference_ffn_projection_batches(model, batch) as count:
        assert count == 5
        for linear in linears:
            assert torch.equal(linear(value).view(torch.uint8), expected.view(torch.uint8))
            assert linear.calls == [batch] * 4
    assert all("forward" not in linear.__dict__ for linear in linears)


def worker(rank, rendezvous):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        for batch in (1, 3):
            adapter = _NativeAdapter(rank, 2)
            value = torch.arange(batch * 30, dtype=torch.float32).reshape(batch, 1, 10, 3, 1)
            reference = adapter.decode_latent(value)
            adapter._h3_decode_tile_batch_size = 4
            actual = adapter.decode_latent(value)
            assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
            stats = adapter.model._h3_vae_reshape_last_stats
            assert stats["active"] and stats["schedule"] == "balanced-native-groups"
            assert stats["total_items"] == 15 and sum(stats["wave_items"]) == 15
            assert max(stats["local_batch_sizes"]) <= 4
            assert all(
                sum(groups) == size * batch
                for groups, size in zip(stats["reference_group_batches"], stats["local_batch_sizes"])
            )
            assert "tiled_decode" not in adapter.model.__dict__
            assert "_run_tile_tasks" not in adapter.model.__dict__
            assert "_h3_projection_out_activity" not in adapter.model.__dict__
    finally:
        dist.destroy_process_group()


def test_balanced_members_positions_and_sample_batches(tmp_path):
    mp.spawn(worker, args=(f"file://{tmp_path / 'balanced-store'}",), nprocs=2, join=True)


def test_packer_preserves_every_group_and_its_member_order():
    groups = [
        (0, 8),
        (1, 9),
        (2, 10),
        (3, 11),
        (4, 12),
        (5, 13),
        (6, 14),
        (7,),
        (15, 23),
        (16, 24),
        (17, 25),
        (18, 26),
        (19, 27),
        (20, 28),
        (21, 29),
        (22,),
        (30, 38),
    ]
    packed = module._pack_native_groups(groups, 8, 4)
    assert packed is not None
    assert sorted(group for rank in packed for group in rank) == sorted(groups)
    assert all(sum(map(len, rank)) == 4 for rank in packed)


@pytest.mark.parametrize(
    ("owner", "name"),
    [("ff", "w1"), ("ff", "w2"), ("attn", "to_qkv"), ("attn", "to_out"), (None, "proj_out")],
)
def test_replaced_reference_projection_keeps_native_path(owner, name):
    adapter = _NativeAdapter()
    block = adapter.model.decoder.transformer_blocks[0]
    target = adapter.model.decoder if owner is None else getattr(block, owner, None)
    if target is None:
        target = nn.Module()
        setattr(block, owner, target)
    setattr(target, name, nn.Identity())
    value = torch.arange(30, dtype=torch.float32).reshape(1, 1, 10, 3, 1)
    reference = adapter.decode_latent(value)
    with module._cross_chunk_tiling(adapter, value, all_outputs=True):
        actual = adapter.decode_latent(value)
    assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
    assert adapter.model._h3_vae_reshape_last_stats == {"active": False, "reason": "replaced reference projection"}
    assert "tiled_decode" not in adapter.model.__dict__
    assert "_h3_projection_out_activity" not in adapter.model.__dict__


@pytest.mark.parametrize("fallback", ["native-group-fallback", "native-group-no-gain", "unsupported"])
def test_native_fallback_does_not_denormalize(monkeypatch, fallback):
    adapter = _NativeAdapter()
    if fallback == "unsupported":
        adapter.model.isolated_first_frame = True
    calls = []

    def denormalize(latent):
        calls.append(1)
        return latent

    monkeypatch.setattr(adapter, "_denormalize_latent", denormalize)
    value = torch.arange(30, dtype=torch.float32).reshape(1, 1, 10, 3, 1)
    reference = adapter.decode_latent(value)
    assert calls == [1]
    calls.clear()
    adapter._h3_decode_tile_batch_size = 1 if fallback == "native-group-fallback" else 4
    actual = adapter.decode_latent(value)
    assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
    assert calls == [1]
    assert adapter.model._h3_vae_reshape_last_stats["active"] is False
    if fallback == "unsupported":
        assert adapter.model._h3_vae_reshape_last_stats["reason"] == "unsupported native boundary/parallel mode"
    else:
        assert adapter.model._h3_vae_reshape_last_stats["status"] == fallback

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.models.minimax_h3.vae_decode_helpers import (
    TemporalAdapter,
    _NativeAdapter,
    make_decoder,
    make_native_plan,
)
from vllm_omni.diffusion.models.minimax_h3 import vae, vae_reshape

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    "config,expected",
    [({"tile_batch_size": 2}, 2), ({"tile_batch_size": 1}, 1), ({"tile_size": 256, "tile_min_overlap": 16}, None)],
)
def test_constructor_enables_explicit_packing_on_native_decoder(monkeypatch, config, expected):
    adapter = make_decoder(monkeypatch, device_type="npu", config=config)
    assert len(adapter.model.decoder.transformer_blocks) == 1
    assert adapter._h3_decode_tile_batch_size == expected


def test_constructor_rejects_packing_before_loading_lite_decoder(monkeypatch):
    def unexpected_load(path):
        pytest.fail("invalid packing configuration reached checkpoint loading")

    monkeypatch.setattr(vae, "_load_component_config", unexpected_load)
    with pytest.raises(ValueError, match="requires the native MiniMax-H3 video decoder"):
        vae.MiniMaxH3VideoVAE(
            "test-checkpoint",
            device=SimpleNamespace(type="npu"),
            lightvae_decoder_path="test-lite-checkpoint",
            decode_tiling={"tile_batch_size": 2},
        )


@pytest.mark.parametrize("tiles,fallback", [(9, True), (4, False)])
def test_stacked_equal_load_requires_fewer_waves(tiles, fallback):
    pool = make_native_plan(tiles, chunks=2, limit=4, ranks=4)
    planned = sum(max(sum(map(len, rank)) for rank in wave) for wave in pool.wave_plans)
    assert planned == max(map(len, pool.native_indices)) * pool.chunks
    assert pool.native_fallback is fallback
    assert len(pool.wave_plans) == (2 if fallback else 1)


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
def test_packing_passes_actual_native_sample_groups_to_projection(batch):
    adapter = _NativeAdapter()
    value = torch.arange(batch * 30, dtype=torch.float32).reshape(batch, 1, 10, 3, 1)
    projection = adapter.model.decoder.transformer_blocks[0].ff.w1
    expected = adapter.decode_latent(value)
    native_calls = list(projection.calls)
    projection.calls.clear()
    adapter._h3_decode_tile_batch_size = 6
    actual = adapter.decode_latent(latent=value)
    assert actual.shape == expected.shape and torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert projection.calls == native_calls == [3 * batch] * 5
    stats = adapter.model._h3_vae_reshape_last_stats
    assert stats["active"] and stats["status"] == "complete"
    assert [size for wave in stats["reference_group_batches"] for size in wave] == projection.calls


@pytest.mark.parametrize("tokens", [9, 10])
def test_streaming_releases_replaced_latent_before_callbacks(tokens):
    adapter = TemporalAdapter()
    value = torch.arange(tokens * 3, dtype=torch.float32).reshape(1, 1, tokens, 3, 1)
    expected = adapter.decode_latent(value)
    chunks, alive = [], []

    def collect(chunk):
        chunks.append(chunk)
        reference = adapter.converted
        alive.append(reference is not None and reference() is not None)

    adapter._h3_decode_tile_batch_size = 8
    adapter.decode_with_chunks(z=value, on_chunk=collect)
    actual = torch.cat(chunks, dim=2)
    assert actual.shape == value.shape
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert alive == [tokens == 10] * 5
    assert adapter.model._h3_vae_reshape_last_stats["active"]


def test_unstacked_one_tile_limit_keeps_native_calls(monkeypatch):
    adapter = TemporalAdapter()
    adapter.model.stack_tiling = adapter.stack_decode_tiles = False
    adapter.model.parallel_tiling = True
    adapter.parallel_state = {"sp_size": 2, "sp_rank": 0, "sp_process_group": None}
    value = torch.arange(40, dtype=torch.float32).reshape(1, 1, 10, 4, 1)
    expected = adapter.decode_latent(value)
    adapter.model.native_calls = 0

    def unexpected_wave(pool):
        pytest.fail("K1 unstacked decode entered a scheduler wave")

    monkeypatch.setattr(vae_reshape._TilePool, "_wave", unexpected_wave)
    adapter._h3_decode_tile_batch_size = 1
    actual = adapter.decode_latent(latent=value)
    assert actual.shape == value.shape and torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert adapter.model.native_calls == 5
    assert adapter.model._h3_vae_reshape_last_stats["active"] is False
    assert adapter.model._h3_vae_reshape_last_stats["status"] == "native-unstacked-no-gain"


@pytest.mark.parametrize(("tiles", "gathers"), [(3, [2, 2, 2, 2, 2, 2]), (1, [])])
def test_unstacked_one_tile_limit_requires_rank_coverage_and_less_tile_load(monkeypatch, tiles, gathers):
    adapter = TemporalAdapter()
    adapter.model.stack_tiling = adapter.stack_decode_tiles = False
    adapter.model.parallel_tiling = True
    adapter.parallel_state = {"sp_size": 2, "sp_rank": 0, "sp_process_group": None}
    value = torch.arange(8 * tiles, dtype=torch.float32).reshape(1, 1, 8, tiles, 1)
    expected = adapter.decode_latent(value)
    observed = []

    def gather(pool, outputs, count):
        observed.append(count)
        return [pool.model.decode(pool._tile(index)) for index in range(pool.next_item, pool.next_item + count)]

    monkeypatch.setattr(vae_reshape.dist, "barrier", lambda **kwargs: None)
    monkeypatch.setattr(vae_reshape._TilePool, "_gather", gather)
    adapter._h3_decode_tile_batch_size = 1
    actual = adapter.decode_latent(latent=value)
    assert actual.shape == value.shape and torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert observed == gathers
    assert adapter.model._h3_vae_reshape_last_stats["active"] is bool(gathers)

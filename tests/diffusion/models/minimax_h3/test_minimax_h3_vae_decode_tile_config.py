# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project


from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.models.minimax_h3.vae_decode_helpers import make_decoder
from vllm_omni.diffusion.models.minimax_h3 import vae_reshape

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def checkpoint():
    return SimpleNamespace(
        vae_ratio=16,
        tile_size=256,
        tile_overlap_min=64,
        decoder_tile_size=256,
        decoder_tile_overlap_min=64,
    )


@pytest.mark.parametrize(
    ("config", "decoder_geometry", "batch_size"),
    [
        (None, (256, 64), None),
        ({}, (256, 64), None),
        ({"tile_batch_size": 3}, (256, 64), 3),
        ({"tile_size": 288}, (288, 64), None),
        ({"tile_min_overlap": 16}, (256, 16), None),
        ({"tile_size": 32, "tile_min_overlap": 16, "tile_batch_size": 1}, (32, 16), 1),
    ],
)
def test_config_updates_only_decoder_geometry(checkpoint, config, decoder_geometry, batch_size):
    assert vae_reshape.configure_video_decode_tiles(checkpoint, config) == batch_size
    assert (checkpoint.decoder_tile_size, checkpoint.decoder_tile_overlap_min) == decoder_geometry
    assert (checkpoint.tile_size, checkpoint.tile_overlap_min) == (256, 64)


@pytest.mark.parametrize(
    ("config", "field"),
    [
        ([], "video_vae_decode"),
        ({"tile_overlap": 16}, "tile_overlap"),
        ({"tile_batch_size": True}, "tile_batch_size"),
        ({"tile_size": "288"}, "tile_size"),
        ({"tile_min_overlap": 0}, "tile_min_overlap"),
        ({"tile_min_overlap": 17, "tile_size": 288}, "tile_min_overlap"),
        ({"tile_size": 64}, "tile_min_overlap"),
    ],
)
def test_invalid_config_does_not_apply_partial_overrides(checkpoint, config, field):
    with pytest.raises(ValueError, match=field):
        vae_reshape.configure_video_decode_tiles(checkpoint, config)
    assert (checkpoint.decoder_tile_size, checkpoint.decoder_tile_overlap_min) == (256, 64)
    assert (checkpoint.tile_size, checkpoint.tile_overlap_min) == (256, 64)


def test_explicit_batch_size_respects_native_cap(monkeypatch):
    adapter = make_decoder(monkeypatch, device_type="npu", config={"tile_batch_size": 9})
    adapter.model.stack_tiling = False
    latent = torch.zeros(1, 1, 4, 4, 4)
    pool = vae_reshape._TilePool(adapter, latent, all_outputs=False)
    assert pool.batch == 7
    assert pool.batching is True
    assert adapter.model.stack_tiling is False


def test_nonuniform_grid_uses_native_decoder(monkeypatch):
    latent = torch.ones(1, 1, 4, 4, 4)
    adapter = make_decoder(monkeypatch, device_type="npu", config={"tile_batch_size": 3})
    adapter.config_dict.update(latents_mean=[0.0], latents_std=[1.0])
    monkeypatch.setattr(adapter, "_decoder_tile_grid_uniform", lambda value: False)
    monkeypatch.setattr(adapter.model, "decode_base", lambda value: value + 1)
    torch.testing.assert_close(adapter.decode_latent(latent), latent + 1)
    assert adapter.model._h3_vae_reshape_last_stats["active"] is False


def test_geometry_survives_the_device_gate(monkeypatch):
    adapter = make_decoder(monkeypatch, device_type="xpu", config={"tile_size": 288, "tile_batch_size": 4})
    assert adapter.model.decoder_tile_size == 288
    assert adapter._h3_decode_tile_batch_size is None

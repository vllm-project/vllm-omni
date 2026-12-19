# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tests.diffusion.models.minimax_h3.vae_decode_helpers import _NativeAdapter, make_native_plan
from vllm_omni.diffusion.models.minimax_h3 import vae_reshape as module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_temporary_bindings_restore_instance_inherited_and_missing_attributes():
    class Owner:
        inherited = "class"

        def __init__(self):
            self.instance = "original"

    owner = Owner()
    with module._temporary_bindings([(owner, "instance", "outer"), (owner, "inherited", "temporary")]):
        with module._temporary_bindings([(owner, "instance", "inner"), (owner, "missing", "temporary")]):
            assert owner.instance == "inner"
            assert owner.inherited == "temporary"
            assert vars(owner)["missing"] == "temporary"
        assert owner.instance == "outer"
        assert owner.inherited == "temporary"
        assert not hasattr(owner, "missing")
    assert owner.instance == "original"
    assert owner.inherited == "class"
    assert "inherited" not in owner.__dict__


class PreparedAdapter(_NativeAdapter):
    def __init__(self):
        super().__init__()
        self.denormalizations = 0
        self.prepared = None
        self.plan_before_tiles = True
        self.model._decode_temporal_output_frame_plan = self.frame_plan

    def _denormalize_latent(self, latent):
        self.denormalizations += 1
        return latent * 1.7 + 0.3

    def frame_plan(self, latent, *args):
        self.prepared = latent
        return ()

    def _decode(self, latent):
        step = self.model.tokens_chunk_size
        pad = -(latent.shape[2] + self.model.token_drop) % step
        if pad:
            latent = torch.cat((latent, latent[:, :, -1:].repeat(1, 1, pad, 1, 1)), dim=2)
        if self.plan_before_tiles:
            self.model._decode_temporal_output_frame_plan(latent, None, None, latent.shape[2] // step, pad)
        return torch.cat(
            [self.model.tiled_decode(latent[:, :, i : i + step]) for i in range(0, latent.shape[2], step)], dim=1
        )


@pytest.mark.parametrize("entry", ["decode_latent", "decode_with_chunks"])
@pytest.mark.parametrize("tokens", [9, 10])
def test_native_keywords_share_one_denormalization(monkeypatch, entry, tokens):
    adapter = PreparedAdapter()
    value = torch.arange(tokens * 3, dtype=torch.float32).reshape(1, 1, tokens, 3, 1)
    reference = adapter.decode_latent(value)
    adapter.denormalizations = 0
    prepared_storage = []
    original = module._TilePool._tile

    def tile(pool, item):
        prepared_storage.append(pool.latent is adapter.prepared)
        return original(pool, item)

    monkeypatch.setattr(module._TilePool, "_tile", tile)
    adapter._h3_decode_tile_batch_size = 6
    if entry == "decode_latent":
        actual = adapter.decode_latent(latent=value)
    else:
        outputs: list[torch.Tensor] = []
        adapter.decode_with_chunks(z=value, on_chunk=outputs.append)
        actual = outputs[0]
    assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
    assert adapter.denormalizations == 1
    assert prepared_storage and all(prepared_storage)
    assert adapter.model._h3_vae_reshape_last_stats["active"]
    assert adapter.model._h3_vae_reshape_last_stats["status"] == "complete"


def _record_temporal_padding(monkeypatch, value):
    padding = []
    original = torch.cat

    def cat(tensors, dim=0, **kwargs):
        result = original(tensors, dim=dim, **kwargs)
        if dim == 2 and tensors[0].shape == value.shape:
            padding.append(result)
        return result

    monkeypatch.setattr(torch, "cat", cat)
    return padding


@pytest.mark.parametrize("reason", ["projection", "unsupported", "limit"])
def test_native_fallback_allocates_only_native_temporal_padding(monkeypatch, reason):
    adapter = PreparedAdapter()
    if reason == "projection":
        adapter.model.decoder.transformer_blocks[0].ff.w2 = nn.Identity()
    elif reason == "unsupported":
        adapter.model.decoder.spatial_parallel = True
    value = torch.arange(27, dtype=torch.float32).reshape(1, 1, 9, 3, 1)
    reference = adapter.decode_latent(value)
    adapter.denormalizations = 0
    padding = _record_temporal_padding(monkeypatch, value)
    adapter._h3_decode_tile_batch_size = 1 if reason == "limit" else 6
    actual = adapter.decode_latent(latent=value)
    assert len(padding) == 1
    assert adapter.denormalizations == 1
    assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
    assert not adapter.model._h3_vae_reshape_last_stats["active"]


def test_native_bindings_restore_after_consumer_failure():
    adapter = PreparedAdapter()
    value = torch.arange(30, dtype=torch.float32).reshape(1, 1, 10, 3, 1)
    reference = adapter.decode_latent(value)
    adapter._h3_decode_tile_batch_size = 6

    def fail(_chunk):
        raise RuntimeError("consumer failed")

    with pytest.raises(RuntimeError, match="consumer failed"):
        adapter.decode_with_chunks(z=value, on_chunk=fail)
    assert "_denormalize_latent" not in adapter.__dict__
    assert "tiled_decode" not in adapter.model.__dict__
    assert adapter.model._decode_temporal_output_frame_plan == adapter.frame_plan
    actual = adapter.decode_latent(latent=value)
    assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))


def test_nonstreaming_temporal_loop_keeps_native_padding(monkeypatch):
    adapter = PreparedAdapter()
    adapter.plan_before_tiles = False
    value = torch.arange(27, dtype=torch.float32).reshape(1, 1, 9, 3, 1)
    reference = adapter.decode_latent(value)
    padding = _record_temporal_padding(monkeypatch, value)
    adapter._h3_decode_tile_batch_size = 6
    actual = adapter.decode_latent(value)
    assert len(padding) == 1
    assert torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
    assert adapter.model._h3_vae_reshape_last_stats["status"] == "native-temporal-fallback"


def test_file_backed_factory_keeps_geometry_on_decoder_only():
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

    geometry = {"tile_size": 256, "tile_min_overlap": 16}
    stages = []

    def video_factory(*, decode_tiling, encode_only=False, **kwargs):
        if encode_only and decode_tiling:
            raise ValueError("video_vae_decode requires the native MiniMax-H3 video decoder")
        stages.append((encode_only, decode_tiling))
        return SimpleNamespace()

    pipeline = SimpleNamespace(
        _file_backed_vae_factories=(partial(video_factory, decode_tiling=geometry), lambda **kwargs: SimpleNamespace()),
        video_vae=None,
        audio_vae=None,
        vae=None,
        _release_stage_cache=lambda: None,
    )
    for encode_only in (True, False):
        with MiniMaxH3Pipeline._file_backed_vaes(pipeline, encode_only=encode_only):
            assert pipeline.video_vae is not None
        assert pipeline.video_vae is pipeline.audio_vae is pipeline.vae is None
    assert stages == [(True, None), (False, geometry)]


def test_synchronized_wave_cost_rejects_more_tile_work():
    pool = make_native_plan(tiles=10, chunks=3, limit=4, ranks=4)
    assert sum(max(sum(map(len, rank)) for rank in wave) for wave in pool.wave_plans) == 10
    assert max(map(len, pool.native_indices)) * pool.chunks == 9
    assert pool.native_fallback
    assert pool.stats["status"] == "native-group-no-gain"

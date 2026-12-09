# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.diffusion.models.minimax_h3.vae_decode_helpers import TemporalAdapter
from vllm_omni.diffusion.models.minimax_h3 import vae_reshape

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("entry", ["decode_latent", "decode_with_chunks"])
@pytest.mark.parametrize("tokens", [9, 10])
def test_native_temporal_storage_preserves_affine_input_and_padding(monkeypatch, entry, tokens):
    adapter = TemporalAdapter()
    value = torch.arange(2 * tokens * 3, dtype=torch.float32).reshape(1, 2, tokens, 3, 1)
    scale = torch.tensor([3.0, 7.0]).reshape(1, 2, 1, 1, 1)
    shift = torch.tensor([0.1, -0.3]).reshape(1, 2, 1, 1, 1)
    conversions = []

    def denormalize(latent):
        conversions.append(1)
        return latent * scale + shift

    monkeypatch.setattr(adapter, "_denormalize_latent", denormalize)
    expected = adapter.decode_latent(value)
    assert conversions == [1]
    conversions.clear()
    prepared = value * scale + shift
    padding = -tokens % adapter.model.tokens_chunk_size
    observed = []
    original = vae_reshape._TilePool._tile
    original_frame_plan = adapter.model._decode_temporal_output_frame_plan

    def tile(pool, item):
        storage = pool.latent
        assert storage.shape[2] == tokens + padding
        assert torch.equal(storage[:, :, :tokens].contiguous().view(torch.uint8), prepared.view(torch.uint8))
        if padding:
            tail = prepared[:, :, -1:].repeat(1, 1, padding, 1, 1)
            assert torch.equal(storage[:, :, tokens:].contiguous().view(torch.uint8), tail.view(torch.uint8))
        observed.append(storage.data_ptr())
        return original(pool, item)

    monkeypatch.setattr(vae_reshape._TilePool, "_tile", tile)
    adapter._h3_decode_tile_batch_size = 8
    if entry == "decode_latent":
        actual = adapter.decode_latent(latent=value)
    else:
        chunks: list[torch.Tensor] = []
        adapter.decode_with_chunks(z=value, on_chunk=chunks.append)
        actual = torch.cat(chunks, dim=2)
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
    assert conversions == [1]
    assert observed and len(set(observed)) == 1
    assert adapter.model._h3_vae_reshape_last_stats["status"] == "complete"
    assert "tiled_decode" not in adapter.model.__dict__
    assert adapter.model._decode_temporal_output_frame_plan == original_frame_plan
    assert adapter._denormalize_latent is denormalize

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project


import pytest
import torch
import torch.distributed as dist

from tests.diffusion.models.minimax_h3.vae_decode_helpers import make_decoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def decoder(monkeypatch):
    return make_decoder(monkeypatch, device_type="npu", config={"tile_batch_size": 6})


@pytest.mark.parametrize("tokens", [9, 10])
def test_public_decode_keeps_adapter_methods_and_uses_native_storage(decoder, tokens):
    value = torch.arange(tokens * 3, dtype=torch.float32).reshape(1, 1, tokens, 3, 1)
    expected = value * 2 + 0.25 + 1
    methods = {"decode_latent", "decode_with_chunks", "_denormalize_latent"}
    assert methods.isdisjoint(vars(decoder))
    full = decoder.decode_latent(latent=value)
    assert decoder.model._h3_vae_reshape_last_stats["status"] == "complete"
    assert torch.equal(full.view(torch.uint8), expected.view(torch.uint8))

    chunks = []

    def collect(chunk):
        assert methods.isdisjoint(vars(decoder))
        chunks.append(chunk)

    decoder.decode_with_chunks(z=value, on_chunk=collect)
    assert decoder.model._h3_vae_reshape_last_stats["status"] == "complete"
    assert torch.equal(torch.cat(chunks, dim=2).view(torch.uint8), expected.view(torch.uint8))
    assert methods.isdisjoint(vars(decoder))


def test_chunk_callback_error_is_synchronized_before_packing_cleanup(decoder, monkeypatch):
    monkeypatch.setattr(decoder, "is_distributed_enabled", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, group: None)
    monkeypatch.setattr(dist, "get_global_rank", lambda group, rank: 0)
    failure_flags = []

    def broadcast(tensor, src, group):
        assert "tiled_decode" in vars(decoder.model)
        failure_flags.append(tensor.item())

    def fail(frames):
        raise RuntimeError("sink failed")

    monkeypatch.setattr(dist, "broadcast", broadcast)
    latent = torch.zeros(1, 1, 9, 3, 1)
    with pytest.raises(RuntimeError, match="sink failed"):
        decoder.decode_with_chunks(z=latent, on_chunk=fail)
    assert failure_flags == [1]
    assert "tiled_decode" not in vars(decoder.model)
    assert "_run_tile_tasks" not in vars(decoder.model)

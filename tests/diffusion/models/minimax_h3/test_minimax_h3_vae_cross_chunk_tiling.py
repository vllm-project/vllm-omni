# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import logging
import types

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from benchmarks.diffusion.minimax_h3_vae_precision import compare
from tests.diffusion.models.minimax_h3.vae_decode_helpers import _NativeAdapter, make_decoder
from vllm_omni.diffusion.models.minimax_h3 import vae_reshape as reshape_module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens_chunk_size = 2
        self.token_overlap = 0
        self.token_drop = 0
        self.vae_ratio = 1
        self.parallel_tiling = False
        self.h3_component_parallel = False
        self._h3_component_group_supported = True
        self.use_3d_conv = True
        self.use_vit_decoder = True
        self.decoder_tiling = True
        self.decoder = types.SimpleNamespace(spatial_parallel=False)
        self.isolated_first_frame = False
        self.isolated_last_frame = False

    def split_tiles(self, length, latent_space):
        assert latent_space is True
        starts = [0, 2]
        lengths = [2, 2]
        overlaps = [0, 0]
        return starts, lengths, overlaps

    def decode(self, z):
        return z.sum().reshape(1)

    def _run_tile_tasks(self, tiles, tile_indices, forward_fn, stack_tiling, cls_agg=None):
        return [forward_fn(tiles[index]) for index in tile_indices]

    def tiled_decode(self, clip):
        ordered = self._run_tile_tasks([], [], self.decode, True)
        if not ordered:
            return torch.zeros(1)
        return torch.stack([value.reshape(()) for value in ordered])

    def _skip_decode_output(self):
        return False


class _FakeAdapter(_NativeAdapter):
    def __init__(self):
        self.model = _FakeModel()
        self.model.eval()
        self.rank, self.size = 0, 1
        self._h3_decode_tile_batch_size = 4

    def _decode(self, denormalized):
        step = self.model.tokens_chunk_size
        chunks = (denormalized.shape[2] + self.model.token_drop) // step - int(self.model.token_drop > 0)
        outputs = []
        for chunk in range(chunks):
            clip = denormalized[:, :, chunk * step : (chunk + 1) * step]
            outputs.append(self.model.tiled_decode(clip))
        return torch.cat(outputs)


def _expected_tile_sums(latent):
    step = 2
    rows = [0, 2]
    cols = [0, 2]
    expected = []
    for chunk in range(latent.shape[2] // step):
        for row in rows:
            for col in cols:
                expected.append(
                    float(latent[:, :, chunk * step : (chunk + 1) * step, row : row + 2, col : col + 2].sum())
                )
    return expected


def test_disabled_decoder_keeps_native_entrypoints(monkeypatch):
    adapter = make_decoder(monkeypatch, device_type="npu", config=None)
    assert adapter.decode_latent.__func__ is type(adapter).decode_latent
    assert adapter._h3_decode_tile_batch_size is None


def test_configured_decoder_completes_the_native_plan():
    adapter = _FakeAdapter()

    latent = torch.arange(1, 65, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    output = adapter.decode_latent(latent)
    expected = torch.tensor(_expected_tile_sums(latent))
    assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8))

    stats = adapter.model._h3_vae_reshape_last_stats
    assert stats["active"] is True
    assert stats["status"] == "complete"
    assert stats["chunks"] == 2
    assert stats["tiles"] == 4
    assert stats["total_items"] == 8
    assert stats["wave_items"] == [4, 4]
    assert stats["local_batch_sizes"] == [4, 4]
    assert stats["idle_item_slots"] == 0
    assert adapter.model.parallel_tiling is False
    assert "_run_tile_tasks" not in adapter.model.__dict__


def test_decode_with_chunks_uses_the_same_scheduler():
    adapter = _FakeAdapter()
    latent = torch.arange(1, 65, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    received: list[torch.Tensor] = []
    adapter.decode_with_chunks(latent, on_chunk=received.append)
    assert len(received) == 1
    expected = torch.tensor(_expected_tile_sums(latent))
    assert torch.equal(received[0].view(torch.uint8), expected.view(torch.uint8))
    assert adapter.model._h3_vae_reshape_last_stats["status"] == "complete"


def test_unsupported_geometry_keeps_the_native_path():
    adapter = _FakeAdapter()
    adapter.model.isolated_first_frame = True
    latent = torch.arange(1, 65, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    adapter.decode_latent(latent)
    stats = adapter.model._h3_vae_reshape_last_stats
    assert stats["active"] is False
    assert "unsupported" in stats["reason"]


def test_wrong_clip_length_is_rejected():
    adapter = _FakeAdapter()
    pool = reshape_module._TilePool(adapter, torch.zeros(1, 1, 4, 4, 4), all_outputs=False)
    with pytest.raises(RuntimeError, match="native temporal plan"):
        pool.decode_chunk(torch.zeros(1, 1, 1, 4, 4))


def test_original_checkpoint_does_not_need_a_private_component_marker():
    adapter = _FakeAdapter()
    del adapter.model._h3_component_group_supported
    assert reshape_module._supported(adapter.model, torch.zeros(1, 1, 4, 4, 4), stack_tiling=False)


def test_native_stacked_batches_keep_their_original_path():
    adapter = _FakeAdapter()
    assert not reshape_module._supported(adapter.model, torch.zeros(1, 1, 4, 4, 4), stack_tiling=True)


class _BatchSensitiveProjection(nn.Linear):
    def __init__(self):
        super().__init__(1, 1)
        self.calls = []

    def forward(self, value):
        self.calls.append(value.shape[0])
        return value + (0.25 if value.shape[0] > 1 else 0.0)


@pytest.mark.parametrize("batch", [3, 4])
def test_ffn_projection_keeps_reference_batch_and_restores_forward(batch):
    projection = _BatchSensitiveProjection()
    model = types.SimpleNamespace(
        decoder=types.SimpleNamespace(
            transformer_blocks=[types.SimpleNamespace(ff=types.SimpleNamespace(w1=projection))]
        )
    )
    value = torch.arange(batch, dtype=torch.float32).reshape(batch, 1, 1)
    assert not torch.equal(projection(value), value)
    projection.calls.clear()
    with reshape_module._reference_ffn_projection_batches(model, 1):
        result = projection(value)
    assert torch.equal(result, value)
    assert projection.calls == [1] * batch
    assert "forward" not in projection.__dict__
    assert not torch.equal(projection(value), value)


def test_ffn_projection_restores_forward_on_failure():
    projection = _BatchSensitiveProjection()
    model = types.SimpleNamespace(
        decoder=types.SimpleNamespace(
            transformer_blocks=[types.SimpleNamespace(ff=types.SimpleNamespace(w1=projection))]
        )
    )
    with pytest.raises(RuntimeError, match="consumer failed"):
        with reshape_module._reference_ffn_projection_batches(model, 1):
            raise RuntimeError("consumer failed")
    assert "forward" not in projection.__dict__


def test_precision_comparator_checks_float_bits_including_signed_zero():
    result = compare(torch.tensor([-0.0]), torch.tensor([0.0]))
    assert result["different_values"] == 0
    assert result["different_bytes"] == 1
    assert result["bit_exact"] is False


def _gather_worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        adapter = _FakeAdapter()
        pool = reshape_module._TilePool(adapter, torch.zeros(1, 1, 4, 4, 4), all_outputs=True)
        pool.state = {"sp_process_group": dist.group.WORLD}
        pool.rank, pool.size = rank, 2
        for count in (1, 2, 3, 4, 7, 8):
            outputs = [torch.full((1,), float(item), dtype=torch.float64) for item in range(rank, count, 2)]
            gathered = pool._gather(outputs, count)
            torch.testing.assert_close(torch.cat(gathered), torch.arange(count, dtype=torch.float64), atol=0, rtol=0)
    finally:
        dist.destroy_process_group()


def test_gather_restores_round_robin_order_with_empty_tail_ranks(tmp_path):
    mp.spawn(_gather_worker, args=(f"file://{tmp_path / 'gather-store'}",), nprocs=2, join=True)


@pytest.mark.parametrize("device", ["xpu", "cuda", "cpu", None])
@pytest.mark.parametrize("config", [None, {"tile_batch_size": 4}])
def test_packing_is_disabled_on_untested_devices(monkeypatch, caplog, device, config):
    caplog.set_level(logging.INFO)
    adapter = make_decoder(monkeypatch, device_type=device, config=config)
    assert adapter.decode_latent.__func__ is type(adapter).decode_latent
    assert adapter._h3_decode_tile_batch_size is None
    skipped = f"H3_VAE_RESHAPE not installed: device {device} is outside the validated npu envelope"
    assert caplog.messages.count(skipped) == (1 if config else 0)


def test_unstacked_path_consults_the_projection_check():
    adapter = _FakeAdapter()
    adapter.model.decoder = types.SimpleNamespace(
        spatial_parallel=False,
        transformer_blocks=[types.SimpleNamespace(ff=types.SimpleNamespace(w2=nn.Identity()))],
    )
    latent = torch.zeros(1, 1, 4, 4, 4)
    with reshape_module._cross_chunk_tiling(adapter, latent, all_outputs=False):
        assert "tiled_decode" not in adapter.model.__dict__
    assert adapter.model._h3_vae_reshape_last_stats["reason"] == "replaced reference projection"

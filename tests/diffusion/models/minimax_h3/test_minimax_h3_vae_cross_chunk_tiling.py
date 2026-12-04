# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU scheduling tests for the MiniMax-H3 cross-chunk tile decoder."""

import importlib.util
import types
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from vllm_omni.diffusion.models.minimax_h3 import vae_reshape as reshape_module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _FakeModel(nn.Module):
    def __init__(self) -> None:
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


class _FakeAdapter:
    def __init__(self) -> None:
        self.model = _FakeModel()
        self.model.eval()
        self.config_dict = {"latent_channels": 1, "latents_mean": [0.0], "latents_std": [1.0]}
        self._device_target = types.SimpleNamespace(type="npu")

    def _native_parallel_state(self):
        return {"sp_size": 1, "sp_rank": 0, "sp_process_group": None}

    def _denormalize_latent(self, latent):
        return latent

    def _native_decode(self, latent):
        denormalized = self._denormalize_latent(latent)
        step = self.model.tokens_chunk_size
        chunks = (denormalized.shape[2] + self.model.token_drop) // step - int(self.model.token_drop > 0)
        outputs = []
        for chunk in range(chunks):
            clip = denormalized[:, :, chunk * step : (chunk + 1) * step]
            outputs.append(self.model.tiled_decode(clip))
        return torch.cat(outputs)

    def decode_latent(self, latent):
        return self._native_decode(latent)

    def decode_with_chunks(self, z, *, on_chunk):
        result = self._native_decode(z)
        on_chunk(result)


def _expected_tile_sums(latent: torch.Tensor) -> list[float]:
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


def test_install_is_a_noop_when_disabled(monkeypatch):
    monkeypatch.delenv("H3_VIDEO_DECODER_CROSS_CHUNK", raising=False)
    adapter = _FakeAdapter()
    original = adapter.decode_latent
    reshape_module.install_cross_chunk_tiling(adapter)
    assert getattr(adapter.decode_latent, "__func__") is getattr(original, "__func__")
    assert getattr(adapter.decode_latent, "__self__") is getattr(original, "__self__")
    assert getattr(adapter, "_h3_vae_reshape_installed", False) is False


def test_install_wraps_entrypoints_and_completes_the_native_plan(monkeypatch):
    monkeypatch.setenv("H3_VIDEO_DECODER_CROSS_CHUNK", "1")
    monkeypatch.setenv("H3_VIDEO_DECODER_TILE_BATCHING", "1")
    monkeypatch.setenv("H3_VIDEO_DECODER_TILE_BATCH_SIZE", "4")
    adapter = _FakeAdapter()
    original_latent = adapter.decode_latent
    original_chunks = adapter.decode_with_chunks
    reshape_module.install_cross_chunk_tiling(adapter)
    assert getattr(adapter, "_h3_vae_reshape_installed") is True
    assert adapter.decode_latent is not original_latent
    assert adapter.decode_with_chunks is not original_chunks

    latent = torch.arange(1, 65, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    output = adapter.decode_latent(latent)
    torch.testing.assert_close(output, torch.tensor(_expected_tile_sums(latent)))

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


def test_decode_with_chunks_uses_the_same_scheduler(monkeypatch):
    monkeypatch.setenv("H3_VIDEO_DECODER_CROSS_CHUNK", "1")
    monkeypatch.setenv("H3_VIDEO_DECODER_TILE_BATCHING", "1")
    monkeypatch.setenv("H3_VIDEO_DECODER_TILE_BATCH_SIZE", "4")
    adapter = _FakeAdapter()
    reshape_module.install_cross_chunk_tiling(adapter)
    latent = torch.arange(1, 65, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    received: list[torch.Tensor] = []
    adapter.decode_with_chunks(latent, on_chunk=received.append)
    assert len(received) == 1
    torch.testing.assert_close(received[0], torch.tensor(_expected_tile_sums(latent)))
    assert adapter.model._h3_vae_reshape_last_stats["status"] == "complete"


def test_unsupported_geometry_keeps_the_native_path(monkeypatch):
    monkeypatch.setenv("H3_VIDEO_DECODER_CROSS_CHUNK", "1")
    adapter = _FakeAdapter()
    adapter.model.isolated_first_frame = True
    reshape_module.install_cross_chunk_tiling(adapter)
    latent = torch.arange(1, 65, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    adapter.decode_latent(latent)
    stats = adapter.model._h3_vae_reshape_last_stats
    assert stats["active"] is False
    assert "unsupported" in stats["reason"]


def test_wrong_clip_length_is_rejected(monkeypatch):
    monkeypatch.setenv("H3_VIDEO_DECODER_TILE_BATCHING", "1")
    monkeypatch.setenv("H3_VIDEO_DECODER_TILE_BATCH_SIZE", "4")
    adapter = _FakeAdapter()
    pool = reshape_module._TilePool(adapter, torch.zeros(1, 1, 4, 4, 4), all_outputs=False)
    with pytest.raises(RuntimeError, match="native temporal plan"):
        pool.decode_chunk(torch.zeros(1, 1, 1, 4, 4))


def test_original_checkpoint_does_not_need_a_private_component_marker():
    adapter = _FakeAdapter()
    del adapter.model._h3_component_group_supported
    assert reshape_module._supported(adapter.model, torch.zeros(1, 1, 4, 4, 4))


def test_native_stacked_batches_keep_their_original_path():
    adapter = _FakeAdapter()
    adapter.model.stack_tiling = True
    assert not reshape_module._supported(adapter.model, torch.zeros(1, 1, 4, 4, 4))


class _BatchSensitiveProjection(nn.Linear):
    def __init__(self):
        super().__init__(1, 1)
        self.calls: list[int] = []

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
    path = Path(__file__).resolve().parents[4] / "benchmarks/diffusion/minimax_h3_vae_precision.py"
    spec = importlib.util.spec_from_file_location("h3_precision_benchmark", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = getattr(module, "compare")(torch.tensor([-0.0]), torch.tensor([0.0]))
    assert result["different_values"] == 0
    assert result["different_bytes"] > 0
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
def test_install_is_a_noop_on_untested_devices(monkeypatch, device):
    monkeypatch.setenv("H3_VIDEO_DECODER_CROSS_CHUNK", "1")
    adapter = _FakeAdapter()
    if device is None:
        del adapter._device_target
    else:
        adapter._device_target = types.SimpleNamespace(type=device)
    original = adapter.decode_latent
    reshape_module.install_cross_chunk_tiling(adapter)
    assert getattr(adapter.decode_latent, "__func__") is getattr(original, "__func__")
    assert getattr(adapter, "_h3_vae_reshape_installed", False) is False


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


def test_active_packing_denormalizes_once(monkeypatch):
    """Keep one native conversion for both packed public entry points."""
    monkeypatch.setenv("H3_VIDEO_DECODER_CROSS_CHUNK", "1")
    monkeypatch.setenv("H3_VIDEO_DECODER_TILE_BATCHING", "1")
    monkeypatch.setenv("H3_VIDEO_DECODER_TILE_BATCH_SIZE", "4")
    adapter = _FakeAdapter()
    calls = []
    adapter._denormalize_latent = (  # type: ignore[method-assign]
        lambda latent: calls.append(1) or latent  # type: ignore[func-returns-value]
    )
    latent = torch.arange(1, 65, dtype=torch.float32).reshape(1, 1, 4, 4, 4)
    adapter.decode_latent(latent)
    native_calls = len(calls)
    assert native_calls == 1
    reshape_module.install_cross_chunk_tiling(adapter)
    for entry in ("decode_latent", "decode_with_chunks"):
        calls.clear()
        if entry == "decode_latent":
            actual = adapter.decode_latent(latent=latent)
        else:
            output: list[torch.Tensor] = []
            adapter.decode_with_chunks(z=latent, on_chunk=output.append)
            assert len(output) == 1
            actual = output[0]
        expected = torch.tensor(_expected_tile_sums(latent))
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
        assert adapter.model._h3_vae_reshape_last_stats["active"] is True
        assert adapter.model._h3_vae_reshape_last_stats["status"] == "complete"
        assert len(calls) == 1

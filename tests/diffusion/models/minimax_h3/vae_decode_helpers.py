# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import weakref
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch import nn

from vllm_omni.diffusion.models.minimax_h3 import vae
from vllm_omni.diffusion.models.minimax_h3 import vae_reshape as module
from vllm_omni.diffusion.models.minimax_h3.temporal_chunks import decode_temporal_chunks


class _PositionSensitiveProjection(nn.Linear):
    def __init__(self):
        super().__init__(1, 1)
        self.calls = []

    def forward(self, value):
        self.calls.append(value.shape[0])
        position = torch.arange(value.shape[0], dtype=value.dtype).reshape(-1, 1, 1)
        return value + value.shape[0] * 0.25 + position


class _NativeModel(nn.Module):
    def __init__(self, rank=0, size=1):
        super().__init__()
        self.tokens_chunk_size = 2
        self.token_overlap = self.token_drop = 0
        self.vae_ratio = 1
        self.parallel_tiling = size > 1
        self.stack_tiling = True
        self.use_3d_conv = self.use_vit_decoder = self.decoder_tiling = True
        self.isolated_first_frame = self.isolated_last_frame = False
        self.decoder = nn.Module()
        self.decoder.spatial_parallel = False
        block = nn.Module()
        block.ff = nn.Module()
        block.ff.w1 = _PositionSensitiveProjection()
        self.decoder.transformer_blocks = nn.ModuleList([block])
        self.rank, self.size = rank, size
        self.eval()

    def split_tiles(self, length, latent_space):
        assert latent_space
        count = 3 if length == 3 else 1
        return list(range(count)), [1] * count, [0] * count

    def _local_tile_indices(self, count, rank, size):
        return list(range(rank, count, size))

    def decode(self, value):
        features = value.sum(dim=(1, 2, 3, 4)).reshape(-1, 1, 1)
        return self.decoder.transformer_blocks[0].ff.w1(features)

    def _run_tile_tasks(self, tiles, indices, forward, stacked, cls_agg=None):
        if stacked and indices:
            batch = tiles[0].shape[0]
            output = forward(torch.cat([tiles[i] for i in indices], dim=0))
            return list(output.unflatten(0, (len(indices), batch)).unbind(dim=0))
        return [forward(tiles[i]) for i in indices]

    def tiled_decode(self, clip):
        tiles = [clip[..., row : row + 1, :] for row in range(3)]
        size = self.size if self.parallel_tiling else 1
        rank = self.rank if self.parallel_tiling else 0
        indices = self._local_tile_indices(3, rank, size)
        results = self._run_tile_tasks(tiles, indices, self.decode, True)
        if size > 1:
            gathered = [None] * size
            dist.all_gather_object(gathered, results)
            results = [gathered[item % size][item // size] for item in range(3)]
        return torch.cat(results, dim=1).squeeze(-1)

    def _skip_decode_output(self):
        return False


class _NativeAdapter:
    def __init__(self, rank=0, size=1):
        self.model = _NativeModel(rank, size)
        self.rank, self.size = rank, size
        self._h3_decode_tile_batch_size = None

    def _native_parallel_state(self):
        return {
            "sp_size": self.size,
            "sp_rank": self.rank,
            "sp_process_group": dist.group.WORLD if self.size > 1 else None,
        }

    def _denormalize_latent(self, latent):
        return latent

    def _decoder_tile_grid_uniform(self, latent):
        return True

    def _decode(self, latent):
        return torch.cat(
            [self.model.tiled_decode(latent[:, :, i : i + 2]) for i in range(0, latent.shape[2], 2)], dim=1
        )

    @torch.inference_mode()
    def decode_latent(self, latent):
        with ExitStack() as tiles:
            return self._decode(module.prepare_decode_latent_with_tiling(self, latent, tiles, all_outputs=False))

    @torch.inference_mode()
    def decode_with_chunks(self, z, *, on_chunk):
        with ExitStack() as tiles:
            on_chunk(self._decode(module.prepare_decode_latent_with_tiling(self, z, tiles, all_outputs=True)))


class _PlanModel:
    tokens_chunk_size = 5
    token_overlap = 2
    token_drop = 3
    vae_ratio = 1
    parallel_tiling = True
    stack_tiling = True

    def __init__(self, tiles):
        self.tiles = tiles

    def split_tiles(self, length, decoder):
        return (list(range(self.tiles)), [1] * self.tiles, []) if length > 1 else ([0], [1], [])

    def _local_tile_indices(self, count, rank, size):
        return list(range(rank, count, size))

    def tiled_decode(self, clip):
        return clip


def make_native_plan(tiles, chunks, limit, *, ranks=8):
    adapter = SimpleNamespace(
        model=_PlanModel(tiles),
        _native_parallel_state=lambda: {"sp_size": ranks, "sp_rank": 0},
        _h3_decode_tile_batch_size=limit,
    )
    latent = torch.zeros(1, 1, 5 * chunks + 2, 2, 1)
    pool = module._BalancedNativeStackTilePool(adapter, latent, all_outputs=True)
    pool._initialize_native_plan()
    return pool


class TemporalModel(_NativeModel):
    def __init__(self):
        super().__init__()
        self.vae_ratio_t = 1
        self.frame_pre_padding = self.frame_overlap = 0
        self.native_calls = 0

    def split_tiles(self, length, latent_space):
        return list(range(length)), [1] * length, [0] * length

    def decode(self, value):
        return value + 1

    def tiled_decode(self, clip):
        self.native_calls += 1
        tiles = [clip[..., row : row + 1, :] for row in range(clip.shape[-2])]
        outputs = self._run_tile_tasks(tiles, list(range(len(tiles))), self.decode, self.stack_tiling)
        return torch.cat(outputs, dim=-2)

    def _adaptive_decode(self, clip):
        return self.tiled_decode(clip)

    def decode_base(self, latent):
        return decode_temporal_chunks(self, latent, None)


class TemporalAdapter(vae.MiniMaxH3VideoVAE):
    def __init__(self):
        nn.Module.__init__(self)
        self.parallel_size = 1
        self.model = TemporalModel()
        self.model.processor = SimpleNamespace(revert_tensor=lambda frames: frames)
        self._h3_decode_tile_batch_size = None
        self.model._decode_temporal_output_frame_plan = self.frame_plan
        self.stack_decode_tiles = True
        self.max_stacked_decode_tiles = 7
        self.parallel_state = {"sp_size": 1, "sp_rank": 0, "sp_process_group": None}
        self.converted = None

    def _native_parallel_state(self):
        return self.parallel_state

    def _denormalize_latent(self, latent):
        value = latent * 1.7 + 0.3
        self.converted = weakref.ref(value.untyped_storage())
        return value

    def frame_plan(self, latent, *args):
        padding = args[-1]
        return latent.shape[2], padding, latent.shape[2] - padding


class _Checkpoint(TemporalModel):
    def _all_gather_tiled_results(self, *args, **kwargs):
        pytest.fail("single-rank decode entered the native tile gather")

    def _decode_temporal_output_frame_plan(self, z, head, tail, num_chunks, padding):
        return z.shape[2], padding, z.shape[2] - padding


def make_decoder(monkeypatch, *, device_type, config):
    remote = nn.Module()
    remote.model = _Checkpoint()
    remote.model.processor = SimpleNamespace(revert_tensor=lambda z: z)
    remote.model.decoder_tile_size = 256
    remote.model.decoder_tile_overlap_min = 64
    normalization = {"latent_channels": 1, "latents_mean": [0.25], "latents_std": [2.0]}
    monkeypatch.setattr(vae, "_load_component_config", lambda path: normalization)
    monkeypatch.setattr(vae, "_check_trust_remote_code", lambda *args: None)
    monkeypatch.setattr(vae, "_load_remote_component", lambda *args, **kwargs: remote)
    monkeypatch.setattr(vae, "install_h3_vae_optimizations", lambda *args, **kwargs: None)
    monkeypatch.setattr(vae.MiniMaxH3VideoVAE, "_build_residency_stagers", lambda *args: None)
    group = {"sp_size": 1, "sp_rank": 0, "sp_process_group": object()}
    monkeypatch.setattr(vae.MiniMaxH3VideoVAE, "_native_parallel_state", lambda self: group)
    if device_type == "xpu":
        for name in ("H3_VAE_XEFMHA", "H3_VAE_COMPILE", "H3_VAE_FP16_WEIGHTS"):
            monkeypatch.setenv(name, "0")
    return vae.MiniMaxH3VideoVAE(
        "test-checkpoint",
        device=SimpleNamespace(type=device_type),
        load_device=torch.device("cpu"),
        decode_tiling=config,
    )

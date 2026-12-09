# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.vae_encode_tiling import (
    configure_video_encode_tiling,
    encode_clip_group,
    reference_video_tile_batching,
    reference_video_tile_geometry,
)
from vllm_omni.diffusion.models.minimax_h3.vae_temporal import _encode_temporal_tail_pad

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _TileEncoder(nn.Module):
    tile_size = decoder_tile_size = 256
    tile_overlap_min = decoder_tile_overlap_min = 64
    vae_ratio = 16
    encoder_tiling = parallel_tiling = True
    encoder_parallel = False
    isolated_first_frame = isolated_last_frame = isolated_key_frame = False
    frame_pre_padding = token_drop = 0
    clip_length = 2

    def __init__(self):
        super().__init__()
        self.encoder = nn.Identity()
        self.calls: list[list[int]] = []

    def encode(self, tile_batch):
        self.calls.append(tile_batch[:, 0, 0, 0, 0].tolist())
        return tile_batch + 1

    def decode(self, tile_batch):
        return tile_batch - 1

    def _run_tile_tasks(self, tiles, indices, forward_fn, stack_tiling, cls_agg=None):
        local_tiles = [tiles[index] for index in indices]
        if cls_agg is not None:
            cls_agg.cls_tokens.extend(tile[:, 0, 0, 0, 0] + 10 for tile in local_tiles)
        if stack_tiling:
            return list(forward_fn(torch.cat(local_tiles)).split(tiles[0].shape[0]))
        return [forward_fn(tile) for tile in local_tiles]

    def _adaptive_encode(self, frames):
        tiles = frames.split(1, dim=-1)
        agg = SimpleNamespace(cls_tokens=[])
        encoded = self._run_tile_tasks(tiles, range(len(tiles)), self.encode, False, agg)
        self.cls_tokens = agg.cls_tokens
        return torch.cat(encoded, dim=-1)


def test_reference_encode_batches_across_clips_without_changing_tile_order():
    model = _TileEncoder()
    video = torch.arange(10).reshape(1, 1, 5, 1, 2)
    baseline = _encode_temporal_tail_pad(model, video)
    geometry = configure_video_encode_tiling(model, batch_size=4, tile_size=288, tile_overlap=16)
    model.calls.clear()
    with reference_video_tile_geometry(model, geometry), reference_video_tile_batching(4):
        encoded = _encode_temporal_tail_pad(model, video)
        assert model.calls == [[0, 4, 1, 5], [8, 9]]
        tile = video[..., :1]
        torch.testing.assert_close(model._run_tile_tasks([tile], [0], model.decode, False), [tile - 1])
        assert (model.tile_size, model.tile_overlap_min) == (288, 16)
    torch.testing.assert_close(encoded, baseline, rtol=0, atol=0)
    model.calls.clear()
    torch.testing.assert_close(_encode_temporal_tail_pad(model, video), baseline, rtol=0, atol=0)
    assert model.calls == [[0], [1], [4], [5], [8], [9]]
    assert (model.tile_size, model.tile_overlap_min) == (256, 64)
    assert (model.decoder_tile_size, model.decoder_tile_overlap_min) == (256, 64)


def _check_distributed_clip_encode(rank, rendezvous):
    world_size = 3
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
    )
    try:
        model = _TileEncoder()
        configure_video_encode_tiling(model, batch_size=4, tile_size=None, tile_overlap=None)
        for tile_count, per_rank in (
            (1, ([0, 2], [1, 3], [])),
            (2, ([0, 4, 3, 7], [1, 5], [2, 6])),
        ):
            frames = torch.arange(4 * tile_count).reshape(4, 1, 1, 1, tile_count)
            model.calls.clear()
            with reference_video_tile_batching(4, dist.group.WORLD):
                encoded = encode_clip_group(model, frames, clip_count=2)
            assert [sample for batch in model.calls for sample in batch] == per_rank[rank]
            torch.testing.assert_close(encoded, frames + 1, rtol=0, atol=0)
            torch.testing.assert_close(torch.stack(model.cls_tokens, dim=-1), frames[:, 0, 0, 0] + 10, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def test_clip_tile_gather_keeps_sample_order_with_idle_ranks(tmp_path):
    mp.spawn(_check_distributed_clip_encode, args=((tmp_path / "tile-group").as_uri(),), nprocs=3)


@pytest.mark.parametrize(
    ("batch", "size", "overlap"),
    [(0, None, None), (True, None, None), (1, 0, 16), (1, 256, 0), (1, 256, 256), (1, 256, 17), (1, 0.5, 16)],
)
def test_invalid_encode_tile_config(batch, size, overlap):
    model = nn.Identity()
    model.vae_ratio = 16
    with pytest.raises(ValueError):
        configure_video_encode_tiling(model, batch_size=batch, tile_size=size, tile_overlap=overlap)


def test_reference_encode_rejects_zero_aligned_tile_extent():
    model = nn.Identity()
    model.isolated_first_frame = False
    with pytest.raises(ValueError, match="non-zero spatial dimensions after alignment"):
        _encode_temporal_tail_pad(model, torch.empty(1, 3, 2, 0, 16))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Reference-only tile options and metadata collectives preserve their scope."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE
from vllm_omni.diffusion.models.minimax_h3.vae_encode_tiling import _gather_clip_results, active_tile_batch
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import _encode_guide_frames, encode_media

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_guide_clip_keeps_checkpoint_geometry_and_batching():
    adapter = MiniMaxH3VideoVAE.__new__(MiniMaxH3VideoVAE)
    nn.Module.__init__(adapter)
    adapter.model = SimpleNamespace(tile_size=256, tile_overlap_min=64)
    adapter.parallel_size = 1
    adapter.encode_tile_geometry = (288, 16)
    adapter.encode_tile_batch_size = 4
    observed = []

    class GuideEncoder:
        def encode_video(self, frames, *, reference=True):
            with adapter._video_encode_tiling(frames, torch.device("cpu"), reference=reference):
                observed.append(
                    (adapter.model.tile_size, adapter.model.tile_overlap_min, active_tile_batch.get().batch_size)
                )
            return torch.zeros(1, 96), (1, 2, 2)

    guide = SimpleNamespace(frames=torch.zeros(2, 32, 32, 3, dtype=torch.uint8), is_clip=True)
    actual = _encode_guide_frames(guide, GuideEncoder(), 32, 32)
    assert actual.shape == (1, 96)
    assert observed == [(256, 64, 1)]
    observed.clear()
    media = SimpleNamespace(
        video_audios=[],
        audios=[],
        audio_mode="free",
        num_frames=2,
        images=[],
        videos=[],
        video_edit=guide.frames,
        timeline_guides=[],
        latent_t=1,
        height=32,
        width=32,
    )
    assert encode_media(media, video_vae=GuideEncoder(), audio_vae=None, emit_conditioning=False) is None
    assert observed == [(256, 64, 1)]
    observed.clear()
    media.videos = [guide.frames]
    media.video_edit = None
    encode_media(media, video_vae=GuideEncoder(), audio_vae=None, emit_conditioning=False)
    assert observed == [(288, 16, 4)]
    assert (adapter.model.tile_size, adapter.model.tile_overlap_min) == (256, 64)


def _check_metadata_subgroup(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=30))
    try:
        ranks = [1, 2, 3]
        data_group = dist.new_group(ranks=ranks, backend="gloo")
        cpu_group = dist.new_group(ranks=ranks, backend="gloo")
        if rank in ranks:
            group_rank = dist.get_rank(data_group)
            local = [torch.tensor([group_rank, group_rank + 10])] if group_rank < 2 else []
            gathered, cls = _gather_clip_results(local, [], 1, 2, data_group, torch.device("cpu"), cpu_group=cpu_group)
            assert torch.equal(gathered[0], torch.tensor([0, 1, 10, 11]))
            assert cls == []
            inconsistent = [torch.zeros(3 if group_rank == 0 else 2)]
            with pytest.raises(ValueError, match="different per-task tensor layouts"):
                _gather_clip_results(inconsistent, [], 1, 3, data_group, torch.device("cpu"), cpu_group=cpu_group)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_metadata_uses_matching_host_subgroup_with_idle_rank(tmp_path):
    mp.spawn(_check_metadata_subgroup, args=((tmp_path / "reference-group").as_uri(),), nprocs=4)

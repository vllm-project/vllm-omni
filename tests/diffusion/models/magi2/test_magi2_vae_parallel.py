# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Full-frame vs tiled Wan2.2 encoder, using reduced channel counts on CPU."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_omni.diffusion.models.lance.wan_vae import LanceWanVAE, WanVAE_
from vllm_omni.diffusion.models.magi2.vae_parallel import _WanEncoder, encode_parallel

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@torch.no_grad()
def _vae():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        vae = LanceWanVAE("unused", dtype=torch.float32, device="cpu", lazy=True)
        vae.model = WanVAE_(dim=4, dec_dim=4, z_dim=2, temperal_downsample=(False, True, True))
        vae.model.encoder.middle[1].proj.weight.normal_(std=0.15)
        vae.register_buffer("_latent_mean", torch.tensor([0.4, 0.2]))
        vae.register_buffer("_latent_inv_std", torch.tensor([1.3, 0.7]))
        vae._built = True
        return vae.eval().requires_grad_(False)


def _pixels(frames):
    return torch.randn(1, 3, frames, 176, 272, generator=torch.Generator().manual_seed(40))


def _serial_tiles(vae, pixels, degree):
    encoder = _WanEncoder(vae, degree)
    tasks, grid = encoder.encode_tile_split(pixels)
    tiles = [encoder.encode_tile_exec(task, grid) for task in tasks]
    return encoder.encode_tile_merge(tiles, grid)


@pytest.mark.parametrize("height,width,degree", [(720, 1280, 8), (320, 192, 4), (512, 896, 8), (1024, 1024, 2)])
def test_image_tiles_cover_each_row_and_include_real_neighbors(height, width, degree):
    encoded = _WanEncoder(_vae(), degree)
    pixels = torch.empty((1, 3, 1, height, width), device="meta")
    tasks, grid = encoded.encode_tile_split(pixels)
    assert grid.split_dims == (3,) and len(tasks) == 2
    first, second = tasks
    cut = height // 32 * 16
    assert first.tensor.size(3) == cut + 16
    assert second.tensor.size(3) == height - cut + 16
    assert second.tensor.storage_offset() == (cut - 16) * width
    assert [t.grid_coord for t in tasks] == [(i,) for i in range(len(tasks))]
    assert sum(keep for _, keep in grid.tile_spec["crops"]) == height // 4


@pytest.mark.parametrize(
    "n,stages,halo", [(5, 1, 4), (7, 1, 4), (8, 2, 6), (11, 2, 6), (25, 2, 6), (26, 3, 11), (39, 3, 11), (95, 3, 11)]
)
def test_temporal_tiles_own_exactly_the_output_chunks(n, stages, halo):
    pixels = torch.empty((1, 3, 4 * n - 3, 512, 896), device="meta")
    tasks, grid = _WanEncoder(_vae(), 8).encode_tile_split(pixels)
    assert len(tasks) == min(8, n - halo)
    assert grid.tile_spec["stages"] == stages
    assert [t.grid_coord for t in tasks] == [(i,) for i in range(len(tasks))]
    assert sum(keep for _, keep in grid.tile_spec["crops"]) == grid.tile_spec["shape"][2]
    for t in tasks[1:]:
        _, keep = grid.tile_spec["crops"][t.tile_id]
        assert t.tensor.size(2) == 1 + 4 * (halo - 1 + keep // (4 >> (stages - 1)))


@pytest.mark.parametrize(
    "frames, degree", [(1, 2), (9, 4), (5, 8), (17, 4), (25, 8), (29, 4), (41, 8), (101, 2), (153, 4)]
)
@torch.inference_mode()
def test_tiled_encoder_crops_halos_before_attention(frames, degree):
    vae = _vae()
    pixels = _pixels(frames)
    if frames > 20:
        pixels = pixels[..., :48, :64].contiguous()
    expected = vae.encode_video(pixels, use_sample=False)
    actual = _serial_tiles(vae, pixels, degree)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert all(x is None for x in vae.model._enc_feat_map)


@torch.inference_mode()
def test_temporal_chunks_keep_causality_and_serial_rounding():
    vae = _vae()
    pixels = _pixels(12)
    latent = _serial_tiles(vae, pixels, 2)
    assert latent.shape == (1, 2, 3, 11, 17)
    torch.testing.assert_close(latent, vae.encode_video(pixels, use_sample=False), rtol=0, atol=0)
    pixels[:, :, 5:] *= -1
    other = _serial_tiles(vae, pixels, 2)
    torch.testing.assert_close(other[:, :, :2], latent[:, :, :2], rtol=0, atol=0)
    assert not torch.equal(other[:, :, 2], latent[:, :, 2])


@torch.inference_mode()
def test_visual_peer_releases_decoder_but_retains_causal_encoding():
    vae = _vae()
    pixels = _pixels(5)
    expected = vae.encode_video(pixels, use_sample=False)
    vae.retain_encoder_only()
    assert not any("decoder" in key for key in vae.state_dict())
    assert torch.equal(vae.encode_video(pixels, use_sample=False), expected)
    with pytest.raises(RuntimeError, match="encoder-only"):
        vae.decode_video(expected)


@torch.inference_mode()
def test_no_group_setup_for_serial_vae():
    vae = _vae()
    pixels = _pixels(1)
    actual = encode_parallel(vae, pixels, SimpleNamespace(world_size=1))
    torch.testing.assert_close(actual, vae.encode_video(pixels, use_sample=False), rtol=0, atol=0)


def _group_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=3, rank=rank, timeout=timedelta(seconds=40))
    try:
        members = dist.new_group([1, 2], backend="gloo", timeout=timedelta(seconds=30))
        if rank in (1, 2):
            group = SimpleNamespace(world_size=2, rank_in_group=rank - 1, device_group=members, cpu_group=members)
            vae = _vae()
            pixels = _pixels(29)[..., :48, :64].contiguous()

            def fail(*args, **kwargs):
                raise torch.OutOfMemoryError("injected")

            for peer, method in ((2, "forward_downsamples"), (1, "forward_tail")):
                with pytest.MonkeyPatch.context() as patcher, pytest.raises(torch.OutOfMemoryError):
                    if rank == peer:
                        patcher.setattr(vae.model.encoder, method, fail)
                    encode_parallel(vae, pixels, group)
            for sample in (pixels, _pixels(5), _pixels(1)):
                actual = encode_parallel(vae, sample, group)
                if rank == 1:
                    torch.testing.assert_close(actual, vae.encode_video(sample, use_sample=False), rtol=0, atol=0)
                else:
                    assert actual is None
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_encoder_subgroup_agrees_on_local_and_merge_failures_then_recovers(tmp_path):
    mp.spawn(_group_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=3, join=True)

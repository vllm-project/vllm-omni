# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Geometry of the distributed Wan VAE tile split: per-rank tiles and crop mode."""

from types import SimpleNamespace

import pytest
import torch
from diffusers.configuration_utils import FrozenDict

from vllm_omni.diffusion import registry
from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import (
    DistributedAutoencoderKLWan,
    wan_vae_crop_halo,
)
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import DistributedVaeExecutor

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

RATIO = 8


def _vae(ranks: int, *, per_rank: bool = True, parallel_mode: str = "tile") -> DistributedAutoencoderKLWan:
    vae = DistributedAutoencoderKLWan.__new__(DistributedAutoencoderKLWan)
    torch.nn.Module.__init__(vae)
    vae.register_parameter("dummy_weight", torch.nn.Parameter(torch.ones(1)))
    vae._internal_dict = FrozenDict(patch_size=None)
    vae.spatial_compression_ratio = RATIO
    vae.tile_sample_min_height = vae.tile_sample_min_width = 256
    vae.tile_sample_stride_height = vae.tile_sample_stride_width = 192
    vae.distributed_executor = SimpleNamespace(parallel_size=ranks, world_size=ranks, parallel_mode=parallel_mode)
    vae.vae_tile_per_rank = per_rank
    vae.clear_cache = lambda: None
    return vae


def _fake_decode(task) -> torch.Tensor:
    """A position-preserving stand-in for the decoder: nearest upsampling by the VAE ratio."""
    latent = torch.cat(task.tensor, dim=2)
    return latent.repeat_interleave(RATIO, dim=3).repeat_interleave(RATIO, dim=4)


def _latent(height: int, width: int) -> torch.Tensor:
    return torch.rand(1, 3, 2, height, width) * 2 - 1


@pytest.mark.parametrize(
    ("height", "width", "ranks", "grid"),
    [(90, 160, 8, (2, 4)), (60, 104, 4, (2, 2)), (60, 104, 2, (1, 2)), (60, 104, 3, (1, 3)), (4, 4, 8, (2, 4))],
)
def test_crop_grid_minimises_the_largest_crop(height, width, ranks, grid):
    assert DistributedAutoencoderKLWan._crop_grid(height, width, ranks, 2) == grid


@pytest.mark.parametrize(
    ("height", "width", "ranks"),
    # (16, 49, 16) selects a 2 x 8 grid; a ceil-divided stride of 7 would emit only 7 columns.
    [(90, 160, 8), (60, 104, 4), (61, 105, 4), (60, 104, 2), (16, 49, 16), (16, 50, 16)],
)
def test_per_rank_tile_split_makes_one_tile_per_rank(height, width, ranks):
    vae = _vae(ranks)
    tasks, grid_spec = vae.tile_split(_latent(height, width))

    rows, cols = grid_spec.grid_shape
    assert len(tasks) == rows * cols == ranks
    assert sorted(t.grid_coord for t in tasks) == [(i, j) for i in range(rows) for j in range(cols)]
    assert (vae.tile_sample_min_height, vae.tile_sample_stride_height) == (256, 192)
    assert (vae.tile_sample_min_width, vae.tile_sample_stride_width) == (256, 192)
    assert grid_spec.tile_spec["blend_height"] == grid_spec.tile_spec["blend_width"] == 64


def test_fixed_tiles_when_per_rank_is_off():
    z = _latent(60, 104)
    fixed_tasks, fixed_spec = _vae(4, per_rank=False).tile_split(z)
    reference_tasks, reference_spec = _vae(4)._tile_split_fixed(z)

    assert fixed_spec.grid_shape == reference_spec.grid_shape == (3, 5)
    assert fixed_spec.tile_spec == reference_spec.tile_spec
    assert [t.grid_coord for t in fixed_tasks] == [t.grid_coord for t in reference_tasks]


@pytest.mark.parametrize("per_rank", [True, False])
@pytest.mark.parametrize(
    ("height", "width", "ranks"), [(60, 104, 4), (61, 105, 4), (30, 52, 8), (16, 49, 16), (16, 50, 16)]
)
def test_tile_split_and_merge_reassemble_the_frame(per_rank, height, width, ranks):
    vae = _vae(ranks, per_rank=per_rank)
    z = _latent(height, width)
    tasks, grid_spec = vae.tile_split(z)

    out = vae.tile_merge({t.grid_coord: _fake_decode(t) for t in tasks}, grid_spec)

    torch.testing.assert_close(out, _fake_decode(SimpleNamespace(tensor=[z])))


@pytest.mark.parametrize("halo", ["0", "2", "5"])
@pytest.mark.parametrize(("height", "width", "ranks"), [(60, 104, 4), (61, 105, 4), (90, 160, 8), (60, 104, 3)])
def test_crop_split_and_merge_reassemble_the_frame(monkeypatch, halo, height, width, ranks):
    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_CROP_HALO", halo)
    vae = _vae(ranks)
    z = _latent(height, width)
    tasks, grid_spec = vae.crop_split(z)

    assert len(tasks) == ranks
    out = vae.crop_merge({t.grid_coord: _fake_decode(t) for t in tasks}, grid_spec)

    torch.testing.assert_close(out, _fake_decode(SimpleNamespace(tensor=[z])))


def test_per_rank_tiles_are_opt_in():
    assert DistributedAutoencoderKLWan.vae_tile_per_rank is False


@pytest.mark.parametrize("halo", ["-1", "two"])
def test_invalid_crop_halo_is_rejected(monkeypatch, halo):
    monkeypatch.setenv("VLLM_OMNI_WAN_VAE_CROP_HALO", halo)
    with pytest.raises(ValueError, match="VLLM_OMNI_WAN_VAE_CROP_HALO"):
        wan_vae_crop_halo()
    with pytest.raises(ValueError, match="VLLM_OMNI_WAN_VAE_CROP_HALO"):
        _vae(4).crop_split(_latent(60, 104))


@pytest.mark.parametrize("mode", ["spatial_shard_width", "spatial_shard_height"])
def test_per_rank_tiles_only_apply_to_tile_mode(mode):
    z = _latent(60, 104)
    tasks, _ = _vae(4, parallel_mode=mode).tile_split(z)
    fixed_tasks, _ = _vae(4, per_rank=False, parallel_mode=mode).tile_split(z)
    assert [t.grid_coord for t in tasks] == [t.grid_coord for t in fixed_tasks]


@pytest.mark.parametrize(("mode", "split"), [("crop", "crop_split"), ("tile", "tile_split")])
def test_tile_parallel_decode_picks_the_operator_for_the_mode(mode, split):
    vae = _vae(4, parallel_mode=mode)
    seen = {}

    def execute(z, operator, broadcast_result):
        seen["split"] = operator.split.__name__
        seen["merge"] = operator.merge.__name__
        return z

    vae.distributed_executor.execute = execute
    vae._tile_parallel_decode(_latent(60, 104), return_dict=False)

    assert seen == {"split": split, "merge": split.replace("split", "merge")}


@pytest.mark.parametrize(("mode", "per_rank"), [("crop", False), ("tile", True), ("tile", False)])
@pytest.mark.parametrize("dp_size", [1, 2], ids=["shared-request", "rank-local-requests"])
def test_registry_wan_tile_and_crop_require_shared_request(monkeypatch, mode, per_rank, dp_size):
    class Pipeline(torch.nn.Module):
        def __init__(self, od_config):
            super().__init__()
            self.vae = _vae(1, per_rank=False)
            executor = DistributedVaeExecutor.__new__(DistributedVaeExecutor)
            executor.set_parallel_size(1, "tile")
            self.vae.distributed_executor = executor

    monkeypatch.setattr(registry.DiffusionModelRegistry, "_try_load_model_cls", lambda _: Pipeline)
    config = OmniDiffusionConfig(
        model_class_name="test_wan_vae",
        vae_fast_path="off",
        vae_tile_per_rank=per_rank,
        parallel_config=DiffusionParallelConfig(
            data_parallel_size=dp_size,
            ulysses_degree=2 if dp_size == 1 else 1,
            vae_patch_parallel_size=2,
            vae_parallel_mode=mode,
        ),
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit"],
            "layer_options": {"dit": {"weight_transfer": "allgather"}},
        },
    )
    if dp_size == 2:
        with pytest.raises(ValueError, match="rank-local DP"):
            registry.initialize_model(config)
    else:
        model = registry.initialize_model(config)
        assert (model.vae.distributed_executor.parallel_size, model.vae.distributed_executor.parallel_mode) == (
            2,
            mode,
        )
        assert model.vae.vae_tile_per_rank is per_rank

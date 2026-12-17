# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for OmniPlatform.supports_var_shape_tile_gather in MiniMaxH3VideoVAE."""

import sys
import time
import types
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module
from vllm_omni.diffusion.models.minimax_h3.vae import MiniMaxH3VideoVAE
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _CheckpointGatherSentinel:
    def __call__(self, tasks, num_tiles):
        raise AssertionError("checkpoint variable-shape tile gather must not be called")


class _FakeCheckpointModel:
    def __init__(self) -> None:
        self._all_gather_tiled_results = _CheckpointGatherSentinel()


def _set_var_shape_tile_gather(monkeypatch: pytest.MonkeyPatch, supported: bool) -> None:
    monkeypatch.setattr(vae_module.current_omni_platform, "supports_var_shape_tile_gather", lambda: supported)


def _construct_vae(monkeypatch: pytest.MonkeyPatch, device: str, model: _FakeCheckpointModel) -> MiniMaxH3VideoVAE:
    class _Remote(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.model = model

    monkeypatch.setattr(
        vae_module,
        "_load_component_config",
        lambda path: {"latent_channels": 1, "latents_mean": [0.0], "latents_std": [1.0]},
    )
    monkeypatch.setattr(vae_module, "_load_remote_component", lambda path, config, **kwargs: _Remote())
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda *args, **kwargs: types.ModuleType("_fake_device_module"),
    )
    return MiniMaxH3VideoVAE("unused", device=torch.device(device))


def _make_equal_shape_vae(
    sp_size: int,
    sp_rank: int,
    group: object,
    *,
    grid_uniform: bool = False,
    expected_hw: tuple[int, int] | None = None,
    monkeypatch: pytest.MonkeyPatch | None = None,
) -> MiniMaxH3VideoVAE:
    state = {
        "sp_size": sp_size,
        "sp_rank": sp_rank,
        "sp_enabled": sp_size > 1,
        "sp_process_group": group,
    }
    pkg = f"fake_equal_gather_ckpt_{sp_size}_{sp_rank}"
    parallel_mod = types.ModuleType(f"{pkg}.parallel")
    setattr(parallel_mod, "get_parallel_state", lambda: state)
    if monkeypatch is not None:
        monkeypatch.setitem(sys.modules, pkg, types.ModuleType(pkg))
        monkeypatch.setitem(sys.modules, f"{pkg}.parallel", parallel_mod)
    else:
        sys.modules[pkg] = types.ModuleType(pkg)
        sys.modules[f"{pkg}.parallel"] = parallel_mod

    vae = object.__new__(MiniMaxH3VideoVAE)
    vae.remote = type("Remote", (), {"__module__": f"{pkg}.klvae"})()
    vae.model = _FakeCheckpointModel()
    vae._device_target = torch.device("cpu")
    vae._tile_gather_workspace = None
    vae._checkpoint_tile_gather = None
    vae._tile_gather_grid_uniform = grid_uniform
    vae._tile_gather_expected_hw = expected_hw
    vae._install_equal_shape_tile_gather()
    return vae


def test_platform_supports_var_shape_tile_gather_by_default():
    assert OmniPlatform.supports_var_shape_tile_gather() is True


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_construction_follows_supports_var_shape_tile_gather_flag(monkeypatch, device):
    _set_var_shape_tile_gather(monkeypatch, True)
    model_default = _FakeCheckpointModel()
    original_default = model_default._all_gather_tiled_results
    vae_default = _construct_vae(monkeypatch, device, model_default)
    assert vae_default.model._all_gather_tiled_results is original_default
    assert vae_default._checkpoint_tile_gather is None

    _set_var_shape_tile_gather(monkeypatch, False)
    model_equal = _FakeCheckpointModel()
    original_equal = model_equal._all_gather_tiled_results
    vae_equal = _construct_vae(monkeypatch, device, model_equal)
    assert vae_equal.model._all_gather_tiled_results == vae_equal._equal_shape_tile_gather
    assert vae_equal._checkpoint_tile_gather is original_equal
    assert vae_equal._tile_gather_workspace is None


@pytest.mark.parametrize(("sp_size", "num_tiles"), [(8, 9), (4, 5), (4, 4)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_equal_shape_typed_tile_gather_uniform_grid_skips_header_collective(monkeypatch, sp_size, num_tiles, dtype):
    tile_shape = (1, 3, 2, 4, 4)
    max_tasks = -(-num_tiles // sp_size)
    all_tiles = [
        (torch.arange(1 * 3 * 2 * 4 * 4, dtype=torch.float32).reshape(tile_shape) + t * 100.0).to(dtype)
        for t in range(num_tiles)
    ]

    expected_stacks = []
    for rank in range(sp_size):
        local = [all_tiles[t] for t in range(rank, num_tiles, sp_size)]
        pad = [torch.zeros_like(local[0]) for _ in range(max_tasks - len(local))]
        expected_stacks.append(torch.stack(local + pad, dim=0))

    fake_group = object()
    monkeypatch.setattr(
        dist,
        "all_gather_into_tensor",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("all_gather_into_tensor must not be called")),
    )

    for sp_rank in range(sp_size):
        recorded: list[tuple] = []

        def fake_all_gather(tensor_list, tensor, group=None, _rec=recorded, _rank=sp_rank):
            _rec.append((group, tensor.dtype, tuple(tensor.shape), tensor.is_contiguous()))
            assert len(tensor_list) == sp_size
            assert all(t.dtype == dtype and tuple(t.shape) == (max_tasks, *tile_shape) for t in tensor_list)
            assert torch.equal(tensor, expected_stacks[_rank])
            for r, src in enumerate(expected_stacks):
                tensor_list[r].copy_(src)

        monkeypatch.setattr(dist, "all_gather", fake_all_gather)
        vae = _make_equal_shape_vae(
            sp_size, sp_rank, fake_group, grid_uniform=True, expected_hw=(4, 4), monkeypatch=monkeypatch
        )
        local_tasks = [all_tiles[t] for t in range(sp_rank, num_tiles, sp_size)]

        results = vae.model._all_gather_tiled_results(local_tasks, num_tiles)

        assert recorded == [(fake_group, dtype, (max_tasks, *tile_shape), True)]
        assert vae._tile_gather_workspace is None
        assert len(results) == num_tiles
        for index, want in enumerate(all_tiles):
            assert results[index].dtype == dtype
            assert torch.equal(results[index], want)


def test_equal_shape_typed_tile_gather_unguarded_cross_rank_guard(monkeypatch):
    sp_size, num_tiles = 2, 3
    tile_a = torch.ones(1, 3, 2, 4, 4)
    tile_edge = torch.ones(1, 3, 2, 4, 2)
    fake_group = object()

    peer_headers = [
        torch.tensor([1, 2, 5, 1, 3, 2, 4, 4, 0, 0, 0], dtype=torch.long),
        torch.tensor([1, 1, 5, 1, 3, 2, 4, 2, 0, 0, 0], dtype=torch.long),
    ]
    calls: list[tuple[torch.dtype, tuple[int, ...]]] = []

    def fake_all_gather(tensor_list, tensor, group=None):
        calls.append((tensor.dtype, tuple(tensor.shape)))
        assert group is fake_group
        for r, src in enumerate(peer_headers):
            tensor_list[r].copy_(src)

    monkeypatch.setattr(dist, "all_gather", fake_all_gather)

    vae0 = _make_equal_shape_vae(
        sp_size=sp_size, sp_rank=0, group=fake_group, grid_uniform=False, monkeypatch=monkeypatch
    )
    with pytest.raises(ValueError, match="per-rank tile shapes"):
        vae0.model._all_gather_tiled_results([tile_a, tile_a], num_tiles)

    vae1 = _make_equal_shape_vae(
        sp_size=sp_size, sp_rank=1, group=fake_group, grid_uniform=False, monkeypatch=monkeypatch
    )
    with pytest.raises(ValueError, match="per-rank tile shapes"):
        vae1.model._all_gather_tiled_results([tile_edge], num_tiles)

    assert calls == [(torch.long, (11,)), (torch.long, (11,))]


def test_equal_shape_typed_tile_gather_validation_errors(monkeypatch):
    vae = _make_equal_shape_vae(
        sp_size=4, sp_rank=2, group=object(), grid_uniform=True, expected_hw=(4, 4), monkeypatch=monkeypatch
    )
    with pytest.raises(ValueError, match="Found empty tasks on sp rank 2"):
        vae.model._all_gather_tiled_results([], 5)

    tile = torch.ones(1, 3, 2, 4, 4)
    with pytest.raises(ValueError, match="round-robin ownership of 5 tiles across 4 ranks gives it 1"):
        vae.model._all_gather_tiled_results([tile, tile], 5)

    vae_rank0 = _make_equal_shape_vae(
        sp_size=4, sp_rank=0, group=object(), grid_uniform=True, expected_hw=(4, 4), monkeypatch=monkeypatch
    )
    with pytest.raises(ValueError, match="round-robin ownership of 5 tiles across 4 ranks gives it 2"):
        vae_rank0.model._all_gather_tiled_results([tile], 5)

    with pytest.raises(ValueError, match="geometry predicted an equal-shape tile grid"):
        vae_rank0.model._all_gather_tiled_results([tile, torch.ones(1, 3, 2, 4, 6)], 5)

    edge_tile = torch.ones(1, 3, 2, 4, 2)
    with pytest.raises(ValueError, match="geometry predicted an equal-shape tile grid"):
        vae_rank0.model._all_gather_tiled_results([edge_tile, edge_tile], 5)


def _gloo_tile_gather_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        vae_uniform = _make_equal_shape_vae(
            sp_size=2, sp_rank=rank, group=dist.group.WORLD, grid_uniform=True, expected_hw=(4, 4)
        )
        for num_tiles in (3, 4):
            all_tiles = [torch.full((1, 2, 2, 4, 4), float(t + 1), dtype=torch.float32) for t in range(num_tiles)]
            local_tasks = [all_tiles[t] for t in range(rank, num_tiles, 2)]
            gathered = vae_uniform.model._all_gather_tiled_results(local_tasks, num_tiles)
            assert len(gathered) == num_tiles
            for index, want in enumerate(all_tiles):
                assert gathered[index].dtype == torch.float32
                assert torch.equal(gathered[index], want)

        vae_unguarded = _make_equal_shape_vae(sp_size=2, sp_rank=rank, group=dist.group.WORLD, grid_uniform=False)
        all_enc_tiles = [torch.full((1, 2, 2, 4, 4), float(t + 10), dtype=torch.float32) for t in range(3)]
        local_enc = [all_enc_tiles[t] for t in range(rank, 3, 2)]
        gathered_enc = vae_unguarded.model._all_gather_tiled_results(local_enc, 3)
        assert len(gathered_enc) == 3
        for index, want in enumerate(all_enc_tiles):
            assert torch.equal(gathered_enc[index], want)

        cross_rank_tasks = (
            [torch.ones(1, 2, 2, 4, 4), torch.ones(1, 2, 2, 4, 4)] if rank == 0 else [torch.ones(1, 2, 2, 4, 2)]
        )
        with pytest.raises(ValueError, match="per-rank tile shapes"):
            vae_unguarded.model._all_gather_tiled_results(cross_rank_tasks, 3)

        local_mismatch_tasks = (
            [torch.ones(1, 2, 2, 4, 4), torch.ones(1, 2, 2, 4, 2)] if rank == 0 else [torch.ones(1, 2, 2, 4, 4)]
        )
        with pytest.raises(ValueError, match="non-uniform local tiles"):
            vae_unguarded.model._all_gather_tiled_results(local_mismatch_tasks, 3)

        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_equal_shape_typed_tile_gather_two_rank_gloo(tmp_path):
    context = mp.spawn(_gloo_tile_gather_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=False)
    deadline = time.monotonic() + 120
    try:
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                pytest.fail("2-rank gloo tile gather timed out")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)

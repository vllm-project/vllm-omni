# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise Sim-Auto camera transfers and failure agreement with Gloo."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_omni.diffusion.distributed.group_coordinator import GroupCoordinator
from vllm_omni.diffusion.models.cosmos3_nano_sim_auto import camera_vae

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_SHAPE = (1, 3, 5, 2, 2)


def _camera_tensor(camera: int) -> torch.Tensor:
    return (torch.arange(60, dtype=torch.float32).reshape(_SHAPE) + camera * 100).transpose(-1, -2)


@torch.inference_mode()
def _worker(rank: int, rendezvous: str) -> None:
    size = 4
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=size, timeout=timedelta(seconds=30))
    try:
        group = GroupCoordinator.__new__(GroupCoordinator)
        group.ranks = list(range(size))
        group.world_size = size
        group.rank_in_group = rank
        group.device = torch.device("cpu")
        group.cpu_group = group.device_group = dist.group.WORLD

        calls: list[int] = []

        def camera(index: int) -> torch.Tensor:
            calls.append(index)
            return _camera_tensor(index)

        for count in (1, 3, 4, 5, 7, 11):
            assigned = list(range(rank, count, size))
            expected = torch.cat([_camera_tensor(index) for index in range(count)], dim=2)
            calls.clear()
            latents = camera_vae.distribute_camera_latents(
                group, count, _SHAPE, torch.float32, lambda cameras: [camera(index) for index in cameras]
            )
            assert calls == assigned
            torch.testing.assert_close(latents, expected, rtol=0, atol=0)

            calls.clear()
            video = camera_vae.gather_camera_video(group, count, _SHAPE, torch.float32, camera)
            assert calls == assigned
            if rank == 0:
                torch.testing.assert_close(video, expected, rtol=0, atol=0)
            else:
                assert video is None

        def fail_decode(index: int) -> torch.Tensor:
            if index == 6:
                raise OSError("camera decode failed")
            return _camera_tensor(index)

        with pytest.raises(RuntimeError, match="decode failed on rank 2.*camera decode failed"):
            camera_vae.gather_camera_video(group, 7, _SHAPE, torch.float32, fail_decode)

        def fail_encode(cameras: range) -> list[torch.Tensor]:
            return [
                _camera_tensor(index).to(torch.float64) if index == 5 else _camera_tensor(index) for index in cameras
            ]

        with pytest.raises(RuntimeError, match="encode failed on rank 1.*Expected camera tensor"):
            camera_vae.distribute_camera_latents(group, 7, _SHAPE, torch.float32, fail_encode)

        original_empty = torch.empty

        def fail_allocation(*args, **kwargs) -> torch.Tensor:
            if rank == 0 and args and isinstance(args[0], tuple) and len(args[0]) == 5:
                raise torch.OutOfMemoryError("host video")
            return original_empty(*args, **kwargs)

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(torch, "empty", fail_allocation)
            calls.clear()
            with pytest.raises(RuntimeError, match="allocate decode buffers failed on rank 0.*host video"):
                camera_vae.gather_camera_video(group, 7, _SHAPE, torch.float32, camera)
            assert calls == []

        original_empty_like = torch.empty_like

        def fail_receive_buffer(tensor, *args, **kwargs):
            if rank == 0 and tensor.ndim == 5:
                raise torch.OutOfMemoryError("receive buffer")
            return original_empty_like(tensor, *args, **kwargs)

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(torch, "empty_like", fail_receive_buffer)
            with pytest.raises(RuntimeError, match="prepare gather failed on rank 0.*receive buffer"):
                camera_vae.gather_camera_video(group, 7, _SHAPE, torch.float32, _camera_tensor)

        original_gather = dist.gather

        def fail_gather(*args, **kwargs):
            original_gather(*args, **kwargs)
            if rank == 2:
                raise OSError("transfer failed")

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(dist, "gather", fail_gather)
            with pytest.raises(RuntimeError, match="copy decoded cameras failed on rank 2.*transfer failed"):
                camera_vae.gather_camera_video(group, 7, _SHAPE, torch.float32, _camera_tensor)

        original_copy = torch.Tensor.copy_

        def fail_copy(destination: torch.Tensor, *args, **kwargs) -> torch.Tensor:
            if rank == 0 and destination.ndim == 5 and not destination.is_contiguous():
                raise OSError("host copy failed")
            return original_copy(destination, *args, **kwargs)

        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(torch.Tensor, "copy_", fail_copy)
            with pytest.raises(RuntimeError, match="copy decoded cameras failed on rank 0.*host copy failed"):
                camera_vae.gather_camera_video(group, 7, _SHAPE, torch.float32, _camera_tensor)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="Gloo unavailable")
def test_camera_vae_distributed(tmp_path: Path) -> None:
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4, join=True)

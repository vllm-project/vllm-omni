# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Distribute independent camera VAE work within one Sim-Auto model replica."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from vllm_omni.diffusion.distributed.group_coordinator import GroupCoordinator


@contextmanager
def agree_camera_vae_failure(group: GroupCoordinator, operation: str) -> Iterator[None]:
    """Report rank-local preparation or output errors before peers proceed."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    failures: list[str | None] = [None] * group.world_size
    dist.all_gather_object(failures, repr(error) if error is not None else None, group=group.cpu_group)
    for rank, failure in zip(group.ranks, failures, strict=True):
        if failure is not None:
            raise RuntimeError(f"Sim-Auto camera VAE {operation} failed on rank {rank}: {failure}") from error


def _check_camera(tensor: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> None:
    if tensor.shape != shape or tensor.dtype != dtype or tensor.device != device:
        raise ValueError(
            f"Expected camera tensor {shape}, {dtype}, {device}; "
            f"got {tuple(tensor.shape)}, {tensor.dtype}, {tensor.device}."
        )


def distribute_camera_latents(
    group: GroupCoordinator,
    num_cameras: int,
    shape: tuple[int, int, int, int, int],
    dtype: torch.dtype,
    encode: Callable[[range], Sequence[torch.Tensor]],
) -> torch.Tensor:
    """Encode local cameras and broadcast their latents in camera order."""
    rank, size = group.rank_in_group, group.world_size
    batch, channels, frames, height, width = shape
    with agree_camera_vae_failure(group, "encode"):
        local = {}
        cameras = range(rank, num_cameras, size)
        if cameras:
            for camera, latent in zip(cameras, encode(cameras), strict=True):
                _check_camera(latent, shape, dtype, group.device)
                local[camera] = latent.contiguous()
        received = torch.empty(shape, dtype=dtype, device=group.device)
        rig = torch.empty((batch, channels, num_cameras * frames, height, width), dtype=dtype, device=group.device)

    for camera in range(num_cameras):
        owner = camera % size
        latent = local.pop(camera) if owner == rank else received
        group.broadcast(latent, src=owner)
        rig.narrow(2, camera * frames, frames).copy_(latent)
    return rig


def gather_camera_video(
    group: GroupCoordinator,
    num_cameras: int,
    shape: tuple[int, int, int, int, int],
    dtype: torch.dtype,
    decode: Callable[[int], torch.Tensor],
) -> torch.Tensor | None:
    """Decode one camera per rank per round and stream results to rank zero's host buffer."""
    rank, size = group.rank_in_group, group.world_size
    batch, channels, frames, height, width = shape
    video = received = None
    with agree_camera_vae_failure(group, "allocate decode buffers"):
        if rank == 0:
            video = torch.empty((batch, channels, num_cameras * frames, height, width), dtype=dtype, device="cpu")
            if num_cameras > 1:
                received = torch.empty(shape, dtype=dtype, device=group.device)

    for start in range(0, num_cameras, size):
        active = min(size, num_cameras - start)
        clip = None
        with agree_camera_vae_failure(group, "decode"):
            if rank < active:
                clip = decode(start + rank)
                _check_camera(clip, shape, dtype, group.device)
                clip = clip.contiguous()

        with agree_camera_vae_failure(group, "copy decoded cameras"):
            if rank == 0:
                assert video is not None and clip is not None
                copy_error = None
                for owner in range(active):
                    source = clip
                    if owner:
                        assert received is not None
                        dist.recv(received, src=group.ranks[owner], group=group.device_group)
                        source = received
                    if copy_error is None:
                        try:
                            video.narrow(2, (start + owner) * frames, frames).copy_(source)
                        except Exception as exc:
                            # Drain the remaining sends before reporting a host copy failure.
                            copy_error = exc
                if copy_error is not None:
                    raise copy_error
            elif rank < active:
                assert clip is not None
                group.send(clip, dst=0)
        del clip
    return video

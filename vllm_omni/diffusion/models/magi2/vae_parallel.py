# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Wan2.2 encode tiles with full-grid attention and independent causal caches."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import GridSpec, TileTask
from vllm_omni.diffusion.distributed.utils import sync_stage_errors
from vllm_omni.diffusion.models.lance.wan_vae import LanceWanVAE, _count_conv3d, _patchify

if TYPE_CHECKING:
    from vllm_omni.diffusion.distributed.group_coordinator import GroupCoordinator


def _length(count: int, stride: int) -> int:
    """Length of the first frame followed by count - 1 causal chunks."""
    return 1 + (count - 1) * stride if count else 0


class _WanEncoder:
    """Split before the attention bottleneck and merge in original order.

    At the first spatial reduction a 16-pixel halo covers the initial
    convolution, four residual convolutions and asymmetric stride kernel.
    For clips, keep full spatial dimensions. One, two and three reductions
    need 10, 20 and 40 frames of history. Replay an extra four-frame chunk
    to isolate the synthetic first-frame boundary.
    """

    def __init__(self, vae: LanceWanVAE, degree: int) -> None:
        self.vae = vae
        self.degree = degree

    def encode_tile_split(self, x: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
        if x.ndim != 5 or x.shape[1] != 3 or min(x.shape) < 1 or x.size(3) % 16 or x.size(4) % 16:
            raise ValueError("MAGI-2 Wan encoder needs [B,3,T,H,W] pixels with H and W divisible by 16")
        self.vae._ensure_built()
        model = self.vae.model
        if model.num_res_blocks != 2 or model.temperal_downsample != [False, True, True] or len(model.dim_mult) != 4:
            raise ValueError("MAGI-2 tile encoding requires the released Wan2.2 encoder layout")
        batch, _, frames, height, width = x.shape
        n = 1 + (frames - 1) // 4
        if n >= 26:
            stages, halo = 3, 11
        elif n >= 8:
            stages, halo = 2, 6
        else:
            stages, halo = 1, 4
        tasks = []
        crops = []
        if n > 1:
            axis = 2
            degree = max(1, min(self.degree, n - halo))
            bounds = [0] + [halo + math.ceil((n - halo) * i / degree) for i in range(1, degree + 1)]
            stride = 4 >> (stages - 1)
            for rank, (first, end) in enumerate(zip(bounds, bounds[1:])):
                start = max(0, first - halo)
                tile = x[:, :, 4 * start : _length(end, 4)]
                keep = _length(end, stride) - _length(first, stride)
                crops.append((_length(first - start, stride), keep))
                tasks.append(TileTask(rank, (rank,), tile, workload=tile.size(2)))
        else:
            stages = 1
            axis = 3 if height >= 32 else 4
            size = x.size(axis)
            degree = min(2, self.degree, size // 16)
            bounds = [size // 16 * i // degree * 16 for i in range(degree + 1)]
            for rank, (first, end) in enumerate(zip(bounds, bounds[1:])):
                start = max(0, first - 16)
                tile = x.narrow(axis, start, min(size, end + 16) - start)
                crops.append(((first - start) // 4, (end - first) // 4))
                tasks.append(TileTask(rank, (rank,), tile, workload=tile.numel()))
        spatial = 2 << stages
        shape = (
            batch,
            model.encoder.dim * model.encoder.dim_mult[stages - 1],
            _length(n, 4 >> (stages - 1)),
            height // spatial,
            width // spatial,
        )
        return tasks, GridSpec(
            split_dims=(axis,),
            grid_shape=(degree,),
            tile_spec=dict(shape=shape, stages=stages, n=n, crops=crops),
            output_dtype=model.encoder.conv1.weight.dtype,
        )

    def encode_tile_exec(self, task: TileTask, grid: GridSpec) -> torch.Tensor:
        assert isinstance(task.tensor, torch.Tensor)
        enc = self.vae.model.encoder
        x = _patchify(task.tensor.contiguous().to(dtype=enc.conv1.weight.dtype), 2)
        cache = [None] * _count_conv3d(enc)
        outputs = []
        for i in range(1 + (x.size(2) - 1) // 4):
            clip = x[:, :, :1] if i == 0 else x[:, :, 4 * i - 3 : 4 * i + 1]
            outputs.append(enc.forward_downsamples(clip, cache, [0], grid.tile_spec["stages"]))
        packed = torch.cat(outputs, dim=2)
        axis = grid.split_dims[0]
        left, keep = grid.tile_spec["crops"][task.tile_id]
        return packed.narrow(axis, left, keep).contiguous()

    def encode_tile_merge(self, tiles: list[torch.Tensor], grid: GridSpec) -> torch.Tensor:
        features = torch.cat(tiles, dim=grid.split_dims[0])
        stages = grid.tile_spec["stages"]
        stride = 4 >> (stages - 1)
        model = self.vae.model
        enc = model.encoder
        cache = [None] * _count_conv3d(enc)
        outputs = []
        for i in range(grid.tile_spec["n"]):
            chunk = features[:, :, _length(i, stride) : _length(i + 1, stride)].contiguous()
            if stages == 1 and chunk.size(2) > 1:
                chunk = chunk.transpose(1, 2).contiguous().transpose(1, 2)
            outputs.append(enc.forward_tail(chunk, cache, [0], stages))
        mean, _ = model.encode_stats(torch.cat(outputs, dim=2), [self.vae._latent_mean, self.vae._latent_inv_std])
        return mean


@torch.inference_mode()
def encode_parallel(vae: LanceWanVAE, pixels: torch.Tensor, group: GroupCoordinator) -> torch.Tensor | None:
    """Gather only the valid prefix activations to the leader of this visual group."""
    if group.world_size == 1:
        return vae.encode_video(pixels, use_sample=False)
    encoder = _WanEncoder(vae, group.world_size)
    rank = group.rank_in_group
    status = torch.empty((), dtype=torch.int32, device="cpu")
    with sync_stage_errors("MAGI-2 VAE tile encode", group.cpu_group, status):
        tasks, grid = encoder.encode_tile_split(pixels)
        dims = []
        for t in tasks:
            shape = list(grid.tile_spec["shape"])
            shape[grid.split_dims[0]] = grid.tile_spec["crops"][t.tile_id][1]
            dims.append(shape)
        sizes = [math.prod(shape) for shape in dims] + [0] * (group.world_size - len(tasks))
        local = (
            encoder.encode_tile_exec(tasks[rank], grid).view(-1)
            if rank < len(tasks)
            else pixels.new_empty(0, dtype=grid.output_dtype)
        )
        if local.numel() != sizes[rank]:
            raise RuntimeError("MAGI-2 encoder tile shape disagrees with its plan")
        receive = local.new_empty(sum(sizes) if rank == 0 else 0)
    dist.all_to_all_single(
        receive,
        local,
        input_split_sizes=[local.numel()] + [0] * (group.world_size - 1),
        output_split_sizes=sizes if rank == 0 else [0] * group.world_size,
        group=group.device_group,
    )
    result = None
    with sync_stage_errors("MAGI-2 VAE tile merge", group.cpu_group, status):
        if rank == 0:
            tiles = [t.view(shape) for t, shape in zip(receive.split(sizes), dims)]
            result = encoder.encode_tile_merge(tiles, grid)
    return result

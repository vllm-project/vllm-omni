# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#
# Copyright (c) 2024 Black Forest Labs.
# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates.
#
# This file has been modified by ByteDance Ltd. and/or its affiliates. on 2025-05-20.
#
# Original file was released under Apache-2.0, with the full license text
# available at https://github.com/black-forest-labs/flux/blob/main/LICENSE.
#
# This modified file is released under the same license.

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedOperator,
    DistributedVaeMixin,
    GridSpec,
    TileTask,
)
from vllm_omni.diffusion.models.flux_vae import Decoder, Encoder

logger = init_logger(__name__)


@dataclass
class AutoEncoderParams:
    resolution: int
    in_channels: int
    downsample: int
    ch: int
    out_ch: int
    ch_mult: list[int]
    num_res_blocks: int
    z_channels: int
    scale_factor: float
    shift_factor: float


class DiagonalGaussian(nn.Module):
    def __init__(self, sample: bool = True, chunk_dim: int = 1):
        super().__init__()
        self.sample = sample
        self.chunk_dim = chunk_dim

    def forward(self, z: Tensor, *, seed: int | None = None) -> Tensor:
        mean, logvar = torch.chunk(z, 2, dim=self.chunk_dim)
        if not self.sample:
            return mean

        std = torch.exp(0.5 * logvar)
        if seed is None:
            noise = torch.randn_like(mean)
        else:
            generator = torch.Generator(device=mean.device).manual_seed(seed)
            noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
        return mean + std * noise


class AutoEncoder(nn.Module):
    def __init__(self, params: AutoEncoderParams):
        super().__init__()
        self.encoder = Encoder(
            resolution=params.resolution,
            in_channels=params.in_channels,
            ch=params.ch,
            ch_mult=params.ch_mult,
            num_res_blocks=params.num_res_blocks,
            z_channels=params.z_channels,
        )
        self.decoder = Decoder(
            resolution=params.resolution,
            in_channels=params.in_channels,
            ch=params.ch,
            out_ch=params.out_ch,
            ch_mult=params.ch_mult,
            num_res_blocks=params.num_res_blocks,
            z_channels=params.z_channels,
        )
        self.reg = DiagonalGaussian()

        self.scale_factor = params.scale_factor
        self.shift_factor = params.shift_factor

    def encode(self, x: Tensor, *, seed: int | None = None) -> Tensor:
        z = self.reg(self.encoder(x), seed=seed)
        z = self.scale_factor * (z - self.shift_factor)
        return z

    def decode(self, z: Tensor) -> Tensor:
        z = z / self.scale_factor + self.shift_factor
        return self.decoder(z)

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))


class DistributedAutoEncoder(AutoEncoder, DistributedVaeMixin):
    def __init__(self, params: AutoEncoderParams):
        super().__init__(params)
        self.init_distributed()

        self.use_tiling = False
        self.tile_sample_min_height = 512
        self.tile_sample_min_width = 512
        self.tile_sample_stride_height = 448
        self.tile_sample_stride_width = 448
        self.spatial_compression_ratio = params.downsample

    def blend_v(self, above: Tensor, current: Tensor, blend_extent: int) -> Tensor:
        blend_extent = min(above.shape[-2], current.shape[-2], blend_extent)
        if blend_extent <= 0:
            return current

        for y in range(blend_extent):
            alpha = y / blend_extent
            current[:, :, y, :] = above[:, :, -blend_extent + y, :] * (1 - alpha) + current[:, :, y, :] * alpha
        return current

    def blend_h(self, left: Tensor, current: Tensor, blend_extent: int) -> Tensor:
        blend_extent = min(left.shape[-1], current.shape[-1], blend_extent)
        if blend_extent <= 0:
            return current

        for x in range(blend_extent):
            alpha = x / blend_extent
            current[:, :, :, x] = left[:, :, :, -blend_extent + x] * (1 - alpha) + current[:, :, :, x] * alpha
        return current

    def decode_tile_split(self, z: Tensor) -> tuple[list[TileTask], GridSpec]:
        _, _, latent_height, latent_width = z.shape

        sample_height = latent_height * self.spatial_compression_ratio
        sample_width = latent_width * self.spatial_compression_ratio

        tile_latent_min_height = self.tile_sample_min_height // self.spatial_compression_ratio
        tile_latent_min_width = self.tile_sample_min_width // self.spatial_compression_ratio
        tile_latent_stride_height = self.tile_sample_stride_height // self.spatial_compression_ratio
        tile_latent_stride_width = self.tile_sample_stride_width // self.spatial_compression_ratio

        blend_height = self.tile_sample_min_height - self.tile_sample_stride_height
        blend_width = self.tile_sample_min_width - self.tile_sample_stride_width

        tiletask_list = []
        for i in range(0, latent_height, tile_latent_stride_height):
            for j in range(0, latent_width, tile_latent_stride_width):
                tile = z[
                    :,
                    :,
                    i : i + tile_latent_min_height,
                    j : j + tile_latent_min_width,
                ]
                tiletask_list.append(
                    TileTask(
                        tile_id=len(tiletask_list),
                        grid_coord=(i // tile_latent_stride_height, j // tile_latent_stride_width),
                        tensor=tile,
                        workload=tile.shape[-2] * tile.shape[-1],
                    )
                )
        grid_spec = GridSpec(
            split_dims=(2, 3),
            grid_shape=(tiletask_list[-1].grid_coord[0] + 1, tiletask_list[-1].grid_coord[1] + 1),
            tile_spec={
                "sample_height": sample_height,
                "sample_width": sample_width,
                "blend_height": blend_height,
                "blend_width": blend_width,
            },
            output_dtype=z.dtype,
        )
        return tiletask_list, grid_spec

    def decode_tile_exec(self, task: TileTask) -> Tensor:
        tile = task.tensor
        tile = tile / self.scale_factor + self.shift_factor
        return self.decoder(tile)

    def decode_tile_merge(self, coord_tensor_map: dict[tuple[int, ...], Tensor], grid_spec: GridSpec) -> Tensor:
        grid_h, grid_w = grid_spec.grid_shape
        result_rows = []

        for i in range(grid_h):
            result_row = []
            for j in range(grid_w):
                tile = coord_tensor_map[(i, j)]
                if i > 0:
                    tile = self.blend_v(coord_tensor_map[(i - 1, j)], tile, grid_spec.tile_spec["blend_height"])
                if j > 0:
                    tile = self.blend_h(coord_tensor_map[(i, j - 1)], tile, grid_spec.tile_spec["blend_width"])

                result_row.append(
                    tile[
                        :,
                        :,
                        : self.tile_sample_stride_height,
                        : self.tile_sample_stride_width,
                    ]
                )
            result_rows.append(torch.cat(result_row, dim=-1))

        dec = torch.cat(result_rows, dim=-2)[
            :,
            :,
            : grid_spec.tile_spec["sample_height"],
            : grid_spec.tile_spec["sample_width"],
        ]
        return dec

    def decode(self, z: Tensor) -> Tensor:
        if not self.is_distributed_enabled():
            return super().decode(z)

        logger.debug("Bagel VAE decode running with distributed executor")
        return self.distributed_executor.execute(
            z,
            DistributedOperator(
                split=self.decode_tile_split,
                exec=self.decode_tile_exec,
                merge=self.decode_tile_merge,
            ),
            broadcast_result=True,
        )

    def encode_tile_split(self, x: Tensor) -> tuple[list[TileTask], GridSpec]:
        _, _, height, width = x.shape

        latent_height = height // self.spatial_compression_ratio
        latent_width = width // self.spatial_compression_ratio

        tile_latent_min_height = self.tile_sample_min_height // self.spatial_compression_ratio
        tile_latent_min_width = self.tile_sample_min_width // self.spatial_compression_ratio

        tile_latent_stride_height = self.tile_sample_stride_height // self.spatial_compression_ratio
        tile_latent_stride_width = self.tile_sample_stride_width // self.spatial_compression_ratio

        blend_height = tile_latent_min_height - tile_latent_stride_height
        blend_width = tile_latent_min_width - tile_latent_stride_width

        tiletask_list = []
        for i in range(0, height, self.tile_sample_stride_height):
            for j in range(0, width, self.tile_sample_stride_width):
                tile = x[
                    :,
                    :,
                    i : i + self.tile_sample_min_height,
                    j : j + self.tile_sample_min_width,
                ]
                tiletask_list.append(
                    TileTask(
                        tile_id=len(tiletask_list),
                        grid_coord=(i // self.tile_sample_stride_height, j // self.tile_sample_stride_width),
                        tensor=tile,
                        workload=tile.shape[-2] * tile.shape[-1],
                    )
                )
        grid_spec = GridSpec(
            split_dims=(2, 3),
            grid_shape=(tiletask_list[-1].grid_coord[0] + 1, tiletask_list[-1].grid_coord[1] + 1),
            tile_spec={
                "latent_height": latent_height,
                "latent_width": latent_width,
                "blend_height": blend_height,
                "blend_width": blend_width,
                "tile_latent_stride_height": tile_latent_stride_height,
                "tile_latent_stride_width": tile_latent_stride_width,
            },
            output_dtype=next(self.parameters()).dtype,
        )
        return tiletask_list, grid_spec

    def encode_tile_exec(self, task: TileTask, *, seed: int | None = None) -> Tensor:
        tile_seed = (seed + task.tile_id) % (1 << 64) if seed is not None else None
        return super().encode(task.tensor, seed=tile_seed)

    def encode_tile_merge(self, coord_tensor_map: dict[tuple[int, ...], Tensor], grid_spec: GridSpec) -> Tensor:
        grid_h, grid_w = grid_spec.grid_shape
        result_rows = []

        for i in range(grid_h):
            result_row = []
            for j in range(grid_w):
                tile = coord_tensor_map[(i, j)]
                if i > 0:
                    tile = self.blend_v(coord_tensor_map[(i - 1, j)], tile, grid_spec.tile_spec["blend_height"])
                if j > 0:
                    tile = self.blend_h(coord_tensor_map[(i, j - 1)], tile, grid_spec.tile_spec["blend_width"])

                result_row.append(
                    tile[
                        :,
                        :,
                        : grid_spec.tile_spec["tile_latent_stride_height"],
                        : grid_spec.tile_spec["tile_latent_stride_width"],
                    ]
                )
            result_rows.append(torch.cat(result_row, dim=-1))

        enc = torch.cat(result_rows, dim=-2)[
            :,
            :,
            : grid_spec.tile_spec["latent_height"],
            : grid_spec.tile_spec["latent_width"],
        ]
        return enc

    def encode(self, x: Tensor, *, seed: int | None = None) -> Tensor:
        if not self.is_distributed_enabled():
            return super().encode(x, seed=seed)
        logger.debug("Bagel VAE encode running with distributed executor")
        return self.distributed_executor.execute(
            x,
            DistributedOperator(
                split=self.encode_tile_split,
                exec=lambda task: self.encode_tile_exec(task, seed=seed),
                merge=self.encode_tile_merge,
            ),
            broadcast_result=True,
        )

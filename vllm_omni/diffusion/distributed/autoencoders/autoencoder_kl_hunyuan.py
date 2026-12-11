# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import Any

import torch

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedVaeMixin,
    GridSpec,
    TileTask,
)
from vllm_omni.diffusion.distributed.autoencoders.spatial_tiling import merge_spatial_tiles, split_spatial_tiles
from vllm_omni.diffusion.models.hunyuan_image3.autoencoder import AutoencoderKLConv3D


class DistributedAutoencoderKLHunyuan(AutoencoderKLConv3D, DistributedVaeMixin):
    @classmethod
    def from_config(cls, config: Any, **kwargs: Any):
        model = super().from_config(config, **kwargs)
        model.init_distributed()
        return model

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any):
        model = super().from_pretrained(*args, **kwargs)
        model.init_distributed()
        return model

    @property
    def use_tiling(self) -> bool:
        return self.use_spatial_tiling

    @use_tiling.setter
    def use_tiling(self, use_tiling: bool) -> None:
        self.use_spatial_tiling = use_tiling

    def tile_split(self, z: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
        overlap_size = int(self.tile_latent_min_size * (1 - self.tile_overlap_factor))
        blend_extent = int(self.tile_sample_min_size * self.tile_overlap_factor)
        row_limit = int(self.tile_sample_min_size - blend_extent)

        return split_spatial_tiles(
            z,
            tile_size=(self.tile_latent_min_size, self.tile_latent_min_size),
            stride=(overlap_size, overlap_size),
            tile_spec={"blend_extent": blend_extent, "row_limit": row_limit},
            output_dtype=self.dtype,
        )

    def tile_exec(self, task: TileTask) -> torch.Tensor:
        return self.decoder(task.tensor)

    def tile_merge(self, coord_tensor_map: dict[tuple[int, ...], torch.Tensor], grid_spec: GridSpec) -> torch.Tensor:
        blend_extent = grid_spec.tile_spec["blend_extent"]
        row_limit = grid_spec.tile_spec["row_limit"]
        return merge_spatial_tiles(
            coord_tensor_map,
            grid_spec.grid_shape,
            blend_v=self.blend_v,
            blend_h=self.blend_h,
            blend_extent=(blend_extent, blend_extent),
            keep_size=(row_limit, row_limit),
        )

    def encode_tile_split(self, x: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
        overlap_size = int(self.tile_sample_min_size * (1 - self.tile_overlap_factor))
        blend_extent = int(self.tile_latent_min_size * self.tile_overlap_factor)
        row_limit = int(self.tile_latent_min_size - blend_extent)

        return split_spatial_tiles(
            x,
            tile_size=(self.tile_sample_min_size, self.tile_sample_min_size),
            stride=(overlap_size, overlap_size),
            tile_spec={"blend_extent": blend_extent, "row_limit": row_limit},
            output_dtype=self.dtype,
        )

    def encode_tile_exec(self, task: TileTask) -> torch.Tensor:
        return self.encoder(task.tensor)

    def encode_tile_merge(
        self, coord_tensor_map: dict[tuple[int, ...], torch.Tensor], grid_spec: GridSpec
    ) -> torch.Tensor:
        return self.tile_merge(coord_tensor_map, grid_spec)

    def encode_tile_batch(self, tile: torch.Tensor) -> torch.Tensor:
        return self.encoder(tile.expand(-1, -1, self.ffactor_temporal, -1, -1))

    tile_runner_name = "hunyuan-image3"
    supports_tile_batch_decode = True
    supports_tile_batch_encode = True

    def tile_input_dtype(self, direction, config, autocast_dtype):
        if autocast_dtype is None:
            return None
        if direction == "decode" and getattr(config, "step_execution", False):
            return torch.bfloat16
        return torch.float32

    def tile_batch_input(self, tensor: torch.Tensor, operation: str) -> torch.Tensor | None:
        if tensor.ndim != 5:
            return None
        if operation == "decode":
            return super().tile_batch_input(tensor, operation)
        if tensor.shape[2] != self.ffactor_temporal or (tensor.shape[2] > 1 and tensor.stride(2) != 0):
            return None
        return tensor[:, :, :1]

    def spatial_tiled_encode(self, x: torch.Tensor):
        return self.execute_tiled_encode(x, super().spatial_tiled_encode)

    def spatial_tiled_decode(self, z: torch.Tensor):
        return self.execute_tiled_decode(z, super().spatial_tiled_decode)

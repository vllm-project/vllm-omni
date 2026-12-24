# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import Any

import torch
from diffusers import AutoencoderKLHunyuanVideo15
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedOperator,
    DistributedVaeMixin,
    GridSpec,
    TileTask,
)
from vllm_omni.diffusion.distributed.autoencoders.spatial_tiling import merge_spatial_tiles, split_spatial_tiles

logger = init_logger(__name__)


class DistributedAutoencoderKLHunyuanVideo15(AutoencoderKLHunyuanVideo15, DistributedVaeMixin):
    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any):
        model = super().from_pretrained(*args, **kwargs)
        model.init_distributed()
        return model

    def tile_split(self, z: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
        overlap_height = int(self.tile_latent_min_height * (1 - self.tile_overlap_factor))
        overlap_width = int(self.tile_latent_min_width * (1 - self.tile_overlap_factor))
        blend_height = int(self.tile_sample_min_height * self.tile_overlap_factor)
        blend_width = int(self.tile_sample_min_width * self.tile_overlap_factor)
        row_limit_height = self.tile_sample_min_height - blend_height
        row_limit_width = self.tile_sample_min_width - blend_width

        return split_spatial_tiles(
            z,
            tile_size=(self.tile_latent_min_height, self.tile_latent_min_width),
            stride=(overlap_height, overlap_width),
            tile_spec={
                "blend_height": blend_height,
                "blend_width": blend_width,
                "row_limit_height": row_limit_height,
                "row_limit_width": row_limit_width,
            },
            output_dtype=self.dtype,
        )

    def tile_exec(self, task: TileTask) -> torch.Tensor:
        return self.decoder(task.tensor)

    def tile_merge(self, coord_tensor_map: dict[tuple[int, ...], torch.Tensor], grid_spec: GridSpec) -> torch.Tensor:
        spec = grid_spec.tile_spec
        return merge_spatial_tiles(
            coord_tensor_map,
            grid_spec.grid_shape,
            blend_v=self.blend_v,
            blend_h=self.blend_h,
            blend_extent=(spec["blend_height"], spec["blend_width"]),
            keep_size=(spec["row_limit_height"], spec["row_limit_width"]),
        )

    def encode_tile_split(self, x: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
        overlap_height = int(self.tile_sample_min_height * (1 - self.tile_overlap_factor))
        overlap_width = int(self.tile_sample_min_width * (1 - self.tile_overlap_factor))
        blend_height = int(self.tile_latent_min_height * self.tile_overlap_factor)
        blend_width = int(self.tile_latent_min_width * self.tile_overlap_factor)
        row_limit_height = self.tile_latent_min_height - blend_height
        row_limit_width = self.tile_latent_min_width - blend_width

        return split_spatial_tiles(
            x,
            tile_size=(self.tile_sample_min_height, self.tile_sample_min_width),
            stride=(overlap_height, overlap_width),
            tile_spec={
                "blend_height": blend_height,
                "blend_width": blend_width,
                "row_limit_height": row_limit_height,
                "row_limit_width": row_limit_width,
            },
            output_dtype=self.dtype,
        )

    def encode_tile_exec(self, task: TileTask) -> torch.Tensor:
        return self.encoder(task.tensor)

    def tiled_encode(self, x: torch.Tensor) -> torch.Tensor:
        if not self.is_distributed_enabled():
            return super().tiled_encode(x)

        logger.debug("Encode running with distributed executor")
        return self.distributed_executor.execute(
            x,
            DistributedOperator(
                split=self.encode_tile_split,
                exec=self.encode_tile_exec,
                merge=self.tile_merge,
            ),
            broadcast_result=True,
        )

    def tiled_decode(self, z: torch.Tensor) -> torch.Tensor:
        if not self.is_distributed_enabled():
            return super().tiled_decode(z)

        logger.debug("Decode running with distributed executor")
        return self.distributed_executor.execute(
            z,
            DistributedOperator(split=self.tile_split, exec=self.tile_exec, merge=self.tile_merge),
            broadcast_result=True,
        )

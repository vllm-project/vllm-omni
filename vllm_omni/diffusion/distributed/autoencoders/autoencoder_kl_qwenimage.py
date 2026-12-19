# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import Any

import torch
from diffusers.models.autoencoders import AutoencoderKLQwenImage
from diffusers.models.autoencoders.vae import DecoderOutput
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedOperator,
    DistributedVaeMixin,
    GridSpec,
    TileTask,
)
from vllm_omni.diffusion.distributed.autoencoders.spatial_tiling import (
    merge_spatial_tiles,
    split_spatial_tiles,
    split_tile_frames,
)

logger = init_logger(__name__)


class DistributedAutoencoderKLQwenImage(AutoencoderKLQwenImage, DistributedVaeMixin):
    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any):
        model = super().from_pretrained(*args, **kwargs)
        model.init_distributed()
        return model

    def tile_split(self, z: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
        _, _, _, height, width = z.shape
        ratio = self.spatial_compression_ratio
        tasks, grid_spec = split_spatial_tiles(
            z,
            tile_size=(self.tile_sample_min_height // ratio, self.tile_sample_min_width // ratio),
            stride=(self.tile_sample_stride_height // ratio, self.tile_sample_stride_width // ratio),
            tile_spec={
                "sample_height": height * ratio,
                "sample_width": width * ratio,
                "blend_height": self.tile_sample_min_height - self.tile_sample_stride_height,
                "blend_width": self.tile_sample_min_width - self.tile_sample_stride_width,
            },
            output_dtype=self.dtype,
        )
        split_tile_frames(tasks)
        return tasks, grid_spec

    def tile_exec(self, task: TileTask) -> torch.Tensor:
        """Decode a single latent tile into RGB space."""
        self.clear_cache()
        time = []
        for k in range(len(task.tensor)):
            self._conv_idx = [0]
            tile = self.post_quant_conv(task.tensor[k])
            decoded = self.decoder(tile, feat_cache=self._feat_map, feat_idx=self._conv_idx)
            time.append(decoded)
        result = torch.cat(time, dim=2)
        return result

    def tile_merge(self, coord_tensor_map: dict[tuple[int, ...], torch.Tensor], grid_spec: GridSpec) -> torch.Tensor:
        """Merge decoded tiles into a full image."""
        self.clear_cache()

        spec = grid_spec.tile_spec
        return merge_spatial_tiles(
            coord_tensor_map,
            grid_spec.grid_shape,
            blend_v=self.blend_v,
            blend_h=self.blend_h,
            blend_extent=(spec["blend_height"], spec["blend_width"]),
            keep_size=(self.tile_sample_stride_height, self.tile_sample_stride_width),
            output_size=(spec["sample_height"], spec["sample_width"]),
        )

    def tiled_decode(self, z: torch.Tensor, return_dict: bool = True):
        if not self.is_distributed_enabled():
            return super().tiled_decode(z, return_dict=return_dict)

        logger.debug("Decode running with distributed executor")
        result = self.distributed_executor.execute(
            z,
            DistributedOperator(split=self.tile_split, exec=self.tile_exec, merge=self.tile_merge),
            broadcast_result=True,
        )
        if not return_dict:
            return (result,)

        return DecoderOutput(sample=result)

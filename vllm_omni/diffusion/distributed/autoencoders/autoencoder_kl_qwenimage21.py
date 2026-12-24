# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from itertools import pairwise
from typing import Any

import torch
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
from vllm_omni.diffusion.models.qwen_image_21.autoencoder_kl_qwenimage21 import (
    AutoencoderKLQwenImage21,
    _cudnn_deterministic,
    _unpatchify,
)

logger = init_logger(__name__)


class DistributedAutoencoderKLQwenImage21(AutoencoderKLQwenImage21, DistributedVaeMixin):
    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any):
        model = super().from_pretrained(*args, **kwargs)
        model.init_distributed()
        return model

    def tile_split(self, z: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
        # mostly copy from AutoencoderKLQwenImage21.tiled_decode
        _, _, _, height, width = z.shape
        sample_height = height * self.spatial_compression_ratio
        sample_width = width * self.spatial_compression_ratio

        tile_latent_min_height = self.tile_sample_min_height // self.spatial_compression_ratio
        tile_latent_min_width = self.tile_sample_min_width // self.spatial_compression_ratio
        tile_latent_stride_height = self.tile_sample_stride_height // self.spatial_compression_ratio
        tile_latent_stride_width = self.tile_sample_stride_width // self.spatial_compression_ratio

        if self.config.patch_size is not None:
            sample_height = sample_height // self.config.patch_size
            sample_width = sample_width // self.config.patch_size

        # Split z into overlapping tiles and decode them separately. The starts
        # are spread evenly so every tile keeps the full decode window (see
        # AutoencoderKLQwenImage21._tile_starts, vllm-omni#8850).
        starts_height = self._tile_starts(height, tile_latent_min_height, tile_latent_stride_height)
        starts_width = self._tile_starts(width, tile_latent_min_width, tile_latent_stride_width)
        # Decoded cells contributed by one latent cell, before unpatchify.
        cells_per_latent = self.spatial_compression_ratio // (self.config.patch_size or 1)
        overlap_height = [
            (start + tile_latent_min_height - following) * cells_per_latent
            for start, following in pairwise(starts_height)
        ]
        overlap_width = [
            (start + tile_latent_min_width - following) * cells_per_latent
            for start, following in pairwise(starts_width)
        ]

        tile_spec = {
            "sample_height": sample_height,
            "sample_width": sample_width,
            "starts_height": starts_height,
            "starts_width": starts_width,
            "cells_per_latent": cells_per_latent,
            "overlap_height": overlap_height,
            "overlap_width": overlap_width,
        }
        tasks, grid_spec = split_spatial_tiles(
            z,
            tile_size=(tile_latent_min_height, tile_latent_min_width),
            starts=(starts_height, starts_width),
            tile_spec=tile_spec,
            output_dtype=self.dtype,
        )
        split_tile_frames(tasks)
        return tasks, grid_spec

    def tile_exec(self, task: TileTask) -> torch.Tensor:
        """Decode a single latent tile into RGB space."""
        self.clear_cache()
        time = []
        with _cudnn_deterministic():
            for k in range(len(task.tensor)):
                tile = self.post_quant_conv(task.tensor[k])
                decoded = self.decoder(tile, first_chunk=(k == 0))
                time.append(decoded)
        result = torch.cat(time, dim=2)
        return result

    def tile_merge(self, coord_tensor_map: dict[tuple[int, ...], torch.Tensor], grid_spec: GridSpec) -> torch.Tensor:
        """Merge decoded tiles into a full image."""
        self.clear_cache()
        spec = grid_spec.tile_spec

        def keep_sizes(starts: list[int], output_size: int) -> list[int]:
            edges = [start * spec["cells_per_latent"] for start in starts]
            edges.append(output_size)
            return [end - start for start, end in pairwise(edges)]

        dec = merge_spatial_tiles(
            coord_tensor_map,
            grid_spec.grid_shape,
            blend_v=self.blend_v,
            blend_h=self.blend_h,
            blend_extent=(spec["overlap_height"], spec["overlap_width"]),
            keep_size=(
                keep_sizes(spec["starts_height"], spec["sample_height"]),
                keep_sizes(spec["starts_width"], spec["sample_width"]),
            ),
            output_size=(spec["sample_height"], spec["sample_width"]),
        )

        if self.config.patch_size is not None:
            dec = _unpatchify(dec, patch_size=self.config.patch_size)

        dec = torch.clamp(dec, min=-1.0, max=1.0)
        return dec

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

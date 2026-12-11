# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import Any

import torch
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl import DistributedAutoencoderKL_base
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedOperator,
    GridSpec,
    TileTask,
)
from vllm_omni.diffusion.distributed.autoencoders.spatial_tiling import split_spatial_tiles

logger = init_logger(__name__)


class DistributedAutoencoderKLFlux2(DistributedAutoencoderKL_base, AutoencoderKLFlux2):
    def encode_tile_split(self, x: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
        overlap_size = int(self.tile_sample_min_size * (1 - self.tile_overlap_factor))
        blend_extent = int(self.tile_latent_min_size * self.tile_overlap_factor)
        row_limit = self.tile_latent_min_size - blend_extent

        return split_spatial_tiles(
            x,
            tile_size=(self.tile_sample_min_size, self.tile_sample_min_size),
            stride=(overlap_size, overlap_size),
            tile_spec={
                "blend_extent": blend_extent,
                "row_limit": row_limit,
            },
            output_dtype=self.dtype,
        )

    def encode_tile_exec(self, task: TileTask) -> torch.Tensor:
        tile = self.encoder(task.tensor)
        if self.quant_conv is not None:
            tile = self.quant_conv(tile)
        return tile

    def encode_tile_merge(
        self, coord_tensor_map: dict[tuple[int, ...], torch.Tensor], grid_spec: GridSpec
    ) -> torch.Tensor:
        return self.tile_merge(coord_tensor_map, grid_spec)

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x.shape
        if self.use_tiling and (width > self.tile_sample_min_size or height > self.tile_sample_min_size):
            if self.is_distributed_enabled():
                logger.debug("Encode running with distributed executor")
                return self.distributed_executor.execute(
                    x,
                    DistributedOperator(
                        split=self.encode_tile_split,
                        exec=self.encode_tile_exec,
                        merge=self.encode_tile_merge,
                    ),
                    broadcast_result=True,
                )
            return self._tiled_encode(x)

        enc = self.encoder(x)
        if self.quant_conv is not None:
            enc = self.quant_conv(enc)
        return enc

    def decode(self, z: torch.Tensor, return_dict: bool = True, *args: Any, **kwargs: Any):
        if self.distributed_executor.parallel_mode == "batch":
            return self._batch_parallel_decode(z, return_dict, *args, **kwargs)
        if not self.is_distributed_enabled():
            return super().decode(z, return_dict, *args, **kwargs)

        split, exec_fn, merge = self._strategy_select(z)

        if split is not None:
            strategy = "tile" if split == self.tile_split else "patch"
            logger.info(f"Decode run with distributed executor, split strategy is {strategy}")
            result = self.distributed_executor.execute(
                z,
                DistributedOperator(split=split, exec=exec_fn, merge=merge),
                broadcast_result=True,
            )
            if not return_dict:
                return (result,)

            from diffusers.models.autoencoders.vae import DecoderOutput

            return DecoderOutput(sample=result)

        return super().decode(z, return_dict, *args, **kwargs)

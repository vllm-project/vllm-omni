# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from diffusers.models.autoencoders import AutoencoderKL as Diffusers_AutoencoderKL
from diffusers.models.autoencoders.vae import DecoderOutput
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedOperator,
    DistributedVaeMixin,
    GridSpec,
    TileTask,
)
from vllm_omni.diffusion.distributed.autoencoders.spatial_tiling import (
    merge_spatial_cores,
    merge_spatial_tiles,
    split_spatial_tiles,
)
from vllm_omni.diffusion.distributed.parallel_state import (
    get_classifier_free_guidance_world_size,
    get_data_parallel_world_size,
    get_pipeline_parallel_world_size,
)

# from vllm_omni.diffusion.models.nextstep_1_1.modeling_flux_vae import AutoencoderKL as Next_Step_AutoencoderKL

logger = init_logger(__name__)


# We use base class because some model re-implement AutoencoderKL, but split is share.
class DistributedAutoencoderKL_base(DistributedVaeMixin):
    if TYPE_CHECKING:
        config: Any
        dtype: torch.dtype
        tile_latent_min_size: int
        tile_sample_min_size: int
        tile_overlap_factor: float
        post_quant_conv: torch.nn.Module
        decoder: torch.nn.Module

        def blend_v(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int) -> torch.Tensor: ...

        def blend_h(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int) -> torch.Tensor: ...

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any):
        model = super().from_pretrained(*args, **kwargs)  # type: ignore[misc]
        model.init_distributed()
        return model

    @classmethod
    def from_config(cls, *args: Any, **kwargs: Any):
        model = super().from_config(*args, **kwargs)  # type: ignore[misc]
        model.init_distributed()
        return model

    def batch_split(self, z: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
        executor = self.distributed_executor
        num_chunks = min(z.shape[0], executor.parallel_size, executor.world_size)
        tasks = [
            TileTask(index, (index,), chunk, workload=chunk.shape[0])
            for index, chunk in enumerate(z.tensor_split(num_chunks, dim=0))
        ]
        # The concrete diffusers base supplies dtype through the mixin MRO.
        output_dtype = (
            torch.get_autocast_dtype(z.device.type) if torch.is_autocast_enabled(z.device.type) else self.dtype  # type: ignore[attr-defined]
        )
        return tasks, GridSpec(split_dims=(0,), grid_shape=(num_chunks,), output_dtype=output_dtype)

    def batch_merge(self, coord_tensor_map: dict[tuple[int, ...], torch.Tensor], grid_spec: GridSpec) -> torch.Tensor:
        return torch.cat([coord_tensor_map[(index,)] for index in range(grid_spec.grid_shape[0])], dim=0)

    def _batch_parallel_decode(self, z: torch.Tensor, return_dict: bool = True, *args: Any, **kwargs: Any):
        # Resolve the native decoder before defining the task callback. Calling
        # self.decode here would recursively enter the distributed path. The
        # concrete diffusers base supplies decode through the mixin MRO.
        native_decode = super().decode  # type: ignore[misc]
        executor = self.distributed_executor
        if z.shape[0] <= 1 or min(executor.parallel_size, executor.world_size) <= 1 or not dist.is_initialized():
            return native_decode(z, return_dict, *args, **kwargs)
        if (
            get_data_parallel_world_size() > 1
            or get_pipeline_parallel_world_size() > 1
            or get_classifier_free_guidance_world_size() > 1
        ):
            raise ValueError("VAE batch parallel decode requires DP, PP, and CFG parallel sizes to be 1")

        def decode_chunk(task: TileTask) -> torch.Tensor:
            # Keep native slicing/tiling and decoder arguments for each complete
            # image chunk; only the batch dimension is distributed.
            return native_decode(task.tensor, False, *args, **kwargs)[0]

        result = executor.execute(
            z,
            DistributedOperator(split=self.batch_split, exec=decode_chunk, merge=self.batch_merge),
            broadcast_result=True,
        )
        return DecoderOutput(sample=result) if return_dict else (result,)

    def tile_split(self, z: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
        overlap_size = int(self.tile_latent_min_size * (1 - self.tile_overlap_factor))
        blend_extent = int(self.tile_sample_min_size * self.tile_overlap_factor)
        row_limit = self.tile_sample_min_size - blend_extent

        return split_spatial_tiles(
            z,
            tile_size=(self.tile_latent_min_size, self.tile_latent_min_size),
            stride=(overlap_size, overlap_size),
            tile_spec={
                "blend_extent": blend_extent,
                "row_limit": row_limit,
            },
        )

    def tile_exec(self, task: TileTask) -> torch.Tensor:
        """Decode a single latent tile into RGB space."""
        tile = task.tensor
        if self.config.use_post_quant_conv:
            tile = self.post_quant_conv(tile)
        decoded = self.decoder(tile)
        return decoded

    def tile_merge(self, coord_tensor_map: dict[tuple[int, ...], torch.Tensor], grid_spec: GridSpec) -> torch.Tensor:
        """Blend overlapping spatial tiles into one tensor."""

        spec = grid_spec.tile_spec
        blend_extent = spec["blend_extent"]
        row_limit = spec["row_limit"]
        return merge_spatial_tiles(
            coord_tensor_map,
            grid_spec.grid_shape,
            blend_v=self.blend_v,
            blend_h=self.blend_h,
            blend_extent=(blend_extent, blend_extent),
            keep_size=(row_limit, row_limit),
        )

    def patch_split(self, z: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
        overlap_latent = int(self.tile_latent_min_size * float(self.tile_overlap_factor))
        halo_base = max(0, overlap_latent // 2)

        _, _, latent_h, latent_w = z.shape
        scale = int(2 ** (len(self.config.block_out_channels) - 1))
        max_parallel_size = self.distributed_executor.parallel_size

        root = int(math.sqrt(max_parallel_size))
        for rows in range(root, 0, -1):
            if max_parallel_size % rows == 0:
                grid_rows, grid_cols = rows, max_parallel_size // rows
                break
        tiletask_list: list[TileTask] = []
        crops = {}
        for i in range(grid_rows):
            for j in range(grid_cols):
                h0 = (i * latent_h) // grid_rows
                h1 = ((i + 1) * latent_h) // grid_rows
                w0 = (j * latent_w) // grid_cols
                w1 = ((j + 1) * latent_w) // grid_cols

                core_h = max(0, h1 - h0)
                core_w = max(0, w1 - w0)
                halo = max(halo_base, min(core_h, core_w) // 2)
                ph0 = max(0, h0 - halo)
                ph1 = min(latent_h, h1 + halo)
                pw0 = max(0, w0 - halo)
                pw1 = min(latent_w, w1 + halo)
                tile = z[:, :, ph0:ph1, pw0:pw1]
                tiletask_list.append(TileTask(len(tiletask_list), (i, j), tile, tile.shape[2] * tile.shape[3]))
                crops[i, j] = (
                    slice((h0 - ph0) * scale, (h1 - ph1) * scale if h1 < ph1 else None),
                    slice((w0 - pw0) * scale, (w1 - pw1) * scale if w1 < pw1 else None),
                )

        grid_spec = GridSpec(
            split_dims=(2, 3),
            grid_shape=(grid_rows, grid_cols),
            tile_spec={"crops": crops},
            output_dtype=self.dtype,
        )
        return tiletask_list, grid_spec

    def patch_exec(self, task: TileTask) -> torch.Tensor:
        return self.tile_exec(task)

    def patch_merge(self, coord_tensor_map: dict[tuple[int, ...], torch.Tensor], grid_spec: GridSpec) -> torch.Tensor:
        return merge_spatial_cores(coord_tensor_map, grid_spec.grid_shape, grid_spec.tile_spec["crops"])

    def _strategy_select(self, z: torch.Tensor):
        tile_latent_min_size = getattr(self, "tile_latent_min_size", None)
        tile_overlap_factor = getattr(self, "tile_overlap_factor", None)
        if tile_latent_min_size is None or tile_overlap_factor is None:
            return None, None, None
        if z.shape[-1] > tile_latent_min_size or z.shape[-2] > tile_latent_min_size:
            return self.tile_split, self.tile_exec, self.tile_merge

        return self.patch_split, self.patch_exec, self.patch_merge

    # Normally, we should override tiled_decode. However, since we also need to
    # support the patch split strategy, we override decode instead.
    def decode(self, z: torch.Tensor, return_dict: bool = True, *args: Any, **kwargs: Any):
        if self.distributed_executor.parallel_mode == "batch":
            return self._batch_parallel_decode(z, return_dict, *args, **kwargs)
        if not self.is_distributed_enabled():
            return super().decode(z, return_dict, *args, **kwargs)  # type: ignore[misc]

        split, exec, merge = self._strategy_select(z)

        if split is not None:
            strategy = "tile" if split == self.tile_split else "patch"
            logger.info(f"Decode run with distributed executor, split strategy is {strategy}")
            result = self.distributed_executor.execute(
                z, DistributedOperator(split=split, exec=exec, merge=merge), broadcast_result=False
            )
            if not return_dict:
                return (result,)

            from diffusers.models.autoencoders.vae import DecoderOutput

            return DecoderOutput(sample=result)
        else:
            return super().decode(z, return_dict, *args, **kwargs)  # type: ignore[misc]


class DistributedAutoencoderKL(DistributedAutoencoderKL_base, Diffusers_AutoencoderKL):
    pass


# Next_Step_AutoencoderKL not support tiling now, so we currently disable it.

# class DistributedAutoencoderKL_NextStep(DistributedAutoencoderKL_base, Next_Step_AutoencoderKL):
#    pass

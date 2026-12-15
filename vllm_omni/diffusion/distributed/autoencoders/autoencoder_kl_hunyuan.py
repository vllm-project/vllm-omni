# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import Any

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedOperator,
    DistributedVaeMixin,
    GridSpec,
    TileTask,
)
from vllm_omni.diffusion.models.hunyuan_image3.autoencoder import AutoencoderKLConv3D

logger = init_logger(__name__)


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
        _, _, _, height, width = z.shape
        overlap_size = int(self.tile_latent_min_size * (1 - self.tile_overlap_factor))
        blend_extent = int(self.tile_sample_min_size * self.tile_overlap_factor)
        row_limit = int(self.tile_sample_min_size - blend_extent)

        tiletask_list: list[TileTask] = []
        for i in range(0, height, overlap_size):
            for j in range(0, width, overlap_size):
                tile = z[:, :, :, i : i + self.tile_latent_min_size, j : j + self.tile_latent_min_size]
                tiletask_list.append(
                    TileTask(
                        len(tiletask_list),
                        (i // overlap_size, j // overlap_size),
                        tile,
                        workload=tile.shape[3] * tile.shape[4],
                    )
                )

        grid_spec = GridSpec(
            split_dims=(3, 4),
            grid_shape=(tiletask_list[-1].grid_coord[0] + 1, tiletask_list[-1].grid_coord[1] + 1),
            tile_spec={"blend_extent": blend_extent, "row_limit": row_limit},
            output_dtype=self.dtype,
        )
        return tiletask_list, grid_spec

    def tile_exec(self, task: TileTask) -> torch.Tensor:
        return self.decoder(task.tensor)

    def tile_merge(self, coord_tensor_map: dict[tuple[int, ...], torch.Tensor], grid_spec: GridSpec) -> torch.Tensor:
        grid_h, grid_w = grid_spec.grid_shape
        result_rows = []
        for i in range(grid_h):
            result_row = []
            for j in range(grid_w):
                tile = coord_tensor_map[(i, j)]
                if i > 0:
                    tile = self.blend_v(coord_tensor_map[(i - 1, j)], tile, grid_spec.tile_spec["blend_extent"])
                if j > 0:
                    tile = self.blend_h(coord_tensor_map[(i, j - 1)], tile, grid_spec.tile_spec["blend_extent"])
                result_row.append(tile[:, :, :, : grid_spec.tile_spec["row_limit"], : grid_spec.tile_spec["row_limit"]])
            result_rows.append(torch.cat(result_row, dim=-1))
        return torch.cat(result_rows, dim=-2)

    def encode_tile_split(self, x: torch.Tensor) -> tuple[list[TileTask], GridSpec]:
        _, _, _, height, width = x.shape
        overlap_size = int(self.tile_sample_min_size * (1 - self.tile_overlap_factor))
        blend_extent = int(self.tile_latent_min_size * self.tile_overlap_factor)
        row_limit = int(self.tile_latent_min_size - blend_extent)

        tiletask_list: list[TileTask] = []
        for i in range(0, height, overlap_size):
            for j in range(0, width, overlap_size):
                tile = x[:, :, :, i : i + self.tile_sample_min_size, j : j + self.tile_sample_min_size]
                tiletask_list.append(
                    TileTask(
                        len(tiletask_list),
                        (i // overlap_size, j // overlap_size),
                        tile,
                        workload=tile.shape[3] * tile.shape[4],
                    )
                )

        grid_spec = GridSpec(
            split_dims=(3, 4),
            grid_shape=(tiletask_list[-1].grid_coord[0] + 1, tiletask_list[-1].grid_coord[1] + 1),
            tile_spec={"blend_extent": blend_extent, "row_limit": row_limit},
            output_dtype=self.dtype,
        )
        return tiletask_list, grid_spec

    def encode_tile_exec(self, task: TileTask) -> torch.Tensor:
        return self.encoder(task.tensor)

    def encode_tile_merge(
        self, coord_tensor_map: dict[tuple[int, ...], torch.Tensor], grid_spec: GridSpec
    ) -> torch.Tensor:
        return self.tile_merge(coord_tensor_map, grid_spec)

    def encode_image_tile(self, tile: torch.Tensor) -> torch.Tensor:
        # AutoencoderKLConv3D.encode expands a single frame before tiling.
        # Recreate the view inside the forward, after packing the images.
        return self.encoder(tile.expand(-1, -1, self.ffactor_temporal, -1, -1))

    def spatial_tiled_encode(self, x: torch.Tensor):
        runner = getattr(self, "vae_tile_encode_runner", None)
        if x.shape[2] != self.ffactor_temporal or (x.shape[2] > 1 and x.stride(2) != 0):
            runner = None  # Temporal chunks keep the original encoder and ordering.
        if runner is not None:
            x = x[:, :, :1]
        if not self.is_distributed_enabled():
            if runner is None:
                return super().spatial_tiled_encode(x)
            tasks, grid = self.encode_tile_split(x)
            outputs = dict(runner.run(tasks))
            return self.encode_tile_merge({task.grid_coord: outputs[task.tile_id] for task in tasks}, grid)

        return self.distributed_executor.execute(
            x,
            DistributedOperator(
                split=self.encode_tile_split,
                exec=self.encode_tile_exec,
                merge=self.encode_tile_merge,
                exec_many=runner.run if runner is not None else None,
            ),
            broadcast_result=True,
        )

    def attach_vae_tile_encoder(self, runner) -> None:
        self.vae_tile_encode_runner = runner

    def attach_vae_tile_runner(self, runner) -> None:
        """Opt into the shared tile runner (RFC #10537).

        Serving attaches via ``vae_tile_serving.setup_hunyuan_vae_tile_runner``
        when ``--vae-tile-batch-size`` / ``--vae-tile-graph`` opt in. Component
        tests may attach a prepared ``VaeTileRunner`` explicitly.
        """
        self.vae_tile_runner = runner

    def spatial_tiled_decode(self, z: torch.Tensor):
        runner = getattr(self, "vae_tile_runner", None) if z.shape[2] == 1 else None
        if not self.is_distributed_enabled():
            if runner is None:
                return super().spatial_tiled_decode(z)
            tasks, grid = self.tile_split(z)
            outputs = dict(runner.run(tasks))
            return self.tile_merge({task.grid_coord: outputs[task.tile_id] for task in tasks}, grid)

        logger.debug("Decode running with distributed executor")
        return self.distributed_executor.execute(
            z,
            DistributedOperator(
                split=self.tile_split,
                exec=self.tile_exec,
                merge=self.tile_merge,
                exec_many=runner.run if runner is not None else None,
            ),
            broadcast_result=True,
        )

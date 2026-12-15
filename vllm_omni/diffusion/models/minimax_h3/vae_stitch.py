# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in stitched spatial merge for the checkpoint's tiled video VAE decode.

The checkpoint's ``tiled_decode`` merges the decoded tiles by materializing a
blended copy of every tile, concatenating each grid row and concatenating the
rows, which copies pixel-scale data up to four times per tile. The fork
installed here keeps the tile split, task dispatch and gather of the original
and writes each tile and its overlap blends straight into the output buffer.
The blend sources, the vertical-then-horizontal order and the dtype of every
product and sum are those of the checkpoint, so the decoded frames are
bit-identical.

Enable it with ``--additional-config '{"video_vae_stitch_tiles": true}'``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import lru_cache, partial
from types import MethodType

import torch
import torch.distributed as dist
import torch.nn as nn
from vllm.logger import init_logger

logger = init_logger(__name__)

STITCH_TILES_CONFIG = "video_vae_stitch_tiles"


def resolve_h3_video_vae_stitch_tiles(additional: Mapping[str, object]) -> bool:
    """The stitched-merge switch from ``--additional-config``, off by default."""
    value = additional.get(STITCH_TILES_CONFIG, False)
    if not isinstance(value, bool):
        raise ValueError(f"{STITCH_TILES_CONFIG} must be a boolean, got {value!r}")
    return value


@lru_cache(maxsize=64)
def _blend_weights(extent: int, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Linear blend weights, reused across tiles and calls.

    The cache holds at most 64 small tensors on the device, and they stay
    allocated after the decoder is offloaded.
    """
    positions = torch.arange(extent, dtype=dtype, device=device)
    return 1 - positions / extent, positions / extent


def _stitch_tiles(
    decoded: list[torch.Tensor],
    rows_count: int,
    cols_count: int,
    y_overlap: list[int],
    x_overlap: list[int],
    device: torch.device,
) -> torch.Tensor:
    """Write ``decoded`` tiles and their overlap blends into one buffer.

    Mirrors the checkpoint's merge: the vertical blend reads the original tile
    above, the horizontal blend then reads the original tile to the left and
    the vertically blended rows of the current tile, and the arithmetic keeps
    the tile dtype. Every tile comes from the same decoder call, so the tiles
    share one dtype. Each tile is copied into the output once, where the
    checkpoint materializes up to two blended copies of every tile plus
    per-row and final concatenations.
    """
    tiles = [tile.to(device) for tile in decoded]
    first = tiles[0]
    heights = [
        int(tiles[row * cols_count].shape[-2]) - (int(y_overlap[row]) if row + 1 < rows_count else 0)
        for row in range(rows_count)
    ]
    widths = [
        int(tiles[col].shape[-1]) - (int(x_overlap[col]) if col + 1 < cols_count else 0) for col in range(cols_count)
    ]
    output = first.new_empty((*first.shape[:-2], sum(heights), sum(widths)))
    y = 0
    for row, height in enumerate(heights):
        x = 0
        for col, width in enumerate(widths):
            tile = tiles[row * cols_count + col]
            target = output[..., y : y + height, x : x + width]
            target.copy_(tile[..., :height, :width])
            if row:
                above = tiles[(row - 1) * cols_count + col]
                extent = min(int(above.shape[-2]), int(tile.shape[-2]), int(y_overlap[row - 1]))
                count = min(extent, height)
                weight_a, weight_b = _blend_weights(extent, tile.dtype, tile.device)
                shape = [1] * tile.ndim
                shape[-2] = count
                weight_a = weight_a[:count].view(shape)
                weight_b = weight_b[:count].view(shape)
                above_overlap = above[..., -extent : -extent + count if count < extent else None, :width]
                blended = above_overlap * weight_a + tile[..., :count, :width] * weight_b
                target[..., :count, :].copy_(blended)
            if col:
                left = tiles[row * cols_count + col - 1]
                extent = min(int(left.shape[-1]), int(tile.shape[-1]), int(x_overlap[col - 1]))
                count = min(extent, width)
                weight_a, weight_b = _blend_weights(extent, tile.dtype, tile.device)
                shape = [1] * tile.ndim
                shape[-1] = count
                weight_a = weight_a[:count].view(shape)
                weight_b = weight_b[:count].view(shape)
                left_overlap = left[..., :height, -extent : -extent + count if count < extent else None]
                blended = left_overlap * weight_a + target[..., :, :count] * weight_b
                target[..., :, :count].copy_(blended)
            x += width
        y += height
    return output


def _tiled_decode_stitched(
    self, z: torch.Tensor, *, parallel_state: Callable[[], Mapping[str, object]]
) -> torch.Tensor:
    """Drop-in fork of the checkpoint's ``tiled_decode``.

    Tile split, task dispatch and gather are those of the original; only the
    merge of the decoded tiles is replaced.
    """
    if self.parallel_tiling:
        state = parallel_state()
        sp_rank = state["sp_rank"]
        sp_size = state["sp_size"]
    else:
        sp_rank, sp_size = 0, 1

    height, width = z.shape[-2] * self.vae_ratio, z.shape[-1] * self.vae_ratio
    y_idx, y_len, y_overlap = self.split_tiles(height, True)
    x_idx, x_len, x_overlap = self.split_tiles(width, True)

    i_max, j_max = len(y_idx), len(x_idx)
    num_tiles = i_max * j_max

    z_tiles = []
    for i_pos, i_len in zip(y_idx, y_len):
        i_pos, i_len = i_pos // self.vae_ratio, i_len // self.vae_ratio
        for j_pos, j_len in zip(x_idx, x_len):
            j_pos, j_len = j_pos // self.vae_ratio, j_len // self.vae_ratio
            z_tiles.append(z[..., i_pos : i_pos + i_len, j_pos : j_pos + j_len])

    stack_tiling = self.stack_tiling and not (self.training and getattr(self.decoder, "mask_enabled", False))
    decoded_tasks = self._run_tile_tasks(
        z_tiles, self._local_tile_indices(num_tiles, sp_rank, sp_size), self.decode, stack_tiling
    )
    if sp_size > 1:
        dist.barrier(group=parallel_state()["sp_process_group"])
        decoded_tasks = self._all_gather_tiled_results(decoded_tasks, num_tiles)
    return _stitch_tiles(decoded_tasks, i_max, j_max, y_overlap, x_overlap, z.device)


def install_stitched_tiled_decode(model: nn.Module, *, parallel_state: Callable[[], Mapping[str, object]]) -> None:
    """Bind the stitched ``tiled_decode`` fork on the checkpoint model instance.

    Like the temporal forks, the replacement is bound on the instance so that
    the checkpoint class shared by every component loaded from the same
    checkpoint is left untouched.
    """
    model.tiled_decode = MethodType(partial(_tiled_decode_stitched, parallel_state=parallel_state), model)
    logger.info("MiniMax-H3 VAE stitched tiled decode patch installed")


__all__ = ["install_stitched_tiled_decode", "resolve_h3_video_vae_stitch_tiles"]

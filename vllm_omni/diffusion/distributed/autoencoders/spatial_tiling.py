# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared spatial tiling helpers for distributed VAE adapters.

Provides grid slicing, per-tile frame chunking, seam-blended merging, and
core-crop merging on top of ``GridSpec`` and ``TileTask`` from
``distributed_vae_executor``. Key entry points: ``split_spatial_tiles``,
``split_tile_frames``, ``merge_spatial_tiles``, and ``merge_spatial_cores``.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import torch

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import GridSpec, TileTask

AxisSizes = int | Sequence[int]
TileMap = Mapping[tuple[int, ...], torch.Tensor] | Mapping[tuple[int, int], torch.Tensor]


def _axis_sizes(value: AxisSizes, count: int, name: str) -> Sequence[int]:
    if isinstance(value, int):
        return (value,) * count
    if len(value) != count:
        raise ValueError(f"Expected {count} entries for {name}, got {len(value)}.")
    return value


def split_spatial_tiles(
    x: torch.Tensor,
    *,
    tile_size: tuple[AxisSizes, AxisSizes],
    stride: tuple[int, int] | None = None,
    starts: tuple[Sequence[int], Sequence[int]] | None = None,
    tile_spec: dict[str, Any],
    output_dtype: torch.dtype | None = None,
) -> tuple[list[TileTask], GridSpec]:
    """Split a tensor's last two spatial dimensions into row-major tile views.

    Args:
        x: Input tensor of shape ``(..., H, W)`` with ``x.ndim >= 2``.
        tile_size: Positive ``(tile_height, tile_width)`` window sizes. Each
            axis may be a single positive integer or a sequence matching the
            number of row / column tiles.
        stride: Positive ``(stride_height, stride_width)`` regular step.
            Mutually exclusive with ``starts``.
        starts: Explicit non-empty ``(row_starts, col_starts)`` offsets.
            Mutually exclusive with ``stride``.
        tile_spec: Adapter-defined metadata stored on the returned ``GridSpec``.
        output_dtype: Optional expected output dtype recorded on ``GridSpec``.

    Returns:
        A ``(tasks, grid_spec)`` pair. Each task tensor is a view sharing
        storage with ``x``, ordered row-major, with ``workload`` equal to the
        sliced tile's spatial area.

    Raises:
        TypeError: If neither or both of ``stride`` and ``starts`` are provided.
        ValueError: If ``x.ndim < 2``, ``stride`` is non-positive, the
            resulting spatial grid is empty, or ``tile_size`` has a length
            mismatch or non-positive entry.
    """
    if (stride is None) == (starts is None):
        raise TypeError("Provide exactly one of stride or starts.")
    if x.ndim < 2:
        raise ValueError(f"Expected a tensor with at least 2 dimensions, got {x.ndim}D.")
    if starts is None:
        assert stride is not None
        stride_h, stride_w = stride
        if stride_h <= 0 or stride_w <= 0:
            raise ValueError(f"stride dimensions must be positive, got {stride!r}.")
        top_edges: Sequence[int] = range(0, x.shape[-2], stride_h)
        left_edges: Sequence[int] = range(0, x.shape[-1], stride_w)
    else:
        top_edges, left_edges = starts
    if not top_edges or not left_edges:
        raise ValueError("Spatial tile grid must be non-empty.")

    tile_heights = _axis_sizes(tile_size[0], len(top_edges), "tile_size[0]")
    tile_widths = _axis_sizes(tile_size[1], len(left_edges), "tile_size[1]")
    if any(size <= 0 for size in tile_heights) or any(size <= 0 for size in tile_widths):
        raise ValueError(f"tile_size dimensions must be positive, got {tile_size!r}.")

    tasks: list[TileTask] = []
    for row, (top, tile_h) in enumerate(zip(top_edges, tile_heights, strict=True)):
        for col, (left, tile_w) in enumerate(zip(left_edges, tile_widths, strict=True)):
            tile = x[..., top : top + tile_h, left : left + tile_w]
            tasks.append(TileTask(len(tasks), (row, col), tile, workload=tile.shape[-2] * tile.shape[-1]))
    return tasks, GridSpec(
        split_dims=(x.ndim - 2, x.ndim - 1),
        grid_shape=(len(top_edges), len(left_edges)),
        tile_spec=tile_spec,
        output_dtype=output_dtype,
    )


def split_tile_frames(tasks: list[TileTask], split_size: int | tuple[int, ...] = 1) -> None:
    """Split each 5D tile task tensor in place along the temporal axis (dim 2).

    Args:
        tasks: Tile tasks whose ``tensor`` attribute holds a 5D
            ``(B, C, T, H, W)`` tensor. Each task's ``tensor`` is replaced in
            place with a list of temporal chunk views.
        split_size: Positive chunk length or explicit tuple of chunk lengths
            passed to ``torch.Tensor.split(..., dim=2)``.

    Raises:
        ValueError: If any task tensor is not 5D.
        RuntimeError: If ``split_size`` is incompatible with the temporal size.
    """
    for task in tasks:
        tile = cast(torch.Tensor, task.tensor)
        if tile.ndim != 5:
            raise ValueError(f"Expected 5D (B, C, T, H, W) tile tensor, got {tile.ndim}D.")
        if tile.size(2) == 1 and (split_size == 1 or split_size == (1,)):
            task.tensor = [tile]
        else:
            task.tensor = list(tile.split(split_size, dim=2))


def merge_spatial_tiles(
    tiles: TileMap,
    grid_shape: tuple[int, ...],
    *,
    blend_v: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
    blend_h: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
    blend_extent: tuple[AxisSizes, AxisSizes],
    keep_size: tuple[AxisSizes, AxisSizes],
    output_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Blend overlapping 2D tile outputs above-then-left and concatenate them.

    Each tile is blended vertically with the already-blended tile directly
    above it (``blended_prev_row[j]``), then horizontally with the
    already-blended tile to its left (``blended_curr_row[j - 1]``), then
    cropped to ``keep_size`` before concatenation. Carrying the blended row
    outputs forward matches Diffusers' in-place corner-blending semantics for
    both in-place and out-of-place ``blend_v`` / ``blend_h`` callbacks
    (callbacks that mutate their second argument in place still mutate tensors
    inside ``tiles``).

    Args:
        tiles: Mapping from ``(row, col)`` coordinates to decoded or encoded
            tile tensors with spatial dimensions at ``(-2, -1)``.
        grid_shape: Two-element ``(grid_h, grid_w)`` positive grid dimensions.
        blend_v: Vertical seam blending callback ``(above, current, extent)``.
        blend_h: Horizontal seam blending callback ``(left, current, extent)``.
        blend_extent: ``(vertical, horizontal)`` blend extents; each axis may
            be a scalar or a sequence of length ``grid_h - 1`` / ``grid_w - 1``.
        keep_size: ``(height, width)`` slice limits retained from each tile;
            each axis may be a scalar or a sequence of length ``grid_h`` /
            ``grid_w``.
        output_size: Optional final ``(height, width)`` crop applied after
            concatenating all rows and columns.

    Returns:
        The stitched tensor with spatial dimensions at ``(-2, -1)``.

    Raises:
        ValueError: If ``grid_shape`` is not a positive 2D shape or any
            per-axis sequence length does not match ``grid_shape``.
    """
    if len(grid_shape) != 2:
        raise ValueError(f"Expected a 2D (rows, cols) grid_shape, got {grid_shape!r}.")
    grid_h, grid_w = grid_shape
    if grid_h <= 0 or grid_w <= 0:
        raise ValueError(f"grid_shape dimensions must be positive, got {grid_shape!r}.")
    blend_heights = _axis_sizes(blend_extent[0], grid_h - 1, "blend_extent[0]")
    blend_widths = _axis_sizes(blend_extent[1], grid_w - 1, "blend_extent[1]")
    keep_heights = _axis_sizes(keep_size[0], grid_h, "keep_size[0]")
    keep_widths = _axis_sizes(keep_size[1], grid_w, "keep_size[1]")

    blended_prev_row: list[torch.Tensor] = []
    rows = []
    for i in range(grid_h):
        blended_curr_row: list[torch.Tensor] = []
        row = []
        for j in range(grid_w):
            tile = tiles[(i, j)]
            # Use blended neighbors since out-of-place callbacks leave the original tiles unchanged.
            if i > 0:
                tile = blend_v(blended_prev_row[j], tile, blend_heights[i - 1])
            if j > 0:
                tile = blend_h(blended_curr_row[j - 1], tile, blend_widths[j - 1])
            blended_curr_row.append(tile)
            row.append(tile[..., : keep_heights[i], : keep_widths[j]])
        blended_prev_row = blended_curr_row
        rows.append(torch.cat(row, dim=-1))
    merged = torch.cat(rows, dim=-2)
    if output_size is None:
        return merged
    height, width = output_size
    return merged[..., :height, :width]


def merge_spatial_cores(
    tiles: TileMap,
    grid_shape: tuple[int, ...],
    crops: dict[tuple[int, int], tuple[slice, slice]],
) -> torch.Tensor:
    """Crop each output tile to its owned spatial core and concatenate the grid.

    Args:
        tiles: Mapping from ``(row, col)`` coordinates to tile tensors with
            spatial dimensions at ``(-2, -1)``.
        grid_shape: Two-element ``(rows, cols)`` positive grid dimensions.
        crops: Mapping from ``(row, col)`` to ``(height_slice, width_slice)``
            applied to each tile before concatenation.

    Returns:
        The concatenated tensor with spatial dimensions at ``(-2, -1)``.

    Raises:
        ValueError: If ``grid_shape`` is not a positive 2D shape.
    """
    if len(grid_shape) != 2:
        raise ValueError(f"Expected a 2D (rows, cols) grid_shape, got {grid_shape!r}.")
    rows, cols = grid_shape
    if rows <= 0 or cols <= 0:
        raise ValueError(f"grid_shape dimensions must be positive, got {grid_shape!r}.")
    result_rows = []
    for i in range(rows):
        row = []
        for j in range(cols):
            height_slice, width_slice = crops[i, j]
            row.append(tiles[i, j][..., height_slice, width_slice])
        result_rows.append(torch.cat(row, dim=-1))
    return torch.cat(result_rows, dim=-2)

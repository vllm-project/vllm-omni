# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math

import pytest
import torch

from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl import DistributedAutoencoderKL
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_flux2 import DistributedAutoencoderKLFlux2
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import DistributedAutoencoderKLHunyuan
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan_video_15 import (
    DistributedAutoencoderKLHunyuanVideo15,
)
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_ltx2 import DistributedAutoencoderKLLTX2Video
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_qwenimage import DistributedAutoencoderKLQwenImage
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_qwenimage21 import (
    DistributedAutoencoderKLQwenImage21,
)
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import DistributedAutoencoderKLWan
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import (
    DistributedVaeExecutor,
    GridSpec,
)
from vllm_omni.diffusion.distributed.autoencoders.spatial_tiling import (
    merge_spatial_cores,
    merge_spatial_tiles,
    split_spatial_tiles,
    split_tile_frames,
)
from vllm_omni.diffusion.models.bagel.autoencoder import DistributedAutoEncoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("shape", "stride", "grid", "output_dtype"),
    [
        ((2, 3, 2, 3), (3, 4), (1, 1), None),
        ((2, 3, 4, 5), (3, 4), (2, 2), torch.float16),
        ((2, 1, 3, 5, 4), (2, 3), (3, 2), torch.bfloat16),
        ((1, 2, 2, 9), (2, 3), (1, 3), None),
        ((1, 2, 6, 2), (3, 4), (2, 1), None),
    ],
)
def test_split_spatial_tile_views(shape, stride, grid, output_dtype):
    x = torch.arange(2 * math.prod(shape)).reshape(*shape[:-1], 2 * shape[-1])[..., ::2]
    tasks, spec = split_spatial_tiles(
        x, tile_size=(3, 4), stride=stride, tile_spec={"row_limit": 2}, output_dtype=output_dtype
    )

    assert spec.grid_shape == grid
    assert spec.split_dims == (x.ndim - 2, x.ndim - 1)
    assert spec.tile_spec == {"row_limit": 2}
    assert spec.output_dtype == output_dtype
    assert len(tasks) == math.prod(grid)
    for index, task in enumerate(tasks):
        row, col = divmod(index, grid[1])
        top, left = row * stride[0], col * stride[1]
        expected = x[..., top : top + 3, left : left + 4]
        assert (task.tile_id, task.grid_coord, task.workload) == (index, (row, col), math.prod(expected.shape[-2:]))
        assert isinstance(task.tensor, torch.Tensor)
        assert task.tensor.data_ptr() == expected.data_ptr()
        torch.testing.assert_close(task.tensor, expected, check_stride=True)


def test_split_spatial_tiles_explicit_starts():
    x = torch.arange(2 * 3 * 7 * 14).reshape(1, 2, 3, 7, 14)[..., ::2]
    row_starts, col_starts = [0, 2, 4], [0, 3]
    tasks, spec = split_spatial_tiles(
        x,
        tile_size=(3, 4),
        starts=(row_starts, col_starts),
        tile_spec={"mode": "explicit"},
        output_dtype=torch.float32,
    )

    assert spec.grid_shape == (3, 2)
    assert spec.split_dims == (3, 4)
    assert spec.tile_spec == {"mode": "explicit"}
    assert spec.output_dtype == torch.float32
    assert len(tasks) == 6
    for index, task in enumerate(tasks):
        row, col = divmod(index, 2)
        top, left = row_starts[row], col_starts[col]
        expected = x[..., top : top + 3, left : left + 4]
        assert (task.tile_id, task.grid_coord, task.workload) == (index, (row, col), math.prod(expected.shape[-2:]))
        assert isinstance(task.tensor, torch.Tensor)
        assert task.tensor.data_ptr() == expected.data_ptr()
        torch.testing.assert_close(task.tensor, expected, check_stride=True)


@pytest.mark.parametrize(
    ("tile_size", "expected_heights", "expected_widths"),
    [
        (([4, 5, 3], [5, 6, 4]), [4, 5, 3], [5, 6, 4]),
        ((3, [5, 6, 4]), [3, 3, 3], [5, 6, 4]),
    ],
)
def test_split_spatial_tiles_per_axis_sizes(tile_size, expected_heights, expected_widths):
    x = torch.arange(2 * 3 * 9 * 22).reshape(1, 2, 3, 9, 22)[..., ::2]
    row_starts, col_starts = [0, 2, 6], [0, 3, 7]
    tasks, spec = split_spatial_tiles(
        x,
        tile_size=tile_size,
        starts=(row_starts, col_starts),
        tile_spec={"mode": "per_rank"},
        output_dtype=torch.float32,
    )

    assert spec.grid_shape == (3, 3)
    assert spec.split_dims == (3, 4)
    assert len(tasks) == 9
    for index, task in enumerate(tasks):
        row, col = divmod(index, 3)
        top, left = row_starts[row], col_starts[col]
        expected = x[..., top : top + expected_heights[row], left : left + expected_widths[col]]
        assert (task.tile_id, task.grid_coord, task.workload) == (index, (row, col), math.prod(expected.shape[-2:]))
        assert isinstance(task.tensor, torch.Tensor)
        assert task.tensor.data_ptr() == expected.data_ptr()
        torch.testing.assert_close(task.tensor, expected, check_stride=True)


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        ({"x": torch.zeros(1, 1, 4, 4), "tile_size": (2, 2), "tile_spec": {}}, TypeError),
        (
            {
                "x": torch.zeros(1, 1, 4, 4),
                "tile_size": (2, 2),
                "stride": (2, 2),
                "starts": ([0], [0]),
                "tile_spec": {},
            },
            TypeError,
        ),
        ({"x": torch.zeros(4), "tile_size": (2, 2), "stride": (2, 2), "tile_spec": {}}, ValueError),
        ({"x": torch.zeros(1, 1, 4, 4), "tile_size": (0, 2), "stride": (2, 2), "tile_spec": {}}, ValueError),
        (
            {"x": torch.zeros(1, 1, 4, 4), "tile_size": ([2, 0], [2, 2]), "starts": ([0, 2], [0, 2]), "tile_spec": {}},
            ValueError,
        ),
        (
            {"x": torch.zeros(1, 1, 4, 4), "tile_size": (2, [2, -1]), "starts": ([0, 2], [0, 2]), "tile_spec": {}},
            ValueError,
        ),
        (
            {"x": torch.zeros(1, 1, 4, 4), "tile_size": ([2], [2, 2]), "starts": ([0, 2], [0, 2]), "tile_spec": {}},
            ValueError,
        ),
        (
            {"x": torch.zeros(1, 1, 4, 4), "tile_size": ([2, 2], [2]), "starts": ([0, 2], [0, 2]), "tile_spec": {}},
            ValueError,
        ),
        ({"x": torch.zeros(1, 1, 4, 4), "tile_size": (2, 2), "stride": (0, 2), "tile_spec": {}}, ValueError),
        ({"x": torch.zeros(1, 1, 4, 4), "tile_size": (2, 2), "stride": (-2, 2), "tile_spec": {}}, ValueError),
        ({"x": torch.zeros(1, 1, 4, 4), "tile_size": (2, 2), "starts": ([], [0]), "tile_spec": {}}, ValueError),
        ({"x": torch.zeros(1, 1, 0, 4), "tile_size": (2, 2), "stride": (2, 2), "tile_spec": {}}, ValueError),
    ],
)
def test_split_spatial_tiles_rejects_invalid_arguments(kwargs, exc_type):
    with pytest.raises(exc_type):
        split_spatial_tiles(**kwargs)


def test_split_tile_frames_validates_rank_and_split_size():
    four_d_tasks, _ = split_spatial_tiles(torch.zeros(1, 1, 4, 6), tile_size=(4, 6), stride=(4, 6), tile_spec={})
    with pytest.raises(ValueError, match="5D"):
        split_tile_frames(four_d_tasks)

    mismatch_tasks, _ = split_spatial_tiles(torch.zeros(1, 1, 1, 4, 4), tile_size=(4, 4), stride=(4, 4), tile_spec={})
    with pytest.raises(RuntimeError):
        split_tile_frames(mismatch_tasks, split_size=(1, 4))

    single_frame = torch.arange(16, dtype=torch.float32).reshape(1, 1, 1, 4, 4)
    ok_tasks, _ = split_spatial_tiles(single_frame, tile_size=(4, 4), stride=(4, 4), tile_spec={})
    split_tile_frames(ok_tasks, split_size=(1,))
    assert len(ok_tasks[0].tensor) == 1
    assert ok_tasks[0].tensor[0].data_ptr() == single_frame.data_ptr()


def _linear_blend_v(a: torch.Tensor, b: torch.Tensor, extent: int, *, inplace: bool) -> torch.Tensor:
    out = b if inplace else b.clone()
    extent = min(a.shape[-2], out.shape[-2], extent)
    for y in range(extent):
        out[..., y, :] = a[..., -extent + y, :] * (1 - y / extent) + out[..., y, :] * (y / extent)
    return out


def _linear_blend_h(a: torch.Tensor, b: torch.Tensor, extent: int, *, inplace: bool) -> torch.Tensor:
    out = b if inplace else b.clone()
    extent = min(a.shape[-1], out.shape[-1], extent)
    for x in range(extent):
        out[..., :, x] = a[..., :, -extent + x] * (1 - x / extent) + out[..., :, x] * (x / extent)
    return out


def test_merge_spatial_tiles_matches_for_inplace_and_functional_blends():
    base_tiles = {
        (0, 0): torch.full((1, 1, 1, 4, 8), 20.0),
        (0, 1): torch.full((1, 1, 1, 4, 8), 24.0),
        (1, 0): torch.full((1, 1, 1, 4, 8), 28.0),
        (1, 1): torch.full((1, 1, 1, 4, 8), 32.0),
    }
    inplace_tiles = {coord: tensor.clone() for coord, tensor in base_tiles.items()}
    functional_tiles = {coord: tensor.clone() for coord, tensor in base_tiles.items()}

    inplace_out = merge_spatial_tiles(
        inplace_tiles,
        (2, 2),
        blend_v=lambda a, b, e: _linear_blend_v(a, b, e, inplace=True),
        blend_h=lambda a, b, e: _linear_blend_h(a, b, e, inplace=True),
        blend_extent=(1, 2),
        keep_size=(3, 6),
    )
    functional_out = merge_spatial_tiles(
        functional_tiles,
        (2, 2),
        blend_v=lambda a, b, e: _linear_blend_v(a, b, e, inplace=False),
        blend_h=lambda a, b, e: _linear_blend_h(a, b, e, inplace=False),
        blend_extent=([1], [2]),
        keep_size=([3, 3], [6, 6]),
    )

    torch.testing.assert_close(functional_out, inplace_out, rtol=0, atol=0)
    for coord, original in base_tiles.items():
        torch.testing.assert_close(functional_tiles[coord], original, rtol=0, atol=0)


def test_merge_spatial_tiles_and_cores_validate_grid_and_axis_lengths():
    tiles = {
        (0, 0): torch.zeros(1, 1, 4, 4),
        (0, 1): torch.zeros(1, 1, 4, 4),
        (1, 0): torch.zeros(1, 1, 4, 4),
        (1, 1): torch.zeros(1, 1, 4, 4),
    }

    def noop(_a: torch.Tensor, b: torch.Tensor, _e: int) -> torch.Tensor:
        return b

    for bad_grid in [(2,), (1, 2, 2), (0, 2), (2, 0)]:
        with pytest.raises(ValueError):
            merge_spatial_tiles(tiles, bad_grid, blend_v=noop, blend_h=noop, blend_extent=(1, 1), keep_size=(2, 2))
        with pytest.raises(ValueError):
            merge_spatial_cores(tiles, bad_grid, {(0, 0): (slice(0, 2), slice(0, 2))})

    with pytest.raises(ValueError, match="blend_extent"):
        merge_spatial_tiles(tiles, (2, 2), blend_v=noop, blend_h=noop, blend_extent=([1, 1], 1), keep_size=(2, 2))
    with pytest.raises(ValueError, match="keep_size"):
        merge_spatial_tiles(tiles, (2, 2), blend_v=noop, blend_h=noop, blend_extent=(1, 1), keep_size=(2, [2, 2, 2]))


@pytest.mark.parametrize("prefix", [(1, 2), (1, 2, 3)])
def test_merge_spatial_cores_assembles_4d_and_5d_grids(prefix):
    full = torch.arange(math.prod(prefix) * 5 * 7, dtype=torch.float32).reshape(*prefix, 5, 7)
    tiles = {
        (0, 0): full[..., 0:4, 0:5],
        (0, 1): full[..., 0:4, 2:7],
        (1, 0): full[..., 1:5, 0:5],
        (1, 1): full[..., 1:5, 2:7],
    }
    crops = {
        (0, 0): (slice(0, 2), slice(0, 3)),
        (0, 1): (slice(0, 2), slice(1, None)),
        (1, 0): (slice(1, None), slice(0, 3)),
        (1, 1): (slice(1, None), slice(1, None)),
    }
    merged = merge_spatial_cores(tiles, (2, 2), crops)
    torch.testing.assert_close(merged, full, rtol=0, atol=0)


def _tiling_vae(cls):
    vae = cls.__new__(cls)
    torch.nn.Module.__init__(vae)
    vae.register_parameter("weight", torch.nn.Parameter(torch.empty(0, dtype=torch.float32)))
    vae.encoder = torch.nn.Identity()
    vae.decoder = torch.nn.Identity()
    vae.temporal_compression_ratio = vae.spatial_compression_ratio = 1
    vae.tile_overlap_factor = 0.25
    vae.tile_sample_min_size = vae.tile_latent_min_size = 8
    vae.tile_sample_min_height, vae.tile_sample_min_width = 8, 16
    vae.tile_latent_min_height, vae.tile_latent_min_width = 8, 16
    vae.tile_sample_stride_height, vae.tile_sample_stride_width = 6, 12
    if cls is DistributedAutoencoderKLWan:
        vae.register_to_config(patch_size=None, scale_factor_temporal=1)
        vae._cached_conv_counts = {"encoder": 0, "decoder": 0}
    return vae


_SQUARE_SEAM = torch.tensor(
    [[0.0] * 7 + [4.0] + [8.0] * 4] * 6
    + [
        [0.0] * 7 + [2.0] + [8.0] * 4,
        [8.0] * 7 + [11.0] + [16.0] * 4,
    ]
    + [[16.0] * 7 + [20.0] + [24.0] * 4] * 4
)

_RECT_SEAM = torch.tensor(
    [[0.0] * 13 + [2.0, 4.0, 6.0] + [8.0] * 8] * 6
    + [
        [0.0] * 13 + [0.5, 2.0, 4.5] + [8.0] * 8,
        [8.0] * 13 + [9.25, 11.0, 13.25] + [16.0] * 8,
    ]
    + [[16.0] * 13 + [18.0, 20.0, 22.0] + [24.0] * 8] * 4
)


@pytest.mark.parametrize(
    ("cls", "operation", "ndim", "rectangular", "output_size", "output_dtype"),
    [
        (DistributedAutoencoderKL, "tile", 4, False, (12, 12), None),
        (DistributedAutoencoderKLFlux2, "encode_tile", 4, False, (12, 12), torch.float32),
        (DistributedAutoencoderKLHunyuan, "tile", 5, False, (12, 12), torch.float32),
        (DistributedAutoencoderKLHunyuan, "encode_tile", 5, False, (12, 12), torch.float32),
        (DistributedAutoencoderKLHunyuanVideo15, "tile", 5, True, (12, 24), torch.float32),
        (DistributedAutoencoderKLHunyuanVideo15, "encode_tile", 5, True, (12, 24), torch.float32),
        (DistributedAutoencoderKLQwenImage, "tile", 5, True, (9, 17), torch.float32),
        (DistributedAutoencoderKLLTX2Video, "tile", 5, True, (9, 17), torch.float32),
        (DistributedAutoencoderKLWan, "tile", 5, True, (9, 17), torch.float32),
        (DistributedAutoencoderKLWan, "encode_tile", 5, True, (9, 17), torch.float32),
        (DistributedAutoEncoder, "decode_tile", 4, True, (9, 17), torch.float16),
        (DistributedAutoEncoder, "encode_tile", 4, True, (9, 17), torch.float32),
    ],
)
def test_adapter_blends_and_crops_tiles(cls, operation, ndim, rectangular, output_size, output_dtype):
    """Give each padded tile a different value so asymmetric height and width seams are observable."""
    vae = _tiling_vae(cls)
    prefix = (1, 1, 2) if ndim == 5 else (1, 2)
    input_hw = (9, 17) if rectangular else (9, 10)
    tile_hw = (8, 16) if rectangular else (8, 8)
    tasks, spec = getattr(vae, f"{operation}_split")(torch.zeros(*prefix, *input_hw, dtype=torch.float16))
    assert spec.grid_shape == (2, 2)
    assert spec.output_dtype == output_dtype
    planes = torch.tensor([0.0, 0.125]).reshape(*prefix, 1, 1)
    tiles = {t.grid_coord: (planes + t.tile_id / 4).expand(*prefix, *tile_hw).clone() for t in tasks}
    merge = getattr(vae, f"{operation}_merge", None) or vae.tile_merge
    output = merge(tiles, spec)

    seam = _RECT_SEAM if rectangular else _SQUARE_SEAM
    height, width = output_size
    torch.testing.assert_close(output, planes + seam[:height, :width] / 32, rtol=0, atol=0)


def test_flux2_encode_tile_merge_delegates_through_tile_merge():
    assert DistributedAutoencoderKLFlux2.encode_tile_merge.__name__ == "encode_tile_merge"

    sentinel = torch.ones(1, 1, 2, 2)
    called = []

    class _OverrideFlux2(DistributedAutoencoderKLFlux2):
        def tile_merge(self, coord_tensor_map, grid_spec):
            called.append((coord_tensor_map, grid_spec))
            return sentinel

    vae = _tiling_vae(_OverrideFlux2)
    spec = GridSpec(split_dims=(2, 3), grid_shape=(1, 1), tile_spec={"blend_extent": 0, "row_limit": 2})
    tiles = {(0, 0): sentinel}
    assert vae.encode_tile_merge(tiles, spec) is sentinel
    assert called == [(tiles, spec)]


@pytest.mark.parametrize(
    "cls",
    [DistributedAutoencoderKLQwenImage, DistributedAutoencoderKLQwenImage21, DistributedAutoencoderKLWan],
)
def test_5d_tile_split_rejects_4d_input(cls):
    vae = _tiling_vae(cls)
    with pytest.raises(ValueError):
        vae.tile_split(torch.zeros(1, 2, 8, 8))


@pytest.mark.parametrize(
    ("cls", "channels", "scale"),
    [(DistributedAutoencoderKL, (8, 16), 2), (DistributedAutoencoderKLFlux2, (8, 16, 32), 4)],
)
def test_patch_decode_crops_to_each_core(cls, channels, scale):
    vae = _tiling_vae(cls)
    vae.tile_latent_min_size = 16
    vae.register_to_config(block_out_channels=channels, use_post_quant_conv=False)
    executor = DistributedVaeExecutor.__new__(DistributedVaeExecutor)
    executor.parallel_size = 6
    vae.distributed_executor = executor
    vae.decoder = torch.nn.Upsample(scale_factor=scale, mode="nearest")
    z = torch.arange(2 * 5 * 7, dtype=torch.float32).reshape(1, 2, 5, 7)

    split, decode, merge = vae._strategy_select(z)
    tasks, spec = split(z)
    assert spec.grid_shape == (2, 3)
    output = merge({task.grid_coord: decode(task) for task in tasks}, spec)
    torch.testing.assert_close(output, vae.decoder(z), atol=0, rtol=0)


@pytest.mark.parametrize("frames", [1, 4])
@pytest.mark.parametrize("cls", [DistributedAutoencoderKLQwenImage, DistributedAutoencoderKLWan])
def test_decode_split_keeps_frame_views_in_order(cls, frames):
    vae = _tiling_vae(cls)
    z = torch.arange(frames * 10 * 50).reshape(1, 1, frames, 10, 50)[..., ::2]
    tasks, spec = vae.tile_split(z)
    assert spec.grid_shape == (2, 3)
    assert len(tasks) == 6
    for index, task in enumerate(tasks):
        row, col = divmod(index, 3)
        expected = z[..., 6 * row : 6 * row + 8, 12 * col : 12 * col + 16]
        assert (task.tile_id, task.grid_coord, task.workload) == (index, (row, col), math.prod(expected.shape[-2:]))
        assert len(task.tensor) == frames
        for k, frame in enumerate(task.tensor):
            ref = expected[:, :, k : k + 1]
            assert frame.data_ptr() == ref.data_ptr()
            torch.testing.assert_close(frame, ref, check_stride=True)


@pytest.mark.parametrize(("frames", "group_sizes"), [(3, [1]), (9, [1, 4, 4]), (11, [1, 4, 4])])
def test_wan_encode_tiles_keep_only_complete_frame_groups(frames, group_sizes):
    vae = _tiling_vae(DistributedAutoencoderKLWan)
    vae.register_to_config(patch_size=2, scale_factor_temporal=4)
    vae.spatial_compression_ratio = 2
    x = torch.arange(frames * 5 * 26).reshape(1, 1, frames, 5, 26)[..., ::2]
    tasks, spec = vae.encode_tile_split(x)
    assert spec.grid_shape == (2, 3)
    for task in tasks:
        row, col = task.grid_coord
        tile = x[..., 3 * row : 3 * row + 4, 6 * col : 6 * col + 8]
        start = 0
        for group, size in zip(task.tensor, group_sizes, strict=True):
            ref = tile[:, :, start : start + size]
            assert group.data_ptr() == ref.data_ptr()
            torch.testing.assert_close(group, ref, check_stride=True)
            start += size


def test_wan_crops_patch_grid_before_unpacking_pixels():
    vae = _tiling_vae(DistributedAutoencoderKLWan)
    vae.register_to_config(patch_size=2)
    vae.spatial_compression_ratio = 2
    _, spec = vae.tile_split(torch.zeros(1, 4, 1, 2, 1))
    channels = torch.tensor([-2.0, 0.5, -0.25, 2.0]).reshape(1, 4, 1, 1, 1)
    output = vae.tile_merge({(0, 0): channels.expand(1, 4, 1, 3, 3)}, spec)

    patch = torch.tensor([[-1.0, -0.25], [0.5, 1.0]])
    torch.testing.assert_close(output, patch.repeat(2, 1).reshape(1, 1, 1, 4, 2), rtol=0, atol=0)

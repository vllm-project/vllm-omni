# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for the opt-in stitched spatial merge of the MiniMax-H3 video VAE."""

import math
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.minimax_h3 import vae as vae_module
from vllm_omni.diffusion.models.minimax_h3 import vae_stitch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

RATIO = 4
TILE, OVERLAP = 16, 4


def get_parallel_state():
    raise AssertionError("parallel tiling is not exercised by these tests")


def _checkpoint_merge(self, all_decoded, i_max, j_max, y_overlap, x_overlap, z):
    """The merge at the end of the checkpoint's ``tiled_decode``, in row-major tile order."""
    rows: list[list[torch.Tensor]] = []
    for i in range(i_max):
        rows.append([all_decoded[i * j_max + j].to(z.device) for j in range(j_max)])

    result_rows = []
    for i, row in enumerate(rows):
        result_row = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = self.blend(rows[i - 1][j], tile, y_overlap[i - 1], dim=-2)
            if j > 0:
                tile = self.blend(row[j - 1], tile, x_overlap[j - 1], dim=-1)
            if i < len(rows) - 1:
                tile = tile[..., : -y_overlap[i], :]
            if j < len(row) - 1:
                tile = tile[..., :, : -x_overlap[j]]
            result_row.append(tile)
        result_rows.append(torch.cat(result_row, dim=-1))
    return torch.cat(result_rows, dim=-2)


class _Decoder:
    mask_enabled = False


class _RecordingProcessor:
    @staticmethod
    def revert_tensor(decoded):
        return decoded


class _CheckpointModel:
    """The checkpoint's tiled decode, with a fixed decoder in place of the ViT."""

    vae_ratio = RATIO
    decoder_tile_size = TILE
    decoder_tile_overlap_min = OVERLAP
    tile_size = TILE
    tile_overlap_min = OVERLAP
    parallel_tiling = False
    training = False

    def __init__(self, stack_tiling=False):
        self.stack_tiling = stack_tiling
        self.decoder = _Decoder()
        generator = torch.Generator().manual_seed(0)
        self.decode_weight = torch.randn(3, 24, generator=generator)
        self.decode_bias = torch.randn(3, generator=generator)

    def decode(self, tile):
        up = tile.float().repeat_interleave(self.vae_ratio, -2).repeat_interleave(self.vae_ratio, -1)
        return (torch.einsum("bcthw,oc->bothw", up, self.decode_weight) + self.decode_bias.view(1, 3, 1, 1, 1)).to(
            tile.dtype
        )

    def split_tiles(self, input_len, is_decoder=False):
        tile_size = self.decoder_tile_size if is_decoder else self.tile_size
        tile_overlap_min = self.decoder_tile_overlap_min if is_decoder else self.tile_overlap_min

        if tile_size >= input_len:
            return [0], [input_len], []

        N = math.ceil(input_len / tile_size)
        while True:
            overlaps = [tile_overlap_min] * (N - 1)
            remaining = tile_size * N - sum(overlaps) - input_len

            if remaining < 0:
                N += 1
            else:
                break

        remaining_units = remaining // self.vae_ratio
        for i in range(remaining_units):
            overlaps[i % (N - 1)] += self.vae_ratio

        tile_start_idx = [0]
        for i in range(N - 1):
            tile_start_idx.append(tile_start_idx[-1] + tile_size - overlaps[i])

        tile_len = [tile_size] * N
        return tile_start_idx, tile_len, overlaps

    def blend(self, a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int) -> torch.Tensor:
        blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)

        positions = torch.arange(blend_extent, device=b.device, dtype=b.dtype)
        weight_a = 1 - positions / blend_extent
        weight_b = positions / blend_extent

        shape = [1] * a.ndim
        shape[dim] = blend_extent
        weight_a = weight_a.view(shape)
        weight_b = weight_b.view(shape)

        slice_a = [slice(None)] * a.ndim
        slice_a[dim] = slice(-blend_extent, None)
        a_overlap = a[tuple(slice_a)]

        slice_b = [slice(None)] * b.ndim
        slice_b[dim] = slice(0, blend_extent)
        b_overlap = b[tuple(slice_b)]

        blended = a_overlap * weight_a + b_overlap * weight_b

        if blend_extent < b.shape[dim]:
            slice_b_rest = [slice(None)] * b.ndim
            slice_b_rest[dim] = slice(blend_extent, None)
            b_rest = b[tuple(slice_b_rest)]
            return torch.cat([blended, b_rest], dim=dim)
        else:
            return blended

    def _local_tile_indices(self, num_tiles, sp_rank, sp_size):
        return list(range(sp_rank, num_tiles, sp_size))

    def _run_tile_tasks(self, tiles, tile_indices, forward_fn, stack_tiling, cls_agg=None):
        if stack_tiling and tile_indices:
            sample_batch_size = tiles[0].shape[0]
            tile_batch = torch.cat([tiles[idx] for idx in tile_indices], dim=0)
            output_batch = forward_fn(tile_batch)
            output_tiles = output_batch.unflatten(0, (len(tile_indices), sample_batch_size)).unbind(dim=0)
            if cls_agg is not None:
                cls_agg.collect_stacked(len(tile_indices), sample_batch_size)
            return list(output_tiles)

        tasks = []
        for idx in tile_indices:
            tasks.append(forward_fn(tiles[idx]))
            if cls_agg is not None:
                cls_agg.collect()
        return tasks

    def tiled_decode(self, z):
        """The checkpoint's ``tiled_decode`` for one rank, verbatim."""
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
        return _checkpoint_merge(self, decoded_tasks, i_max, j_max, y_overlap, x_overlap, z)


def _latent(height, width, dtype):
    generator = torch.Generator().manual_seed(1)
    return torch.randn(1, 24, 2, height, width, generator=generator).to(dtype)


def _assert_bitwise_equal(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def _install(model):
    vae_stitch.install_stitched_tiled_decode(model, parallel_state=get_parallel_state)


@pytest.mark.parametrize(("rows", "cols"), [(1, 1), (1, 3), (3, 1), (2, 2), (2, 3), (3, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize(("short_tail", "special_values"), [(False, False), (True, False), (True, True)])
def test_stitch_matches_the_checkpoint_merge_on_tile_grids(rows, cols, dtype, short_tail, special_values):
    generator = torch.Generator().manual_seed(42)
    tiles = []
    for row in range(rows):
        for col in range(cols):
            height = 5 if short_tail and row == rows - 1 else 8
            width = 6 if short_tail and col == cols - 1 else 9
            tile = torch.randn(2, 3, 2, height, width, generator=generator).to(dtype)
            if special_values:
                tile.flatten()[:6] = torch.tensor(
                    [0.0, -0.0, float("inf"), float("-inf"), float("nan"), 1.0], dtype=dtype
                )
            tiles.append(tile)
    y_overlap, x_overlap = [3] * (rows - 1), [4] * (cols - 1)
    model = _CheckpointModel()

    expected = _checkpoint_merge(model, tiles, rows, cols, y_overlap, x_overlap, torch.zeros(1))
    actual = vae_stitch._stitch_tiles(tiles, rows, cols, y_overlap, x_overlap, torch.device("cpu"))

    _assert_bitwise_equal(actual, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_stitch_matches_the_checkpoint_merge_when_an_overlap_exceeds_the_cropped_tile(dtype):
    """Overlaps of 6 and 5 on 8x9 tiles leave crops shorter than the blend extent."""
    generator = torch.Generator().manual_seed(7)
    tiles = [torch.randn(2, 3, 2, 8, 9, generator=generator).to(dtype) for _ in range(6)]
    model = _CheckpointModel()

    expected = _checkpoint_merge(model, tiles, 3, 2, [6, 5], [6], torch.zeros(1))
    actual = vae_stitch._stitch_tiles(tiles, 3, 2, [6, 5], [6], torch.device("cpu"))

    _assert_bitwise_equal(actual, expected)


@pytest.mark.parametrize(("height", "width"), [(4, 4), (4, 12), (12, 4), (12, 12), (9, 7)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("stack_tiling", [False, True])
def test_stitched_decode_matches_the_checkpoint(height, width, dtype, stack_tiling):
    model = _CheckpointModel(stack_tiling=stack_tiling)
    latent = _latent(height, width, dtype)
    expected = model.tiled_decode(latent)

    _install(model)
    actual = model.tiled_decode(latent)

    _assert_bitwise_equal(actual, expected)
    _assert_bitwise_equal(latent, _latent(height, width, dtype))


def test_install_leaves_the_checkpoint_class_and_other_instances_alone():
    model, other = _CheckpointModel(), _CheckpointModel()
    latent = _latent(9, 7, torch.float32)
    expected = model.tiled_decode(latent)

    _install(model)

    assert "tiled_decode" not in other.__dict__
    _assert_bitwise_equal(other.tiled_decode(latent), expected)
    assert type(model).tiled_decode is _CheckpointModel.tiled_decode


def test_stitched_decode_dispatches_and_gathers_like_the_checkpoint(monkeypatch):
    """With tile parallelism the fork decodes its share, barriers, then gathers every tile."""
    model = _CheckpointModel()
    model.parallel_tiling = True
    group = object()
    state = {"sp_rank": 0, "sp_size": 2, "sp_process_group": group}
    run_tile_tasks = model._run_tile_tasks
    dispatch: tuple[int, list[int], bool] = (0, [], False)
    all_tiles: list[torch.Tensor] = []
    gather_call = (0, 0)
    decode = model.decode

    def recording_run(tiles, tile_indices, forward_fn, stack_tiling, cls_agg=None):
        nonlocal dispatch, all_tiles, decode
        dispatch = (len(tiles), tile_indices, stack_tiling)
        all_tiles = tiles
        decode = forward_fn
        return run_tile_tasks(tiles, tile_indices, forward_fn, stack_tiling, cls_agg)

    def gather(tasks, num_tiles):
        nonlocal gather_call
        gather_call = (len(tasks), num_tiles)
        return [decode(tile) for tile in all_tiles]

    barriers = []
    monkeypatch.setattr(vae_stitch.dist, "barrier", lambda **kwargs: barriers.append(kwargs))
    monkeypatch.setattr(model, "_run_tile_tasks", recording_run)
    monkeypatch.setattr(model, "_all_gather_tiled_results", gather, raising=False)
    latent = _latent(9, 7, torch.float32)
    expected = _CheckpointModel().tiled_decode(latent)

    vae_stitch.install_stitched_tiled_decode(model, parallel_state=lambda: state)
    actual = model.tiled_decode(latent)

    assert dispatch == (6, [0, 2, 4], False)
    assert gather_call == (3, 6)
    assert barriers == [{"group": group}]
    _assert_bitwise_equal(actual, expected)


@pytest.mark.parametrize(
    ("additional", "expected"),
    [({}, False), ({"video_vae_stitch_tiles": True}, True), ({"video_vae_stitch_tiles": False}, False)],
)
def test_stitch_switch_resolves_to_a_boolean(additional, expected):
    assert vae_stitch.resolve_h3_video_vae_stitch_tiles(additional) is expected


@pytest.mark.parametrize("value", [1, 0, "true", None, [True]])
def test_stitch_switch_rejects_non_boolean_values(value):
    with pytest.raises(ValueError, match="video_vae_stitch_tiles must be a boolean"):
        vae_stitch.resolve_h3_video_vae_stitch_tiles({"video_vae_stitch_tiles": value})


@pytest.mark.parametrize("stitch_tiles", [False, True])
def test_adapter_decodes_the_checkpoint_frames_only_with_the_stitched_merge_when_requested(monkeypatch, stitch_tiles):
    model = _CheckpointModel()
    remote = nn.Module()
    remote.model = model
    monkeypatch.setattr(
        vae_module,
        "_load_component_config",
        lambda _: {"latent_channels": 24, "latents_mean": [0.0] * 24, "latents_std": [1.0] * 24},
    )
    monkeypatch.setattr(vae_module, "_load_remote_component", lambda *args, **kwargs: remote)
    monkeypatch.setattr(vae_module, "install_h3_vae_optimizations", lambda *args, **kwargs: None)
    monkeypatch.setattr(model, "decode_base", lambda sample: model.tiled_decode(sample), raising=False)
    monkeypatch.setattr(model, "processor", _RecordingProcessor(), raising=False)
    latent = _latent(9, 7, torch.float32)

    vae = vae_module.MiniMaxH3VideoVAE("unused", device=torch.device("cpu"), stitch_tiles=stitch_tiles)
    vae.stack_decode_tiles = False
    frames = vae.decode_latent(latent=latent)

    assert ("tiled_decode" in model.__dict__) is stitch_tiles
    assert vae.model is model
    _assert_bitwise_equal(frames, _CheckpointModel().tiled_decode(latent))


@pytest.mark.parametrize(("additional", "expected"), [({}, False), ({"video_vae_stitch_tiles": True}, True)])
def test_decoder_pipeline_passes_the_stitch_switch(monkeypatch, tmp_path, additional, expected):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3_decoder as decoder

    config = OmniDiffusionConfig(model=str(tmp_path), task_type="fl2va", additional_config=additional)
    monkeypatch.setattr(decoder, "get_local_device", lambda: torch.device("cpu"))
    create_video_vae = Mock(return_value=nn.Module())
    monkeypatch.setattr(decoder, "MiniMaxH3VideoVAE", create_video_vae)
    monkeypatch.setattr(decoder, "MiniMaxH3AudioVAE", lambda *args, **kwargs: nn.Module())
    monkeypatch.setattr(
        decoder.MiniMaxH3DecoderPipeline, "setup_diffusion_pipeline_profiler", lambda *args, **kwargs: None
    )

    decoder.MiniMaxH3DecoderPipeline(od_config=config)

    assert create_video_vae.call_args.kwargs["stitch_tiles"] is expected

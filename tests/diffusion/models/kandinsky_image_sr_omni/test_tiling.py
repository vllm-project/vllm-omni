# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tile positions, padding and blending windows of the Kandinsky ImageSR port."""

import itertools

import pytest
import torch

from vllm_omni.diffusion.models.kandinsky_image_sr.tiling import boundary_aware_window, pad_to_min_tile, tile_positions

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

CPU = torch.device("cpu")


def test_tile_positions_snap_last_tile_to_edge():
    assert tile_positions(100, 32, 24) == [0, 24, 48, 68]


def test_tile_positions_single_tile_when_image_fits():
    assert tile_positions(32, 32, 24) == [0]
    assert tile_positions(5, 32, 24) == [0]


@pytest.mark.parametrize(
    "length,tile,overlap",
    [(1, 256, 0.25), (256, 256, 0.25), (257, 256, 0.25), (2048, 512, 0.5), (1537, 1024, 0.01)],
)
def test_tile_positions_match_reference(length, tile, overlap):
    ref = pytest.importorskip("kandinsky_image_sr.tiling")
    stride = max(1, int(tile * (1 - overlap)))
    assert tile_positions(length, tile, stride) == ref.tile_positions(length, tile, stride)


def test_pad_to_min_tile_replicates_and_records_original_shape():
    image = torch.arange(18, dtype=torch.float32).reshape(1, 3, 2, 3)
    padded, height, width = pad_to_min_tile(image, 4)
    assert (height, width) == (2, 3)
    assert padded.shape == (1, 3, 4, 4)
    assert torch.equal(padded[:, :, -1, -1], image[:, :, -1, -1])
    assert torch.equal(padded[:, :, 3, :3], image[:, :, 1, :])
    assert torch.equal(padded[:, :, :2, 3], image[:, :, :, 2])


def test_pad_to_min_tile_leaves_large_images_alone():
    image = torch.rand(1, 3, 5, 6)
    padded, height, width = pad_to_min_tile(image, 4)
    assert padded is image
    assert (height, width) == (5, 6)


@pytest.mark.parametrize("edges", list(itertools.product([False, True], repeat=4)))
def test_window_matches_reference(edges):
    ref = pytest.importorskip("kandinsky_image_sr.tiling")
    top, bottom, left, right = edges
    flags = {"top": top, "bottom": bottom, "left": left, "right": right, "device": CPU}
    assert torch.equal(boundary_aware_window(64, 48, **flags), ref.boundary_aware_window(64, 48, **flags))


def test_window_is_one_on_frame_edges_and_zero_on_inner_seams():
    corner = boundary_aware_window(16, 16, top=True, bottom=False, left=True, right=False, device=CPU)
    assert corner[0, 0] == 1
    assert corner[:8, :8].eq(1).all()
    assert corner[-1, -1] > 0
    inner = boundary_aware_window(16, 16, top=False, bottom=False, left=False, right=False, device=CPU)
    assert inner[0, 0] == 0
    assert inner[8, 8] == 1

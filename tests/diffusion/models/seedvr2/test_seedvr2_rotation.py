# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Display-rotation handling in SeedVR2 input loading.

Regression tests for https://github.com/vllm-project/vllm-omni/issues/11795:
a portrait MOV whose only orientation signal is the display matrix reached the
model sideways because the coded frames were used as-is.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tests.helpers.media import get_asset_path
from vllm_omni.diffusion.models.seedvr2.pipeline_seedvr2 import (
    _quarter_turns_from_display_matrix,
    read_video,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_HEIGHT, _WIDTH = 48, 64
_IDENTITY = [65536, 0, 0, 0, 65536, 0, 0, 0, 1073741824]


def _pattern() -> np.ndarray:
    """An asymmetric pattern: a wrong rotation is visible, not just a blur."""
    image = np.zeros((_HEIGHT, _WIDTH, 3), dtype=np.uint8)
    image[0, :, 1] = np.linspace(0, 255, _WIDTH).astype(np.uint8)
    image[:, 0, 2] = np.linspace(0, 255, _HEIGHT).astype(np.uint8)
    image[2:10, 2:10] = (255, 0, 0)
    return image


def _rotated_matrix(rotation: float) -> list[int]:
    """The display matrix FFmpeg writes for a given ``av_display_rotation_get`` angle."""
    theta = np.radians(-rotation)
    a, b = round(np.cos(theta) * 65536), round(np.sin(theta) * 65536)
    return [a, b, 0, -b, a, 0, 0, 0, 1073741824]


@pytest.mark.parametrize(
    ("matrix", "expected"),
    [
        (_IDENTITY, 0),
        (_rotated_matrix(-90), 3),  # iPhone portrait: coded landscape, displayed upright
        (_rotated_matrix(90), 1),
        (_rotated_matrix(180), 2),
        (_rotated_matrix(270), 3),
        # Non-cardinal angles must not snap to the nearest quarter turn.
        (_rotated_matrix(46), 0),
        (_rotated_matrix(-46), 0),
        (_rotated_matrix(91.0), 0),  # exactly one degree off: FFmpeg's window is strict
        (_rotated_matrix(91.1), 0),  # just outside the one-degree cardinal window
        (_rotated_matrix(90.9), 1),  # inside the window, e.g. fixed-point rounding noise
        (_rotated_matrix(-90.5), 3),
        ([-65536, 0, 0, 0, 65536, 0, 0, 0, 1073741824], 0),  # mirrored: no rotation-only fix
        ([0, 0, 0, 0, 0, 0, 0, 0, 0], 0),  # degenerate scales
        ([65536, 0, 0], 0),  # truncated matrix
    ],
)
def test_quarter_turns_from_display_matrix(matrix: list[int], expected: int) -> None:
    assert _quarter_turns_from_display_matrix(matrix) == expected


def _write_clip(path: Path) -> None:
    """Mux a tiny constant-rate clip without a display matrix."""
    import av

    container = av.open(str(path), "w")
    stream = container.add_stream("mpeg4", rate=8)
    stream.width, stream.height = _WIDTH, _HEIGHT
    stream.pix_fmt = "yuv420p"
    pattern = _pattern()
    for index in range(4):
        frame = av.VideoFrame.from_ndarray(pattern, format="rgb24")
        frame.pts = index
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


# Pre-muxed clips carrying display matrices (4 frames of _pattern(), mpeg4 in
# MOV). Writing a display matrix needs PyAV >= 17 (set_display_rotation);
# checking the fixtures in keeps the read path exercised on the pinned
# minimum PyAV 14 too. Regenerate by muxing _pattern() with
# stream.set_display_rotation(angle) for -90, +90, 180 and 46 degrees.


@pytest.mark.parametrize(
    ("fixture", "k"),
    [
        ("display_matrix_minus90.mov", 3),
        ("display_matrix_plus90.mov", 1),
        ("display_matrix_180.mov", 2),
    ],
)
def test_read_video_applies_display_rotation(fixture: str, k: int) -> None:
    frames, _ = read_video(get_asset_path(f"seedvr2/{fixture}"))
    expected = np.ascontiguousarray(np.rot90(_pattern(), k))
    assert frames.shape == (4, *expected.shape)
    assert frames.dtype == torch.uint8
    # mpeg4 is lossy; the comparison only needs to beat the unrotated reading decisively.
    actual = frames[0].numpy().astype(np.int16)
    rotated_error = np.abs(actual - expected.astype(np.int16)).mean()
    # The 180-degree-off reading has the same shape, so the comparison is decisive.
    wrong = np.ascontiguousarray(np.rot90(_pattern(), (k + 2) % 4))
    wrong_error = np.abs(actual - wrong.astype(np.int16)).mean()
    assert rotated_error < 12
    assert rotated_error < wrong_error


def test_read_video_ignores_non_cardinal_display_rotation() -> None:
    """A 46-degree display matrix must not come out as a 90-degree rotation."""
    frames, _ = read_video(get_asset_path("seedvr2/display_matrix_46.mov"))
    # A quarter turn would swap height and width; the shape alone rules it out.
    assert frames.shape == (4, _HEIGHT, _WIDTH, 3)
    actual = frames[0].numpy().astype(np.int16)
    coded_error = np.abs(actual - _pattern().astype(np.int16)).mean()
    # The 180-degree reading keeps the shape, so the comparison is decisive.
    flipped = np.ascontiguousarray(np.rot90(_pattern(), 2))
    flipped_error = np.abs(actual - flipped.astype(np.int16)).mean()
    assert coded_error < 12
    assert coded_error < flipped_error


def test_read_video_without_display_rotation_keeps_coded_orientation(tmp_path: Path) -> None:
    clip = tmp_path / "plain.mov"
    _write_clip(clip)
    frames, _ = read_video(clip)
    assert frames.shape == (4, _HEIGHT, _WIDTH, 3)
    actual = frames[0].numpy().astype(np.int16)
    assert np.abs(actual - _pattern().astype(np.int16)).mean() < 12

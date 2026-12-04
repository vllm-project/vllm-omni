# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import io

import av
import numpy as np
import pytest

from vllm_omni.diffusion.utils.media_utils import ChunkedMP4Encoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

_VIDEO_FRAME = av.VideoFrame


class _FrameStorageWitness:
    def __init__(self) -> None:
        self.pointers: list[tuple[int, int]] = []

    def _record(self, data: np.ndarray, frame: av.VideoFrame) -> av.VideoFrame:
        self.pointers.append((int(data.ctypes.data), frame.planes[0].buffer_ptr))
        return frame

    def from_ndarray(self, data: np.ndarray, format: str) -> av.VideoFrame:
        return self._record(data, _VIDEO_FRAME.from_ndarray(data, format=format))

    def from_numpy_buffer(self, data: np.ndarray, format: str) -> av.VideoFrame:
        return self._record(data, _VIDEO_FRAME.from_numpy_buffer(data, format=format))


@pytest.mark.parametrize("padded_rows", [False, True])
def test_packed_rgb_keeps_the_source_storage(monkeypatch, padded_rows):
    source = np.random.default_rng(721).integers(0, 256, size=(4, 16, 96, 3), dtype=np.uint8)
    frames = source[:, :, :48]
    if not padded_rows:
        frames = frames.copy()
    witness = _FrameStorageWitness()
    monkeypatch.setattr(av, "VideoFrame", witness)
    encoder = ChunkedMP4Encoder(
        width=48,
        height=16,
        fps=24,
        video_codec_options={"threads": "1", "mbtree": "0", "preset": "ultrafast"},
    )
    try:
        encoder.push(frames)
        video = encoder.finish()
        assert len(witness.pointers) == 4
        assert all(source_pointer == frame_pointer for source_pointer, frame_pointer in witness.pointers)
        with av.open(io.BytesIO(video)) as container:
            assert len(list(container.decode(video=0))) == 4
    finally:
        encoder.abort()

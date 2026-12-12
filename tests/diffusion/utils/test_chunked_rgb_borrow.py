# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import io

import av
import numpy as np
import pytest
import torch

from vllm_omni.diffusion.utils.chunked_video import ChunkedVideoMP4Session
from vllm_omni.diffusion.utils.media_utils import ChunkedMP4Encoder, mux_av_video_audio_bytes

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    "layout", ["contiguous", "padded_rows", "columns", "reverse_rows", "reverse_channels", "readonly"]
)
def test_borrowed_rgb_preserves_media_and_input(layout):
    source = np.random.default_rng(711).integers(0, 256, size=(6, 16, 96, 3), dtype=np.uint8)
    frames = source[:, :, :48].copy()
    if layout == "padded_rows":
        frames = source[:, :, :48]
    elif layout == "columns":
        frames = source[:, :, ::2]
    elif layout == "reverse_rows":
        frames = frames[:, ::-1]
    elif layout == "reverse_channels":
        frames = frames[:, :, :, ::-1]
    elif layout == "readonly":
        frames.setflags(write=False)
    before = frames.copy()
    options = {"threads": "1", "mbtree": "0", "preset": "ultrafast"}
    expected = mux_av_video_audio_bytes(
        (av.VideoFrame.from_ndarray(x, format="rgb24") for x in frames),
        48,
        16,
        fps=24,
        video_codec_options=options,
        encode_audio_first=True,
    )
    released = []
    encoder = ChunkedMP4Encoder(width=48, height=16, fps=24, video_codec_options=options)
    try:
        encoder.push(frames, on_consumed=lambda: released.append(1))
        actual = encoder.finish()
        assert actual == expected
        assert released == [1]
        assert np.array_equal(frames, before)
    finally:
        encoder.abort()


def test_single_slot_reuse_with_delayed_codec_preserves_frames():
    frames = torch.rand((1, 3, 20, 16, 48), generator=torch.Generator().manual_seed(819))
    options = {"threads": "1", "preset": "medium", "bf": "3", "mbtree": "0"}
    outputs = []
    for slots in (0, 1):
        session = ChunkedVideoMP4Session(
            value_range=(0.0, 1.0),
            fps=24,
            batch_frames=2,
            transfer_slots=slots,
            max_pending=1,
            single_chunk=True,
            video_codec_options=options,
        )
        try:
            for chunk in frames.split(2, dim=2):
                session.push(chunk)
            outputs.append(session.finish())
            assert session.frame_counts == [20]
        finally:
            session.abort()
    assert outputs[0] == outputs[1]
    with av.open(io.BytesIO(outputs[1][0])) as container:
        assert len(list(container.decode(video=0))) == 20


def test_consumed_rgb_can_be_overwritten_before_delayed_codec_flush():
    frames = np.random.default_rng(933).integers(0, 256, size=(20, 16, 48, 3), dtype=np.uint8)
    options = {"threads": "1", "preset": "medium", "bf": "3", "mbtree": "0"}
    expected = mux_av_video_audio_bytes(
        (av.VideoFrame.from_ndarray(x, format="rgb24") for x in frames),
        48,
        16,
        fps=24,
        video_codec_options=options,
        encode_audio_first=True,
    )
    encoder = ChunkedMP4Encoder(width=48, height=16, fps=24, video_codec_options=options)
    try:
        encoder.push(frames, on_consumed=lambda: frames.fill(0))
        assert encoder.finish() == expected
        assert not frames.any()
    finally:
        encoder.abort()

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import threading

import numpy as np
import pytest
import torch

from vllm_omni.diffusion.utils import media_utils
from vllm_omni.diffusion.utils.chunked_video import ChunkedVideoMP4Session
from vllm_omni.diffusion.utils.media_utils import ChunkedMP4Encoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("value_range", [(0.0, 1.0), (-1.0, 1.0)])
@pytest.mark.parametrize("batch_frames", [1, 6])
def test_single_chunk_and_split_finish_preserve_media(value_range, batch_frames):
    source = torch.linspace(-1.1, 1.1, 3 * 7 * 16 * 48).reshape(1, 3, 7, 16, 48)
    edges = torch.tensor([-float("inf"), -1.0, -0.0, 0.0, 0.5 / 255, 1.5 / 255, 0.5, 1.0, float("inf"), float("nan")])
    source.flatten()[:20] = edges.repeat_interleave(2)
    chunks = [source[:, :, :3, :, ::2], source[:, :, 3:, :, ::2]]
    original = source.clone()
    audio = np.sin(np.arange(9600, dtype=np.float32) * 0.05) * 0.1
    outputs = []
    for single_chunk in (False, True):
        session = ChunkedVideoMP4Session(
            value_range=value_range,
            fps=24,
            batch_frames=batch_frames,
            transfer_slots=0,
            single_chunk=single_chunk,
            audio_waveforms=[audio],
            audio_sample_rate=32000,
            video_codec_options={"threads": "1", "mbtree": "0"},
        )
        try:
            for chunk in chunks:
                session.push(chunk)
            if single_chunk:
                session.begin_finish()
                session.begin_finish()
            outputs.append(session.finish())
            assert session.frame_counts == [7]
            assert session.finish() == outputs[-1]
        finally:
            session.abort()
    assert outputs[0] == outputs[1]
    assert torch.equal(source.view(torch.uint8), original.view(torch.uint8))


def test_begin_finish_closes_input_and_releases_rejected_chunk():
    encoder = ChunkedMP4Encoder(width=24, height=16, fps=24)
    released = []
    try:
        encoder.push(np.zeros((2, 16, 24, 3), dtype=np.uint8))
        encoder.begin_finish()
        encoder.begin_finish()
        with pytest.raises(RuntimeError, match="already closed"):
            encoder.push(np.zeros((1, 16, 24, 3), dtype=np.uint8), on_consumed=lambda: released.append(1))
        assert released == [1]
        result = encoder.finish()
        assert result
        assert encoder.finish() == result
    finally:
        encoder.abort()


class _PausedMuxer:
    def __init__(self):
        self.started = threading.Event()
        self.resume = threading.Event()

    def __call__(self, frames, **kwargs):
        next(frames)
        self.started.set()
        assert self.resume.wait(timeout=5)
        tuple(frames)
        return b"mp4"


def test_abort_after_begin_finish_discards_pending_and_joins(monkeypatch):
    muxer = _PausedMuxer()
    monkeypatch.setattr(media_utils, "mux_av_video_audio_bytes", muxer)
    encoder = ChunkedMP4Encoder(width=24, height=16, fps=24, max_pending=2)
    released = []
    pending_released = threading.Event()
    aborter = None

    def release_pending() -> None:
        released.append("pending")
        pending_released.set()

    try:
        encoder.push(np.zeros((2, 16, 24, 3), dtype=np.uint8), on_consumed=lambda: released.append("active"))
        assert muxer.started.wait(timeout=5)
        encoder.push(
            np.ones((1, 16, 24, 3), dtype=np.uint8),
            on_consumed=release_pending,
        )
        encoder.begin_finish()
        aborter = threading.Thread(target=encoder.abort)
        aborter.start()
        assert pending_released.wait(timeout=5)
        muxer.resume.set()
        aborter.join(timeout=5)
        assert not aborter.is_alive()
        assert sorted(released) == ["active", "pending"]
        with pytest.raises(RuntimeError, match="aborted"):
            encoder.finish()
    finally:
        muxer.resume.set()
        if aborter is not None:
            aborter.join(timeout=5)
        encoder.abort()


def test_empty_session_split_finish_has_no_output():
    session = ChunkedVideoMP4Session(value_range=(0.0, 1.0), fps=24)
    session.begin_finish()
    assert session.finish() == []
    assert session.frame_counts == []
    session.abort()

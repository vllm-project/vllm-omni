# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import numpy as np
import pytest

from vllm_omni.worker_v2.streaming_audio import StreamingAudioBuffer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_streaming_audio_buffer_chunk_ramp() -> None:
    spf = 4
    buf = StreamingAudioBuffer(samples_per_frame=spf, chunk_frames=16, chunk_ramp=(1, 1, 2, 4, 8))
    req = buf.add("req-1")
    emitted_frames: list[int] = []
    for step in range(40):
        pcm = np.full(spf, step, dtype=np.float32)
        out = req.push(pcm, ended=(step == 39))
        if out is not None:
            emitted_frames.append(len(out) // spf)
    assert emitted_frames == [1, 1, 2, 4, 8, 16, 8]


def test_streaming_audio_buffer_chunk_ramp_direct_first_audio() -> None:
    spf = 4
    buf = StreamingAudioBuffer(samples_per_frame=spf, chunk_frames=16, chunk_ramp=(1, 1, 2, 4, 8))
    req = buf.add("req-1")
    req.accept_first_audio()
    emitted_frames: list[int] = []
    for step in range(40):
        pcm = np.full(spf, step, dtype=np.float32)
        out = req.push(pcm, ended=(step == 39))
        if out is not None:
            emitted_frames.append(len(out) // spf)
    assert emitted_frames == [1, 2, 4, 8, 16, 8]

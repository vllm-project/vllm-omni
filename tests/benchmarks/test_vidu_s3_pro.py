# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Output checks for the offline Vidu S3 TP4 benchmark."""

import numpy as np
import pytest

from benchmarks.diffusion.bench_vidu_s3_pro import validate_clip

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _clip(samples=0, *, fps=24, rate=48_000, size=None, count=3):
    pytest.importorskip("av")
    from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes

    width, height = size or ((768, 1376) if samples else (832, 1248))
    frames = np.zeros((count, height, width, 3), dtype=np.uint8)
    audio = np.zeros((2, samples), dtype=np.float32) if samples else None
    return mux_video_audio_bytes(frames, audio, fps=fps, audio_sample_rate=rate)


def test_accepts_complete_outputs():
    validate_clip(_clip(), "editing", 3)
    validate_clip(_clip(6_000), "avatar", 3)


@pytest.mark.parametrize(("task", "frames"), [("editing", 48), ("avatar", 49)])
def test_rejects_wrong_resolution(task, frames):
    samples = frames * 2_000 if task == "avatar" else 0
    clip = _clip(samples, size=(48, 32), count=frames)
    with pytest.raises(ValueError, match="resolution"):
        validate_clip(clip, task, frames)


def test_rejects_partial_or_mistimed_outputs():
    av = pytest.importorskip("av")
    with pytest.raises(av.error.InvalidDataError):
        validate_clip(b"invalid", "editing", 3)
    with pytest.raises(ValueError, match="decoded 3"):
        validate_clip(_clip(), "editing", 4)
    with pytest.raises(ValueError, match="24 fps"):
        validate_clip(_clip(fps=25), "editing", 3)
    with pytest.raises(ValueError, match="track count"):
        validate_clip(_clip(), "avatar", 3)
    with pytest.raises(ValueError, match="track count"):
        validate_clip(_clip(6_000), "editing", 3)
    with pytest.raises(ValueError, match="48 kHz"):
        validate_clip(_clip(5_500, rate=44_100), "avatar", 3)
    with pytest.raises(ValueError, match="durations differ"):
        validate_clip(_clip(2_000), "avatar", 3)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The decoded output is trimmed back to the requested frame count.

``resolve_minimax_h3_shape`` snaps any requested frame count up to the 17n+5
boundary the chunked VAE decodes, so a 97-frame request decodes as 107 frames.
These tests pin the post-decode crop on the request path, the stepwise path,
and the split decoder stage.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
    _STEP_AUDIO_ROWS,
    _STEP_BRANCH,
    _STEP_SHAPE,
    MiniMaxH3Pipeline,
    _suppress_trim_for_requested_content,
    _trim_minimax_h3_output_frames,
    minimax_h3_requested_num_frames,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_trim_crops_video_and_audio_proportionally():
    video = torch.zeros(1, 3, 107, 4, 4)
    audio = torch.arange(1426 * 2, dtype=torch.float32).reshape(1, 2, 1426)

    video, audio = _trim_minimax_h3_output_frames(video, audio, requested_num_frames=97)

    assert video.shape == (1, 3, 97, 4, 4)
    assert audio.shape == (1, 2, round(1426 * 97 / 107))


def test_trim_is_noop_for_aligned_or_missing_request():
    video = torch.zeros(1, 3, 107, 4, 4)
    audio = torch.zeros(1, 2, 1426)

    for requested in (None, 107, 120):
        trimmed_video, trimmed_audio = _trim_minimax_h3_output_frames(video, audio, requested_num_frames=requested)
        assert trimmed_video is video
        assert trimmed_audio is audio


def test_trim_tolerates_absent_audio():
    video = torch.zeros(1, 3, 107, 4, 4)

    video, audio = _trim_minimax_h3_output_frames(video, None, requested_num_frames=97)

    assert video.shape == (1, 3, 97, 4, 4)
    assert audio is None


@pytest.mark.parametrize(
    ("num_frames", "extra", "expected"),
    [
        (97, {}, 97),
        (100, {}, 100),
        # duration_seconds wins over num_frames, as in resolve_minimax_h3_shape.
        (97, {"duration_seconds": 4.03}, 97),
        (None, {}, None),
        (None, {"duration": 5}, 120),
    ],
)
def test_requested_num_frames_resolution(num_frames, extra, expected):
    sampling = SimpleNamespace(num_frames=num_frames, extra_args=extra)

    assert minimax_h3_requested_num_frames(sampling) == expected


def _post_decode_output(requested_num_frames, aligned_frames=107, samples=1426):
    """Run post_decode with the VAE decode stubbed out."""
    video_latent = torch.zeros(1, 16, 2, 2, 2)
    audio_latent = torch.zeros(1, 8, 2)
    decoded_video = torch.zeros(1, 3, aligned_frames, 8, 8)
    decoded_audio = torch.zeros(1, 2, samples)

    pipeline = object.__new__(MiniMaxH3Pipeline)
    pipeline.od_config = None
    pipeline.load_vae_decoder = True
    pipeline._unpack_denoised_rows = lambda *args, **kwargs: (video_latent, audio_latent)
    pipeline.decode = lambda *args, **kwargs: (decoded_video, decoded_audio)
    pipeline._offload_model_cpu_stage_output = lambda tensor: tensor
    pipeline._release_stage_cache = lambda: None

    state = SimpleNamespace(
        extra={
            _STEP_BRANCH: 0,
            _STEP_AUDIO_ROWS: torch.zeros(1, 2),
            _STEP_SHAPE: {
                "height": 8,
                "width": 8,
                "latent_t": 2,
                "latent_h": 2,
                "latent_w": 2,
                "audio_t": 2,
                "latent_continuation": None,
                "latent_cache_key": None,
                "preencode_mp4": False,
                "num_frames": aligned_frames,
                "requested_num_frames": requested_num_frames,
            },
        },
        latents=torch.zeros(1, 2, 2),
    )
    return pipeline.post_decode(state)


def test_post_decode_trims_to_requested_frames():
    output = _post_decode_output(requested_num_frames=97)

    video, audio = output.output
    # _prepare_minimax_h3_video_output permutes to [B, F, H, W, C] uint8.
    assert video.shape == (1, 97, 8, 8, 3)
    assert video.dtype == torch.uint8
    assert audio.shape == (1, 2, round(1426 * 97 / 107))


def test_post_decode_keeps_aligned_output():
    output = _post_decode_output(requested_num_frames=None)

    video, audio = output.output
    assert video.shape == (1, 107, 8, 8, 3)
    assert audio.shape == (1, 2, 1426)


def _conditioning(num_frames: int = 107, keyframes=(), guides=()):
    return SimpleNamespace(num_frames=num_frames, keyframe_frame_indices=list(keyframes), guide_blocks=list(guides))


def test_guard_keeps_trim_when_no_content_extends_past_request():
    cond = _conditioning(keyframes=[0, 96], guides=[{"frame_index": 50, "kind": "image", "latent_t": 1}])
    assert _suppress_trim_for_requested_content(97, conditioning=cond) == 97


def test_guard_suppresses_trim_for_end_keyframe():
    # An FL2VA end keyframe at the aligned tail (106) would be cropped by a 97 trim.
    cond = _conditioning(keyframes=[0, 106])
    assert _suppress_trim_for_requested_content(97, conditioning=cond) is None


def test_guard_suppresses_trim_for_trailing_guide():
    cond = _conditioning(guides=[{"frame_index": 100, "kind": "image", "latent_t": 1}])
    assert _suppress_trim_for_requested_content(97, conditioning=cond) is None


def test_guard_suppresses_trim_for_overlong_video_guide():
    # latent_t=7 decodes as ((7-2)//5)*17+5 = 22 frames starting at 90 -> 112 > 97.
    cond = _conditioning(guides=[{"frame_index": 90, "kind": "video", "latent_t": 7}])
    assert _suppress_trim_for_requested_content(97, conditioning=cond) is None


def test_guard_suppresses_trim_for_excess_guide_audio():
    # 5*90 + 3*40 = 570 audio positions > 3*((5*97+1)//3) = 486.
    cond = _conditioning(guides=[{"frame_index": 90, "kind": "audio", "latent_t": 1, "ref_audio_t": 40}])
    assert _suppress_trim_for_requested_content(97, conditioning=cond) is None


def test_guard_no_trim_needed_when_request_meets_aligned_count():
    cond = _conditioning(keyframes=[0, 106])
    assert _suppress_trim_for_requested_content(107, conditioning=cond) == 107

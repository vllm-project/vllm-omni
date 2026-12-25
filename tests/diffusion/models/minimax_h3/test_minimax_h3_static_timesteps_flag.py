# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU tests for OmniPlatform.prefers_static_timestep_table in MiniMax-H3 denoise_loop."""

import pytest
import torch

from tests.diffusion.models.minimax_h3.h3_denoise_helpers import make_branch
from vllm_omni.diffusion.models.minimax_h3 import denoise_loop
from vllm_omni.platforms.interface import OmniPlatform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _set_static_timesteps_platform(monkeypatch: pytest.MonkeyPatch, *, static_timesteps: bool) -> None:
    monkeypatch.setattr(denoise_loop.current_omni_platform, "prefers_static_timestep_table", lambda: static_timesteps)


def test_platform_defaults_for_static_timestep_table():
    assert OmniPlatform.prefers_static_timestep_table() is False


@pytest.mark.parametrize("static_timesteps", [False, True])
def test_t2va_unique_timesteps_shape_across_steps(monkeypatch, static_timesteps):
    _set_static_timesteps_platform(monkeypatch, static_timesteps=static_timesteps)
    branch = make_branch(video_targets=3, video_cond=0, audio_targets=2, audio_cond=0)
    steps = [
        (0.0, 0.0, 1),
        (0.25, 0.4, 2),
        (0.6, 0.8, 2),
    ]

    for t_video, t_audio, expected_unpadded_len in steps:
        scalars = {
            "t_video": t_video,
            "t_audio": t_audio,
            "imgvid_cond_timestep": 0.999,
            "audio_ref_cond_timestep": 1.0,
        }
        expected_rows = torch.empty(branch.seq_len, dtype=torch.float32)
        branch.fill_timesteps(expected_rows, **scalars)

        unique, inverse = branch.unique_step_timesteps(**scalars)

        expected_width = 4 if static_timesteps else expected_unpadded_len
        assert unique.shape == (expected_width,)
        assert getattr(unique, "_h3_host_key", None) == repr(unique.tolist())
        assert torch.all(unique[:-1] <= unique[1:])
        assert torch.equal(unique[inverse], expected_rows)


@pytest.mark.parametrize("locked_audio", [False, True])
@pytest.mark.parametrize(
    ("video_cond", "audio_cond", "t_video", "t_audio", "expected_unpadded"),
    [
        (0, 0, 0.0, 0.0, 1),
        (2, 0, 0.25, 0.4, 3),
        (2, 1, 0.25, 0.4, 4),
    ],
)
def test_static_timestep_table_matches_unpadded_gather_and_inverse(
    monkeypatch,
    locked_audio,
    video_cond,
    audio_cond,
    t_video,
    t_audio,
    expected_unpadded,
):
    branch = make_branch(video_targets=3, video_cond=video_cond, audio_targets=2, audio_cond=audio_cond)
    branch.locked_audio_rows = torch.zeros(1) if locked_audio else None
    scalars = {
        "t_video": t_video,
        "t_audio": t_audio,
        "imgvid_cond_timestep": 0.999,
        "audio_ref_cond_timestep": 1.0,
    }
    expected_rows = torch.empty(branch.seq_len, dtype=torch.float32)
    branch.fill_timesteps(expected_rows, **scalars)

    _set_static_timesteps_platform(monkeypatch, static_timesteps=False)
    unpadded_unique, unpadded_inverse = branch.unique_step_timesteps(**scalars)

    _set_static_timesteps_platform(monkeypatch, static_timesteps=True)
    padded_unique, padded_inverse = branch.unique_step_timesteps(**scalars)

    assert padded_unique.shape == (4,)
    assert getattr(unpadded_unique, "_h3_host_key", None) == repr(unpadded_unique.tolist())
    assert getattr(padded_unique, "_h3_host_key", None) == repr(padded_unique.tolist())
    assert torch.equal(padded_inverse, unpadded_inverse)
    assert torch.equal(padded_unique[: unpadded_unique.shape[0]], unpadded_unique)
    assert torch.all(padded_unique[unpadded_unique.shape[0] :] == unpadded_unique[-1])
    assert torch.equal(padded_unique[padded_inverse], expected_rows)
    if not locked_audio:
        assert unpadded_unique.shape == (expected_unpadded,)

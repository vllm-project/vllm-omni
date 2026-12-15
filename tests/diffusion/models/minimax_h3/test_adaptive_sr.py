# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.adaptive_sr import (
    AdaptiveSR,
    apply_student,
    highband,
    paired_noise,
    resolve_split,
)
from vllm_omni.diffusion.models.minimax_h3.hybrid_sr import upscale
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import minimax_h3_patchify_video_latent
from vllm_omni.model_executor.models.minimax_h3.adaptive_geometry import plan

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    "target,low,high,branch",
    [
        ((480, 864), (384, 672), (480, 864), "2d"),
        ((720, 1280), (384, 672), (736, 1280), "2d"),
        ((766, 1344), (384, 672), (768, 1344), "2d"),
        ((768, 1344), (384, 672), (768, 1344), "3d"),
        ((1920, 1080), (960, 544), (1920, 1088), "3d"),
    ],
)
def test_canvas_and_upscaler(target, low, high, branch):
    canvas = plan(*target)
    assert (canvas.output, canvas.low, canvas.high) == (target, low, high)
    video = torch.zeros(1, 24, 1, *(dim // 16 for dim in low))
    size = (1, *(dim // 16 for dim in high))
    two, three = Mock(), Mock()
    upscale(two, three, video, size, min(target))
    active, inactive = (two, three) if branch == "2d" else (three, two)
    inactive.upscale.assert_not_called()
    resolved = active.upscale.call_args.args[1]
    assert (resolved.height, resolved.width) == high


def test_invalid():
    for shape in ((721, 1280), (0, 720), (None, 768), (352, 1920)):
        with pytest.raises(ValueError):
            plan(*shape)
    assert resolve_split(True, 8, 6) == 6
    assert resolve_split({"lr_steps": 5, "refine_steps": 3}, 8, 6) == 5
    for lr, hr in [(6, 3), (0, 8), (8, 0), (True, 7), (5.0, 3)]:
        with pytest.raises(ValueError):
            resolve_split({"lr_steps": lr, "refine_steps": hr}, 8, 6)


def test_noise_and_frequency():
    noise = torch.randn(1, 24, 2, 48, 84, generator=torch.Generator().manual_seed(127))
    eager = noise.reshape(1, 24, 2, 24, 2, 42, 2).sum((4, 6)) / 2
    assert torch.equal(paired_noise(noise, (24, 42)), eager)
    cropped = paired_noise(noise[..., :30, :54], (24, 42))
    assert abs(float(cropped.std()) - 1) < 0.025
    base = torch.zeros_like(noise)
    out = highband(base, noise, (24, 42), 0.4)
    assert out.abs().mean() > 0.1
    assert out.shape == noise.shape
    torch.testing.assert_close(highband(out, noise, (24, 42), 0), out)
    torch.testing.assert_close(highband(base, torch.ones_like(noise), (24, 42), 0.4), base, atol=2e-5, rtol=0)


def test_student_cleanup():
    layer = nn.Sequential(nn.Linear(4, 6, bias=False))
    x = torch.randn(3, 4)
    base = layer(x)
    parts = [(torch.randn(2, 4), torch.randn(3, 2)) for _ in range(2)]
    with pytest.raises(RuntimeError, match="cancel"):
        with apply_student(layer, {"0": parts}):
            expected = torch.cat([x @ a.T @ b.T for a, b in parts], dim=-1)
            torch.testing.assert_close(layer(x), base + expected)
            raise RuntimeError("cancel")
    assert torch.equal(layer(x), base)


@pytest.mark.parametrize("lr,hr,shift", [(6, 2, 6.0), (5, 3, 6.0), (3, 1, 12.0)])
def test_native_pipeline_schedules(monkeypatch, lr, hr, shift):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as h3
    from vllm_omni.model_executor.models.minimax_h3.encoder_processing import resolve_minimax_h3_shape

    params = SimpleNamespace(height=720, width=1280, extra_args={"adaptive_sr": True, "aspect_ratio": "16:9"})
    assert resolve_minimax_h3_shape("ref2va", params, None)[:2] == (736, 1280)
    params.extra_args.pop("adaptive_sr")
    assert resolve_minimax_h3_shape("ref2va", params, None)[:2] == (704, 1280)
    pipe = object.__new__(h3.MiniMaxH3Pipeline)
    nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe.transformer = nn.Identity()
    pipe.progress_bar = lambda **kw: nullcontext(Mock())
    video = torch.randn(1, 24, 2, 30, 54)
    audio = torch.randn(6, 32)
    pipe._initial_noise = Mock(return_value=(minimax_h3_patchify_video_latent(video, patch_size=(1, 2, 2)), audio))
    calls = []

    def fake_loop(**kwargs):
        if not calls:
            expected = paired_noise(video, (24, 42))
            packed = minimax_h3_patchify_video_latent(expected, patch_size=(1, 2, 2))
            torch.testing.assert_close(kwargs["initial_video_rows"][kwargs["positive"].update_mask], packed)
            torch.testing.assert_close(kwargs["initial_audio_rows"][kwargs["positive"].audio_update_mask], audio)
        calls.append((kwargs["sigmas_video"], kwargs["sigmas_audio"]))
        return kwargs["initial_video_rows"], kwargs["initial_audio_rows"]

    monkeypatch.setattr(h3, "minimax_h3_denoise_loop", fake_loop)
    runner = AdaptiveSR.__new__(AdaptiveSR)
    runner.lr, runner.hr = {}, {}
    runner.bridge = lambda v, a, shape, requested_short=None: (torch.zeros_like(video), torch.zeros_like(a))
    kwargs = dict(
        task="ref2va",
        text_embeddings=torch.zeros(2, 4),
        text_tags=torch.ones(2, dtype=torch.long),
        seed=127,
        latent_t=2,
        latent_h=30,
        latent_w=54,
        audio_t=3,
        num_frames=22,
        num_steps=lr + hr,
        video_shift=shift,
        audio_shift=3.0,
        base_schedule=None,
        visual_condition=torch.zeros(6, 96),
        visual_condition_shape=(1, 4, 6),
        audio_condition=None,
        ref_audio_t=None,
        ref_blocks=[{"kind": "image", "latent_h": 4, "latent_w": 6}],
    )
    v, a = runner.run(pipe, kwargs, (384, 672), lambda: None, requested_short=480, lr_steps=lr)
    assert [len(sigmas) - 1 for sigmas, _ in calls] == [lr, hr]
    for actual, factor in zip(calls[1], (shift, 3.0), strict=True):
        expected = [factor * i / (lr + hr + (factor - 1) * i) for i in range(hr, -1, -1)]
        assert actual == pytest.approx(expected)
    sv, sa = (sigmas[0] for sigmas in calls[1])
    torch.testing.assert_close(v, highband(torch.zeros_like(video), video, (24, 42), sv))
    torch.testing.assert_close(a, sa * audio.reshape(2, 3, 32).transpose(1, 2))

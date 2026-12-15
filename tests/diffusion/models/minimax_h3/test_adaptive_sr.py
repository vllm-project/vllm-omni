# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.minimax_h3.adaptive_sr import (
    AdaptiveSR,
    apply_student,
    highband,
    paired_noise,
)
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import minimax_h3_unpatchify_video_tokens
from vllm_omni.model_executor.models.minimax_h3.adaptive_geometry import plan

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    "target,low,high",
    [
        ((384, 672), None, (384, 672)),
        ((480, 864), (384, 672), (480, 864)),
        ((576, 1024), (384, 672), (576, 1024)),
        ((720, 1280), (384, 672), (736, 1280)),
        ((768, 1344), (384, 672), (768, 1344)),
        ((960, 1728), (480, 864), (960, 1728)),
        ((1080, 1920), (544, 960), (1088, 1920)),
        ((1920, 1080), (960, 544), (1920, 1088)),
    ],
)
def test_canvas(target, low, high):
    p = plan(*target)
    assert (p.output, p.low, p.high) == (target, low, high)


def test_invalid():
    for shape in ((721, 1280), (0, 720), (None, 768), (352, 1920)):
        with pytest.raises(ValueError):
            plan(*shape)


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


@pytest.mark.parametrize("h,w", [(30, 54), (48, 84), (46, 80)])
def test_two_passes(h, w):
    calls = []
    video = torch.randn(1, 24, 1, h, w)
    audio = torch.randn(6, 32)
    from vllm_omni.diffusion.models.minimax_h3.packed_tokens import minimax_h3_patchify_video_latent

    def diffuse(**args):
        calls.append(args)
        ctx = args["request_context"]
        rows, sound = ctx["precomputed_initial_noise"]
        a, b = args["latent_h"], args["latent_w"]
        x = minimax_h3_unpatchify_video_tokens(rows, latent_shape=(1, a // 2, b // 2, 24), patch_size=(1, 2, 2))
        if len(calls) == 1:
            assert torch.equal(x, paired_noise(video, (24, 42)))
            assert torch.equal(sound, audio)
        else:
            assert ctx["adaptive_hr"] and (a, b) == (h, w)
            torch.testing.assert_close(x, highband(torch.zeros_like(video), video, (24, 42), 2 / 3))
            torch.testing.assert_close(sound, 0.5 * audio)
        return torch.zeros_like(x), torch.zeros(2, 32, 3)

    runner = AdaptiveSR.__new__(AdaptiveSR)
    runner.lr, runner.hr = {}, {}
    runner.bridge = lambda v, a, shape, requested_short=None: (torch.zeros_like(video), a)
    pipe = SimpleNamespace(
        device="cpu",
        diffuse=diffuse,
        _transformer_for_task=lambda task: nn.Identity(),
        _initial_noise=lambda **k: (minimax_h3_patchify_video_latent(video, patch_size=(1, 2, 2)), audio),
    )
    runner.run(
        pipe,
        dict(seed=127, latent_h=h, latent_w=w, latent_t=1, audio_t=3, video_shift=6.0, audio_shift=3.0, num_steps=8),
        (384, 672),
        lambda: None,
    )
    assert [c["num_steps"] for c in calls] == [6, 8]


def test_native_pipeline_schedules(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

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
    calls = []

    def fake_loop(**kwargs):
        calls.append((kwargs["sigmas_video"], kwargs["sigmas_audio"]))
        return kwargs["initial_video_rows"], kwargs["initial_audio_rows"]

    monkeypatch.setattr(h3, "minimax_h3_denoise_loop", fake_loop)
    runner = AdaptiveSR.__new__(AdaptiveSR)
    runner.lr, runner.hr = {}, {}
    runner.bridge = lambda v, a, shape, requested_short=None: (torch.zeros(1, 24, *shape), a)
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
        num_steps=8,
        video_shift=6.0,
        audio_shift=3.0,
        base_schedule=None,
        visual_condition=torch.zeros(6, 96),
        visual_condition_shape=(1, 4, 6),
        audio_condition=None,
        ref_audio_t=None,
        ref_blocks=[{"kind": "image", "latent_h": 4, "latent_w": 6}],
    )
    v, a = runner.run(pipe, kwargs, (384, 672), lambda: None)
    assert v.shape == (1, 24, 2, 30, 54) and a.shape == (2, 32, 3)
    assert [len(video) - 1 for video, _ in calls] == [6, 2]
    assert calls[1][0] == pytest.approx([2 / 3, 6 / 13, 0])
    assert calls[1][1] == pytest.approx([0.5, 0.3, 0])


@pytest.mark.parametrize("height,width", [(480, 864), (720, 1280), (768, 1344), (1080, 1920), (384, 672)])
def test_forward_routing_and_crop(height, width, monkeypatch):
    from unittest.mock import Mock

    from PIL import Image

    from vllm_omni.diffusion.models.minimax_h3.lora import parse_turbo_filename
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    monkeypatch.delenv("H3_EXPERIMENT_FUSED_TURBO", raising=False)
    pipe = object.__new__(MiniMaxH3Pipeline)
    nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe.partition = "ref2va"
    pipe.supported_tasks = {"ref2va"}
    pipe.load_text_encoder = pipe.load_vae_encoder = pipe.load_vae_decoder = True
    pipe.default_video_shift, pipe.default_audio_shift = 6.0, 3.0
    pipe.parallel_config = SimpleNamespace(ulysses_degree=4)
    pipe.od_config = SimpleNamespace(
        enable_layerwise_offload=False,
        additional_config={"adaptive_sr_bundle": "test"},
        step_execution=False,
        cache_backend="none",
        diffusion_offload_config=None,
        diffusion_attention_schedule=None,
    )
    pipe._quality_policy = SimpleNamespace(resolve=Mock(return_value=SimpleNamespace(cache_dit=None)))
    pipe._cache_dit_runtime = Mock()
    pipe.transformer = nn.Identity()
    pipe._release_stage_cache = Mock()
    pipe.encode_prompt = Mock(return_value=(torch.ones(2, 5120, dtype=torch.bfloat16), torch.ones(2, dtype=torch.long)))
    pipe.video_vae = Mock()
    pipe.audio_vae = Mock()
    pipe.video_vae.is_distributed_enabled.return_value = False
    pipe.video_vae.encode_image.side_effect = lambda image: torch.ones((image.height // 32) * (image.width // 32), 96)
    name = "minimax_h3_ref2v_turbo_8step_v1.1_768p_bf16.safetensors"
    pipe._active_turbo_spec = Mock(return_value=parse_turbo_filename(name))
    pipe._adaptive_sr = SimpleNamespace(turbo=name, run=Mock(return_value=(torch.zeros(1), torch.zeros(1))))
    pipe.diffuse = Mock(return_value=(torch.zeros(1), torch.zeros(1)))
    pipe.decode = Mock(return_value=(torch.zeros(1, 3, 1, 32, 32), torch.zeros(1)))
    params = OmniDiffusionSamplingParams(
        height=height,
        width=width,
        num_frames=124,
        num_inference_steps=8,
        quality="lossless",
        extra_args={"task": "ref2va", "adaptive_sr": True, "aspect_ratio": "16:9"},
    )
    prompt = {"prompt": "test", "multi_modal_data": {"image": Image.new("RGB", (256, 256))}}
    pipe.forward(SimpleNamespace(prompts=[prompt], sampling_params=params))
    assert pipe.decode.call_args.kwargs == {"height": height, "width": width}
    expected = plan(height, width)
    if expected.low:
        pipe.diffuse.assert_not_called()
        _, kw, low, _ = pipe._adaptive_sr.run.call_args.args
        assert low == expected.low
        assert (kw["latent_h"] * 16, kw["latent_w"] * 16) == expected.high
    else:
        pipe._adaptive_sr.run.assert_not_called()
        pipe.diffuse.assert_called_once()


@pytest.mark.parametrize(
    "width,height,branch",
    [
        (480, 864, "2d"),
        (1280, 720, "2d"),
        (766, 1344, "2d"),
        (1344, 768, "3d"),
        (768, 1366, "3d"),
        (770, 1370, "3d"),
        (1080, 1920, "3d"),
    ],
)
def test_hybrid(width, height, branch):
    from vllm_omni.diffusion.models.minimax_h3.hybrid_sr import upscale

    canvas = plan(height, width)
    assert canvas.low is not None
    z = torch.zeros(1, 24, 1, *[s // 16 for s in canvas.low])
    shape = (1, *[s // 16 for s in canvas.high])
    calls = []

    def two(x, *, target_hw, tier, enable_chunking):
        assert tier == 1 and not enable_chunking
        calls.append("2d")
        return x.new_zeros(1, 24, 1, *target_hw)

    def three(x, size):
        calls.append("3d")
        assert tuple(n * 2 for n in x.shape[-2:]) == size[-2:]
        return x.new_zeros(1, 24, *size)

    y = upscale(two, three, z, shape, 0.0, 1.0, min(canvas.output))
    assert calls == [branch]
    assert y.shape[-3:] == shape

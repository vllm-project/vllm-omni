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


@pytest.mark.parametrize("variant", [None, "fullband"])
def test_bundle_variant(monkeypatch, variant):
    from vllm_omni.diffusion.models.minimax_h3 import adaptive_sr as sr

    turbo = SimpleNamespace(denoise_steps=8, video_shift=6.0, audio_shift=3.0, filename="turbo")
    cfg = {
        "phase": "C",
        "schedule": dict(lr_steps=6, bridge_step=6, hr_steps=8, video_shift=6.0, audio_shift=3.0),
        "unified_lr": dict(height=384, width=672),
        "model": dict(upscaler_type="3d", turbo_lora="turbo", lora_rank=32),
    }
    if variant:
        cfg["renoise_variant"] = variant
    bundle = dict.fromkeys(("lr_lora", "hr_lora", "adapter", "sr"))
    bundle.update(
        contract="minimax-h3-sr-three-stage-v1",
        config=cfg,
        completed=1,
        objective=f"hr8_renoise_{variant or 'highband'}",
    )
    monkeypatch.setattr(torch, "load", Mock(return_value=bundle))
    monkeypatch.setattr(sr, "student_weights", Mock())
    monkeypatch.setattr(sr, "_adapter", Mock())
    monkeypatch.setattr(sr.hybrid_sr, "build_upscalers", Mock(return_value=(None, None)))
    assert AdaptiveSR("bundle", "cpu", None, turbo).renoise_variant == (variant or "highband")
    cfg["renoise_variant"] = "highband" if variant else "fullband"
    with pytest.raises(ValueError, match="objective"):
        AdaptiveSR("bundle", "cpu", None, turbo)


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


@pytest.mark.parametrize(
    "lr,hr,shift,variant",
    [(6, 2, 6.0, "fullband"), (6, 2, 6.0, "highband"), (5, 3, 6.0, "highband"), (3, 1, 12.0, "highband")],
)
def test_native_pipeline_schedules(monkeypatch, lr, hr, shift, variant):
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
    runner.renoise_variant = variant
    clean = torch.ones_like(video)
    runner.bridge = lambda v, a, shape, requested_short=None: (clean, torch.zeros_like(a))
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
    expected = (1 - sv) * clean + sv * video if variant == "fullband" else highband(clean, video, (24, 42), sv)
    torch.testing.assert_close(v, expected)
    torch.testing.assert_close(a, sa * audio.reshape(2, 3, 32).transpose(1, 2))


def test_pika_paired_preview():
    from vllm_omni.diffusion.models.minimax_h3.adaptive_sr import PairedPikaSampler
    from vllm_omni.diffusion.models.minimax_h3.packed_tokens import minimax_h3_pack_audio_latent
    from vllm_omni.diffusion.sampler import SamplingState

    sampler = PairedPikaSampler(1, 2, 4, 3)
    state = SamplingState((torch.zeros(2, 96), torch.zeros(6, 32)), sampler.sigmas)
    steps = []

    def predict(evaluations):
        (e,) = evaluations
        return [tuple(torch.ones_like(x) for x in e.latents)]

    sampler.sample(predict, [state], callback=lambda s: steps.append(s.latents), step_context=lambda _: nullcontext())
    assert state.step_index == len(steps) == 6
    rng = torch.Generator().manual_seed(127)
    for i in range(5):
        high = torch.randn(1, 24, 1, 4, 8, generator=rng)
        low = high.reshape(1, 24, 1, 2, 2, 4, 2).sum((4, 6)) / 2
        video = minimax_h3_patchify_video_latent(low, patch_size=(1, 2, 2))
        audio = minimax_h3_pack_audio_latent(torch.randn(2, 32, 3, generator=rng))
        for out, noise, schedule in zip(steps[i], (video, audio), sampler.sigmas, strict=True):
            sigma = schedule[i + 1]
            assert torch.equal(out, (1 - sigma) * torch.ones_like(noise) + sigma * noise)
    assert all(torch.all(x == 1) for x in steps[-1])


@pytest.mark.parametrize("ratio", [0.0, 0.9])
def test_pika_reference_images(monkeypatch, ratio):
    import sys

    mindiesd = SimpleNamespace(sparse_attention=None)
    monkeypatch.setitem(sys.modules, "mindiesd", mindiesd)
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.backends.rainfusion_attn import RainFusionAttentionImpl
    from vllm_omni.diffusion.models.minimax_h3.denoise_loop import MiniMaxH3DenoiseBranch
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import (
        _compact_reference_video_layout,
        _reference_kv_video_layout,
    )
    from vllm_omni.diffusion.models.minimax_h3.packed_sequence import minimax_h3_packed_sequence_ref2va_blocks

    packed = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=466,
        latent_t=37,
        latent_h=24,
        latent_w=42,
        audio_t=207,
        ref_blocks=[dict(kind="image", latent_h=18, latent_w=30), dict(kind="image", latent_h=16, latent_w=38)],
    )
    branch = MiniMaxH3DenoiseBranch(
        packed=packed, text_embeddings=torch.zeros(466, 4), token_tags=packed["token_tags"], device=torch.device("cpu")
    )
    layout = branch.static_kwargs["video_token_layout"]
    assert layout.image_spans == ((466, 9, 15), (601, 8, 19))
    pos = branch.img_pos[~branch.update_mask]
    compact = _compact_reference_video_layout(layout, pos, layout.used_len - pos.numel())
    kv = _reference_kv_video_layout(layout, pos, compact)
    assert kv.image_spans == ((0, 9, 15), (135, 8, 19))
    calls = []

    def sparse(q, k, v, *, video_spans, **kwargs):
        calls.append(kwargs)
        return q

    monkeypatch.setattr(mindiesd, "sparse_attention", sparse)
    impl = RainFusionAttentionImpl(
        num_heads=1,
        head_size=128,
        softmax_scale=128**-0.5,
        prefix="blocks.0.attn",
        qkv_layout="BSND",
        backend_kwargs={"sparsity": 0.8, "image_sparsity": ratio},
    )
    for geom in [layout, kv]:
        x = torch.zeros(1, geom.used_len, 1, 1)
        impl.forward_npu(x, x, x, AttentionMetadata(extra={"max_seqlen_q": geom.used_len}, video_layout=geom))
        if ratio:
            assert calls[-1]["image_sparsity"] == ratio
            assert calls[-1]["image_spans"] == [{"start": s, "latent_shape": [h, w]} for s, h, w in geom.image_spans]
        else:
            assert "image_spans" not in calls[-1]


def test_reference_sparsity_config():
    from vllm_omni.diffusion.data import AttentionSpec

    def backend_kwargs(ratio):
        return AttentionSpec(backend="RAINFUSION_ATTN", block_sparse={"image_sparsity": ratio}).backend_kwargs()

    assert "image_sparsity" not in backend_kwargs(0)
    assert backend_kwargs(0.9)["image_sparsity"] == 0.9
    with pytest.raises(ValueError, match="image_sparsity"):
        backend_kwargs(1.1)

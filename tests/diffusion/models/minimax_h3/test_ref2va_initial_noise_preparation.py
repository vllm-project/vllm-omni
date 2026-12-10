# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from typing import Any

import pytest
import torch
from PIL import Image

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.condition_noise import minimax_h3_imgvid_cond_noise_rows
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
    _MINIMAX_H3_DENOISE_INPUT_KEYS,
    MiniMaxH3Pipeline,
)
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.fixture
def pipeline():
    # Exercise real CPU tensor methods without loading model weights.
    instance = object.__new__(MiniMaxH3Pipeline)
    torch.nn.Module.__init__(instance)
    instance.device = torch.device("cpu")
    return instance


@pytest.mark.parametrize("seed", [0, 42, 2101])
@pytest.mark.parametrize("shape", [(2, 4, 6, 3), (7, 8, 10, 12)])
def test_background_initial_noise_matches_direct_sampling(pipeline, seed, shape):
    latent_t, latent_h, latent_w, audio_t = shape
    params = dict(seed=seed, latent_t=latent_t, latent_h=latent_h, latent_w=latent_w, audio_t=audio_t)
    rng_state = torch.get_rng_state().clone()
    expected = pipeline._initial_noise(**params)
    with ThreadPoolExecutor(max_workers=1) as executor:
        actual = executor.submit(pipeline._initial_noise, **params).result()

    for direct, prepared in zip(expected, actual, strict=True):
        assert torch.equal(prepared.view(torch.int32), direct.view(torch.int32))
        assert prepared.device.type == "cpu"
        assert prepared.dtype == torch.float32
        assert prepared.is_contiguous()
    assert torch.equal(torch.get_rng_state(), rng_state)


def _ref2va_kwargs(seed):
    return dict(
        task="ref2va",
        text_embeddings=torch.zeros(2, 4),
        text_tags=torch.ones(2, dtype=torch.long),
        seed=seed,
        latent_t=2,
        latent_h=4,
        latent_w=6,
        audio_t=3,
        num_frames=22,
        num_steps=3,
        video_shift=12.0,
        audio_shift=3.0,
        base_schedule=None,
        visual_condition=torch.arange(6 * 96, dtype=torch.float32).reshape(6, 96) / 100,
        visual_condition_shape=(1, 4, 6),
        audio_condition=torch.arange(4 * 32, dtype=torch.float32).reshape(4, 32) / 100,
        ref_audio_t=2,
        ref_blocks=[{"kind": "image", "latent_h": 4, "latent_w": 6}, {"kind": "audio", "ref_audio_t": 2}],
    )


@pytest.mark.parametrize("seed", [42, 2101])
def test_ref2va_precomputed_noise_preserves_denoise_inputs(pipeline, seed):
    kwargs = _ref2va_kwargs(seed)
    expected = pipeline._build_denoise_inputs(**kwargs)
    with ThreadPoolExecutor(max_workers=1) as executor:
        noise = executor.submit(
            pipeline._initial_noise, seed=seed, latent_t=2, latent_h=4, latent_w=6, audio_t=3
        ).result()
        visual_noise = executor.submit(
            minimax_h3_imgvid_cond_noise_rows,
            condition_shapes=[kwargs["visual_condition_shape"]],
            target_latent_t=kwargs["latent_t"],
            imgvid_cond_num_frames=1,
            seed=seed,
        ).result()
    actual = pipeline._build_denoise_inputs(
        **kwargs, precomputed_initial_noise=noise, precomputed_visual_condition_noise=visual_noise
    )

    for key in ("video_rows", "audio_rows", "cond_anchor", "audio_anchor"):
        assert torch.equal(actual[key].view(torch.int32), expected[key].view(torch.int32))
    assert actual["sigmas_video"] == expected["sigmas_video"]
    assert actual["sigmas_audio"] == expected["sigmas_audio"]
    assert torch.equal(actual["branch"].token_tags_dev, expected["branch"].token_tags_dev)


def test_shared_denoise_kwargs_exclude_first_seed_noise(pipeline):
    context = {key: None for key in _MINIMAX_H3_DENOISE_INPUT_KEYS}
    context.update(_ref2va_kwargs(42))
    context["precomputed_initial_noise"] = pipeline._initial_noise(
        seed=42, latent_t=2, latent_h=4, latent_w=6, audio_t=3
    )
    context["precomputed_visual_condition_noise"] = torch.zeros(4, 96)

    kwargs = pipeline._denoise_kwargs(context)
    assert "precomputed_initial_noise" not in kwargs
    assert "precomputed_visual_condition_noise" not in kwargs
    assert kwargs["seed"] == 42
    assert kwargs["latent_t"] == 2
    assert kwargs["latent_h"] == 4
    assert kwargs["latent_w"] == 6
    assert kwargs["audio_t"] == 3


def test_consumed_host_noise_is_released_before_denoising(pipeline, monkeypatch):
    kwargs = _ref2va_kwargs(42)
    noise = pipeline._initial_noise(seed=42, latent_t=2, latent_h=4, latent_w=6, audio_t=3)
    visual_noise = minimax_h3_imgvid_cond_noise_rows(
        condition_shapes=[kwargs["visual_condition_shape"]], target_latent_t=2, imgvid_cond_num_frames=1, seed=42
    )
    references = [weakref.ref(tensor) for tensor in (*noise, visual_noise)]
    context = {"precomputed_initial_noise": noise, "precomputed_visual_condition_noise": visual_noise}
    del noise, visual_noise
    # Real CPU-to-meta copies have distinct storage without loading model weights.
    pipeline.device = torch.device("meta")

    def stop_before_denoising(task):
        assert all(reference() is None for reference in references)
        raise RuntimeError("checked noise lifetime")

    monkeypatch.setattr(pipeline, "_transformer_for_task", stop_before_denoising)
    with pytest.raises(RuntimeError, match="checked noise lifetime"):
        pipeline.diffuse(
            **kwargs,
            request_context=context,
        )


@pytest.mark.parametrize("failure_stage", ["text", "media"])
def test_encoder_failure_cancels_pending_noise_and_joins_worker(pipeline, monkeypatch, failure_stage):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    pool = ThreadPoolExecutor(max_workers=1)
    release = Event()
    started = Event()
    futures = []
    submit = pool.submit
    shutdown = pool.shutdown

    def hold_worker():
        started.set()
        assert release.wait(10)

    blocker = submit(hold_worker)
    assert started.wait(10)

    def record_submit(*args, **kwargs):
        future = submit(*args, **kwargs)
        futures.append(future)
        return future

    def release_and_shutdown(*, wait=True, cancel_futures=False):
        shutdown(wait=False, cancel_futures=cancel_futures)
        release.set()
        shutdown(wait=wait)

    def encode_prompt(prepared):
        if failure_stage == "text":
            raise RuntimeError("text encoder failed")
        return torch.zeros(2, 4), torch.ones(2, dtype=torch.long)

    def fail_media(media):
        raise RuntimeError("media encoder failed")

    pipeline._fasth3 = None
    pipeline.supported_tasks = ("ref2va",)
    pipeline.od_config = OmniDiffusionConfig()
    monkeypatch.setattr(pool, "submit", record_submit)
    monkeypatch.setattr(pool, "shutdown", release_and_shutdown)
    monkeypatch.setattr(module, "ThreadPoolExecutor", lambda **kwargs: pool)
    monkeypatch.setattr(pipeline, "encode_prompt", encode_prompt)
    monkeypatch.setattr(pipeline, "_encode_local_media", fail_media)
    sampling = OmniDiffusionSamplingParams(height=64, width=64, seed=42, extra_args={"task": "ref2va", "duration": 4.4})
    prompt = {"prompt": "reference", "multi_modal_data": {"image": Image.new("RGB", (256, 256))}}
    try:
        with pytest.raises(RuntimeError, match=f"{failure_stage} encoder failed"):
            pipeline._prepare_local_conditioning(prompt, sampling, request_context={})
        assert len(futures) == 2
        assert all(future.cancelled() for future in futures)
        assert blocker.done()
    finally:
        release.set()
        shutdown(wait=True, cancel_futures=True)


@pytest.mark.parametrize("task", ["t2va", "fl2va"])
def test_t2va_and_fl2va_precompute_initial_noise_in_background(pipeline, monkeypatch, task):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    recorded: list[dict[str, Any]] = []
    encoded: list[Any] = []
    direct_initial_noise = pipeline._initial_noise

    def recording_initial_noise(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        recorded.append(kwargs)
        return direct_initial_noise(**kwargs)

    def encode_local_media(media: Any) -> Any:
        encoded.append(media)
        shapes = ((1, media.height // 16, media.width // 16),) if task == "fl2va" else ()
        rows = sum(t * (h // 2) * (w // 2) for t, h, w in shapes)
        return module.MiniMaxH3EncoderMediaConditioning(
            task=task,
            height=media.height,
            width=media.width,
            num_frames=media.num_frames,
            latent_t=media.latent_t,
            audio_t=media.audio_t,
            visual_condition=torch.zeros(rows, 96, dtype=torch.float32) if shapes else None,
            visual_condition_shapes=shapes,
        )

    pipeline._fasth3 = None
    pipeline.supported_tasks = ("t2va", "fl2va", "ref2va")
    pipeline.od_config = OmniDiffusionConfig()
    monkeypatch.setattr(pipeline, "_initial_noise", recording_initial_noise)
    monkeypatch.setattr(
        pipeline,
        "encode_prompt",
        lambda prepared: (torch.zeros(2, 5120, dtype=torch.bfloat16), torch.ones(2, dtype=torch.long)),
    )
    monkeypatch.setattr(pipeline, "_encode_local_media", encode_local_media)
    sampling = OmniDiffusionSamplingParams(
        height=64,
        width=64,
        seed=42,
        extra_args={"task": task, "duration": 4.4, "aspect_ratio": "1:1"},
    )
    prompt: dict[str, Any] = {"prompt": "hello"}
    if task == "fl2va":
        prompt["multi_modal_data"] = {"image": Image.new("RGB", (256, 256))}
    context: dict[str, Any] = {}
    pipeline._prepare_local_conditioning(prompt, sampling, request_context=context)

    assert len(recorded) == 1
    assert len(encoded) == 1
    assert recorded[0] == {
        "seed": 42,
        "latent_t": encoded[0].latent_t,
        "latent_h": encoded[0].height // 16,
        "latent_w": encoded[0].width // 16,
        "audio_t": encoded[0].audio_t,
    }
    assert "precomputed_initial_noise" in context
    assert "precomputed_visual_condition_noise" not in context
    expected = direct_initial_noise(**recorded[0])
    for actual_tensor, expected_tensor in zip(context["precomputed_initial_noise"], expected, strict=True):
        assert torch.equal(actual_tensor.view(torch.int32), expected_tensor.view(torch.int32))


def test_encoded_shapes_that_disagree_reject_the_precomputed_noise(pipeline, monkeypatch):
    from vllm_omni.diffusion.models.minimax_h3 import pipeline_minimax_h3 as module

    def encode_local_media(media: Any) -> Any:
        return module.MiniMaxH3EncoderMediaConditioning(
            task="t2va",
            height=media.height,
            width=media.width,
            num_frames=media.num_frames,
            latent_t=media.latent_t + 5,
            audio_t=media.audio_t,
        )

    pipeline._fasth3 = None
    pipeline.supported_tasks = ("t2va", "fl2va", "ref2va")
    pipeline.od_config = OmniDiffusionConfig()
    monkeypatch.setattr(
        pipeline,
        "encode_prompt",
        lambda prepared: (torch.zeros(2, 5120, dtype=torch.bfloat16), torch.ones(2, dtype=torch.long)),
    )
    monkeypatch.setattr(pipeline, "_encode_local_media", encode_local_media)
    sampling = OmniDiffusionSamplingParams(
        height=64,
        width=64,
        seed=42,
        extra_args={"task": "t2va", "duration": 4.4, "aspect_ratio": "1:1"},
    )

    with pytest.raises(RuntimeError, match="initial noise shapes"):
        pipeline._prepare_local_conditioning({"prompt": "hello"}, sampling, request_context={})

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import PIL.Image
import pytest
import torch
import torch.distributed as dist

from vllm_omni.diffusion.models.kandinsky_s2v import pipeline_kandinsky_s2v as pipeline_module
from vllm_omni.diffusion.models.kandinsky_s2v.pipeline_kandinsky_s2v import (
    DEFAULT_PROMPT,
    KandinskyS2VPipeline,
    _check_request,
    _prompt_text,
    get_kandinsky_s2v_post_process_func,
    get_kandinsky_s2v_pre_process_func,
    init_memory,
    memory_rope_pos,
    pad_waveform_with_silence,
    plan_num_chunks,
    resize_and_crop,
    roll_memory,
    select_resolution,
    split_audio_embeds,
)
from vllm_omni.diffusion.models.kandinsky_s2v.scheduling_kandinsky_s2v import KandinskyS2VPiflowScheduler
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

CLASS_NAME = "KandinskyS2VDistilledModularPipeline"
TRANSFORMER = SimpleNamespace(
    patch_size=(1, 2, 2),
    frame_buckets=(2, 4, 24),
    memory_coefs=((1, 1, 1), (2, 2, 2), (4, 4, 4)),
    in_visual_dim=16,
)


def _prompt(**multi_modal_data):
    image = PIL.Image.new("RGB", (64, 64))
    return {"prompt": "", "multi_modal_data": {"image": image, "audio": "speech.wav", **multi_modal_data}}


@pytest.mark.parametrize("model_class", [CLASS_NAME, "KandinskyS2VModularPipeline"])
def test_registered_as_a_video_model(model_class):
    """The pipeline crops the reference frame to its bucket itself, so serving must not resize it."""
    from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
    from vllm_omni.diffusion.registry import (
        _DIFFUSION_MODELS,
        _DIFFUSION_POST_PROCESS_FUNCS,
        _DIFFUSION_PRE_PROCESS_FUNCS,
    )
    from vllm_omni.model_extras.registry import should_preserve_reference_image_size

    assert _DIFFUSION_MODELS[model_class] == ("kandinsky_s2v", "pipeline_kandinsky_s2v", "KandinskyS2VPipeline")
    assert _DIFFUSION_PRE_PROCESS_FUNCS[model_class] == "get_kandinsky_s2v_pre_process_func"
    assert _DIFFUSION_POST_PROCESS_FUNCS[model_class] == "get_kandinsky_s2v_post_process_func"
    metadata = get_diffusion_model_metadata(model_class)
    assert metadata.final_output_type == "video"
    assert metadata.max_multimodal_image_inputs == 1
    assert should_preserve_reference_image_size(model_class, model=None)


@pytest.mark.parametrize(
    "size,bucket",
    [((1024, 1024), (512, 512)), ((1280, 720), (512, 768)), ((720, 1280), (768, 512)), ((1000, 900), (512, 512))],
)
def test_resolution_bucket_and_crop(size, bucket):
    image = PIL.Image.new("RGB", size)
    assert select_resolution(image) == bucket
    assert resize_and_crop(image, *bucket).size == (bucket[1], bucket[0])


@pytest.mark.parametrize("size", [(1, 2048), (2048, 1)])
def test_extreme_reference_only_resizes_the_center(monkeypatch, size):
    image = PIL.Image.new("RGB", size)
    height, width = select_resolution(image)
    image.paste("red", (size[0] // 4, size[1] // 4, size[0] * 3 // 4 + 1, size[1] * 3 // 4 + 1))
    resize = image.resize

    def bounded_resize(target, **kwargs):
        assert target == (width, height)
        return resize(target, **kwargs)

    monkeypatch.setattr(image, "resize", bounded_resize)
    result = resize_and_crop(image, height, width)
    assert result.getcolors() == [(height * width, (255, 0, 0))]


def test_reference_crop_preserves_rounding():
    rng = np.random.default_rng(42)
    image = PIL.Image.fromarray(rng.integers(0, 256, (101, 156, 3), dtype=np.uint8))
    expected = image.resize((99, 64), resample=PIL.Image.Resampling.BILINEAR).crop((18, 0, 82, 64))
    assert resize_and_crop(image, 64, 64).tobytes() == expected.tobytes()


def test_chunk_plan_and_speech_split():
    """A chunk is 125 frames at 25 fps: 5 s."""
    assert plan_num_chunks(12.0) == 3
    assert plan_num_chunks(5.0) == 1
    assert plan_num_chunks(0.1) == 1
    chunks = split_audio_embeds(torch.arange(377 * 2.0).view(377, 2), 3)
    assert [c.shape[0] for c in chunks] == [125, 125, 125]
    padded = pad_waveform_with_silence(np.ones(16000, np.float32), 2.0)
    assert padded.shape == (32000,) and padded[16000:].sum() == 0


def test_memory_roll_and_positions():
    memory = init_memory(TRANSFORMER, 64, 96, torch.device("cpu"))
    assert [m.shape for m in memory] == [(2, 64, 96, 16), (4, 64, 96, 16), (24, 64, 96, 16)]
    latents = torch.randn(32, 64, 96, 16)
    rolled = roll_memory(TRANSFORMER, latents)
    assert torch.equal(rolled[0], latents[-2:])
    assert torch.equal(rolled[1], latents[-6:-2])
    assert torch.equal(rolled[2], latents[-30:-6])
    pos = memory_rope_pos(TRANSFORMER, rolled, torch.device("cpu"))
    assert pos[0][0].tolist() == [-2, -1]
    assert pos[2][0].tolist() == list(range(-30, -6, 4))


def test_blank_prompt_means_the_reference_prompt():
    assert _prompt_text({"prompt": "  "}) == DEFAULT_PROMPT
    assert _prompt_text({}) == DEFAULT_PROMPT
    assert _prompt_text({"prompt": "a person talking"}) == "a person talking"


@pytest.mark.parametrize(
    "prompt,params,message",
    [
        (_prompt(image=[None]), {}, "reference image"),
        (_prompt(audio=np.array([np.nan])), {}, "finite"),
        (_prompt(), {"num_inference_steps": 0}, "positive integer"),
        (_prompt(), {"num_inference_steps": 1.5}, "positive integer"),
        (_prompt(image=None), {}, "reference image"),
        (_prompt(image=[PIL.Image.new("RGB", (8, 8))] * 2), {}, "one reference image"),
        (_prompt(audio=None), {}, "speech track"),
        (_prompt(), {"num_outputs_per_prompt": 2}, "one video"),
        (_prompt(), {"fps": 24}, "25 fps"),
        (_prompt(), {"num_frames": 96}, "lasts as long as the speech"),
        (_prompt(), {"height": 520, "width": 512}, "multiple of 16"),
        (_prompt(), {"height": 2064, "width": 512}, "from 64 to 2048"),
        (_prompt(), {"height": 512, "width": 48}, "from 64 to 2048"),
        (_prompt(), {"height": 512}, "both `height` and `width`"),
        (_prompt(audio=np.zeros(16000, np.int16)), {}, "1-D float array"),
        (_prompt(audio=np.zeros((2, 16000), np.float32)), {}, "1-D float array"),
        (_prompt(audio=torch.zeros(16000)), {}, "speech track"),
        (_prompt(audio=["a.wav", "b.wav"]), {}, "speech track"),
        (_prompt(), {"sigmas": [1.0, 0.5]}, "own schedule"),
    ],
)
def test_unsupported_requests_are_client_errors(prompt, params, message):
    """Each request the pipeline cannot serve is a client error raised before dispatch."""
    with pytest.raises(OmniClientError, match=message):
        _check_request(prompt, OmniDiffusionSamplingParams(**params))


@pytest.mark.parametrize("audio", ["speech.wav", ["speech.wav"], np.zeros(16000, np.float32)])
def test_supported_speech_inputs_pass(audio):
    _check_request(_prompt(audio=audio), OmniDiffusionSamplingParams(height=512, width=768))


def test_pre_and_post_process():
    request = SimpleNamespace(prompt=_prompt(), sampling_params=OmniDiffusionSamplingParams(fps=25))
    assert get_kandinsky_s2v_pre_process_func(None)(request).sampling_params.num_inference_steps == 16
    output = get_kandinsky_s2v_post_process_func(None)({"video": np.zeros(1), "audio": np.zeros(1)})
    assert output["fps"] == 25.0 and set(output) == {"video", "audio", "fps"}


@pytest.mark.parametrize(
    "given", [{}, {"guidance_scale": 5.0, "guidance_scale_provided": True}, {"negative_prompt": "blurry"}]
)
def test_ignored_guidance_is_warned(monkeypatch, given):
    """Guidance is distilled into the checkpoints, so a requested guidance scale or negative prompt is
    warned about, not silently dropped."""
    warnings: list[str] = []
    monkeypatch.setattr(pipeline_module.logger, "warning_once", warnings.append)
    prompt = _prompt() | {k: v for k, v in given.items() if k == "negative_prompt"}
    params = OmniDiffusionSamplingParams(**{k: v for k, v in given.items() if k.startswith("guidance")})
    get_kandinsky_s2v_pre_process_func(None)(SimpleNamespace(prompt=prompt, sampling_params=params))
    assert len(warnings) == (1 if given else 0)


@pytest.mark.parametrize(
    "parallel,config,message",
    [
        ({"ring_degree": 2}, {}, "not ring or all-gather"),
        ({"allgather_degree": 2}, {}, "not ring or all-gather"),
        ({"cfg_parallel_size": 2}, {}, "CFG-Parallel"),
        ({"pipeline_parallel_size": 2}, {}, "pipeline parallel"),
        ({"text_encoder_tp_size": 2}, {}, "text encoder tensor parallel"),
        ({"use_hsdp": True}, {}, "HSDP or VAE patch parallel"),
        ({"vae_patch_parallel_size": 2}, {}, "HSDP or VAE patch parallel"),
        ({}, {"cache_backend": "cache_dit"}, "cache backend"),
        ({}, {"cache_backend": "tea_cache"}, "cache backend"),
        ({}, {"quantization_config": "fp8"}, "quantization or LoRA"),
        ({}, {"lora_path": "/loras/style"}, "quantization or LoRA"),
    ],
)
def test_unsupported_layouts_and_features_fail_at_startup(parallel, config, message):
    """Each parallel layout or feature the pipeline does not implement is rejected before any weights load."""
    parallel_defaults = dict(
        ring_degree=1,
        allgather_degree=1,
        cfg_parallel_size=1,
        pipeline_parallel_size=1,
        text_encoder_tp_size=1,
        use_hsdp=False,
        vae_patch_parallel_size=1,
    )
    config_defaults = dict(cache_backend="none", quantization_config=None, lora_path=None)
    od_config = SimpleNamespace(
        parallel_config=SimpleNamespace(**(parallel_defaults | parallel)), **(config_defaults | config)
    )
    with pytest.raises(NotImplementedError, match=message):
        KandinskyS2VPipeline(od_config=od_config)


def _scheduler():
    """The released checkpoints' PiFlow configuration."""
    return KandinskyS2VPiflowScheduler(shift=10.0, n_grid=5)


def test_piflow_schedule_walks_segments():
    """Diffusers walks the raw grid one segment at a time and ends the final segment at eps;
    ``1 - i * segment`` differs in the last bits."""
    scheduler = _scheduler()
    scheduler.set_timesteps(16)
    segment = 1.0 / (16 - 0.5)
    raw = torch.ones((), dtype=torch.float32)
    expected = []
    for step_segment in [segment] * 15 + [segment * 0.5]:
        expected.append(raw)
        raw = (raw - step_segment).clamp(min=1e-6)
    assert torch.equal(scheduler._piflow_raw_timesteps, torch.stack(expected))
    assert scheduler._piflow_segments[-1] == segment * 0.5
    with pytest.raises(ValueError):
        scheduler.set_timesteps(16, sigmas=[1.0, 0.5])


def test_piflow_steps_reach_a_clean_sample():
    scheduler = _scheduler()
    scheduler.set_timesteps(4)
    generator = torch.Generator().manual_seed(0)
    sample = torch.randn(2, 4, 6, 16, generator=generator)
    for t in scheduler.timesteps:
        model_output = torch.randn(2, 4, 6, 80, generator=generator) * 0.1
        sample = scheduler.step(model_output, t, sample, return_dict=False)[0]
    assert sample.shape == (2, 4, 6, 16) and sample.dtype == torch.float32
    assert torch.isfinite(sample).all()


class _GlooGroup:
    """The slice of ``GroupCoordinator`` that ``decode_video`` uses, over the default gloo group."""

    cpu_group = None

    def __init__(self, rank: int, world_size: int):
        self.rank_in_group, self.world_size = rank, world_size
        self.ranks = list(range(world_size))


def _decode_worker(
    rank: int, world_size: int, num_chunks: int, failing_rank: int | str | None, init_method: str
) -> None:
    """Each rank decodes only the chunks it owns and rank 0 ends with all of them in order;
    a failure on one rank raises on every rank instead of leaving peers waiting."""
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world_size, timeout=timedelta(seconds=30)
    )
    try:
        pipeline = KandinskyS2VPipeline.__new__(KandinskyS2VPipeline)
        torch.nn.Module.__init__(pipeline)
        decoded = []

        def decode_chunk(latents: torch.Tensor) -> torch.Tensor:
            if rank == failing_rank:
                raise torch.OutOfMemoryError("injected decode failure")
            decoded.append(int(latents[0, 0, 0, 0]))
            return torch.full((9, 16, 24, 3), decoded[-1], dtype=torch.uint8)

        pipeline.decode_chunk = decode_chunk
        pipeline._decode_group = lambda: _GlooGroup(rank, world_size)
        chunks = [torch.full((3, 2, 3, 16), float(k)) for k in range(num_chunks)]
        if failing_rank == "allocation":
            error = "injected receive allocation failure"
            failure = MemoryError(error) if rank == 0 else None
            detail = error if rank == 0 else "another rank failed"
            with (
                patch.object(torch, "empty", wraps=torch.empty, side_effect=failure) as alloc,
                pytest.raises(RuntimeError, match=f"Kandinsky S2V decode failed: .*{detail}"),
            ):
                pipeline.decode_video(chunks)
            if rank == 0:
                alloc.assert_called_once_with((18, 16, 24, 3), dtype=torch.uint8, device="cpu")
            return
        if failing_rank is not None:
            with pytest.raises(torch.OutOfMemoryError, match="Kandinsky S2V decode failed"):
                pipeline.decode_video(chunks)
            return
        frames = pipeline.decode_video(chunks)
        assert decoded == list(range(rank, num_chunks, world_size))
        if rank == 0:
            assert frames.shape == (9 * num_chunks, 16, 24, 3)
            assert frames[::9, 0, 0, 0].tolist() == list(range(num_chunks))
        else:
            assert frames.shape == (0, 16, 24, 3)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world_size,num_chunks,failing_rank",
    [(2, 1, None), (2, 3, None), (3, 2, None), (3, 7, None), (2, 1, 0), (3, 4, 1), (2, 2, "allocation")],
)
def test_decode_video_splits_chunks_over_ranks(world_size, num_chunks, failing_rank, tmp_path: Path):
    init_method = (tmp_path / "rendezvous").as_uri()
    ctx = torch.multiprocessing.spawn(
        _decode_worker, args=(world_size, num_chunks, failing_rank, init_method), nprocs=world_size, join=False
    )
    deadline = time.monotonic() + 120
    while not ctx.join(timeout=max(0, deadline - time.monotonic())):
        if time.monotonic() >= deadline:
            for proc in ctx.processes:
                if proc.is_alive():
                    proc.kill()
                proc.join(timeout=5)
            pytest.fail("Gloo decode workers did not finish in 120 seconds")


@pytest.mark.parametrize("scale", [float("nan"), float("inf")])
def test_base_rejects_nonfinite_guidance(scale):
    prepare = get_kandinsky_s2v_pre_process_func(SimpleNamespace(model_class_name="KandinskyS2VModularPipeline"))
    params = OmniDiffusionSamplingParams(guidance_scale=scale)
    with pytest.raises(OmniClientError, match="finite"):
        prepare(OmniDiffusionRequest(prompt=_prompt(), sampling_params=params, request_id="base"))


@pytest.mark.parametrize("scale", [None, 0.0, 1.0, 4.5])
def test_base_defaults_and_overrides(scale):
    """The base model uses Euler and joint guidance unless the caller overrides them."""
    prepare = get_kandinsky_s2v_pre_process_func(SimpleNamespace(model_class_name="KandinskyS2VModularPipeline"))
    params = OmniDiffusionSamplingParams(guidance_scale=scale)
    request = OmniDiffusionRequest(prompt=_prompt(), sampling_params=params, request_id="base")
    prepare(request)
    assert params.num_inference_steps == 50
    assert params.guidance_scale == (3.0 if scale is None else scale)
    params.num_inference_steps = 1
    with pytest.raises(OmniClientError, match="two timesteps"):
        prepare(request)
    params.num_inference_steps = 2
    request.prompt["negative_prompt"] = " "
    with pytest.raises(OmniClientError, match="negative prompt"):
        prepare(request)


@pytest.mark.parametrize("scale", [1.0, 3.0])
def test_base_euler_joint_guidance(scale):
    """Two updates on a shifted three-point grid with constant predictions."""
    from diffusers import FlowMatchEulerDiscreteScheduler

    calls = []

    def predict(hidden_states, timestep, **inputs):
        calls.append((timestep.item(), inputs["audio_hidden_states"].item(), inputs["text_rope_pos"].numel()))
        return torch.full_like(hidden_states, 2.0 if inputs["audio_hidden_states"].item() else 1.0)

    pipeline = SimpleNamespace(is_base=True, scheduler=FlowMatchEulerDiscreteScheduler(shift=10.0), transformer=predict)
    inputs = dict(audio_hidden_states=torch.ones(1), text_rope_pos=torch.arange(3))
    negative = (torch.zeros(2, 4), torch.zeros(1, 4)) if scale != 1 else None
    result = KandinskyS2VPipeline._denoise_chunk(
        pipeline, torch.zeros(1), inputs, 3, torch.float32, SimpleNamespace(update=lambda: None), negative, scale
    )
    assert result.item() == pytest.approx(-(1 + scale))
    assert [(a, n) for _, a, n in calls] == ([(1, 3), (0, 2)] if negative else [(1, 3)]) * 2
    assert calls[-1][0] == pytest.approx(10000 / 11)

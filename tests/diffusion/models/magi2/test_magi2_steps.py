# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 joint sampler, request-local state and cooperative abort boundaries."""

from __future__ import annotations

import asyncio
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig

from vllm_omni.diffusion.cancellation import RequestCancellationRegistry, request_cancellation_scope
from vllm_omni.diffusion.data import DiffusionRequestAbortedError, OmniDiffusionConfig
from vllm_omni.diffusion.models.interface import supports_step_execution
from vllm_omni.diffusion.models.magi2 import editing, region_editing
from vllm_omni.diffusion.models.magi2.configuration import MAGI2_GENERATION_CONFIG
from vllm_omni.diffusion.models.magi2.pipeline import Magi2VideoPipeline, get_magi2_video_pre_process_func
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.input_batch import InputBatch
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.fixture
def pipeline(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(current_omni_platform, "synchronize", lambda: None)
    pipe = Magi2VideoPipeline.__new__(Magi2VideoPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.deterministic = False
    pipe.max_seconds = 30.0
    pipe.enable_diffusion_pipeline_profiler = False
    pipe.device_str = "cpu"
    pipe._sequence_parallel_size = 8
    pipe._is_output_rank = True
    pipe.set_progress_bar_config(disable=True)

    def conditions(prompt, media, width, height):
        return {
            "text": torch.ones(3, 5120, dtype=torch.bfloat16),
            "first_frame": torch.ones(48, 1, height // 16, width // 16) if media.first_frame is not None else None,
            "ref_images": [torch.zeros(48, 1, 3, 4)] if media.spec else [],
            "ref_videos": [torch.zeros(48, 2, 4, 3)] if media.spec else [],
            "ref_audios": [torch.zeros(3, 64)] if media.spec else [],
            "audio_parents": [0] if media.spec else [],
        }

    def forward(x, text, coords, modality, time_features, valid):
        assert x.shape[0] % 8 == 0 and x.shape[0] - valid < 8
        return x + time_features

    pipe._shared_conditions = Mock(side_effect=conditions)
    pipe.transformer = Mock(spec=[], side_effect=forward)
    pipe._decode_video = Mock(side_effect=lambda latent, *, tail: latent.numpy())
    pipe._decode_audio = Mock(side_effect=lambda latent: latent.numpy())
    return pipe


def _state(seed=42, *, image=False, refs=False):
    prompt: dict[str, Any] = {"prompt": "snow"}
    extra: dict[str, Any] = {"seconds": 0.22}
    if image:
        prompt["multi_modal_data"] = {"image": "first.png"}
    if refs:
        prompt["multi_modal_data"] = {"image": ["first.png", "ref.png"], "video": "clip.mp4"}
        extra.update(first_frame=0, reference_groups=[{"image": 1}, {"video": 0, "audio": "track"}])
    sampling = OmniDiffusionSamplingParams(num_inference_steps=3, seed=seed, extra_args=extra)
    return StepRequestState(request_id=f"req-{seed}", prompt=prompt, sampling=sampling)


def _batch(state):
    return DiffusionRequestBatch(
        requests=[
            OmniDiffusionRequest(prompt=state.prompt, sampling_params=state.sampling, request_id=state.request_id)
        ]
    )


def test_video_grid_is_request_local_in_both_modes(pipeline):
    seen = []

    class Probe(torch.nn.Module):
        def prepare_metadata(self, coords, modality, valid, video_rows):
            return (SimpleNamespace(video_rows=video_rows),)

        def forward(self, x, *args, packed_metadata, video_rows):
            ctx = packed_metadata[0]
            assert np.prod(ctx.video_grid) == ctx.video_rows == video_rows
            seen.append(ctx)
            return x

    pipeline.transformer = Probe()
    pipeline(_batch(_state()))
    state = pipeline.prepare_encode(_state(seed=43, refs=True))
    for _ in range(3):
        pipeline.denoise_step(InputBatch.make_batch([state]), states=[state])
    pipeline.post_decode(state)
    assert len(seen) == 6
    assert seen[0] is seen[2] and seen[3] is seen[5]
    assert seen[0] is not seen[3]


@pytest.mark.parametrize("image,refs", [(False, False), (True, False), (True, True)])
def test_step_mode_matches_request_mode_on_both_streams(pipeline, image, refs):
    assert supports_step_execution(pipeline)
    state = _state(image=image, refs=refs)
    expected = pipeline(_batch(state))
    assert pipeline.prepare_encode(state) is state
    batch = None
    for n in range(3):
        batch = InputBatch.make_batch([state], cached_batch=batch)
        assert pipeline.denoise_step(batch, states=[state]) == {state.request_id: None}
        assert state.step_index == n + 1
        if image:
            assert state.latents[0, :, 0].eq(1).all()
        if n < 2:
            with pytest.raises(RuntimeError, match="unfinished"):
                pipeline.post_decode(state)
    assert state.request_denoise_completed
    actual = pipeline.post_decode(state)
    for kind in ("video", "audio"):
        np.testing.assert_array_equal(expected.output["payload"][kind], actual.output["payload"][kind])
    assert actual.output["metadata"] == expected.output["metadata"]
    assert pipeline.transformer.call_count == 6
    assert pipeline._shared_conditions.call_count == 2
    assert not state.extra


@pytest.mark.parametrize("decoder", ["turbo", "wan"])
@pytest.mark.parametrize("fps,frames,rows", [(12.5, 5, 18), (25, 6, 11)])
def test_540p_decode_and_coordinates_match_across_both_execution_modes(pipeline, decoder, fps, frames, rows):
    state = _state(image=True, refs=True)
    state.sampling.fps = fps
    state.sampling.extra_args["resolution"] = "540p"
    pipeline.video_decoder_name = decoder
    pipeline._distributed_video_decode = decoder == "turbo"
    pipeline.od_config = SimpleNamespace(pin_cpu_memory=False)
    pipeline._component_on_device = nullcontext
    pipeline._decode_video = Magi2VideoPipeline._decode_video.__get__(pipeline)

    def decode(latent):
        assert latent.shape == (1, 48, 2, 32, 56)
        return torch.linspace(-1, 1, 5).view(1, 1, 5, 1, 1).expand(1, 3, 5, 2, 2)

    pipeline.video_decoder = SimpleNamespace(decode=decode)
    pipeline.image_vae = SimpleNamespace(decode_video=decode)
    expected = pipeline(_batch(state))
    coords = pipeline.transformer.call_args.args[2]
    pipeline.prepare_encode(state)
    sequence = state.extra["magi2"].sequence
    assert sequence.cfg.fps == fps
    assert sequence.audio_rows == rows
    assert torch.equal(coords, sequence.coords)
    for _ in range(3):
        pipeline.denoise_step(InputBatch.make_batch([state]))
    actual = pipeline.post_decode(state)
    assert actual.output["metadata"]["video"] == {"fps": fps, "frame_counts": [frames]}
    assert actual.output["metadata"] == expected.output["metadata"]
    video = actual.output["payload"]["video"]
    assert video[:5, 0, 0, 0].tolist() == [0, 63, 127, 191, 255]
    if fps == 25:
        np.testing.assert_array_equal(video[5], video[4])
    for kind in ("video", "audio"):
        np.testing.assert_array_equal(actual.output["payload"][kind], expected.output["payload"][kind])


@pytest.mark.parametrize("feather,crop,fps", [(0, False, 25), (3, False, 25), (0, True, 25), (0, True, 12.5)])
def test_local_edit_step_and_request_restore_source_and_release_state(pipeline, monkeypatch, feather, crop, fps):
    from vllm_omni.diffusion.models.magi2 import pipeline as base

    monkeypatch.setattr(base, "_resolve_size", lambda *args: ("4:3", 64, 48) if crop else ("1:1", 32, 32))
    monkeypatch.setattr(region_editing, "MAGI2_SIZES", {"1:1": (32, 32)})
    frames, rows = (6, 11) if fps == 25 else (5, 18)
    rgb = np.full((frames, 48, 64, 3) if crop else (frames, 32, 32, 3), 75, dtype=np.uint8)
    pcm = np.full((rows * 1024, 2), 0.25, dtype=np.float32)

    def read_video(value, grid, cfg):
        assert grid == ((2, 3, 4) if crop else (2, 2, 2))
        assert cfg.fps == fps
        return rgb.copy()

    monkeypatch.setattr(editing, "read_video", read_video)
    monkeypatch.setattr(editing, "read_audio", lambda inputs, rows: pcm)
    pipeline._broadcast_object = lambda obj: obj
    pipeline._component_on_device = nullcontext
    pipeline.image_vae = Mock()
    pipeline.image_vae.encode_video.return_value = torch.full((1, 48, 2, 2, 2), 0.25)
    pipeline.audio_vae = Mock()
    pipeline.audio_vae.encode.return_value = torch.full((rows, 64), 0.25)
    pipeline._decode_video = lambda latent, *, tail: np.full((5 + tail, 32, 32, 3), 200, np.uint8)
    pipeline._decode_audio = lambda latent: np.zeros_like(pcm)
    state = _state()
    state.sampling.fps = fps
    state.sampling.extra_args["edit_feather_px"] = feather
    state.prompt["multi_modal_data"] = {
        "source_video": "clip.mp4",
        "video_noise_mask": [[0, 1], [0, 1]],
        "audio_noise_mask": 0,
    }
    if crop:
        state.sampling.extra_args["edit_region"] = [8, 6, 16, 16]
        state.prompt["multi_modal_data"]["video_noise_mask"] = {"noise": [[0, 1], [0, 1]], "alpha": [[1, 1], [1, 0]]}
    expected = pipeline(_batch(state)).output["payload"]
    pipeline.prepare_encode(state)
    assert pipeline.image_vae.encode_video.call_args.args[0].shape == (1, 3, 5, 32, 32)
    batch = None
    for _ in range(3):
        batch = InputBatch.make_batch([state], cached_batch=batch)
        pipeline.denoise_step(batch, states=[state])
        assert state.latents[..., 0].eq(0.25).all()
        assert state.extra["magi2"].audio.eq(0.25).all()
    actual = pipeline.post_decode(state).output["payload"]
    for kind in ("video", "audio"):
        np.testing.assert_array_equal(expected[kind], actual[kind])
    if crop:
        rgb[:, 6:14, 16:24] = 200
        np.testing.assert_array_equal(actual["video"], rgb)
    else:
        assert np.all(actual["video"][:, :, :16] == 75)
        assert np.all(actual["video"][:, :, 16 + feather :] == 200)
        if feather:
            assert np.all(actual["video"][:, :, 16] == 95)
    np.testing.assert_array_equal(actual["audio"], pcm)
    assert not state.extra
    assert np.all(pipeline(_batch(_state())).output["payload"]["video"] == 200)


def test_all_generate_masks_are_a_noop_without_sources(pipeline):
    pipeline._broadcast_object = lambda obj: obj
    state = _state()
    expected = pipeline(_batch(state)).output["payload"]
    state.prompt["multi_modal_data"] = {"video_noise_mask": 1, "audio_noise_mask": 1}
    actual = pipeline(_batch(state)).output["payload"]
    for kind in ("video", "audio"):
        np.testing.assert_array_equal(expected[kind], actual[kind])


def test_protected_frame_survives_a_fully_active_latent_grid(pipeline, monkeypatch):
    from vllm_omni.diffusion.models.magi2 import pipeline as base

    # The second latent has both active and protected frames. Pooling alone
    # would make the mask look like an ordinary text-to-video request.
    mask = torch.ones(6, 1, 1)
    mask[3] = 0
    media = base._resolve_media({"video_noise_mask": mask, "source_video": "clip.mp4"}, {})
    rgb = np.full((6, 16, 16, 3), 75, dtype=np.uint8)
    monkeypatch.setattr(editing, "read_video", lambda value, grid, cfg: rgb)
    pipeline._broadcast_object = lambda value: value
    pipeline._component_on_device = nullcontext
    pipeline.image_vae = Mock()
    pipeline.image_vae.encode_video.return_value = torch.ones(1, 48, 2, 1, 1)
    edit, restore = pipeline._prepare_edit(media, (2, 1, 1), 11)
    assert edit.video.raw.eq(1).all()
    video = np.zeros_like(rgb)
    restore.restore(video, np.zeros((11 * 1024, 2)))
    np.testing.assert_array_equal(video[3], rgb[3])
    assert np.count_nonzero(video) == rgb[3].size


def test_missing_audio_hops_generate_and_the_partial_hop_keeps_its_samples(pipeline, monkeypatch):
    from vllm_omni.diffusion.models.magi2 import pipeline as base

    media = base._resolve_media({"audio_noise_mask": 0, "source_audio": "short.wav"}, {})
    pcm = np.full((1100, 2), 0.25, dtype=np.float32)
    monkeypatch.setattr(editing, "read_audio", lambda inputs, rows: pcm)
    pipeline._broadcast_object = lambda value: value
    pipeline._component_on_device = nullcontext
    pipeline.audio_vae = Mock()
    pipeline.audio_vae.encode.return_value = torch.ones(3, 64)
    edit, restore = pipeline._prepare_edit(media, (2, 1, 1), 3)
    assert edit.video is None and edit.audio.raw.flatten().tolist() == [0, 0, 1]
    padded = pipeline.audio_vae.encode.call_args.args[0]
    assert padded.shape == (2, 3 * 1024) and not padded[:, len(pcm) :].any()
    audio = np.full((3 * 1024, 2), 0.75, dtype=np.float32)
    restore.restore(np.zeros((6, 16, 16, 3)), audio)
    np.testing.assert_array_equal(audio[: len(pcm)], pcm)
    assert np.all(audio[len(pcm) :] == 0.75)


def test_edit_rejects_ambiguous_first_frame_and_multiple_hsdp_replicas(pipeline):
    state = _state(image=True)
    state.prompt["multi_modal_data"].update(source_video="clip.mp4", video_noise_mask=0)
    with pytest.raises(OmniClientError, match="first frame"):
        pipeline(_batch(state))
    pipeline._hsdp_dp = True
    with pytest.raises(OmniClientError, match="single HSDP"):
        pipeline.prepare_encode(state)
    pipeline.transformer.assert_not_called()


@pytest.mark.parametrize("mode", ["request", "step"])
def test_abort_mid_forward_does_not_commit_or_decode_and_next_request_works(pipeline, mode):
    registry = RequestCancellationRegistry()
    state = _state()
    signal = registry.create(state.request_id)
    called = pipeline.transformer.side_effect

    def cancel(*args):
        registry.cancel([state.request_id])
        return called(*args)

    pipeline.transformer.side_effect = cancel
    try:
        with request_cancellation_scope([signal]):
            if mode == "step":
                pipeline.prepare_encode(state)
                video, audio = state.latents, state.extra["magi2"].audio
                with pytest.raises(DiffusionRequestAbortedError):
                    pipeline.denoise_step(InputBatch.make_batch([state]))
                assert state.step_index == 0 and state.latents is video and state.extra["magi2"].audio is audio
                pipeline.release_step_request(state)
                pipeline.release_step_request(state)
                assert not state.extra and state.latents is state.timesteps is None
            else:
                with pytest.raises(DiffusionRequestAbortedError):
                    pipeline(_batch(state))
        assert pipeline.transformer.call_count == 1
        pipeline._decode_video.assert_not_called()
        pipeline._decode_audio.assert_not_called()

        registry.finish(state.request_id)
        pipeline.transformer.side_effect = called
        next_state = _state()
        with request_cancellation_scope([registry.create(next_state.request_id)]):
            if mode == "step":
                pipeline.prepare_encode(next_state)
                for _ in range(3):
                    pipeline.denoise_step(InputBatch.make_batch([next_state]))
                pipeline.post_decode(next_state)
            else:
                pipeline(_batch(next_state))
        pipeline._decode_video.assert_called_once()
        pipeline._decode_audio.assert_called_once()
    finally:
        registry.close()


def test_state_isolation_and_single_request_guard(pipeline):
    a, b = _state(5), _state(12)
    pipeline.prepare_encode(a)
    pipeline.prepare_encode(b)
    initial_audio = b.extra["magi2"].audio.clone()
    initial_video = b.latents.clone()
    with pytest.raises(OmniClientError, match="one active step request"):
        pipeline.denoise_step(InputBatch.make_batch([a, b]))
    pipeline.denoise_step(InputBatch.make_batch([a]))
    assert a.step_index == 1 and b.step_index == 0
    assert torch.equal(initial_audio, b.extra["magi2"].audio)
    assert torch.equal(initial_video, b.latents)
    pipeline.release_step_request(a)
    assert not a.extra and b.extra


@pytest.mark.asyncio
@pytest.mark.parametrize("step_execution", [False, True])
@pytest.mark.parametrize("use_cache", [False, True])
async def test_engine_aborts_running_and_queued_then_accepts_same_id(
    pipeline, monkeypatch, tmp_path, step_execution, use_cache
):
    """Keep the real admission, signal registry, scheduler, worker and model runner."""

    from vllm_omni.diffusion.cache.cachedit.backend import CacheDiTBackend
    from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    backend = None
    slow_ticks = []
    residual_buffers = []
    if use_cache:
        from tests.diffusion.models.magi2.test_magi2_model import _inputs, _oracle

        model = _oracle()
        packed = _inputs()
        pipeline.transformer.block = model.block
        model.layers[1].register_forward_hook(lambda *args: slow_ticks.append(pipeline.transformer.call_count))
        backend = CacheDiTBackend(
            dict(Fn_compute_blocks=1, Bn_compute_blocks=0, max_warmup_steps=1, residual_diff_threshold=1.0)
        )
        backend.enable(pipeline)

    def init_cpu(worker):
        worker.device = torch.device("cpu")
        worker.vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))

    def load_pipeline(worker, **kwargs):
        worker.model_runner.pipeline = pipeline
        worker.model_runner.kv_transfer_manager = None
        worker.model_runner.cache_backend = backend

    monkeypatch.setattr(DiffusionWorker, "init_device", init_cpu)
    monkeypatch.setattr(DiffusionWorker, "load_model", load_pipeline)
    for method in ("is_available", "max_memory_reserved", "max_memory_allocated", "reset_peak_memory_stats"):
        monkeypatch.setattr(current_omni_platform, method, lambda: 0)
    engine = DiffusionEngine(
        OmniDiffusionConfig(
            model=str(tmp_path),
            model_class_name="Magi2VideoPipeline",
            distributed_executor_backend="uni",
            step_execution=step_execution,
            max_num_seqs=1,
            cache_backend="cache_dit" if use_cache else "none",
            enable_execution_summary=use_cache,
        )
    )
    started = threading.Event()
    resume = threading.Event()
    forward = pipeline.transformer.side_effect

    def stop_on_last_tick(*args):
        if use_cache:
            model(*packed)
            context = model.block._context_manager.get_context(model.block._context_names[0])
            residual_buffers.append(context.buffers)
        if pipeline.transformer.call_count == 3:
            started.set()
            assert resume.wait(10), "abort never arrived"
        return forward(*args)

    def submit(seed, steps=3):
        state = _state(seed)
        state.sampling.num_inference_steps = steps
        return engine.add_request(
            OmniDiffusionRequest(request_id=state.request_id, prompt=state.prompt, sampling_params=state.sampling)
        )

    async def terminal(request_id):
        outputs = [output async for output in engine.get_output_stream(request_id)]
        assert len(outputs) == 1 and outputs[0].finished
        assert outputs[0].error is None
        return outputs[0]

    pipeline.transformer.side_effect = stop_on_last_tick
    try:
        running, queued = submit(1), submit(2)
        await engine._check_and_start_background_loop()
        assert await asyncio.to_thread(started.wait, 10), "last denoise tick never reached"
        if use_cache:
            assert residual_buffers[-1]
        engine.abort([queued, running, running])
        resume.set()

        for rid in (running, queued):
            assert (await asyncio.wait_for(terminal(rid), 10)).aborted
            assert engine.scheduler.get_request_state(rid) is None
        worker = engine.executor.driver_worker.worker
        assert not worker._step_lora_state
        assert not worker.model_runner.state_cache
        assert worker.model_runner.input_batch is None
        assert not engine._request_cancellations._signals
        pipeline._decode_video.assert_not_called()
        pipeline._decode_audio.assert_not_called()
        pipeline._shared_conditions.assert_called_once()
        if use_cache:
            assert slow_ticks[0] == 1 and 2 not in slow_ticks
            assert not any(residual_buffers)

        assert submit(1, steps=None) == running
        result = await asyncio.wait_for(terminal(running), 10)
        assert not result.aborted and set(result.output["payload"]) == {"video", "audio"}
        assert pipeline.transformer.call_count == 3 + MAGI2_GENERATION_CONFIG.num_inference_steps
        assert not engine._request_cancellations._signals
        pipeline._decode_video.assert_called_once()
        pipeline._decode_audio.assert_called_once()
        if use_cache:
            assert 4 in slow_ticks and 5 not in slow_ticks
            assert result.num_cached_steps > 0
            if step_execution:
                assert not any(residual_buffers)
    finally:
        resume.set()
        engine.close()
        if backend is not None:
            backend.disable(pipeline)


@pytest.mark.parametrize(
    "overrides", [{"timesteps": [1, 0]}, {"sigmas": [1, 0]}, {"step_index": 1}, {"num_inference_steps": 0}]
)
@pytest.mark.parametrize("step", [False, True])
def test_admission_rejects_inconsistent_schedule(overrides, step):
    prepare = get_magi2_video_pre_process_func(SimpleNamespace(step_execution=step, cache_backend="cache_dit"))
    sampling = OmniDiffusionSamplingParams(**overrides)
    request = OmniDiffusionRequest(request_id="invalid", prompt="snow", sampling_params=sampling)
    with pytest.raises(OmniClientError, match="MAGI-2"):
        prepare(request)


@pytest.mark.parametrize("component", ["transformer", "_decode_video", "_decode_audio"])
def test_request_error_releases_residuals_before_recovery(pipeline, monkeypatch, component):
    import cache_dit

    pipeline._cache_dit_targets = (object(),)
    pipeline.transformer.block = object()
    reset = Mock()
    monkeypatch.setattr(cache_dit, "refresh_context", reset)
    module = getattr(pipeline, component)
    original = module.side_effect
    module.side_effect = RuntimeError("failed component")
    with pytest.raises(RuntimeError, match="failed component"):
        pipeline(_batch(_state()))
    reset.assert_called_once_with(pipeline.transformer.block)

    module.side_effect = original
    assert set(pipeline(_batch(_state())).output["payload"]) == {"video", "audio"}


@pytest.mark.parametrize("step", [False, True])
@pytest.mark.parametrize("cancel_at", [None, "denoise", "video"])
def test_resident_dit_lifetime_and_cancellation_between_codecs(pipeline, step, cancel_at):
    state = _state()
    registry = RequestCancellationRegistry()
    controller = Mock()
    pipeline._dlo_residency_controller = controller
    original = pipeline.transformer.side_effect

    def denoise(*args):
        controller.load_resident_layers.assert_called_once()
        controller.offload_resident_layers.assert_not_called()
        if cancel_at == "denoise":
            registry.cancel([state.request_id])
        return original(*args)

    def video(latent, *, tail):
        controller.offload_resident_layers.assert_called_once()
        if cancel_at == "video":
            registry.cancel([state.request_id])
        return latent.numpy()

    pipeline.transformer.side_effect = denoise
    pipeline._decode_video.side_effect = video

    def run():
        if not step:
            return pipeline(_batch(state))
        try:
            pipeline.prepare_encode(state)
            for _ in range(3):
                pipeline.denoise_step(InputBatch.make_batch([state]))
            return pipeline.post_decode(state)
        finally:
            pipeline.release_step_request(state)
            pipeline.release_step_request(state)

    try:
        with request_cancellation_scope([registry.create(state.request_id)]):
            if cancel_at is None:
                run()
                pipeline._decode_audio.assert_called_once()
            else:
                with pytest.raises(DiffusionRequestAbortedError):
                    run()
                pipeline._decode_audio.assert_not_called()
        controller.load_resident_layers.assert_called_once()
        controller.offload_resident_layers.assert_called_once()
    finally:
        registry.close()


@pytest.mark.parametrize("stage", ["step request", "prepare denoising step", "stage Turbo decoder"])
def test_peer_failure_prevents_entering_the_next_collective(pipeline, stage, monkeypatch):
    from contextlib import contextmanager

    @contextmanager
    def agree(name):
        yield
        if name == stage:
            raise RuntimeError("peer ran out of memory")

    monkeypatch.setattr(pipeline, "_agree_stage", agree)
    state = _state()
    if stage == "stage Turbo decoder":
        pipeline.video_decoder_name = "turbo"
        pipeline._distributed_video_decode = True
        pipeline._keep_codecs = False
        pipeline.text_encoder = Mock()
        pipeline.video_decoder = Mock()
        with pytest.raises(RuntimeError, match="peer"):
            Magi2VideoPipeline._decode_video(pipeline, torch.ones(48, 2, 4, 4))
        pipeline.video_decoder.module.decode.assert_not_called()
        pipeline.video_decoder.offload_to_cpu.assert_called_once()
    else:
        with pytest.raises(RuntimeError, match="peer"):
            pipeline.prepare_encode(state)
        pipeline.release_step_request(state)
        assert not state.extra and state.latents is None
        if stage == "step request":
            pipeline._shared_conditions.assert_not_called()
    pipeline.transformer.assert_not_called()


def test_unified_decoder_transfer_failure_reaches_stage_agreement(pipeline, monkeypatch):
    from contextlib import contextmanager

    from vllm_omni.diffusion.models.magi2.pipeline import _UnifiedAuxiliary

    @contextmanager
    def agree(name):
        try:
            yield
        except torch.OutOfMemoryError as exc:
            raise RuntimeError(f"{name} failed") from exc

    monkeypatch.setattr(pipeline, "_agree_stage", agree)
    pipeline.video_decoder_name = "turbo"
    pipeline._distributed_video_decode = True
    decoder = torch.nn.Module()
    decoder.decode = Mock()
    pipeline.video_decoder = _UnifiedAuxiliary(decoder)
    pipeline.video_decoder.register_forward_pre_hook(Mock(side_effect=torch.OutOfMemoryError("load decoder")))
    with pytest.raises(RuntimeError, match="stage Turbo decoder failed"):
        Magi2VideoPipeline._decode_video(pipeline, torch.ones(48, 2, 4, 4))
    decoder.decode.assert_not_called()

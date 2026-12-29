# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import json
import weakref
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.diffusion.ar_diffusion.test_capability_runner import make_runner
from tests.diffusion.models.hy_nomas.test_pixelumm_parallel import make_decoder
from vllm_omni.config.resolver import resolve_omni_config
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.interaction.coordinator import InteractionCoordinator
from vllm_omni.diffusion.models.hy_nomas.attention import assemble_kv
from vllm_omni.diffusion.models.hy_nomas.configuration_hy_nomas import REQUIRED_FILES, HyNomasARConfig
from vllm_omni.diffusion.models.hy_nomas.interaction import (
    HyNomasCameraInteractionHandler,
    HyNomasPromptInteractionHandler,
)
from vllm_omni.diffusion.models.hy_nomas.pipeline_hy_nomas import HyNomasPipeline, validate_config
from vllm_omni.diffusion.models.hy_nomas.processing_hy_nomas import normalize_request, plan_chunks
from vllm_omni.diffusion.models.interface import supports_interaction_apply, supports_step_execution
from vllm_omni.diffusion.output_formatter import format_diffusion_outputs, normalize_diffusion_postprocess_output
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.input_batch import InputBatch
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.errors import OmniClientError
from vllm_omni.experimental.ar_diffusion.capability import SupportsARDiffusionPipeline
from vllm_omni.experimental.ar_diffusion.engine import AR_DIFFUSION_MODEL_RUNNER_CLS
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionControlInput, ARDiffusionTickRequest
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class DecoderStub:
    """A decoder dependency with a three-frame lookahead, not a PixelUMM quality test."""

    def __init__(self, hold_frames=3):
        self.hold_frames = hold_frames
        self.available_pixel_frames = 0
        self.pending = torch.empty((1, 3, 0, 32, 32))
        self.finished = False

    def push(self, latent, *, pixel_frames):
        assert not self.finished
        frames = latent[:, :1].repeat_interleave(4, 2)[:, :, :pixel_frames].expand(-1, 3, -1, 32, 32)
        self.pending = torch.cat((self.pending, frames), 2)
        self.available_pixel_frames += pixel_frames
        stable, self.pending = self.pending[:, :, : -self.hold_frames], self.pending[:, :, -self.hold_frames :]
        return stable

    def finish(self):
        assert not self.finished
        self.finished = True
        tail, self.pending = self.pending, self.pending[:, :, :0]
        return tail


class SchedulerStub:
    def __init__(self, steps):
        self.timesteps = torch.linspace(1000, 1, steps)

    def step(self, *, sample, model_output, **kwargs):
        return (sample.float() - model_output.float() / len(self.timesteps),)


class PipelineWithCPUComponents(HyNomasPipeline):
    """Learned components are substituted; the pipeline's generation and session methods are real."""

    target_dtype = torch.float32
    in_channels = 2
    s_ratio = 32
    patch_size = (1, 1, 1)
    num_double_blocks = 2
    heads_num = 2
    hidden_size = 8
    cache_noise_sigma = 0.206897

    def __init__(self):
        nn.Module.__init__(self)
        self.args = SimpleNamespace(text_len=8)
        self.transformer = SimpleNamespace(
            config=SimpleNamespace(out_channels=2),
            camera_injection_mode="extrinsics_attn",
            forward_with_cache=self.transformer_forward,
            clear_attention_cache=lambda: None,
        )
        self.vae = SimpleNamespace(
            temporal_window_latents=8,
            create_streaming_decode_session=lambda **kwargs: DecoderStub(),
            decode=self.decode,
        )
        self.text_encoder = SimpleNamespace()
        self.calls = []
        self.encoded = []
        self.camera_calls = []
        self.fail_clean = False
        self.device = torch.device("cpu")
        self.sp_size = 1
        self._sp_error_status = torch.empty(1, dtype=torch.int32)
        self.decoder_parallel_mode = "none"
        self._cpu_offload = False
        self._vae_offloaded = False

    def _encode_prompt(self, text, *args, **kwargs):
        self.encoded.append(text)
        length = 7 if text == "longer prompt" else 4
        return {"text_states": torch.ones(1, length, 2), "text_mask": torch.tensor([[1] * (length - 1) + [0]])}

    def _component_context(self, component):
        return nullcontext()

    def prepare_camera(self, transformer, config, camera, *, num_frames, **kwargs):
        self.camera_calls.append((camera, num_frames))
        return None if camera is None else torch.arange((num_frames - 1) // 4 + 1).reshape(1, -1, 1)

    def _new_scheduler(self, steps):
        return SchedulerStub(steps)

    def transformer_forward(self, **kwargs):
        hidden = kwargs["hidden_states"]
        start = kwargs["cache_valid_len"]
        image = hidden.shape[2] * hidden.shape[3] * hidden.shape[4]
        count = image + (kwargs["text_states"].shape[1] if kwargs["cache_txt"] else 0)
        history = None
        for layer in range(self.num_double_blocks):
            state = kwargs.get("kv_cache_state")
            cache = state if state is not None else kwargs["kv_cache_list"][layer]
            key = hidden.new_full(
                (1, image + kwargs["text_states"].shape[1], 2, 4), layer + kwargs["global_frame_counter"] + 1
            )
            full_key, _ = assemble_kv(
                cache,
                layer,
                key,
                -key,
                history=start,
                media_tokens=image,
                cache_text=kwargs["cache_txt"],
                update=kwargs["update_cache"],
            )
            if layer == 0:
                history = full_key[:, :start].clone()
            if kwargs["update_cache"]:
                mask = kwargs["cache_mask_list"][layer]
                mask[:, start : start + image] = True
                if kwargs["cache_txt"]:
                    mask[:, start + image :] = kwargs["text_mask"].bool()
                if self.fail_clean and layer == 0:
                    raise RuntimeError("injected clean-forward failure")
        self.calls.append(
            {
                "commit": kwargs["update_cache"],
                "position": kwargs["global_frame_counter"],
                "mask": kwargs["cache_mask_list"][0][:, :start].clone(),
                "mask_id": id(kwargs["cache_mask_list"][0]),
                "mask_list_id": id(kwargs["cache_mask_list"]),
                "text_length": kwargs["text_states"].shape[1],
                "timestep_dtype": kwargs["timestep"].dtype,
                "cache_txt": kwargs["cache_txt"],
                "history": history,
            }
        )
        return torch.ones_like(hidden) * 0.25, count if kwargs["update_cache"] else 0

    def _prepare_vae_decode_latents(self, latents):
        return latents

    def decode(self, latents):
        return SimpleNamespace(sample=latents[:, :1].repeat_interleave(4, 2).expand(-1, 3, -1, 32, 32))


@pytest.fixture
def pipeline(monkeypatch):
    pipeline = PipelineWithCPUComponents()
    monkeypatch.setattr("vllm_omni.diffusion.models.hy_nomas.pipeline_hy_nomas.prepare_camera", pipeline.prepare_camera)
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.hy_nomas.pipeline_hy_nomas.action_conditioning", lambda *args: (2, None, None)
    )
    pipeline.initialize_ar(
        {
            "ar_height": 32,
            "ar_width": 32,
            "ar_chunk_latent_frames": 3,
            "ar_max_latent_frames": 12,
            "ar_max_segments": 4,
            "ar_session_capacity": 2,
        }
    )
    return pipeline


@pytest.fixture
def runner(pipeline, monkeypatch):
    monkeypatch.setattr(
        "vllm_omni.experimental.ar_diffusion.runner.current_omni_platform", SimpleNamespace(synchronize=lambda: None)
    )
    return make_runner(pipeline)


@pytest.fixture
def recent_runner(pipeline, monkeypatch):
    pipeline.ar_config = replace(pipeline.ar_config, history_mode="recent", history_latent_frames=18)
    monkeypatch.setattr(
        "vllm_omni.experimental.ar_diffusion.runner.current_omni_platform", SimpleNamespace(synchronize=lambda: None)
    )
    return make_runner(pipeline)


def sampling(*, frames=9, seed=7, extra=None):
    return OmniDiffusionSamplingParams(
        num_frames=frames,
        height=32,
        width=32,
        seed=seed,
        num_inference_steps=4,
        guidance_scale=1,
        extra_args=extra or {},
    )


def batch(*, session="s", index=0, close=False, seed=7, prompt="forest", controls=(), request_id=None):
    tick = ARDiffusionTickRequest(
        session, request_id or f"request-{index}", index, (index,), prompt, controls, close_session=close
    )
    return DiffusionRequestBatch(
        requests=[
            OmniDiffusionRequest(
                prompt=prompt,
                sampling_params=sampling(seed=seed, extra=tick.to_extra_args()),
                request_id=tick.request_id,
            )
        ]
    )


def execute(runner, request, session="s"):
    with runner._bound_ar_session(session, description="test"):
        return runner.pipeline.forward(request)


def step_chunk(pipeline, state, cached=None):
    pipeline.prepare_next_chunk(state)
    inputs = InputBatch.make_batch([state], cached_batch=cached)
    for _ in range(state.chunk_num_steps):
        prediction = pipeline.denoise_step(inputs, states=[state])
        pipeline.step_scheduler(state, prediction)
    return pipeline.post_decode(state), inputs


def test_capabilities_and_real_kv_geometry(pipeline):
    assert supports_step_execution(pipeline)
    assert supports_interaction_apply(pipeline)
    assert isinstance(pipeline, SupportsARDiffusionPipeline)
    spec = pipeline.ar_diffusion_kv_cache_spec()
    assert (spec.num_layers, spec.num_kv_heads, spec.head_size) == (2, 2, 4)
    assert spec.segmented.max_retained_tokens == 12 + 4 * 8
    pipeline.sp_size = 2
    assert pipeline.ar_diffusion_kv_cache_spec().num_kv_heads == 1


@pytest.mark.parametrize(
    "name,value",
    [
        ("ar_height", 33),
        ("ar_width", False),
        ("ar_max_segments", 0),
        ("ar_session_capacity", 1.5),
        ("ar_chunk_latent_frames", 121),
        ("ar_history_mode", "uniform"),
        ("ar_history_latent_frames", 0),
        ("ar_max_total_latent_frames", False),
        ("ar_max_total_segments", -1),
    ],
)
def test_invalid_ar_capacity_fails_before_loading(name, value):
    with pytest.raises(ValueError):
        HyNomasARConfig.from_args({name: value})


def test_chunk_plan_preserves_all_pixels_and_segment_boundaries():
    request = normalize_request("first ||| second", sampling(frames=25, extra={"segment_frame_boundaries": [0, 8, 25]}))
    chunks = plan_chunks(request, 3)
    assert [(chunk.segment, chunk.start, chunk.end, chunk.pixel_frames) for chunk in chunks] == [
        (0, 0, 2, 8),
        (1, 2, 5, 12),
        (1, 5, 7, 5),
    ]
    assert sum(chunk.pixel_frames for chunk in chunks) == 25


@pytest.mark.parametrize(
    "latent_frames,lengths",
    [(17, [17]), (23, [23]), (24, [16, 8]), (31, [16, 15]), (33, [16, 17]), (39, [16, 23]), (40, [16, 16, 8])],
)
def test_chunk_plan_matches_reference_short_tail_merge(latent_frames, lengths):
    request = normalize_request("forest", sampling(frames=latent_frames * 4 - 3))
    chunks = plan_chunks(request, 16)
    assert [chunk.end - chunk.start for chunk in chunks] == lengths
    assert sum(chunk.pixel_frames for chunk in chunks) == request.num_frames


def test_short_tail_merge_preserves_prompt_boundaries():
    request = normalize_request("first|||second", sampling(frames=69, extra={"segment_frame_boundaries": [0, 68, 69]}))
    assert [(chunk.segment, chunk.start, chunk.end) for chunk in plan_chunks(request, 16)] == [(0, 0, 17), (1, 17, 18)]


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_invalid_chunk_size_fails_before_planning(size):
    with pytest.raises(ValueError, match="positive integer"):
        plan_chunks(normalize_request("forest", sampling()), size)


@pytest.mark.parametrize("mode", ["full", "recent"])
def test_merged_tail_is_in_pending_budget_and_executes(pipeline, monkeypatch, mode):
    pipeline.ar_config = replace(pipeline.ar_config, chunk_latent_frames=4, history_mode=mode)
    spec = pipeline.ar_diffusion_kv_cache_spec()
    assert pipeline.ar_config.max_chunk_latent_frames == 5
    assert spec.segmented.max_pending_tokens == 5 + 8
    assert spec.segmented.max_pending_segments == (5 if mode == "recent" else 1)
    monkeypatch.setattr(
        "vllm_omni.experimental.ar_diffusion.runner.current_omni_platform", SimpleNamespace(synchronize=lambda: None)
    )
    runner = make_runner(pipeline)
    request = DiffusionRequestBatch(
        requests=[OmniDiffusionRequest(prompt="forest", sampling_params=sampling(frames=33), request_id="merged")]
    )
    output = execute(runner, request)
    assert len(output.output["payload"]["video"]) == 33
    assert [call["position"] for call in pipeline.calls if call["commit"]] == [0, 4]
    runner.close_session("s")


def test_continuation_keeps_real_kv_noise_and_decoder_timeline(runner):
    first = execute(runner, batch())
    formatted = normalize_diffusion_postprocess_output(first.output)
    assert formatted.metadata["ar_diffusion"]["session_id"] == "s"
    session = runner.pipeline._ar_sessions["s"]
    noise = session.noise.clone()
    decoder = session.decoder
    history = runner._sessions["s"].segmented("cond")
    assert history.history_tokens == 7
    assert len(first.output["payload"]["video"]) == 6
    second = execute(runner, batch(index=1, close=True, prompt="longer prompt"))
    assert session.decoder is decoder and decoder.finished
    torch.testing.assert_close(session.noise, noise)
    assert (session.latent_frames, session.tick_index, session.emitted_frames) == (6, 2, 18)
    assert history.history_tokens == 17
    assert len(second.output["payload"]["video"]) == 12
    assert second.output["metadata"]["hy_nomas"]["frame_start"] == 6
    assert second.output["metadata"]["ar_diffusion"]["applied_event_ids"] == [1]
    assert runner.pipeline._ar_state is None
    calls = runner.pipeline.calls
    assert len(calls) == 10 and sum(call["commit"] for call in calls) == 2
    assert calls[5]["position"] == 3
    assert calls[5]["mask"].tolist() == [[True, True, True, True, True, False, False]]


def test_interleaved_sessions_restore_their_own_pages(runner):
    execute(runner, batch())
    execute(runner, batch(session="other", seed=19), "other")
    execute(runner, batch(index=1))
    assert runner.pipeline._ar_sessions["s"].latent_frames == 6
    assert runner.pipeline._ar_sessions["other"].latent_frames == 3
    torch.testing.assert_close(runner.pipeline.calls[-5]["history"], torch.ones(1, 7, 2, 4))


@pytest.mark.parametrize("bad", ["seed", "index", "shape", "capacity"])
def test_invalid_continuation_fails_closed(runner, bad):
    execute(runner, batch())
    request = batch(index=2 if bad == "index" else 1, seed=8 if bad == "seed" else 7)
    if bad == "shape":
        request.sampling_params.height = 64
    if bad == "capacity":
        runner.pipeline._ar_sessions["s"].latent_frames = 12
    with pytest.raises(OmniClientError):
        execute(runner, request)
    assert "s" not in runner._sessions and "s" not in runner.pipeline._ar_sessions
    assert runner.pipeline._ar_state is None


def test_clean_forward_failure_releases_kv_and_decoder(runner):
    free = runner.kv_cache.cache_manager.get_num_free_blocks()
    execute(runner, batch())
    runner.pipeline.fail_clean = True
    with pytest.raises(RuntimeError, match="injected clean-forward failure"):
        execute(runner, batch(index=1))
    assert runner.kv_cache.cache_manager.get_num_free_blocks() == free
    assert not runner._sessions and not runner.pipeline._ar_sessions


def test_reset_replays_the_initial_frames_and_close_reclaims_pages(runner):
    free = runner.kv_cache.cache_manager.get_num_free_blocks()
    expected = execute(runner, batch()).output["payload"]["video"]
    runner.reset_session("s")
    actual = execute(runner, batch()).output["payload"]["video"]
    np.testing.assert_array_equal(actual, expected)
    runner.close_session("s")
    assert runner.kv_cache.cache_manager.get_num_free_blocks() == free
    assert not runner.pipeline._ar_sessions


def test_live_chunks_flush_tail_and_update_prompt_without_trimming(runner):
    pipeline = runner.pipeline
    state = StepRequestState(request_id="live", sampling=sampling(frames=21), prompt="forest")
    with runner._bound_ar_session("live", description="test"):
        pipeline.prepare_encode(state)
        first, inputs = step_chunk(pipeline, state)
        assert not first.finished and len(first.output["payload"]["video"]) == 9
        assert inputs.prompt_embeds.shape[1] == 4
        handler = HyNomasPromptInteractionHandler()
        handler.enqueue(
            state, event_id="change", received_at=2, payload={"prompt": "longer prompt"}, transition_chunks=0
        )
        metadata = handler.apply_at_chunk_boundary(state, boundary_at=3)
        second, inputs = step_chunk(pipeline, state, inputs)
        assert metadata.completed_event_ids == ["change"]
        assert inputs.prompt_embeds.shape[1] == 7
        assert second.finished and len(second.output["payload"]["video"]) == 12
        assert second.output["metadata"]["hy_nomas"]["withheld_frames"] == 0
        assert pipeline.calls[-5]["text_length"] == 7


def test_unchanged_prompt_is_cached_once_and_camera_is_sliced(runner):
    pipeline = runner.pipeline
    state = StepRequestState(
        request_id="live", sampling=sampling(frames=21, extra={"camera_trajectory": "pan_left"}), prompt="forest"
    )
    with runner._bound_ar_session("live", description="test"):
        pipeline.prepare_encode(state)
        step_chunk(pipeline, state)
        step_chunk(pipeline, state)
        assert pipeline.encoded == ["forest"]
        assert pipeline.camera_calls == [("pan_left", 21)]
        assert not pipeline.calls[-5]["cache_txt"]
        assert state.extra["hy_nomas_camera"].flatten().tolist() == [3, 4, 5]


def test_camera_tick_and_live_updates(runner):
    control = ARDiffusionControlInput("camera", "hy_nomas.camera.v1", {"camera_trajectory": "pan_left"})
    execute(runner, batch(controls=(control,)))
    assert runner.pipeline.camera_calls == [("pan_left", 9)]
    state = StepRequestState(request_id="live", sampling=sampling(), prompt="forest")
    handler = HyNomasCameraInteractionHandler()
    for event_id, timestamp, camera in [("old", 1, "pan_left"), ("new", 2, None)]:
        handler.enqueue(
            state, event_id=event_id, received_at=timestamp, payload={"camera_trajectory": camera}, transition_chunks=0
        )
    assert handler.apply_at_chunk_boundary(state, boundary_at=1.5) is None
    metadata = handler.apply_at_chunk_boundary(state, boundary_at=3)
    assert metadata.coalesced_event_ids == ["old"]
    assert metadata.completed_event_ids == ["new"]
    assert state.extra["hy_nomas_camera_override"] is None


def test_invalid_composite_interaction_does_not_queue_prompt():
    state = StepRequestState(request_id="live", sampling=sampling(), prompt="forest")
    coordinator = InteractionCoordinator(
        {"prompt": HyNomasPromptInteractionHandler(), "camera": HyNomasCameraInteractionHandler()}
    )
    with pytest.raises(ValueError, match="camera_trajectory"):
        coordinator.enqueue_parts(
            state,
            parts=[("prompt", {"prompt": "changed"}), ("camera", {"invalid": 1})],
            event_id="bad",
            received_at=1,
            transition_chunks=0,
        )
    assert not state.interaction_sessions


def test_independent_request_reuses_default_session_without_old_state(runner):
    request = DiffusionRequestBatch(
        requests=[
            OmniDiffusionRequest(
                request_id="ordinary",
                prompt="forest",
                sampling_params=sampling(),
            )
        ]
    )
    first = execute(runner, request, "default")
    second = execute(runner, request, "default")
    np.testing.assert_array_equal(first.output["payload"]["video"], second.output["payload"]["video"])
    assert runner.pipeline._ar_sessions["default"].latent_frames == 3


def test_aggregated_ar_request_reports_the_first_visible_frame(runner):
    request = DiffusionRequestBatch(
        requests=[OmniDiffusionRequest(request_id="ordinary", prompt="forest", sampling_params=sampling(frames=21))]
    )
    output = execute(runner, request, "default")
    assert len(output.output["payload"]["video"]) == 21
    assert output.output["metadata"]["hy_nomas"]["frame_start"] == 0
    assert output.output["metadata"]["stream"]["frame_start"] == 0


def test_cancel_releases_step_session_without_another_execution_wave(runner):
    free = runner.kv_cache.cache_manager.get_num_free_blocks()
    execute(runner, batch(session="live"), "live")
    runner.release_step_requests(["live"])
    assert not runner.pipeline._ar_sessions and not runner._sessions
    assert runner.kv_cache.cache_manager.get_num_free_blocks() == free


def test_incomplete_chunk_cannot_commit(runner):
    state = StepRequestState(request_id="live", sampling=sampling(), prompt="forest")
    with runner._bound_ar_session("live", description="test"):
        runner.pipeline.prepare_encode(state)
        runner.pipeline.prepare_next_chunk(state)
        with pytest.raises(RuntimeError, match="complete every denoising step"):
            runner.pipeline.post_decode(state)
        assert runner._sessions["live"].segmented("cond").history_tokens == 0


def test_empty_decoder_chunk_preserves_tick_metadata(runner):
    runner.pipeline.vae.create_streaming_decode_session = lambda **kwargs: DecoderStub(hold_frames=100)
    request = batch()
    output = execute(runner, request)
    [formatted] = format_diffusion_outputs(
        request=request.requests[0],
        od_config=OmniDiffusionConfig(model_class_name="HyNomasPipeline"),
        diffusion_output=output,
        output_data=output.output,
        postprocess_output=normalize_diffusion_postprocess_output(output.output),
    )
    assert len(formatted.images) == 1
    assert formatted.images[0].shape == (0, 32, 32, 3)
    assert formatted.multimodal_output["metadata"]["ar_diffusion"]["chunk_index"] == 0
    stream = formatted.multimodal_output["metadata"]["stream"]
    assert stream["frame_start"] == 0 and stream["generated_raw_frames"] == 12
    assert stream["generated_frames"] == stream["withheld_frames"] == 9
    assert len(execute(runner, batch(index=1, close=True)).output["payload"]["video"]) == 18


def test_hy_nomas_validates_the_effective_runner_for_step_execution():
    config = OmniDiffusionConfig(
        distributed_executor_backend="mp",
        step_execution=True,
        streaming_output=True,
        dtype=torch.bfloat16,
        diffusion_model_runner_cls=AR_DIFFUSION_MODEL_RUNNER_CLS,
    )
    validate_config(config)
    config.engine_backend = "vllm_omni.experimental.ar_diffusion.engine.ARDiffusionEngine"
    config.diffusion_model_runner_cls = "vllm_omni.diffusion.worker.diffusion_model_runner.DiffusionModelRunner"
    with pytest.raises(ValueError, match="requires ARDiffusionModelRunner"):
        validate_config(config)


@pytest.mark.parametrize(
    ("decoder_mode", "sp_size"), [(None, 2), ("window", 2), ("window", 4), ("window", 8), ("window", 16)]
)
def test_public_deploy_resolution_preserves_ar_configuration(tmp_path, decoder_mode, sp_size):
    for relative in REQUIRED_FILES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"_class_name": "HyNomasModularPipeline"}) if relative == "modular_model_index.json" else "{}"
        )
    deployment = Path(__file__).resolve().parents[4] / "vllm_omni/deploy/hy_nomas_ar.yaml"
    resolution = resolve_omni_config(
        str(tmp_path),
        trust_remote_code=None,
        deploy_config_path=str(deployment),
        cli_overrides=(
            {}
            if decoder_mode is None
            else {"ulysses_degree": sp_size, "custom_pipeline_args": {"decoder_parallel_mode": decoder_mode}}
        ),
        stage_overrides=None
        if decoder_mode is None
        else {"0": {"devices": ",".join(str(rank) for rank in range(sp_size))}},
        strategy_config_path=None,
    )
    [stage] = resolution.stage_configs
    assert stage.diffusion_config.engine_backend == "default"
    assert stage.diffusion_config.diffusion_model_runner_cls == AR_DIFFUSION_MODEL_RUNNER_CLS
    assert stage.diffusion_config.step_execution and stage.diffusion_config.streaming_output
    assert stage.parallel_config.ulysses_degree == sp_size
    assert stage.parallel_config.sequence_parallel_size == sp_size
    if decoder_mode is not None:
        assert stage.runtime_config.devices == ",".join(str(rank) for rank in range(sp_size))
        assert stage.diffusion_config.custom_pipeline_args["decoder_parallel_mode"] == decoder_mode
    assert stage.diffusion_config.custom_pipeline_args["ar_max_latent_frames"] == 120


@pytest.mark.parametrize("sp_size", [1, 2, 4, 8, 16])
def test_offline_deploy_selects_isolated_executor(tmp_path, sp_size):
    for relative in REQUIRED_FILES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"_class_name": "HyNomasModularPipeline"}) if relative == "modular_model_index.json" else "{}"
        )
    deployment = Path(__file__).resolve().parents[4] / "vllm_omni/deploy/hy_nomas.yaml"
    resolution = resolve_omni_config(
        str(tmp_path),
        trust_remote_code=None,
        deploy_config_path=str(deployment),
        cli_overrides=(
            {}
            if sp_size == 1
            else {"ulysses_degree": sp_size, "custom_pipeline_args": {"decoder_parallel_mode": "window"}}
        ),
        stage_overrides=None if sp_size == 1 else {"0": {"devices": ",".join(str(rank) for rank in range(sp_size))}},
        strategy_config_path=None,
    )
    [stage] = resolution.stage_configs
    assert stage.diffusion_config.distributed_executor_backend == "mp"
    assert stage.model_config.enforce_eager
    assert not stage.diffusion_config.step_execution
    assert stage.parallel_config.ulysses_degree == sp_size
    if sp_size > 1:
        assert stage.runtime_config.devices == ",".join(str(rank) for rank in range(sp_size))
        assert stage.diffusion_config.custom_pipeline_args["decoder_parallel_mode"] == "window"


@pytest.mark.parametrize("local_failure", [False, True])
def test_decode_failure_is_propagated_to_every_sp_rank(runner, monkeypatch, local_failure):
    flags = []

    def reduce_status(value):
        flags.append(value.item())
        return value if len(flags) < 3 else torch.ones_like(value)

    def fail_decode(*args, **kwargs):
        raise RuntimeError("injected decode failure")

    monkeypatch.setattr(
        "vllm_omni.diffusion.models.hy_nomas.pipeline_hy_nomas.get_sp_group",
        lambda: SimpleNamespace(all_reduce=reduce_status),
    )
    state = StepRequestState(request_id="live", sampling=sampling(), prompt="forest")
    free = runner.kv_cache.cache_manager.get_num_free_blocks()
    match = "injected decode failure" if local_failure else "another SP rank"
    with pytest.raises(RuntimeError, match=match), runner._bound_ar_session("live", description="test"):
        pipeline = runner.pipeline
        pipeline.prepare_encode(state)
        pipeline.prepare_next_chunk(state)
        for _ in range(state.chunk_num_steps):
            pipeline.step_scheduler(state, pipeline.denoise_step(None, states=[state]))
        if local_failure:
            monkeypatch.setattr(pipeline._session().decoder, "push", fail_decode)
        pipeline.sp_size = 2
        pipeline.post_decode(state)
    assert flags == [0, 0, int(local_failure)]
    assert not runner._sessions and not runner.pipeline._ar_sessions
    assert runner.kv_cache.cache_manager.get_num_free_blocks() == free


def test_cache_commit_timestep_keeps_reference_precision(runner):
    with set_default_torch_dtype(torch.bfloat16):
        execute(runner, batch())
    assert runner.pipeline.calls[-1]["commit"]
    assert runner.pipeline.calls[-1]["timestep_dtype"] == torch.float32


def test_recent_crosses_legacy_limits_with_bounded_exact_history(recent_runner):
    runner = recent_runner
    free = runner.kv_cache.cache_manager.get_num_free_blocks()
    positions = []
    for index in range(45):
        output = execute(runner, batch(index=index, close=index == 44))
        metadata = output.output["metadata"]["hy_nomas"]
        session = runner.pipeline._ar_sessions["s"]
        cache = runner._sessions["s"].segmented("cond")
        assert metadata["sampling_version"] == "incremental_v1"
        assert metadata["latent_position"] == (index + 1) * 3
        assert session.segments == index + 1
        assert cache.history_tokens == session.history_mask.shape[1] <= 18
        assert len(session.history_frames) <= 18
        assert cache.handles == tuple(frame.handle for frame in session.history_frames)
        assert session.noise.numel() == 0
        positions.append(runner.pipeline.calls[-1]["position"])
        # A frame carrying text is indivisible; evict it together when the
        # budget cannot keep any video from that record.
        if index >= 2:
            assert [frame.position for frame in session.history_frames] == list(range((index - 1) * 3, (index + 1) * 3))
            assert cache.history_tokens == 14
            assert session.action_tails == [(index, 5, 7), (index + 1, 12, 14)]
    assert positions == list(range(0, 135, 3))
    assert metadata["withheld_frames"] == 0 and session.emitted_frames == 405
    runner.close_session("s")
    assert runner.kv_cache.cache_manager.get_num_free_blocks() == free
    assert not runner._sessions and not runner.pipeline._ar_sessions


def test_recent_recaches_current_text_after_its_history_is_evicted(recent_runner):
    pipeline = recent_runner.pipeline
    state = StepRequestState(request_id="live", sampling=sampling(frames=105), prompt="forest")
    cached = None
    cached_text = []
    with recent_runner._bound_ar_session("live", description="test"):
        pipeline.prepare_encode(state)
        while not state.request_denoise_completed:
            output, cached = step_chunk(pipeline, state, cached)
            cached_text.append(pipeline.calls[-5]["cache_txt"])
        assert cached_text == [True, False, False, False, False, False, True, False, False]
        assert pipeline.encoded == ["forest"]
        assert pipeline._session().segments == 1 and pipeline._session().emitted_frames == 105
        assert output.output["metadata"]["hy_nomas"]["withheld_frames"] == 0


def test_recent_noise_is_independent_of_storage_budget_and_sessions(recent_runner):
    runner = recent_runner
    first = execute(runner, batch()).output["payload"]["video"]
    session = runner.pipeline._ar_sessions["s"]
    noise_state = session.noise_generator.get_state().clone()
    commit_state = session.generator.get_state().clone()
    execute(runner, batch(session="other", seed=19), "other")
    second = execute(runner, batch(index=1, close=True)).output["payload"]["video"]
    runner.reset_session("s")
    runner.pipeline.ar_config = replace(runner.pipeline.ar_config, history_latent_frames=9)
    replay = execute(runner, batch()).output["payload"]["video"]
    np.testing.assert_array_equal(replay, first)
    torch.testing.assert_close(runner.pipeline._ar_sessions["s"].noise_generator.get_state(), noise_state)
    torch.testing.assert_close(runner.pipeline._ar_sessions["s"].generator.get_state(), commit_state)
    np.testing.assert_array_equal(execute(runner, batch(index=1, close=True)).output["payload"]["video"], second)


@pytest.fixture
def undo_runner(pipeline, monkeypatch):
    pipeline.target_dtype = torch.bfloat16
    pipeline.vae = make_decoder().to(dtype=torch.bfloat16)
    pipeline.ar_config = replace(
        pipeline.ar_config,
        history_mode="recent",
        history_latent_frames=18,
        history_archive_max_bytes=1 << 20,
        enable_undo=True,
    )
    monkeypatch.setattr(
        "vllm_omni.experimental.ar_diffusion.runner.current_omni_platform", SimpleNamespace(synchronize=lambda: None)
    )
    runner = make_runner(pipeline, preallocate=False)
    runner.od_config.dtype = torch.bfloat16
    runner._preallocate_kv_cache(available_bytes=1 << 28)
    return runner


def _published_undo_state(runner):
    session = runner.pipeline._ar_sessions["s"]
    cache = runner._sessions["s"].segmented("cond")
    cache.prepare_layer_views(1, 0)
    current = torch.zeros(1, cache.cache.num_kv_heads, cache.cache.head_size, dtype=cache.cache.dtype)
    layers = []
    for layer in range(runner.pipeline.num_double_blocks):
        key, value = cache.assemble(layer, current[:0], current[:0], current, current)
        layers.append((key[: cache.history_tokens].clone(), value[: cache.history_tokens].clone()))
    decoder = session.decoder
    archive = session.history_archive
    return {
        "layers": layers,
        "positions": [frame.position for frame in session.history_frames],
        "mask": session.history_mask.clone(),
        "action_tails": list(session.action_tails),
        "rng": (session.generator.get_state().clone(), session.noise_generator.get_state().clone()),
        "timeline": (session.tick_index, session.segments, session.latent_frames, session.emitted_frames),
        "decoder": (decoder.available_latent_frames, decoder.available_pixel_frames, decoder.withheld_pixel_frames),
        "archive": (archive.frames, archive.payload_bytes, [record.frame_start for record in archive.records]),
    }


def test_undo_restores_evicted_rows_and_replays_the_same_pixels(undo_runner, monkeypatch):
    runner = undo_runner
    free = runner.kv_cache.cache_manager.get_num_free_blocks()
    camera = ARDiffusionControlInput("camera", "hy_nomas.camera.v1", {"camera_trajectory": "pan_left"})
    noise = []
    prepare = runner.pipeline.prepare_next_chunk

    def record_noise(state):
        prepare(state)
        noise.append(state.latents.clone())

    monkeypatch.setattr(runner.pipeline, "prepare_next_chunk", record_noise)

    def generate(index, *, session="s", replay=False):
        tick = batch(
            session=session,
            index=index,
            close=index == 3,
            prompt="longer prompt" if index == 2 else "forest",
            controls=(camera,) if index == 2 else (),
            request_id=f"{session}-{index}-{'replay' if replay else 'initial'}",
        )
        return execute(runner, tick, session).output

    prefix = [generate(index)["payload"]["video"] for index in (0, 1)]
    before = _published_undo_state(runner)
    original = generate(2)
    after = _published_undo_state(runner)
    assert set(before["positions"]) - set(after["positions"])
    assert original["metadata"]["hy_nomas"]["frame_start"] == sum(map(len, prefix))
    assert len(original["payload"]["video"]) > 0

    assert runner.undo_last_segment("s", 1) is None
    torch.testing.assert_close(_published_undo_state(runner), after, rtol=0, atol=0)
    assert runner.undo_last_segment("s", 2) == sum(map(len, prefix))
    torch.testing.assert_close(_published_undo_state(runner), before, rtol=0, atol=0)
    assert runner.undo_last_segment("s", 1) is None

    replay = generate(2, replay=True)
    torch.testing.assert_close(noise[3], noise[2], rtol=0, atol=0)
    np.testing.assert_array_equal(replay["payload"]["video"], original["payload"]["video"])
    assert replay["metadata"]["hy_nomas"] == original["metadata"]["hy_nomas"]
    torch.testing.assert_close(_published_undo_state(runner), after, rtol=0, atol=0)
    actual = np.concatenate([*prefix, replay["payload"]["video"], generate(3)["payload"]["video"]])
    expected = np.concatenate([generate(index, session="reference")["payload"]["video"] for index in range(4)])
    assert len(actual) == len(expected) == 36
    np.testing.assert_array_equal(actual, expected)
    runner.close_session("s")
    runner.close_session("reference")
    assert runner.kv_cache.cache_manager.get_num_free_blocks() == free


def test_undo_failed_second_layer_preserves_current_history_and_can_retry(undo_runner, monkeypatch):
    runner = undo_runner
    for index in range(3):
        execute(runner, batch(index=index))
    cache = runner._sessions["s"].segmented("cond")
    original = _published_undo_state(runner)
    handles = cache.handles
    free = runner.kv_cache.cache_manager.get_num_free_blocks()
    validate_layer = cache._validate_layer
    attempted = []

    def fail_second_layer(layer):
        attempted.append(layer)
        if layer == 1:
            raise RuntimeError("injected restore failure on second layer")
        validate_layer(layer)

    with monkeypatch.context() as patch:
        patch.setattr(cache, "_validate_layer", fail_second_layer)
        assert runner.undo_last_segment("s", 2) is None
    assert attempted == [0, 1]
    assert cache.handles == handles and not cache.commit_active
    assert runner.kv_cache.cache_manager.get_num_free_blocks() == free
    torch.testing.assert_close(_published_undo_state(runner), original, rtol=0, atol=0)
    assert runner.undo_last_segment("s", 2) is not None
    runner.close_session("s")


def test_scheduled_undo_restores_archived_rows_into_granted_pages(undo_runner):
    from tests.diffusion.ar_diffusion.test_scheduler_reservation import _assert_released, _engine
    from vllm_omni.diffusion.sched.interface import CachedRequestData, DiffusionSchedulerOutput, NewRequestData
    from vllm_omni.diffusion.worker.utils import RunnerOutput

    runner = undo_runner
    engine = _engine(runner, step=False, explicit=True)
    allocation = engine.scheduler.kv_cache_manager

    def generate(index):
        tick = batch(index=index)
        (req,) = tick.requests
        new = NewRequestData(req.request_id, req)
        output = DiffusionSchedulerOutput(index, [new], CachedRequestData.make_empty(), set(), 1, 0)
        allocation.schedule(output)
        metadata = output.kv_metadata.for_rank(0)
        with runner.bind_diffusion_kv_metadata(metadata, [req]):
            video = execute(runner, tick).output["payload"]["video"]
        allocation.update(output, RunnerOutput(req.request_id, kv_commits=(runner.kv_commits(metadata),)))
        return video

    generate(0)
    generate(1)
    expected = generate(2)
    before = allocation._histories[0]["s"]
    method = "undo_last_ar_diffusion_segment"
    assert engine._execute_rpc(method, None, ("s", 1), {}, None) == [{"frame_start": None}]
    assert allocation._histories[0]["s"] == before
    _assert_released(engine.scheduler)
    (result,) = engine._execute_rpc(method, None, ("s", 2), {}, None)
    assert result["frame_start"] is not None and "kv_commit" not in result
    assert set(allocation._histories[0]["s"]) - set(before)
    assert allocation._histories[0]["s"] == runner.retained_kv("s")
    _assert_released(engine.scheduler)
    np.testing.assert_array_equal(generate(2), expected)
    engine.scheduler.close()


def test_default_recent_undo_is_non_destructive(recent_runner):
    runner = recent_runner
    assert runner.undo_last_segment("absent", 0) is None
    assert not runner._sessions and not runner.pipeline._ar_sessions
    execute(runner, batch())
    assert runner.undo_last_segment("s", 0) is None
    continued = execute(runner, batch(index=1, close=True)).output
    assert continued["metadata"]["hy_nomas"]["latent_position"] == 6
    runner.close_session("s")


@pytest.mark.parametrize("limit", ["max_total_latent_frames", "max_total_segments"])
def test_recent_total_limits_fail_closed_and_allow_fresh_generation(recent_runner, limit):
    runner = recent_runner
    runner.pipeline.ar_config = replace(runner.pipeline.ar_config, **{limit: 3 if limit.endswith("frames") else 1})
    free = runner.kv_cache.cache_manager.get_num_free_blocks()
    expected = execute(runner, batch()).output["payload"]["video"]
    with pytest.raises(OmniClientError, match="total.*limit"):
        execute(runner, batch(index=1))
    assert not runner._sessions and not runner.pipeline._ar_sessions
    assert runner.kv_cache.cache_manager.get_num_free_blocks() == free
    np.testing.assert_array_equal(execute(runner, batch()).output["payload"]["video"], expected)
    runner.close_session("s")


@pytest.mark.parametrize("phase", ["allocation", "stage", "archive", "peer_stage"])
def test_recent_failed_commit_preserves_published_history(recent_runner, monkeypatch, phase):
    runner = recent_runner
    runner.pipeline.ar_config = replace(runner.pipeline.ar_config, history_archive_max_bytes=1 << 20)
    execute(runner, batch())
    archive = runner.pipeline._ar_sessions["s"].history_archive
    records = archive.records
    archive_bytes = archive.payload_bytes
    cache = runner._sessions["s"].segmented("cond")
    handles = cache.handles
    masks = runner.pipeline._ar_sessions["s"].history_mask.clone()
    free = runner.kv_cache.cache_manager.get_num_free_blocks()

    def fail(*args, **kwargs):
        raise RuntimeError("injected commit failure")

    if phase == "allocation":
        monkeypatch.setattr(cache, "begin_commit", fail)
    elif phase == "archive":
        monkeypatch.setattr(archive, "stage", fail)
    elif phase == "stage":
        original = cache.stage

        def stage(layer):
            if layer == 1:
                fail()
            original(layer)

        monkeypatch.setattr(cache, "stage", stage)
    else:
        monkeypatch.setattr(
            "vllm_omni.diffusion.models.hy_nomas.pipeline_hy_nomas.get_sp_group",
            lambda: SimpleNamespace(all_reduce=lambda value: torch.ones_like(value)),
        )
        original = runner.pipeline._check_sp_error

        def peer_error(error, operation):
            if operation == "KV staging":
                runner.pipeline.sp_size = 2
            original(error, operation)

        monkeypatch.setattr(runner.pipeline, "_check_sp_error", peer_error)
    with runner._bound_ar_session("s", description="test"):
        with pytest.raises(RuntimeError, match="commit failure|another SP rank"):
            runner.pipeline.forward(batch(index=1))
        assert cache.handles == handles and not cache.commit_active
        assert archive.records is records and archive.payload_bytes == archive_bytes
        with pytest.raises(RuntimeError, match="no pending"):
            archive.publish()
        torch.testing.assert_close(runner.pipeline._ar_sessions["s"].history_mask, masks)
        assert runner.kv_cache.cache_manager.get_num_free_blocks() == free
    runner.close_session("s")


def test_recent_archive_preserves_evicted_rows_and_generation(recent_runner):
    runner = recent_runner
    reference = [execute(runner, batch(index=index)).output["payload"]["video"] for index in range(4)]
    assert runner.pipeline._ar_sessions["s"].history_archive is None
    runner.reset_session("s")
    runner.pipeline.ar_config = replace(runner.pipeline.ar_config, history_archive_max_bytes=1 << 20)
    for index, expected in enumerate(reference):
        output = execute(runner, batch(index=index))
        np.testing.assert_array_equal(output.output["payload"]["video"], expected)
    session = runner.pipeline._ar_sessions["s"]
    archive = session.history_archive
    assert [record.frame_start for record in archive.records] == [0, 3, 6, 9]
    assert session.history_frames[0].position > archive.records[0].frame_start
    for index, record in enumerate(archive.records):
        assert record.mask.tolist() == [[True] * 6 + [False]]
        assert record.frame_rows(index * 3 + 2) == slice(2, 3)
        assert (record.segment, record.text_tokens, record.action_start) == (index + 1, 4, 2)
        for layer, (key, value) in enumerate(record.layers):
            assert key.device.type == value.device.type == "cpu"
            torch.testing.assert_close(key, torch.full((7, 2, 4), index * 3 + layer + 1.0))
            torch.testing.assert_close(value, -key)
    assert archive.payload_bytes == 4 * (7 * 2 * 4 * 4 * 2 * 2 + 7)
    assert output.output["metadata"]["hy_nomas"]["archive_latent_frames"] == 12
    assert output.output["metadata"]["hy_nomas"]["archive_payload_bytes"] == archive.payload_bytes
    runner.close_session("s")
    assert archive.records == () and archive.payload_bytes == 0


def test_archive_excludes_transient_conditioning_and_isolates_sessions(recent_runner):
    runner = recent_runner
    runner.pipeline.ar_config = replace(runner.pipeline.ar_config, history_archive_max_bytes=1 << 20)
    state = StepRequestState(request_id="live", sampling=sampling(frames=21), prompt="forest")
    with runner._bound_ar_session("live", description="test"):
        runner.pipeline.prepare_encode(state)
        step_chunk(runner.pipeline, state)
        step_chunk(runner.pipeline, state)
        archive = runner.pipeline._session().history_archive
        assert [record.text_tokens for record in archive.records] == [4, 0]
        assert [record.layers[0][0].shape[0] for record in archive.records] == [7, 3]
        assert archive.records[1].mask.tolist() == [[True, True, True]]
    execute(runner, batch(session="other", seed=19), "other")
    other = runner.pipeline._ar_sessions["other"].history_archive
    assert other is not archive and other.frames == 3 and archive.frames == 6
    runner.reset_session("live")
    assert archive.records == () and other.frames == 3
    runner.release_step_requests(["other"])
    assert other.records == () and not runner.pipeline._ar_sessions


@pytest.mark.parametrize("limit", ["history_archive_max_bytes", "history_archive_max_frames"])
def test_archive_limit_reclaims_session_and_allows_fresh_generation(recent_runner, limit):
    runner = recent_runner
    runner.pipeline.ar_config = replace(
        runner.pipeline.ar_config,
        history_archive_max_bytes=903 if limit.endswith("bytes") else 1 << 20,
        history_archive_max_frames=3 if limit.endswith("frames") else 4096,
    )
    free = runner.kv_cache.cache_manager.get_num_free_blocks()
    expected = execute(runner, batch()).output["payload"]["video"]
    archive = runner.pipeline._ar_sessions["s"].history_archive
    with pytest.raises(OmniClientError, match="archive quota"):
        execute(runner, batch(index=1))
    assert archive.records == () and archive.payload_bytes == 0
    assert not runner._sessions and not runner.pipeline._ar_sessions
    assert runner.kv_cache.cache_manager.get_num_free_blocks() == free
    np.testing.assert_array_equal(execute(runner, batch()).output["payload"]["video"], expected)
    runner.close_session("s")


@pytest.mark.parametrize("limit", ["history_archive_max_bytes", "history_archive_max_frames"])
def test_archive_client_error_response_reclaims_runner_session(recent_runner, monkeypatch, limit):
    from vllm_omni.diffusion.data import DiffusionOutput
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

    runner = recent_runner
    runner.pipeline.ar_config = replace(
        runner.pipeline.ar_config,
        history_archive_max_bytes=903 if limit.endswith("bytes") else 1 << 20,
        history_archive_max_frames=3 if limit.endswith("frames") else 4096,
    )

    def serialized_forward(self, req, **kwargs):
        # The base runner converts client exceptions before the AR wrapper sees them.
        try:
            return self.pipeline.forward(DiffusionRequestBatch([req]))
        except OmniClientError as exc:
            return DiffusionOutput.from_exception(exc)

    monkeypatch.setattr(DiffusionModelRunner, "execute_model", serialized_forward)
    free = runner.kv_cache.cache_manager.get_num_free_blocks()
    expected = runner.execute_model(batch().requests[0]).output["payload"]["video"]
    archive = runner.pipeline._ar_sessions["s"].history_archive
    error = runner.execute_model(batch(index=1).requests[0])
    assert "archive quota" in error.error
    assert error.error_status_code == 400
    assert archive.records == () and archive.payload_bytes == 0
    assert not runner._sessions and not runner.pipeline._ar_sessions
    assert runner.kv_cache.cache_manager.get_num_free_blocks() == free
    actual = runner.execute_model(batch().requests[0]).output["payload"]["video"]
    np.testing.assert_array_equal(actual, expected)
    runner.close_session("s")


def test_worker_cancellation_reclaims_committed_and_pending_archive_tensors(recent_runner):
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    runner = recent_runner
    runner.pipeline.ar_config = replace(runner.pipeline.ar_config, history_archive_max_bytes=1 << 20)
    worker = object.__new__(DiffusionWorker)
    worker.model_runner = runner
    worker._step_lora_state = {}
    free = runner.kv_cache.cache_manager.get_num_free_blocks()

    def stage_pending_and_observe(archive):
        record = archive.records[-1]
        archive.stage(
            record.layers,
            record.mask,
            frame_start=archive.frames,
            frame_count=record.frame_count,
            tokens_per_frame=record.tokens_per_frame,
            segment=record.segment + 1,
            text_tokens=record.text_tokens,
            action_start=record.action_start,
        )
        return [
            weakref.ref(tensor)
            for chunk in archive._pending
            for tensor in (chunk.mask, *(tensor for pair in chunk.layers for tensor in pair))
        ]

    expected = None
    for _ in range(3):
        video = execute(runner, batch()).output["payload"]["video"]
        if expected is None:
            expected = video.copy()
        np.testing.assert_array_equal(video, expected)
        archive = runner.pipeline._ar_sessions["s"].history_archive
        refs = stage_pending_and_observe(archive)
        # The last held request may never see another scheduling wave.
        worker.release_step_requests(["s"])
        worker.release_step_requests(["s"])
        gc.collect()
        assert all(ref() is None for ref in refs)
        assert archive.records == () and archive.frames == archive.payload_bytes == 0
        with pytest.raises(RuntimeError, match="no pending"):
            archive.publish()
        assert not runner._sessions and not runner.pipeline._ar_sessions
        assert runner.kv_cache.cache_manager.get_num_free_blocks() == free


def test_chunk_reuses_mask_across_denoise_steps_and_clears_after_commit(runner):
    pipeline = runner.pipeline
    state = StepRequestState(request_id="live", sampling=sampling(frames=21), prompt="forest")
    with runner._bound_ar_session("live", description="test"):
        pipeline.prepare_encode(state)
        pipeline.prepare_next_chunk(state)
        assert state.extra["hy_nomas_chunk_masks"] is None
        inputs = InputBatch.make_batch([state], cached_batch=None)
        for _ in range(state.chunk_num_steps):
            prediction = pipeline.denoise_step(inputs, states=[state])
            cm = state.extra.get("hy_nomas_chunk_masks")
            assert cm is not None and cm[0] is not None and cm[1] == [cm[0]] * pipeline.num_double_blocks
            pipeline.step_scheduler(state, prediction)
        pipeline.post_decode(state)
        assert state.extra["hy_nomas_chunk_masks"] is None
        chunk0_calls = pipeline.calls[: state.chunk_num_steps + 1]
        assert len({call["mask_id"] for call in chunk0_calls}) == 1
        assert len({call["mask_list_id"] for call in chunk0_calls}) == 1
        step_chunk(pipeline, state, inputs)
        chunk1_calls = pipeline.calls[state.chunk_num_steps + 1 :]
        assert len({call["mask_id"] for call in chunk1_calls}) == 1
        assert len({call["mask_list_id"] for call in chunk1_calls}) == 1
    runner.close_session("live")


def test_inference_mode_boundary_preserves_versioned_masks_and_plan_cache(runner):
    from tests.diffusion.models.hy_nomas.test_native_runtime import _small_transformer

    pipeline, probe, plan_ids = runner.pipeline, _small_transformer(num_layers=runner.pipeline.num_double_blocks), []
    orig_fwd, orig_res, calls = pipeline.transformer_forward, probe.attention.resolve_masks, [0]
    probe.attention.resolve_masks = lambda *a, **kw: (calls.__setitem__(0, calls[0] + 1), orig_res(*a, **kw))[1]

    def wrapped_forward(**kw):
        vl, tm, cms, hs = kw["cache_valid_len"], kw["text_mask"], kw["cache_mask_list"], kw["hidden_states"]
        assert not tm.is_inference() and all(not m.is_inference() for m in cms)
        if vl > 0:
            shape = (hs.shape[0], hs.shape[2], hs.shape[3], hs.shape[4])
            img = hs.reshape(hs.shape[0], -1, hs.shape[1])
            act = (kw["intra_seg_txt_offsets"], kw["intra_seg_vid_windows"])
            probe._last = (shape, img, tm, cms, vl, kw["update_cache"], kw["cache_txt"], act)
            plan_ids.append(id(probe._resolve_step_attention_plan(*probe._last)[0][0]))
        return orig_fwd(**{**kw, "cache_mask_list": [m.clone() for m in cms]})

    pipeline.transformer.forward_with_cache = wrapped_forward
    with torch.inference_mode():
        assert execute(runner, batch(index=0)).error is None and execute(runner, batch(index=1)).error is None
        assert not pipeline._ar_sessions["s"].history_mask.is_inference()
        assert len(plan_ids) == 5 and len(set(plan_ids)) == 1 and calls[0] == 1
        probe._last[3][0][0, 0] = not probe._last[3][0][0, 0]
        probe._resolve_step_attention_plan(*probe._last[:5], False, *probe._last[6:])
        assert calls[0] == 2
    runner.close_session("s")

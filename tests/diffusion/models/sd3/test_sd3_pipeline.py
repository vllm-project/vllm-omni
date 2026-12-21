# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import copy
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import msgspec
import pytest
import torch
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from torch import nn

from tests.diffusion.test_diffusion_step_pipeline import _make_runner, _noop_forward_context
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine, DiffusionExecutionMode
from vllm_omni.diffusion.models.interface import allows_streaming_step_execution, supports_step_execution
from vllm_omni.diffusion.models.sd3.pipeline_sd3 import StableDiffusion3Pipeline
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.interface import DiffusionRequestStatus
from vllm_omni.diffusion.utils.pipeline_utils import resolve_pipeline_cls
from vllm_omni.diffusion.worker import diffusion_model_runner as runner_module
from vllm_omni.diffusion.worker.input_batch import InputBatch
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.lora.request import LoRARequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_sd3_sampling(**overrides):
    values = {
        "height": 32,
        "width": 32,
        "num_inference_steps": 2,
        "sigmas": None,
        "max_sequence_length": None,
        "num_outputs_per_prompt": 0,
        "generator": None,
        "latents": None,
        "guidance_scale": 4.0,
        "output_type": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _make_sd3_pipeline():
    pipeline = object.__new__(StableDiffusion3Pipeline)
    nn.Module.__init__(pipeline)
    pipeline._interrupt = False
    pipeline.vae_scale_factor = 8
    pipeline.patch_size = 2
    pipeline.default_sample_size = 128
    pipeline.transformer = SimpleNamespace(in_channels=1)
    return pipeline


def test_sd3_missing_step_flag_after_protocol_check(monkeypatch):
    pipeline = _make_sd3_pipeline()
    assert supports_step_execution(pipeline)
    monkeypatch.delattr(StableDiffusion3Pipeline, "supports_step_execution")
    for candidate in (StableDiffusion3Pipeline, pipeline):
        assert supports_step_execution(candidate) is False


def test_sd3_algorithm_adapter_can_disable_inherited_step_execution():
    class RequestOnlySD3(StableDiffusion3Pipeline):
        supports_step_execution = False

    assert supports_step_execution(StableDiffusion3Pipeline)
    assert not allows_streaming_step_execution(StableDiffusion3Pipeline)
    for candidate in (RequestOnlySD3, object.__new__(RequestOnlySD3)):
        assert not supports_step_execution(candidate)
        assert not allows_streaming_step_execution(candidate)


def test_forward_collates_request_prompt_tensors_for_sd3():
    pipeline = _make_sd3_pipeline()

    class StopAfterDiffuseError(Exception):
        pass

    encode_calls = []
    diffuse_call = {}

    def _fake_encode_prompt(**kwargs):
        encode_calls.append(kwargs)
        prompt_embeds = kwargs["prompt_embeds"]
        if prompt_embeds is None:
            prompt_embeds = torch.empty(2, 2, 3)
        return prompt_embeds, kwargs.get("pooled_prompt_embeds")

    def _fake_diffuse(**kwargs):
        diffuse_call.update(kwargs)
        raise StopAfterDiffuseError

    pipeline.encode_prompt = _fake_encode_prompt
    pipeline.prepare_latents = lambda *args, **kwargs: torch.zeros(2, 1, 1, 1)
    pipeline.prepare_timesteps = lambda *args, **kwargs: (torch.tensor([1.0]), 1)
    pipeline.diffuse = _fake_diffuse

    prompt_embeds_a = torch.zeros(2, 3)
    prompt_embeds_b = torch.ones(2, 3)
    pooled_prompt_embeds_a = torch.full((4,), 2.0)
    pooled_prompt_embeds_b = torch.full((4,), 3.0)
    negative_prompt_embeds_a = torch.full((2, 3), 4.0)
    negative_prompt_embeds_b = torch.full((2, 3), 5.0)
    negative_pooled_prompt_embeds_a = torch.full((4,), 6.0)
    negative_pooled_prompt_embeds_b = torch.full((4,), 7.0)

    batch = DiffusionRequestBatch(
        requests=[
            SimpleNamespace(
                request_id="sd3-prompt-a",
                prompt={
                    "prompt": "prompt-a",
                    "negative_prompt": "negative-a",
                    "prompt_embeds": prompt_embeds_a,
                    "pooled_prompt_embeds": pooled_prompt_embeds_a,
                    "negative_prompt_embeds": negative_prompt_embeds_a,
                    "negative_pooled_prompt_embeds": negative_pooled_prompt_embeds_a,
                },
                sampling_params=_make_sd3_sampling(),
            ),
            SimpleNamespace(
                request_id="sd3-prompt-b",
                prompt={
                    "prompt": "prompt-b",
                    "negative_prompt": "negative-b",
                    "additional_information": {
                        "prompt_embeds": [prompt_embeds_b],
                        "pooled_prompt_embeds": [pooled_prompt_embeds_b],
                        "negative_prompt_embeds": [negative_prompt_embeds_b],
                        "negative_pooled_prompt_embeds": [negative_pooled_prompt_embeds_b],
                    },
                },
                sampling_params=_make_sd3_sampling(),
            ),
        ]
    )

    with pytest.raises(StopAfterDiffuseError):
        pipeline.forward(batch)

    assert encode_calls[0]["prompt"] is None
    assert encode_calls[0]["prompt_2"] is None
    assert encode_calls[0]["prompt_3"] is None
    torch.testing.assert_close(
        encode_calls[0]["prompt_embeds"],
        torch.stack([prompt_embeds_a, prompt_embeds_b], dim=0),
    )
    torch.testing.assert_close(
        encode_calls[0]["pooled_prompt_embeds"],
        torch.stack([pooled_prompt_embeds_a, pooled_prompt_embeds_b], dim=0),
    )

    assert encode_calls[1]["prompt"] is None
    assert encode_calls[1]["prompt_2"] is None
    assert encode_calls[1]["prompt_3"] is None
    torch.testing.assert_close(
        encode_calls[1]["prompt_embeds"],
        torch.stack([negative_prompt_embeds_a, negative_prompt_embeds_b], dim=0),
    )
    torch.testing.assert_close(
        encode_calls[1]["pooled_prompt_embeds"],
        torch.stack([negative_pooled_prompt_embeds_a, negative_pooled_prompt_embeds_b], dim=0),
    )
    torch.testing.assert_close(
        diffuse_call["pooled_prompt_embeds"],
        torch.stack([pooled_prompt_embeds_a, pooled_prompt_embeds_b], dim=0),
    )
    torch.testing.assert_close(
        diffuse_call["negative_pooled_prompt_embeds"],
        torch.stack([negative_pooled_prompt_embeds_a, negative_pooled_prompt_embeds_b], dim=0),
    )


def test_encode_prompt_preserves_direct_pooled_prompt_embeds():
    pipeline = _make_sd3_pipeline()
    prompt_embeds = torch.zeros(1, 2, 3)
    pooled_prompt_embeds = torch.ones(1, 4)

    actual_prompt_embeds, actual_pooled_prompt_embeds = pipeline.encode_prompt(
        prompt=None,
        prompt_2=None,
        prompt_3=None,
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
    )

    assert actual_prompt_embeds is prompt_embeds
    assert actual_pooled_prompt_embeds is pooled_prompt_embeds


@pytest.mark.parametrize(
    ("guidance_scale", "expected"),
    [
        pytest.param(4.0, True, id="cfg"),
        pytest.param(1.0, False, id="no-cfg"),
    ],
)
def test_forward_tells_cache_dit_whether_the_request_runs_cfg(
    monkeypatch: pytest.MonkeyPatch,
    guidance_scale: float,
    expected: bool,
):
    """Regression test for https://github.com/vllm-project/vllm-omni/issues/8734."""
    pipeline = _make_sd3_pipeline()

    class StopAfterDiffuseError(Exception):
        pass

    def _fake_diffuse(**kwargs):
        raise StopAfterDiffuseError

    pipeline.encode_prompt = lambda **kwargs: (torch.empty(1, 2, 3), torch.empty(1, 4))
    pipeline.prepare_latents = lambda *args, **kwargs: torch.zeros(1, 1, 1, 1)
    pipeline.prepare_timesteps = lambda *args, **kwargs: (torch.tensor([1.0]), 1)
    pipeline.diffuse = _fake_diffuse

    calls = []
    monkeypatch.setattr(
        "vllm_omni.diffusion.models.sd3.pipeline_sd3.set_separate_cfg",
        lambda transformer, do_true_cfg: calls.append((transformer, do_true_cfg)),
    )

    batch = DiffusionRequestBatch(
        requests=[
            SimpleNamespace(
                request_id="sd3-cache-dit-cfg",
                prompt="a prompt",
                sampling_params=_make_sd3_sampling(guidance_scale=guidance_scale),
            )
        ]
    )

    with pytest.raises(StopAfterDiffuseError):
        pipeline.forward(batch)

    assert calls == [(pipeline.transformer, expected)]


def _make_step_sd3_pipeline():
    pipeline = _make_sd3_pipeline()
    pipeline.device = torch.device("cpu")
    pipeline.od_config = OmniDiffusionConfig(dtype=torch.float32)
    pipeline.scheduler = FlowMatchEulerDiscreteScheduler()

    def predict(do_cfg, scale, positive, negative, normalize):
        def branch(values):
            condition = values["encoder_hidden_states"].mean(dim=(1, 2))
            pooled = values["pooled_projections"].mean(dim=1)
            timestep = values["timestep"].reshape(-1, 1, 1, 1)
            return values["hidden_states"] * 0.1 + timestep * 0.001 + (condition + pooled).reshape(-1, 1, 1, 1)

        conditional = branch(positive)
        if not do_cfg:
            return conditional
        unconditional = branch(negative)
        return unconditional + scale * (conditional - unconditional)

    pipeline.predict_noise_maybe_with_cfg = predict
    return pipeline


def _make_step_sd3_requests(guidance_scale, num_outputs=1):
    requests = []
    for index in range(2):
        sampling = OmniDiffusionSamplingParams(
            height=16,
            width=16,
            num_inference_steps=3,
            guidance_scale=guidance_scale,
            output_type="latent",
            num_outputs_per_prompt=num_outputs,
            latents=torch.arange(num_outputs, dtype=torch.float32).view(-1, 1, 1, 1).expand(-1, 1, 2, 2)
            + index * num_outputs,
        )
        requests.append(
            OmniDiffusionRequest(
                request_id=f"step-{index}",
                sampling_params=sampling,
                prompt={
                    "prompt_embeds": torch.full((2, 3), float(index + 1)),
                    "pooled_prompt_embeds": torch.full((4,), float(index + 2)),
                    "negative_prompt_embeds": torch.full((2, 3), -float(index + 1)),
                    "negative_pooled_prompt_embeds": torch.full((4,), -float(index + 2)),
                },
            )
        )
    return requests


@pytest.mark.parametrize("guidance_scale", [1.0, 4.0])
@pytest.mark.parametrize("num_outputs", [1, 2])
def test_step_execution_matches_full_loop_with_reordered_requests(monkeypatch, guidance_scale, num_outputs):
    pipeline = _make_step_sd3_pipeline()
    monkeypatch.setattr("vllm_omni.diffusion.models.sd3.pipeline_sd3.set_separate_cfg", lambda *args: None)
    requests = _make_step_sd3_requests(guidance_scale, num_outputs)
    expected = pipeline.forward(DiffusionRequestBatch(requests=copy.deepcopy(requests)))
    for request, output in zip(requests, expected, strict=True):
        (isolated,) = pipeline.forward(DiffusionRequestBatch(requests=[copy.deepcopy(request)]))
        assert output.output.shape[0] == num_outputs
        torch.testing.assert_close(output.output, isolated.output, rtol=0, atol=0)
    states = [
        StepRequestState(request_id=req.request_id, sampling=req.sampling_params, prompt=req.prompt)
        for req in copy.deepcopy(requests)
    ]

    def advance(step_states):
        order = torch.arange(len(step_states) - 1, -1, -1)
        batch = InputBatch.make_batch(step_states, idx_mapping=order)
        predictions = pipeline.denoise_step(batch)
        for state, prediction in zip(batch.states, predictions.split(num_outputs), strict=True):
            pipeline.step_scheduler(state, prediction)

    pipeline.prepare_encode(states[0])
    advance(states[:1])
    pipeline.prepare_encode(states[1])
    assert states[0].scheduler is not states[1].scheduler
    assert all(state.scheduler is not pipeline.scheduler for state in states)
    for _ in range(2):
        advance(states)
    advance(states[1:])
    for state, output in zip(states, expected, strict=True):
        assert state.denoise_completed and state.step_index == 3
        torch.testing.assert_close(pipeline.post_decode(state).output, output.output, rtol=0, atol=0)


def _sd3_step_runtime(monkeypatch):
    config = OmniDiffusionConfig(
        model_class_name="StableDiffusion3Pipeline",
        step_execution=True,
        max_num_seqs=2,
        output_type="latent",
    )
    engine = object.__new__(DiffusionEngine)
    engine.od_config = config
    engine._init_process_hooks(config)
    engine.execution_mode = engine._resolve_execution_mode(config)
    engine._init_scheduler(config)
    engine._init_runtime_state()

    runner = _make_runner()
    runner.od_config = config
    pipeline = runner.pipeline = _make_step_sd3_pipeline()
    pipeline._get_clip_prompt_embeds = lambda prompt, **_: (torch.ones(len(prompt), 4, 2), torch.ones(len(prompt), 2))
    pipeline._get_t5_prompt_embeds = lambda prompt, **kw: torch.ones(len(prompt), kw["max_sequence_length"], 4)
    monkeypatch.setattr("vllm_omni.diffusion.models.sd3.pipeline_sd3.set_separate_cfg", lambda *_: None)
    monkeypatch.setattr(runner_module, "set_forward_context", _noop_forward_context)
    for name in ("reset_peak_memory_stats", "max_memory_reserved", "max_memory_allocated"):
        monkeypatch.setattr(runner_module.current_omni_platform, name, lambda: 0)
    engine.executor = SimpleNamespace(
        collective_rpc=lambda method, args: getattr(runner, method)(*args),
    )
    return engine, runner


@pytest.mark.parametrize(
    ("second_length", "second_scale", "shares_wave"),
    [(64, 4.0, True), (128, 4.0, False), (64, 7.0, False)],
)
def test_sd3_admission_batches_compatible_conditions(monkeypatch, second_length, second_scale, shares_wave):
    engine, runner = _sd3_step_runtime(monkeypatch)
    runner.pipeline.vae = SimpleNamespace(
        dtype=torch.float32,
        config=SimpleNamespace(scaling_factor=2.0, shift_factor=0.5),
        decode=lambda latents, **_: (latents.expand(-1, 3, -1, -1),),
    )
    requests = _make_step_sd3_requests(4.0, num_outputs=2)
    requests[1].sampling_params.guidance_scale = second_scale
    for index, (request, length) in enumerate(zip(requests, (64, second_length), strict=True)):
        request.prompt = f"prompt {index}" if shares_wave else "same prompt"
        request.sampling_params.max_sequence_length = length
        request.sampling_params.output_type = "pil"

    expected = {
        req.request_id: runner.pipeline.forward(DiffusionRequestBatch(requests=[copy.deepcopy(req)]))[0].output
        for req in requests
    }
    a, b = [req.request_id for req in requests]
    traces: dict[str, list[int]] = {a: [], b: []}

    def advance():
        wave = engine.scheduler.schedule()
        outputs = runner.execute_stepwise(wave)
        engine.scheduler.update_from_output(wave, outputs)
        for rid in wave.scheduled_request_ids:
            output = outputs.get_request_output(rid)
            traces[rid].append(output.step_index)
            if output.finished:
                assert engine.scheduler.get_request_state(rid).status == DiffusionRequestStatus.FINISHED_COMPLETED
                result = engine._finalize_finished_request(rid, output)
                assert result.output.shape[:2] == (2, 3)
                torch.testing.assert_close(result.output, expected[rid], atol=0, rtol=0)
        return set(wave.scheduled_request_ids)

    assert engine.add_request(requests[0]) == a
    assert advance() == {a}
    assert engine.add_request(requests[1]) == b
    assert advance() == ({a, b} if shares_wave else {a})
    for _ in range(4 if not shares_wave else 2):
        advance()
    assert traces == {a: [1, 2, 3], b: [1, 2, 3]}


@pytest.mark.parametrize("schedule", [None, "sigmas", "timesteps"])
def test_sd3_step_admission_resolves_schedule_before_enqueuing(monkeypatch, schedule):
    engine, runner = _sd3_step_runtime(monkeypatch)
    request = _make_step_sd3_requests(1.0)[0]
    request.sampling_params.num_inference_steps = None
    if schedule == "timesteps":
        request.sampling_params.timesteps = [1000, 500]
        with pytest.raises(OmniClientError, match="custom timesteps"):
            engine.add_request(request)
        assert engine.scheduler.get_request_state(request.request_id) is None
        return
    if schedule == "sigmas":
        request.sampling_params.sigmas = [1.0, 0.5]

    rid = engine.add_request(request)
    expected_steps = 2 if schedule == "sigmas" else 28
    if schedule is None:
        assert request.sampling_params.num_inference_steps == 28
    wave = engine.scheduler.schedule()
    output = runner.execute_stepwise(wave).get_request_output(rid)
    assert output.step_index == 1 and not output.finished
    assert len(runner.state_cache[rid].timesteps) == expected_steps


def test_sd3_conditioning_preprocessing():
    from vllm_omni.diffusion.models.sd3.pipeline_sd3 import get_sd3_pre_process_func

    preprocess = get_sd3_pre_process_func(OmniDiffusionConfig(step_execution=True))
    a, b = _make_step_sd3_requests(4.0)
    key = preprocess(a).batch_compatibility_key
    nested = copy.deepcopy(a)
    nested.prompt = {"additional_information": {k: [v] for k, v in nested.prompt.items()}}
    assert preprocess(nested).batch_compatibility_key == key
    gpu_source = copy.deepcopy(a)
    gpu_source.prompt = {k: v.to("meta") for k, v in gpu_source.prompt.items()}
    assert preprocess(gpu_source).batch_compatibility_key == key

    b.prompt["prompt_embeds"] = torch.zeros(3, 3)
    assert preprocess(b).batch_compatibility_key != key
    b.prompt["prompt_embeds"] = a.prompt["prompt_embeds"]
    b.prompt["negative_prompt_embeds"] = torch.zeros(3, 3)
    assert preprocess(b).batch_compatibility_key != key
    b.prompt.pop("negative_pooled_prompt_embeds")
    with pytest.raises(OmniClientError, match="negative_pooled_prompt_embeds"):
        preprocess(b)

    for request in (a, b):
        request.sampling_params.guidance_scale = 1.0
    assert preprocess(a).batch_compatibility_key == preprocess(b).batch_compatibility_key
    for request, length in zip((a, b), (None, 256), strict=True):
        request.prompt = "example"
        request.sampling_params.max_sequence_length = length
        assert preprocess(request).batch_compatibility_key == (("text", 256), None)
    c = _make_step_sd3_requests(4.0)[0]
    assert get_sd3_pre_process_func(OmniDiffusionConfig(step_execution=False))(c).batch_compatibility_key is None


@pytest.mark.parametrize("weight_backend", ["legacy", "unified"])
@pytest.mark.parametrize(
    ("model", "overrides", "step"),
    [
        ("StableDiffusion3Pipeline", {"cache_backend": "tea_cache"}, False),
        ("StableDiffusion3Pipeline", {"step_execution": True}, True),
        ("QwenImagePipeline", {}, True),
    ],
)
def test_streaming_engine_and_runner_agree_on_execution_mode(monkeypatch, weight_backend, model, overrides, step):
    def new_config():
        return OmniDiffusionConfig(
            model_class_name=model,
            streaming_output=True,
            enforce_eager=True,
            weight_backend=weight_backend,
            **overrides,
        )

    engine = object.__new__(DiffusionEngine)
    mode = engine._resolve_execution_mode(new_config())
    assert mode == (DiffusionExecutionMode.STEP_BATCH if step else DiffusionExecutionMode.REQUEST_BATCH)

    runner = _make_runner()
    runner.od_config = new_config()
    runner.weight_stack = None
    pipeline = object.__new__(resolve_pipeline_cls(runner.od_config))
    nn.Module.__init__(pipeline)
    monkeypatch.setattr(
        "vllm_omni.diffusion.weight_management.startup.run_unified_startup",
        lambda ctx: SimpleNamespace(model=pipeline, mark_in_service=lambda: None),
    )
    monkeypatch.setattr(
        runner_module, "DiffusersPipelineLoader", lambda *a, **kw: SimpleNamespace(load_model=lambda **_: pipeline)
    )
    monkeypatch.setattr(runner_module, "DeviceMemoryProfiler", lambda: nullcontext(SimpleNamespace(consumed_memory=0)))
    monkeypatch.setattr(runner_module.current_omni_platform, "init_diffusion_model_runner_runtime", lambda **_: None)
    monkeypatch.setattr(runner_module, "enable_offload_backend", lambda cfg, pipe, **_: (pipe, None))
    cache = SimpleNamespace(enable=lambda model: None)
    monkeypatch.setattr(runner_module, "get_cache_backend", lambda name, _: cache if name == "tea_cache" else None)

    runner.load_model()
    assert runner.od_config.step_execution is step
    if runner.od_config.cache_backend == "tea_cache":
        assert runner.cache_backend is cache


def _advance_step(pipeline, state):
    noise = pipeline.denoise_step(InputBatch.make_batch([state]))
    pipeline.step_scheduler(state, noise)


def test_cpu_snapshot_restores_in_fresh_process_without_original_objects(monkeypatch, tmp_path):
    pipeline = _make_step_sd3_pipeline()
    monkeypatch.setattr("vllm_omni.diffusion.models.sd3.pipeline_sd3.set_separate_cfg", lambda *args: None)
    request = _make_step_sd3_requests(4.0, num_outputs=2)[0]
    state = StepRequestState(
        request_id=request.request_id,
        external_req_id="original-client-request",
        sampling=request.sampling_params,
        prompt=request.prompt,
    )
    pipeline.prepare_encode(state)
    state.sampling.lora_request = LoRARequest("adapter-v7", 7, "/served/adapter-v7")
    state.sampling.generator = torch.Generator().manual_seed(42)
    state.sampling.seed = None
    state.sampling.extra_args["requested_outputs"] = ["image_latent", "image_preview"]
    torch.randn(7, generator=state.sampling.generator)
    _advance_step(pipeline, state)
    path = tmp_path / "request.msgpack"
    path.write_bytes(pipeline.export_step_state(state, policy_ref="served-adapter-v7", max_bytes=1 << 20))
    expected_rng = torch.randn(4, generator=state.sampling.generator)
    while not state.denoise_completed:
        _advance_step(pipeline, state)
    command = """
import json, random, sys
from pathlib import Path
import torch
from tests.diffusion.models.sd3.test_sd3_pipeline import _make_step_sd3_pipeline, _advance_step
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
pipeline = _make_step_sd3_pipeline()
payload = Path(sys.argv[1]).read_bytes()
random_state = random.getstate()
request = pipeline.step_request_from_snapshot(payload, policy_ref='served-adapter-v7', max_bytes=1 << 20)
assert random.getstate() == random_state
state = pipeline.restore_step_state(payload, policy_ref='served-adapter-v7', max_bytes=1 << 20)
assert request.request_id == state.request_id
DiffusionModelRunner._check_step_restore_request(state, request)
assert request.external_req_id == state.external_req_id == 'original-client-request'
assert request.sampling_params.step_index == state.step_index == 1
assert state.latents.shape[0] == request.sampling_params.num_outputs_per_prompt == 2
assert request.sampling_params.seed is None and request.sampling_params.generator is None
assert request.sampling_params.guidance_scale_2_provided is state.sampling.guidance_scale_2_provided
assert list(request.sampling_params.extra_args['requested_outputs']) == ['image_latent', 'image_preview']
assert request.sampling_params.lora_request == state.sampling.lora_request
rng = torch.randn(4, generator=state.sampling.generator)
while not state.denoise_completed:
    _advance_step(pipeline, state)
adapter = state.sampling.lora_request
Path(sys.argv[2]).write_text(json.dumps({'latent': state.latents.tolist(), 'rng': rng.tolist(), 'step': state.step_index,
    'adapter': [adapter.lora_name, adapter.lora_int_id, adapter.lora_path]}))
"""
    result_path = tmp_path / "restored.json"
    subprocess.run(
        [sys.executable, "-c", command, str(path), str(result_path)],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        check=True,
        timeout=120,
    )
    restored = json.loads(result_path.read_text())
    assert restored["step"] == state.step_index == 3
    assert restored["adapter"] == ["adapter-v7", 7, "/served/adapter-v7"]
    torch.testing.assert_close(torch.tensor(restored["latent"]), state.latents, rtol=0, atol=0)
    torch.testing.assert_close(torch.tensor(restored["rng"]), expected_rng, rtol=0, atol=0)


@pytest.mark.parametrize("shared", [False, True])
def test_snapshot_preserves_shared_and_independent_generator_streams(monkeypatch, shared):
    pipeline = _make_step_sd3_pipeline()
    monkeypatch.setattr("vllm_omni.diffusion.models.sd3.pipeline_sd3.set_separate_cfg", lambda *args: None)
    request = _make_step_sd3_requests(1.0)[0]
    state = StepRequestState(request_id=request.request_id, sampling=request.sampling_params, prompt=request.prompt)
    pipeline.prepare_encode(state)
    generator = torch.Generator().manual_seed(42)
    torch.randn(7, generator=generator)
    second = generator if shared else torch.Generator().set_state(generator.get_state())
    state.sampling.generator = [generator, second]
    payload = pipeline.export_step_state(state, policy_ref="same-policy", max_bytes=1 << 20)
    expected = torch.stack([torch.randn(3, generator=item) for item in state.sampling.generator])
    restored = pipeline.restore_step_state(payload, policy_ref="same-policy", max_bytes=1 << 20)
    actual = torch.stack([torch.randn(3, generator=item) for item in restored.sampling.generator])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert (restored.sampling.generator[0] is restored.sampling.generator[1]) == shared


def test_snapshot_policy_mismatch_and_budget_leave_original_state_usable(monkeypatch):
    pipeline = _make_step_sd3_pipeline()
    monkeypatch.setattr("vllm_omni.diffusion.models.sd3.pipeline_sd3.set_separate_cfg", lambda *args: None)
    request = _make_step_sd3_requests(1.0)[0]
    state = StepRequestState(request_id=request.request_id, sampling=request.sampling_params, prompt=request.prompt)
    pipeline.prepare_encode(state)
    before = state.latents.clone()
    payload = pipeline.export_step_state(state, policy_ref="v7", max_bytes=1 << 20)
    with pytest.raises(ValueError, match="policy"):
        pipeline.restore_step_state(payload, policy_ref="v8", max_bytes=1 << 20)
    with pytest.raises(ValueError, match="byte budget"):
        pipeline.export_step_state(state, policy_ref="v7", max_bytes=1)
    assert state.step_index == 0 and torch.equal(state.latents, before)
    _advance_step(pipeline, state)
    assert state.step_index == 1


@pytest.mark.parametrize("different", ["dtype", "bf16_reduction", "quantized"])
def test_snapshot_execution_profile_is_checked_before_tensor_decode(monkeypatch, different):
    pipeline = _make_step_sd3_pipeline()
    monkeypatch.setattr("vllm_omni.diffusion.models.sd3.pipeline_sd3.set_separate_cfg", lambda *args: None)
    request = _make_step_sd3_requests(1.0)[0]
    state = StepRequestState(request_id=request.request_id, sampling=request.sampling_params, prompt=request.prompt)
    pipeline.prepare_encode(state)
    _advance_step(pipeline, state)
    if different == "bf16_reduction":
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 0))
        monkeypatch.setattr(torch.backends.cuda, "preferred_blas_library", lambda: "default")
        matmul = SimpleNamespace(
            allow_tf32=False, allow_bf16_reduced_precision_reduction=False, allow_fp16_reduced_precision_reduction=False
        )
        monkeypatch.setattr(torch.backends.cuda, "matmul", matmul)
        pipeline.device = torch.device("cuda")
    payload = pipeline.export_step_state(state, policy_ref="stable", max_bytes=1 << 20)
    if different == "dtype":
        pipeline.od_config.dtype = torch.bfloat16
    elif different == "bf16_reduction":
        matmul.allow_bf16_reduced_precision_reduction = True
    else:
        pipeline.od_config.quantization_config = object()

    def fail_decode(*_):
        raise AssertionError("Decoded tensors from an incompatible snapshot")

    monkeypatch.setattr("vllm_omni.diffusion.models.sd3.step_state._StateDecoder.decode", fail_decode)
    with pytest.raises(ValueError, match="quantized" if different == "quantized" else "execution profile"):
        pipeline.restore_step_state(payload, policy_ref="stable", max_bytes=1 << 20)


def test_snapshot_requires_explicit_format():
    pipeline = _make_step_sd3_pipeline()
    request = _make_step_sd3_requests(1.0)[0]
    state = StepRequestState(request_id=request.request_id, sampling=request.sampling_params, prompt=request.prompt)
    pipeline.prepare_encode(state)
    payload = pipeline.export_step_state(state, policy_ref="stable", max_bytes=1 << 20)
    envelope = msgspec.msgpack.decode(payload)
    assert envelope.pop("format") == "sd3-state-v2"
    unversioned = msgspec.msgpack.encode(envelope)
    for decode in (pipeline.step_request_from_snapshot, pipeline.restore_step_state):
        with pytest.raises(ValueError, match="format"):
            decode(unversioned, policy_ref="stable", max_bytes=1 << 20)


def _make_snapshot_worker(rank=0):
    from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

    worker = object.__new__(DiffusionWorker)
    worker.rank = rank
    worker._step_lora_state = {}
    worker.lora_manager = None
    runner = object.__new__(DiffusionModelRunner)
    runner.pipeline = _make_step_sd3_pipeline()
    runner.state_cache = {}
    worker.model_runner = runner
    return worker


def test_runner_snapshot_handoff_is_atomic_and_releases_batch(monkeypatch):
    import weakref

    worker = _make_snapshot_worker()
    runner = worker.model_runner
    monkeypatch.setattr("vllm_omni.diffusion.models.sd3.pipeline_sd3.set_separate_cfg", lambda *args: None)
    requests = _make_step_sd3_requests(4.0)
    for request in requests:
        state = StepRequestState(request_id=request.request_id, sampling=request.sampling_params, prompt=request.prompt)
        runner.pipeline.prepare_encode(state)
        _advance_step(runner.pipeline, state)
        runner.state_cache[state.request_id] = state
    del state
    request_ids = list(runner.state_cache)
    runner.input_batch = InputBatch.make_batch(list(runner.state_cache.values()))
    references = [weakref.ref(state) for state in runner.state_cache.values()]
    limit = 1 << 20
    bundle = worker.export_step_requests(request_ids, policy_ref="v7", max_bytes=limit)
    worker.release_step_requests(request_ids)
    assert not runner.state_cache and runner.input_batch is None
    assert all(reference() is None for reference in references)

    expected = {request.request_id: request for request in requests}
    options = {"policy_ref": "v7", "max_bytes": limit, "expected_steps": dict.fromkeys(request_ids, 1)}
    request.sampling_params.seed = 1337
    with pytest.raises(RuntimeError, match="request setting 'seed'"):
        worker.restore_step_requests(bundle, expected_requests=expected, **options)
    assert not runner.state_cache and not worker._step_lora_state

    worker.restore_step_requests(bundle, **options)
    restored = tuple(runner.state_cache.values())
    worker.restore_step_requests(bundle, **options)
    assert all(state is old and state.step_index == 1 for state, old in zip(runner.state_cache.values(), restored))
    bad = [{**bundle[0], request_ids[-1]: bundle[0][request_ids[-1]][:-1]}]
    with pytest.raises(RuntimeError, match="different snapshot"):
        worker.restore_step_requests(bad, **options)
    assert all(state is old for state, old in zip(runner.state_cache.values(), restored))


def _snapshot_gloo_worker(rank, rendezvous):
    from datetime import timedelta

    import torch.distributed as dist
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.lora_weights import LoRALayerWeights

    from vllm_omni.diffusion.models.sd3 import pipeline_sd3
    from vllm_omni.diffusion.sched.interface import CachedRequestData, DiffusionSchedulerOutput, NewRequestData
    from vllm_omni.diffusion.worker import diffusion_worker
    from vllm_omni.diffusion.worker.utils import RunnerOutput
    from vllm_omni.lora.manager import LoRAManager

    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        diffusion_worker.get_world_group = lambda: SimpleNamespace(cpu_group=dist.group.WORLD)
        pipeline_sd3.set_separate_cfg = lambda *args: None
        worker = _make_snapshot_worker(rank)
        runner, pipeline = worker.model_runner, worker.model_runner.pipeline
        request = _make_step_sd3_requests(1.0)[0]
        request.sampling_params.latents.fill_(rank + 1)
        request.sampling_params.lora_request = LoRARequest("adapter-v7", 7, "/served/adapter-v7")
        request.sampling_params.lora_scale = 0.75
        manager = object.__new__(LoRAManager)
        manager._fixed_adapter = False
        manager._merged_adapters = {}
        weights = LoRALayerWeights("transformer.proj", 1, 1, torch.ones(1, 2), torch.ones(2, 1))
        manager._registered_adapters = {7: LoRAModel(7, rank=1, loras={weights.module_name: weights})}
        worker.lora_manager = manager
        manager.set_request_adapters = lambda *_: setattr(manager, "_active_adapter_id", 7)
        worker._activate_step_lora(
            DiffusionSchedulerOutput(
                step_id=0,
                scheduled_new_reqs=[NewRequestData(request_id=request.request_id, req=request)],
                scheduled_cached_reqs=CachedRequestData([]),
                finished_req_ids=set(),
                num_running_reqs=1,
                num_waiting_reqs=0,
            )
        )
        state = StepRequestState(request_id=request.request_id, prompt=request.prompt, sampling=request.sampling_params)
        pipeline.prepare_encode(state)
        _advance_step(pipeline, state)
        runner.state_cache[state.request_id] = state
        runner.input_batch = InputBatch.make_batch([state])
        snapshots = worker.export_step_requests([state.request_id], policy_ref="v7", max_bytes=1 << 20)
        counts = [None] * dist.get_world_size()
        dist.all_gather_object(counts, len(snapshots))
        assert counts == [2, 0], counts
        bundle = [snapshots]
        dist.broadcast_object_list(bundle, src=0)
        snapshots = bundle[0]
        assert len(snapshots) == 2 and snapshots[0] != snapshots[1]
        worker.release_step_requests([state.request_id])
        bad = [snapshots[0], {state.request_id: snapshots[1][state.request_id][:-1]}]
        with pytest.raises(RuntimeError, match="rank 1.*truncated"):
            worker.restore_step_requests(bad, policy_ref="v7", max_bytes=1 << 20)
        assert not runner.state_cache and runner.input_batch is None and not worker._step_lora_state
        worker.restore_step_requests(snapshots, policy_ref="v7", max_bytes=1 << 20)

        advanced = []
        worker._flashinfer_autotune_on = False

        def run_step(output):
            advanced.extend(output.scheduled_request_ids)
            return RunnerOutput(state.request_id, step_index=2, finished=False)

        runner.execute_stepwise = run_step
        wave = DiffusionSchedulerOutput(
            step_id=1,
            scheduled_new_reqs=[],
            scheduled_cached_reqs=CachedRequestData([state.request_id]),
            finished_req_ids=set(),
            num_running_reqs=1,
            num_waiting_reqs=0,
        )
        if rank == 1:
            replacement = LoRALayerWeights(weights.module_name, 1, 1, weights.lora_a, weights.lora_b + 1)
            manager._registered_adapters[7] = LoRAModel(7, rank=1, loras={weights.module_name: replacement})
        with pytest.raises(RuntimeError, match="rank 1.*LoRA changed after restore"):
            worker.execute_stepwise(wave)
        assert not advanced and not runner.state_cache and not worker._step_lora_state
    finally:
        dist.destroy_process_group()


def test_worker_snapshot_handoff_and_peer_failure_with_real_gloo(tmp_path):
    import time

    context = torch.multiprocessing.spawn(_snapshot_gloo_worker, args=(str(tmp_path / "gloo"),), nprocs=2, join=False)
    try:
        deadline = time.monotonic() + 180
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU snapshot collectives did not finish")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=10)


def test_snapshot_rejects_missing_scheduler_index_after_first_step(monkeypatch):
    from vllm_omni.diffusion.models.sd3 import step_state

    pipeline = _make_step_sd3_pipeline()
    request = _make_step_sd3_requests(1.0)[0]
    state = StepRequestState(request_id=request.request_id, sampling=request.sampling_params, prompt=request.prompt)
    pipeline.prepare_encode(state)
    initial = pipeline.export_step_state(state, policy_ref="stable", max_bytes=1 << 20)
    assert pipeline.restore_step_state(initial, policy_ref="stable", max_bytes=1 << 20).step_index == 0

    _advance_step(pipeline, state)
    payload = pipeline.export_step_state(state, policy_ref="stable", max_bytes=1 << 20)
    decode = step_state._StateDecoder.decode

    def missing_index(decoder, raw):
        decoded = decode(decoder, raw)
        decoded["scheduler_state"]["_step_index"] = None
        return decoded

    monkeypatch.setattr(step_state._StateDecoder, "decode", missing_index)
    with pytest.raises(ValueError, match="scheduler and request progress"):
        pipeline.restore_step_state(payload, policy_ref="stable", max_bytes=1 << 20)

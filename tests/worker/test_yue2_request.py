# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native song inputs, automatic ABC and paired CFG through the YuE2 adapter."""

import pytest
import torch
from vllm import SamplingParams
from vllm.config import ModelConfig, SchedulerConfig, VllmConfig
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.outputs import SamplerOutput
from vllm.v1.request import Request, RequestStatus

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.core.sched.output import OmniSchedulerOutput
from vllm_omni.engine import OmniEngineCoreOutput
from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext
from vllm_omni.entrypoints.openai.tts_adapters.yue2 import Yue2Adapter
from vllm_omni.model_executor.models.yue2.request import AUTO_ABC, SEMANTIC_ARGS, prepare_song
from vllm_omni.model_executor.models.yue2.runtime import Yue2ForCausalLM, Yue2Scheduler, Yue2SchedulerBase
from vllm_omni.model_executor.models.yue2.yue2 import (
    ABC_END,
    ABC_SAMPLING,
    CODEC_OFFSET,
    CODEC_SIZE,
    KEY_MAX_AUDIO_FRAMES,
    MUSIC_END,
    MUSIC_START,
    SEMANTIC_SAMPLING,
    Yue2Backbone,
)
from vllm_omni.request import OmniRequest
from vllm_omni.tokenizers.yue2_prompt import abc_prefix_ids, semantic_prefix_ids
from vllm_omni.tokenizers.yue2_tokenizer import YuE2TextTokenizer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_offline_frame_limit_only_caps_semantic(mocker):
    from examples.offline_inference.yue2.end2end import sampling_params

    engine = mocker.Mock()
    engine.resolve_sampling_params_list.return_value = [SamplingParams()]
    abc = sampling_params(engine, phase="abc", seed=831001, max_frames=8, prompt_ids=[1])
    semantic = sampling_params(engine, phase="semantic", seed=831001, max_frames=8, prompt_ids=[1])

    assert abc.extra_args[KEY_MAX_AUDIO_FRAMES] == abc.max_tokens == ABC_SAMPLING["max_tokens"]
    assert semantic.extra_args[KEY_MAX_AUDIO_FRAMES] == 8
    assert semantic.max_tokens == 8 + 2


def encode(text):
    return list(text.encode())


@pytest.fixture
def scheduler(monkeypatch, mocker):
    scheduler = object.__new__(Yue2Scheduler)
    scheduler._pairs, scheduler._request_pairs, scheduler.requests = {}, {}, {}
    scheduler._internal_ids, scheduler._rejected = set(), {}
    scheduler.scheduler_config = mocker.Mock(spec=SchedulerConfig, enable_chunked_prefill=False)
    scheduler.max_model_len, scheduler.block_size = 24576, 16
    scheduler.max_num_running_reqs = scheduler.max_num_active_reqs = 4
    scheduler.max_num_scheduled_tokens, scheduler._capacity = 24576, 4096
    monkeypatch.setattr(OmniARScheduler, "add_request", lambda self, r: self.requests.update({r.request_id: r}))
    return scheduler


@pytest.mark.parametrize(
    "cot,abc", [("off", None), ("melody", "CDEF"), ("full", "CDEF"), ("melody", None), ("full", None)]
)
def test_song_prefix_and_independent_phase_presets(cot, abc):
    prompt, params = prepare_song(encode, "style", "lyrics", cot=cot, abc=abc, max_frames=200, max_abc_tokens=32)
    automatic = cot != "off" and abc is None
    expected = (
        abc_prefix_ids(encode, "style", "lyrics", cot)
        if automatic
        else semantic_prefix_ids(encode, "style", "lyrics", cot, None if abc is None else encode(abc))
    )
    assert prompt["prompt_token_ids"] == expected
    args = params.extra_args
    assert bool(args.get(AUTO_ABC)) == automatic
    assert params.max_tokens == (32 if automatic else 202)
    assert args["yue2_temperature"] == (ABC_SAMPLING if automatic else SEMANTIC_SAMPLING)["temperature"]
    if automatic:
        assert args[SEMANTIC_ARGS]["yue2_temperature"] == SEMANTIC_SAMPLING["temperature"]
        assert args[SEMANTIC_ARGS]["yue2_seed"] == args["yue2_seed"]
        assert args[SEMANTIC_ARGS]["yue2_max_audio_frames"] == 200
        assert not args[SEMANTIC_ARGS]["yue2_skip_synthesis"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cot": "bad"},
        {"abc": "CDEF"},
        {"cot": "full", "abc": ""},
        {"max_frames": True},
        {"max_abc_tokens": 0},
        {"seed": -1},
        {"cot": "full", "max_model_len": 100},
    ],
)
def test_bad_song_rejected_before_admission(kwargs):
    with pytest.raises(ValueError):
        prepare_song(encode, "style", "lyrics", **kwargs)


@pytest.mark.parametrize("eos", [True, False])
@pytest.mark.parametrize("seeded", [True, False])
def test_abc_tokens_are_hidden_and_budget_rolls_to_semantic(eos, seeded):
    from vllm_omni.core.sched.seeded_isolation import request_is_seeded

    prompt, params = prepare_song(encode, "style", "lyrics", cot="full", max_abc_tokens=2)
    if seeded:
        params.seed = 17
        params.extra_args["omni_user_seed"] = True
    request = Request("song", prompt["prompt_token_ids"], params, None)
    scheduler = object.__new__(Yue2SchedulerBase)
    scheduler.max_model_len = 24576
    assert scheduler._update_request_with_output(request, [42]) == ([], False)
    assert not hasattr(request, "yue2_next_prefix")
    request.num_output_placeholders = 1
    assert scheduler._update_request_with_output(request, [ABC_END if eos else 43]) == ([], False)
    assert request.num_output_placeholders == 0
    abc = [42] if eos else [42, 43]
    assert request.yue2_abc_ids == abc
    assert request.yue2_abc_truncated == (not eos)
    expected = prompt["prompt_token_ids"] + abc + [ABC_END, MUSIC_START]
    assert not hasattr(request, "yue2_next_prefix")
    if not eos:
        assert request.yue2_abc_bridge == ABC_END
        assert scheduler._update_request_with_output(request, [ABC_END]) == ([], False)
    assert request.yue2_abc_bridge == MUSIC_START
    request.num_output_placeholders = 1
    assert scheduler._update_request_with_output(request, [MUSIC_START]) == ([], False)
    assert request.num_output_placeholders == 0
    assert request.yue2_abc_bridge is None
    assert request.prompt_token_ids == prompt["prompt_token_ids"]
    assert list(request.output_token_ids) == abc + [ABC_END, MUSIC_START]
    assert request.sampling_params.extra_args["yue2_prefix_ids"] == expected
    assert request.sampling_params.extra_args["yue2_phase"] == "semantic"
    assert request_is_seeded(request.sampling_params) is seeded
    assert not request.is_finished()


def test_invalid_abc_fails_only_request():
    for tokens in ([ABC_END], [MUSIC_START]):
        prompt, params = prepare_song(encode, "style", "lyrics", cot="full", max_abc_tokens=1)
        request = Request("song", prompt["prompt_token_ids"], params, None)
        scheduler = object.__new__(Yue2SchedulerBase)
        assert scheduler._update_request_with_output(request, tokens) == ([], True)
        assert request.status == RequestStatus.FINISHED_ERROR


@pytest.mark.parametrize(
    "abc_truncated,semantic_truncated", [(True, False), (False, True), (True, True), (False, False)]
)
def test_speech_truncation_includes_either_phase(abc_truncated, semantic_truncated):
    from vllm_omni.entrypoints.openai.tts_adapters.yue2 import Yue2Adapter

    adapter = object.__new__(Yue2Adapter)
    metadata: dict[str, bool] = {}
    adapter.collect_response_metadata(
        {"meta.abc_truncated": abc_truncated, "meta.truncated": semantic_truncated}, metadata
    )
    assert metadata["audio_truncated"] == (abc_truncated or semantic_truncated)


@pytest.mark.parametrize(
    "overrides,expected_fragments",
    [
        pytest.param({"instructions": None}, ("instructions",), id="instructions_missing"),
        pytest.param({"instructions": "   "}, ("instructions",), id="instructions_blank"),
        pytest.param({"input": "   "}, ("input",), id="lyrics_blank"),
        pytest.param({"voice": "alloy"}, ("voice",), id="voice_rejected"),
        pytest.param({"speed": 1.5}, ("speed",), id="speed_rejected"),
        pytest.param(
            {"extra_params": {"temperature": 0.3}},
            ("temperature",),
            id="temperature_rejected",
        ),
        pytest.param(
            {"max_new_tokens": Yue2Adapter.max_new_tokens_min - 1},
            ("max_new_tokens",),
            id="frame_budget_below_minimum",
        ),
        pytest.param(
            {"max_new_tokens": Yue2Adapter.max_new_tokens_max + 1},
            ("max_new_tokens",),
            id="frame_budget_above_maximum",
        ),
        pytest.param(
            {"extra_params": {"abc": "X:1\nK:C\nC"}},
            ("abc", "cot"),
            id="abc_without_cot",
        ),
    ],
)
def test_yue2_adapter_validation_rejects_invalid_requests(overrides, expected_fragments):
    body = {
        "input": "lyrics",
        "instructions": "style",
        "max_new_tokens": 250,
    }
    for key, value in overrides.items():
        if value is None:
            body.pop(key)
        else:
            body[key] = value

    adapter = Yue2Adapter(SpeechServingContext(server=None))
    error = adapter.validate(OpenAICreateSpeechRequest(**body))

    assert error is not None
    assert all(fragment in error for fragment in expected_fragments)


@pytest.mark.parametrize("cot,cfg_scale", [("melody", 1), ("full", 1), ("full", 1.5), ("off", 1.5)])
@pytest.mark.asyncio
async def test_http_song_sampling_isolated_from_defaults(mocker, cot, cfg_scale):
    engine = mocker.Mock(
        spec=AsyncOmni,
        vllm_config=mocker.Mock(spec=VllmConfig, model_config=mocker.Mock(spec=ModelConfig, max_model_len=16384)),
    )
    adapter = Yue2Adapter(SpeechServingContext(server=None, engine_client=engine))
    adapter._cached_tokenizer = mocker.Mock(spec=YuE2TextTokenizer, encode=encode)
    request = OpenAICreateSpeechRequest(
        input="lyrics",
        instructions="style",
        seed=42,
        max_new_tokens=200,
        extra_params={"cot": cot, "abc_max_tokens": 32, "cfg_scale": cfg_scale},
    )
    assert adapter.validate(request) is None
    defaults = [SamplingParams(extra_args={"unchanged": True})]
    built = await adapter.build(request, defaults, False)
    params = adapter.apply_sampling_overrides(defaults, request, built.prompt)
    args = params[0].extra_args
    automatic = cot != "off"
    assert bool(args.get(AUTO_ABC)) == automatic and args["yue2_seed"] == 42
    assert params[0].max_tokens == (32 if automatic else 202)
    assert defaults[0].extra_args == {"unchanged": True}
    semantic = args[SEMANTIC_ARGS] if automatic else args
    assert semantic.get("yue2_cfg_scale", 1) == cfg_scale
    if cfg_scale != 1:
        assert semantic["yue2_cfg_needs_abc"] == automatic


@pytest.mark.parametrize("scale", [float("nan"), float("inf"), -1, 21, True, "2"])
def test_invalid_guidance(scale):
    with pytest.raises(ValueError, match="cfg_scale"):
        prepare_song(encode, "style", "lyrics", cfg_scale=scale)


@pytest.mark.parametrize("cot,abc", [("off", None), ("full", "CDEF"), ("melody", None)])
def test_internal_negative_uses_native_registry_and_exact_abc(scheduler, monkeypatch, cot, abc):
    prompt, params = prepare_song(encode, "style", "lyrics", cot=cot, abc=abc, cfg_scale=1.5)
    request = OmniRequest("song", prompt["prompt_token_ids"], params, None)
    scheduler.add_request(request)
    if cot == "melody":
        assert list(scheduler.requests) == ["song"]
        request.yue2_abc_ids = [42, 43]
        request.sampling_params.extra_args = params.extra_args[SEMANTIC_ARGS]
        scheduler._add_negative(request)
    scheduler._add_negative(request)
    assert set(scheduler.requests) == {"song", "song-yue2-negative"}
    child = scheduler.requests["song-yue2-negative"]
    assert child.sampling_params.extra_args["yue2_cfg_parent"] == "song"
    assert child.sampling_params.extra_args["yue2_skip_synthesis"]
    assert "yue2_cfg_parent" not in request.sampling_params.extra_args
    assert child.sampling_params.extra_args is not request.sampling_params.extra_args
    if cot == "melody":
        assert child.prompt_token_ids[-4:] == [42, 43, ABC_END, MUSIC_START]
    if abc is not None:
        assert child.prompt_token_ids[-6:] == encode(abc) + [ABC_END, MUSIC_START]
    assert child.max_tokens == request.max_tokens
    monkeypatch.setattr(
        OmniARScheduler, "finish_requests", lambda self, ids, status: [self.requests.pop(i) for i in ids]
    )
    stopped = scheduler.finish_requests("song", RequestStatus.FINISHED_ABORTED)
    assert [r.request_id for r in stopped] == ["song"]
    assert not scheduler.requests and not scheduler._pairs


@pytest.fixture
def device_history():
    rows = torch.arange(2)
    return torch.zeros(2, 24, dtype=torch.int32), rows, torch.zeros_like(rows), rows


def test_guidance_precedes_one_native_sample_and_copies_token(monkeypatch, device_history):
    model = Yue2ForCausalLM.__new__(Yue2ForCausalLM)
    torch.nn.Module.__init__(model)
    model._step_rows = [("negative", 5, 1), ("parent", 20, 1)]
    model._cfg_step = [{"yue2_cfg_parent": "parent", "yue2_cfg_scale": 1.5}, {}]
    model._step_discard = [False, False]
    logits = torch.full((2, CODEC_OFFSET + CODEC_SIZE), -torch.inf, dtype=torch.bfloat16)
    logits[0, MUSIC_END:] = 0.25
    logits[1, MUSIC_END:] = 0.5

    def sample(self, guided, metadata, *, device_history):
        assert self._step_discard == [True, False]
        assert (guided[1, MUSIC_END:] == 0.625).all()
        assert torch.isneginf(guided[:, :MUSIC_END]).all()
        return SamplerOutput(sampled_token_ids=torch.tensor([[0], [123]], dtype=torch.int32), logprobs_tensors=None)

    monkeypatch.setattr(Yue2Backbone, "sample", sample)
    result = model.sample(logits, None, device_history=device_history)
    assert result.sampled_token_ids.tolist() == [[123], [123]]
    assert model._step_discard == [False, False]
    model._step_rows[1] = ("missing", 20, 1)
    with pytest.raises(RuntimeError, match="without its parent"):
        model.sample(logits, None, device_history=device_history)


def test_child_outputs_hidden_but_worker_cleanup_preserved(monkeypatch, mocker):
    scheduler = object.__new__(Yue2Scheduler)
    scheduler._internal_ids = {"negative"}
    scheduler._rejected = {}
    scheduler.requests = {}
    scheduler.finished_req_ids = {"negative", "parent"}
    batch = EngineCoreOutputs(
        outputs=[OmniEngineCoreOutput(request_id=i, new_token_ids=[]) for i in ("negative", "parent")],
        finished_requests={"negative", "parent"},
    )
    monkeypatch.setattr(Yue2SchedulerBase, "update_from_output", lambda *args: {0: batch})
    scheduler.update_from_output(mocker.Mock(spec=OmniSchedulerOutput, num_scheduled_tokens={}), None)
    assert [o.request_id for o in batch.outputs] == ["parent"]
    assert batch.finished_requests == {"parent"}
    assert scheduler.finished_req_ids == {"negative", "parent"}
    assert not scheduler._internal_ids


def test_existing_model_and_pipeline_names_resolve_to_unified_path():
    from importlib import import_module
    from pathlib import Path

    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
    from vllm_omni.config.stage_config import PipelineConfig, load_deploy_config, merge_pipeline_deploy
    from vllm_omni.entrypoints.openai.tts_adapters import detect_tts_model_type
    from vllm_omni.model_executor.models.registry import _OMNI_MODELS

    assert [key for key in OMNI_PIPELINES if key.startswith("yue2")] == ["yue2"]
    assert [key for key in _OMNI_MODELS if key.startswith("Yue2")] == ["Yue2ForCausalLM"]
    assert _OMNI_MODELS["Yue2ForCausalLM"] == ("yue2", "runtime", "Yue2ForCausalLM")
    pipeline = OMNI_PIPELINES["yue2"]
    assert isinstance(pipeline, PipelineConfig)
    assert pipeline.default_deploy_config_name == "yue2.yaml"
    module, name = pipeline.stages[0].scheduler_cls.rsplit(".", 1)
    assert getattr(import_module(module), name) is Yue2Scheduler
    deploy_root = Path(__file__).parents[2] / "vllm_omni/deploy"
    deploy = load_deploy_config(deploy_root / "yue2.yaml")
    assert deploy.pipeline == "yue2"
    stages = merge_pipeline_deploy(pipeline, deploy)
    assert all(stage.yaml_engine_args["use_v2_model_runner"] for stage in stages)
    assert stages[0].yaml_engine_args.get("worker_cls", "auto") == "auto"
    family, module, name = _OMNI_MODELS["Yue2ForCausalLM"]
    assert getattr(import_module(f"vllm_omni.model_executor.models.{family}.{module}"), name) is Yue2ForCausalLM
    assert detect_tts_model_type("yue2", "Yue2ForCausalLM") == "yue2"


@pytest.mark.parametrize("paired", [False, True])
def test_unpaired_admission_stays_native(monkeypatch, paired):
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue

    from vllm_omni.core.sched.omni_cfg_ar_scheduler import OmniCFGARScheduler

    scheduler = object.__new__(Yue2Scheduler)
    scheduler._pairs = {"pair": {}} if paired else {}
    scheduler._rejected = {}
    scheduler.requests = {}
    scheduler.waiting = create_request_queue(SchedulingPolicy.FCFS)
    called = []

    def advance(name):
        def run(self, throttle_prefills=False):
            called.append(name)
            return SchedulerOutput.make_empty()

        return run

    monkeypatch.setattr(OmniARScheduler, "schedule", advance("native"))
    monkeypatch.setattr(OmniCFGARScheduler, "schedule", advance("atomic"))
    scheduler.schedule()
    assert called == ["atomic" if paired else "native"]


def test_cfg1_sample_calls_original_sampler_directly(monkeypatch, device_history):
    model = Yue2ForCausalLM.__new__(Yue2ForCausalLM)
    torch.nn.Module.__init__(model)
    model._cfg_step = [{}, None]
    expected = SamplerOutput(torch.tensor([[2], [3]]), None)
    monkeypatch.setattr(Yue2Backbone, "sample", lambda *args, **kwargs: expected)
    assert model.sample(None, None, device_history=device_history) is expected


@pytest.mark.parametrize("limit", ["slots", "prefill", "kv", "chunked"])
def test_unfit_cfg_returns_request_error_without_admitting_negative(scheduler, monkeypatch, mocker, limit):
    from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
    from vllm.v1.engine import FinishReason

    prompt, params = prepare_song(encode, "style", "lyrics", cfg_scale=1.5)
    request = OmniRequest("bad", prompt["prompt_token_ids"], params, None)
    scheduler.requests = {"bad": request}
    scheduler.waiting = create_request_queue(SchedulingPolicy.FCFS)
    scheduler.waiting.add_request(request)
    scheduler.scheduler_config.enable_chunked_prefill = limit == "chunked"
    scheduler.max_num_running_reqs = scheduler.max_num_active_reqs = 1 if limit == "slots" else 4
    scheduler.max_num_scheduled_tokens = 1 if limit == "prefill" else 24576
    scheduler._capacity = 1 if limit == "kv" else 4096
    scheduler._add_negative(request)
    assert not scheduler._pairs and not scheduler._internal_ids
    assert list(scheduler._rejected) == ["bad"]

    def finish(self, ids, status):
        assert set(ids) == {"bad"} and status == RequestStatus.FINISHED_ERROR
        request.status = status
        self.requests.pop("bad")
        self.waiting.remove_requests([request])
        return [request]

    monkeypatch.setattr(OmniARScheduler, "finish_requests", finish)
    monkeypatch.setattr(Yue2SchedulerBase, "update_from_output", lambda *args: {})
    output = scheduler.update_from_output(mocker.Mock(spec=OmniSchedulerOutput, num_scheduled_tokens={}), None)
    assert output[0].outputs[0].finish_reason == FinishReason.ERROR
    assert "capacity" in output[0].outputs[0].stop_reason
    assert not scheduler.requests and not scheduler._rejected and not scheduler.waiting

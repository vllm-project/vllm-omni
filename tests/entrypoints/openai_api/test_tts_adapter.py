# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for the TTS serving adapter registry (RFC #4327).

Pure-Python registry/resolution logic; no model or GPU resources are loaded.
"""

import asyncio
import base64
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, call

import numpy as np
import pytest
import torch
from tokenizers import AddedToken, Regex, Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen2.tokenization_qwen2 import PRETOKENIZE_REGEX
from vllm.sampling_params import SamplingParams

from tests.helpers.stage_metadata import make_stage_metadata
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.stage_diffusion_client import StageDiffusionClient
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.engine.cfg_companion_tracker import CfgCompanionTracker
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState
from vllm_omni.engine.stage_pool import StagePool
from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech
from vllm_omni.entrypoints.openai.tts_adapters import (
    TTS_ADAPTER_REGISTRY,
    ARTTSAdapter,
    DiffusionTTSAdapter,
    SpeechServingContext,
    all_tts_model_types,
    detect_tts_model_type,
    resolve_adapter,
)
from vllm_omni.entrypoints.openai.tts_adapters import ming3_tts as ming3_tts_module
from vllm_omni.entrypoints.openai.tts_adapters import qwen3_tts as qwen3_tts_module
from vllm_omni.entrypoints.openai.tts_adapters.auk import AuKAdapter
from vllm_omni.entrypoints.openai.tts_adapters.base import (
    IncrementalInputNotReadyError,
    TTSCapabilities,
    resolve_stage_model_path,
)
from vllm_omni.entrypoints.openai.tts_adapters.covo_audio import CovoAudioAdapter
from vllm_omni.entrypoints.openai.tts_adapters.higgs_audio_v2 import HiggsAudioV2Adapter
from vllm_omni.entrypoints.openai.tts_adapters.indextts2 import (
    IndexTTS2Adapter,
    IndexTTS25Adapter,
    indextts2_conditioning_cache_salt,
)
from vllm_omni.entrypoints.openai.tts_adapters.ming3_audio_tts import Ming3AudioTTSAdapter
from vllm_omni.entrypoints.openai.tts_adapters.ming3_tts import Ming3TTSAdapter
from vllm_omni.entrypoints.openai.tts_adapters.ming_flash_omni_tts import MingFlashOmniTTSAdapter
from vllm_omni.entrypoints.openai.tts_adapters.moss_tts import (
    MossTTSAdapter,
    MossTTSNanoAdapter,
    _code_grid_cache_salt,
)
from vllm_omni.entrypoints.openai.tts_adapters.omnivoice import OmniVoiceAdapter
from vllm_omni.entrypoints.openai.tts_adapters.qwen3_tts import (
    Qwen3TTSAdapter,
)
from vllm_omni.entrypoints.openai.tts_adapters.step_audio2 import StepAudio2Adapter
from vllm_omni.entrypoints.openai.tts_adapters.voxtral import VoxtralTTSAdapter
from vllm_omni.entrypoints.openai.tts_adapters.yue2 import Yue2Adapter
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.indextts2 import prompt_utils
from vllm_omni.model_executor.models.indextts2.tokenizer_v2_5 import (
    INDEXTTS25_TOKENIZER_FILE,
)
from vllm_omni.model_executor.models.ming_flash_omni.reference_audio import unpack_reference_audio
from vllm_omni.model_executor.models.moss_tts import processor_loading as moss_processor_loading
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PRECOMPUTED_TEXT_IDS_KEY,
    build_assistant_text,
    build_instruct_text,
)
from vllm_omni.model_executor.stage_input_processors.auk import encoder2dit

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


# Every dedicated TTS model-type must have an adapter so the orchestrator's
# uniform ``self._adapter.build(...)`` dispatch covers it.
EXPECTED_MODEL_TYPES = {
    "chatterbox_original",
    "phonon",
    "qwen3_tts",
    "voxcpm2",
    "voxtral_tts",
    "fish_tts",
    "cosyvoice3",
    "omnivoice",
    "covo_audio",
    "ming_tts",
    "ming3_tts",
    "moss_tts_nano",
    "moss_tts",
    "higgs_audio_v2",
    "higgs_audio_v3",
    "glm_tts",
    "breeze_tts_2",
    "step_audio2",
    "indextts2",
    "indextts2_5",
    "auk",
    "gepard",
}


def test_all_model_types_registered():
    assert EXPECTED_MODEL_TYPES <= all_tts_model_types()


def test_registry_keyed_by_name():
    for name, cls in TTS_ADAPTER_REGISTRY.items():
        assert cls.name == name


def test_resolve_each_model_type():
    for model_type in EXPECTED_MODEL_TYPES:
        cls = resolve_adapter(model_type)
        assert cls is not None, model_type
        assert cls.name == model_type


def test_resolve_qwen3_tts_class():
    assert resolve_adapter("qwen3_tts") is Qwen3TTSAdapter


def test_resolve_unknown_returns_none():
    assert resolve_adapter("not_a_real_model") is None
    assert resolve_adapter(None) is None


@pytest.fixture
def auk_adapter(mocker):
    server = mocker.Mock(spec=OmniOpenAIServingSpeech)
    server._max_instructions_length = 4096
    server._validate_ref_audio_format.return_value = None
    server._resolve_ref_audio = AsyncMock(return_value=([0.1] * 480, 24000, "key"))
    return AuKAdapter(SpeechServingContext(server=server))


def test_auk_adapter_detection(mocker):
    assert detect_tts_model_type("encoder", "AuKForConditionalGeneration") == "auk"
    # ``encoder`` is shared with MiniMax H3, so AuK must not claim the stage key.
    assert AuKAdapter.stage_keys == frozenset()
    assert AuKAdapter.arch_identifies_entry_stage
    assert detect_tts_model_type("encoder", "MiniMaxH3Encoder") is None
    assert detect_tts_model_type("encoder", None) is None

    server = mocker.Mock(spec=OmniOpenAIServingSpeech)
    server._diffusion_mode = False
    server._tts_model_type = detect_tts_model_type("encoder", "AuKForConditionalGeneration")
    server._adapter = None
    server.engine_client = SimpleNamespace()

    adapter = OmniOpenAIServingSpeech._get_tts_adapter(server)
    assert isinstance(adapter, AuKAdapter)
    server._drop_shadowing_uploads.assert_called_once_with()


@pytest.mark.parametrize("vae_sample", [False, True])
def test_auk_source_length_default_and_complete_instruction(auk_adapter, vae_sample):
    request = OpenAICreateSpeechRequest(
        input="",
        ref_audio="reference.wav",
        ref_text="Accepted transcript",
        instructions="Change the pitch by one semitone.",
        extra_params={"sway": -0.5, "t_grid": [0, 0.25, 1], "vae_sample": vae_sample},
    )
    assert auk_adapter.validate(request) is None
    prepared = asyncio.run(auk_adapter.build(request, [], True))
    assert "Change the pitch by one semitone." in prepared.prompt["prompt"]
    assert "content to speak" not in prepared.prompt["prompt"]
    knobs = prepared.prompt["additional_information"]["auk"]
    assert knobs["gen_seconds"] is None
    assert knobs["vae_sample"] is vae_sample
    assert knobs["t_grid"] == [0, 0.25, 1]
    auk_adapter.ctx.server._resolve_ref_audio.assert_awaited_once_with("reference.wav")


@pytest.mark.parametrize(
    "t_grid",
    [
        [],
        [0.0],
        [0.0, 0.0],
        [0.5, 0.25],
        [0.0, float("nan")],
        [0.0, float("inf")],
        [0.0, 10**400],
        [0.0, "invalid"],
        "0,1",
    ],
)
def test_auk_rejects_invalid_t_grid_before_dispatch(auk_adapter, t_grid):
    request = OpenAICreateSpeechRequest(
        input="Say the following: 'target text'",
        duration_seconds=2,
        extra_params={"t_grid": t_grid},
    )

    error = auk_adapter.validate(request)

    assert error == "AuK extra_params.t_grid must contain at least two finite, strictly increasing values"
    auk_adapter.ctx.server._resolve_ref_audio.assert_not_awaited()


@pytest.mark.parametrize("name", ["num_inference_steps", "guidance_scale", "sway"])
@pytest.mark.parametrize("value", [None, [], {}, float("nan"), float("inf"), "NaN", "Infinity", 10**400])
def test_auk_rejects_invalid_numeric_knobs_before_dispatch(auk_adapter, name, value):
    request = OpenAICreateSpeechRequest(input="Say hello.", duration_seconds=1, extra_params={name: value})

    error = auk_adapter.validate(request)

    assert error is not None and f"extra_params.{name}" in error
    auk_adapter.ctx.server._resolve_ref_audio.assert_not_awaited()


@pytest.mark.parametrize("value", [None, "false", 0, 1, [], {}])
def test_auk_rejects_nonboolean_vae_sample_before_dispatch(auk_adapter, value):
    request = OpenAICreateSpeechRequest(input="Say hello.", duration_seconds=1, extra_params={"vae_sample": value})

    assert auk_adapter.validate(request) == "AuK extra_params.vae_sample must be a boolean"
    auk_adapter.ctx.server._resolve_ref_audio.assert_not_awaited()


@pytest.mark.parametrize("steps", [0, -1])
def test_auk_rejects_nonpositive_step_count(auk_adapter, steps):
    request = OpenAICreateSpeechRequest(
        input="Say hello.", duration_seconds=1, extra_params={"num_inference_steps": steps}
    )

    assert auk_adapter.validate(request) == "AuK extra_params.num_inference_steps must resolve to a positive integer"


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"num_inference_steps": "4", "guidance_scale": "1.5", "sway": "-0.5"},
        {"num_inference_steps": True, "guidance_scale": True, "sway": True},
        {"num_inference_steps": 4.9},
    ],
)
def test_auk_numeric_knob_defaults_and_coercions(auk_adapter, extra):
    request = OpenAICreateSpeechRequest(input="Say hello.", duration_seconds=1, extra_params=extra)
    defaults = [SamplingParams(max_tokens=1), OmniDiffusionSamplingParams(num_inference_steps=32, guidance_scale=2.0)]

    assert auk_adapter.validate(request) is None
    prepared = asyncio.run(auk_adapter.build(request, defaults, False))
    updated = auk_adapter.apply_sampling_overrides(defaults, request)

    assert updated[1].num_inference_steps == int(extra.get("num_inference_steps", 32))
    assert updated[1].guidance_scale == float(extra.get("guidance_scale", 2.0))
    assert prepared.prompt["additional_information"]["auk"]["sway"] == float(extra.get("sway", -1.0))
    assert prepared.prompt["additional_information"]["auk"]["vae_sample"] is False
    assert defaults[1].num_inference_steps == 32
    assert defaults[1].guidance_scale == 2.0


@pytest.mark.parametrize(
    ("task_type", "expected_instruction"),
    [
        ("CustomVoice", 'Say the following: "target text"'),
        ("Base", 'Say the following with the same voice: "target text"'),
    ],
)
def test_auk_task_type_normalizes_benchmark_text(auk_adapter, task_type, expected_instruction, mocker):
    warning_once = mocker.patch("vllm_omni.entrypoints.openai.tts_adapters.auk.logger.warning_once")
    request = OpenAICreateSpeechRequest(
        input="target text",
        task_type=task_type,
        duration_seconds=2,
        ref_audio="reference.wav" if task_type == "Base" else None,
    )

    server = mocker.Mock(spec=OmniOpenAIServingSpeech)
    server._validate_speech_sample_rate.return_value = None
    server._get_tts_adapter.return_value = auk_adapter
    assert OmniOpenAIServingSpeech._validate_tts_request(server, request) is None

    assert request.input == ""
    assert request.instructions == expected_instruction
    assert request.task_type is None
    warning_once.assert_called_once()
    assert "prefer a complete `instructions` prompt" in warning_once.call_args.args[0]

    auk_adapter.normalize(request)

    assert request.instructions == expected_instruction
    warning_once.assert_called_once()


def test_auk_task_type_quotes_embedded_delimiters(auk_adapter):
    request = OpenAICreateSpeechRequest(
        input='It\'s called "AuK"\\Flash',
        task_type="CustomVoice",
        duration_seconds=2,
    )

    auk_adapter.normalize(request)

    assert request.instructions == 'Say the following: "It\'s called \\"AuK\\"\\\\Flash"'
    assert request.task_type is None


def test_auk_task_type_preserves_explicit_instructions(auk_adapter, mocker):
    warning_once = mocker.patch("vllm_omni.entrypoints.openai.tts_adapters.auk.logger.warning_once")
    warning = mocker.patch("vllm_omni.entrypoints.openai.tts_adapters.auk.logger.warning")
    request = OpenAICreateSpeechRequest(
        input="target text",
        task_type="Base",
        instructions="Use this complete AuK instruction.",
        duration_seconds=2,
    )

    server = mocker.Mock(spec=OmniOpenAIServingSpeech)
    server._validate_speech_sample_rate.return_value = None
    server._get_tts_adapter.return_value = auk_adapter
    assert OmniOpenAIServingSpeech._validate_tts_request(server, request) is None

    assert request.input == ""
    assert request.instructions == "Use this complete AuK instruction."
    assert request.task_type is None
    warning_once.assert_called_once()
    warning.assert_called_once()
    assert "without applying another task template" in warning.call_args.args[0]


def test_auk_task_type_does_not_double_wrap_preformatted_input(auk_adapter, mocker):
    warning_once = mocker.patch("vllm_omni.entrypoints.openai.tts_adapters.auk.logger.warning_once")
    warning = mocker.patch("vllm_omni.entrypoints.openai.tts_adapters.auk.logger.warning")
    instruction = "Say the following with the same voice: 'target text'"
    request = OpenAICreateSpeechRequest(
        input=instruction,
        task_type="Base",
        duration_seconds=2,
        ref_audio="reference.wav",
    )
    server = mocker.Mock(spec=OmniOpenAIServingSpeech)
    server._validate_speech_sample_rate.return_value = None
    server._get_tts_adapter.return_value = auk_adapter

    assert OmniOpenAIServingSpeech._validate_tts_request(server, request) is None

    assert request.input == ""
    assert request.instructions == instruction
    assert request.task_type is None
    warning_once.assert_called_once()
    warning.assert_called_once()
    assert "already contains a complete task instruction" in warning.call_args.args[0]


def test_auk_sampling_overrides_reach_stage1_pipeline(auk_adapter, mocker):
    """Exercise one request from the Speech adapter through stage-1 admission."""

    class RecordingDiffusionStage:
        stage_type = "diffusion"
        final_output = True
        engine_input_source = [0]
        requires_multimodal_data = False
        custom_process_input_func = staticmethod(encoder2dit)

        def __init__(self) -> None:
            self.request: OmniDiffusionRequest | None = None

        async def add_request_async(self, request_id, prompt, sampling_params, **_kwargs) -> None:
            # Match the stage-client wire boundary and the receiving diffusion
            # process, where params are serialized then reconstructed before
            # creating the request consumed by the pipeline.
            wire_params = StageDiffusionClient._sampling_params_to_dict(sampling_params)
            self.request = OmniDiffusionRequest(
                prompt=prompt,
                sampling_params=OmniDiffusionSamplingParams.from_dict(wire_params),
                request_id=request_id,
            )

    defaults = [SamplingParams(max_tokens=1), OmniDiffusionSamplingParams(seed=0, num_inference_steps=32)]
    request = OpenAICreateSpeechRequest(
        input="",
        instructions='Generate speech based on the following description: "A calm voice". The content to speak is: "Hello".',
        duration_seconds=2,
        seed=9,
        extra_params={
            "num_inference_steps": 4,
            "guidance_scale": 1.5,
            "sway": -0.5,
            "t_grid": [0.0, 0.25, 1.0],
            "vae_sample": True,
        },
    )
    prepared = asyncio.run(auk_adapter.build(request, defaults, False))
    updated = auk_adapter.apply_sampling_overrides(defaults, request)
    assert defaults[1].num_inference_steps == 32
    assert defaults[1].seed == 0
    assert updated[0].max_tokens == 1

    source_stage = SimpleNamespace(
        stage_type="llm",
        final_output=False,
        get_kv_sender_info=lambda: None,
        get_payload_sender_info=lambda: None,
    )
    diffusion_stage = RecordingDiffusionStage()
    orchestrator = object.__new__(Orchestrator)
    orchestrator.stage_pools = [StagePool(0, source_stage), StagePool(1, diffusion_stage)]
    orchestrator.stage_metadata = [
        make_stage_metadata(),
        make_stage_metadata(
            stage_id=1,
            stage_type="diffusion",
            final_output=True,
            engine_input_source=diffusion_stage.engine_input_source,
            custom_process_input_func=diffusion_stage.custom_process_input_func,
        ),
    ]
    orchestrator._cfg_tracker = CfgCompanionTracker()
    orchestrator.duplex_control_plane = None
    orchestrator._running_counter = None

    req_state = OrchestratorRequestState(
        request_id="auk-sampling-override",
        prompt=prepared.prompt,
        sampling_params_list=updated,
        final_stage_id=1,
    )
    encoder_output = SimpleNamespace(
        request_id=req_state.request_id,
        finished=True,
        multimodal_output={"hidden_states": {"output": torch.ones(3, 4)}},
        outputs=[],
    )
    asyncio.run(Orchestrator._forward_to_next_stage(orchestrator, req_state.request_id, 0, encoder_output, req_state))

    received = diffusion_stage.request
    assert received is not None
    assert received.prompt["prompt_embeds"].shape == (3, 4)
    assert received.prompt["additional_information"]["auk"] == {
        "gen_seconds": 2,
        "sway": -0.5,
        "t_grid": [0.0, 0.25, 1.0],
        "vae_sample": True,
        "has_audio": False,
    }
    assert received.sampling_params.num_inference_steps == 4
    assert received.sampling_params.guidance_scale == 1.5
    assert received.sampling_params.guidance_scale_provided is True
    assert received.sampling_params.seed == 9

    runner = mocker.Mock(spec=DiffusionModelRunner)
    runner.device = torch.device("cpu")
    DiffusionModelRunner._initialize_generator(runner, received.sampling_params)
    assert received.sampling_params.generator.initial_seed() == 9

    pipeline_params = DiffusionRequestBatch(requests=[received]).sampling_params
    assert pipeline_params is received.sampling_params
    assert pipeline_params.generator.initial_seed() == 9


def test_auk_instructions_take_precedence_over_input(auk_adapter, mocker):
    warning = mocker.patch("vllm_omni.entrypoints.openai.tts_adapters.auk.logger.warning")
    request = OpenAICreateSpeechRequest(
        input="ignored input",
        instructions='Generate speech based on the following description: "Speak warmly". The content to speak is: "Hello".',
        duration_seconds=2,
    )
    assert auk_adapter.validate(request) is None
    prepared = asyncio.run(auk_adapter.build(request, [], False))
    prompt = prepared.prompt
    assert 'Generate speech based on the following description: "Speak warmly".' in prompt["prompt"]
    assert 'The content to speak is: "Hello".' in prompt["prompt"]
    assert "|<no_prompt_audio>|" in prompt["prompt"]
    assert prompt["additional_information"]["auk"]["gen_seconds"] == 2
    warning.assert_called_once()
    assert "using the complete `instructions`" in warning.call_args.args[0]


def test_auk_input_only_is_treated_as_complete_instruction(auk_adapter, mocker):
    warning = mocker.patch("vllm_omni.entrypoints.openai.tts_adapters.auk.logger.warning")
    request = OpenAICreateSpeechRequest(
        input="Say the following with the same voice: 'Hello world.'",
        ref_audio="reference.wav",
        duration_seconds=2,
    )
    assert auk_adapter.validate(request) is None
    prepared = asyncio.run(auk_adapter.build(request, [], True))
    assert "Say the following with the same voice: 'Hello world.'" in prepared.prompt["prompt"]
    assert warning.call_count == 1
    assert 'Prefer `input=""`' in warning.call_args.args[0]


def test_auk_complete_instruction_does_not_require_spoken_text(auk_adapter):
    request = OpenAICreateSpeechRequest(
        input="",
        instructions="Replace 'morning' with 'evening' in the source recording.",
        ref_audio="reference.wav",
    )
    assert auk_adapter.validate(request) is None
    prepared = asyncio.run(auk_adapter.build(request, [], True))
    assert prepared.prompt["prompt"].count("Replace 'morning'") == 1
    assert "Generate speech based on" not in prepared.prompt["prompt"]
    assert prepared.prompt["additional_information"]["auk"]["gen_seconds"] is None


def test_stage_model_path_prefers_typed_override():
    engine_client = SimpleNamespace(
        stage_configs=[
            SimpleNamespace(engine_args=SimpleNamespace(model="legacy-stage-model")),
            SimpleNamespace(
                model_config=SimpleNamespace(model="typed-stage-model"),
            ),
        ],
        model="served-model",
    )

    assert resolve_stage_model_path(engine_client) == "typed-stage-model"


def test_stage_model_path_falls_back_to_legacy_then_served_model():
    legacy_client = SimpleNamespace(
        stage_configs=[SimpleNamespace(engine_args=SimpleNamespace(model="legacy-stage-model"))],
        model="served-model",
    )
    served_client = SimpleNamespace(stage_configs=[SimpleNamespace()], model="served-model")

    assert resolve_stage_model_path(legacy_client) == "legacy-stage-model"
    assert resolve_stage_model_path(served_client) == "served-model"


def test_voxcpm2_resolves():
    """VoxCPM2 (the served ``latent_generator`` model) resolves cleanly.

    Detection never returns the legacy ``voxcpm`` type, so there is no shared
    stage-key ambiguity to resolve.
    """
    assert resolve_adapter("voxcpm2") is not None
    assert resolve_adapter("voxcpm") is None


def test_all_adapters_are_ar_or_diffusion():
    for cls in TTS_ADAPTER_REGISTRY.values():
        assert issubclass(cls, (ARTTSAdapter, DiffusionTTSAdapter))
        assert cls.backend in ("ar", "diffusion")


@pytest.mark.parametrize("adapter_cls", [MossTTSAdapter, MossTTSNanoAdapter])
def test_moss_tts_applies_request_max_new_tokens(adapter_cls):
    adapter = adapter_cls(SimpleNamespace(server=object()))
    stage_defaults = [SimpleNamespace(max_tokens=4096)]

    overridden = adapter.apply_sampling_overrides(
        stage_defaults,
        SimpleNamespace(max_new_tokens=512),
    )

    assert overridden[0].max_tokens == 512
    assert stage_defaults[0].max_tokens == 4096


def _build_moss_tts_request(adapter_cls, mocker, *, request_seed):
    server = mocker.Mock()
    adapter = adapter_cls(SpeechServingContext(server=server))
    adapter._build_moss_tts_params = mocker.AsyncMock(return_value={})
    request = OpenAICreateSpeechRequest(input="hello", seed=request_seed)

    return asyncio.run(
        adapter.build(
            request,
            [SamplingParams(seed=42)],
            has_inline_ref_audio=False,
        )
    )


@pytest.mark.parametrize(
    ("adapter_cls", "expect_accumulate"),
    [(MossTTSAdapter, False), (MossTTSNanoAdapter, True)],
)
def test_moss_tts_accumulate_nonstreaming_follows_adapter_flag(adapter_cls, expect_accumulate, mocker):
    prepared = _build_moss_tts_request(adapter_cls, mocker, request_seed=7)

    assert adapter_cls.accumulate_nonstreaming is expect_accumulate
    assert prepared.output_policy.accumulate_nonstreaming is expect_accumulate


# Full-family coverage pins the adapter contract; only Nano consumes this seed end to end today.
@pytest.mark.parametrize("adapter_cls", [MossTTSAdapter, MossTTSNanoAdapter])
@pytest.mark.parametrize("request_seed", [0, 1234])
def test_moss_tts_request_seed_overrides_stage_default(adapter_cls, request_seed, mocker):
    prepared = _build_moss_tts_request(
        adapter_cls,
        mocker,
        request_seed=request_seed,
    )

    assert prepared.tts_params["seed"] == [request_seed]


@pytest.mark.parametrize("adapter_cls", [MossTTSAdapter, MossTTSNanoAdapter])
def test_moss_tts_seed_falls_back_to_stage_default(adapter_cls, mocker):
    prepared = _build_moss_tts_request(
        adapter_cls,
        mocker,
        request_seed=None,
    )

    assert prepared.tts_params["seed"] == [42]


@pytest.mark.parametrize(
    "variant,ref_text,mode",
    [
        ("local", " Reference. ", "continuation"),
        ("local", None, "generation"),
        ("local", "  ", "generation"),
        ("tts", "Reference.", "generation"),
    ],
)
@pytest.mark.parametrize("token_count", [None, 64])
def test_moss_reference_transcript_mode(variant, ref_text, mode, token_count, mocker):
    import torch

    reference = [torch.ones((3, 12), dtype=torch.int64)]
    unified = torch.arange(52, dtype=torch.int64).reshape(1, 4, 13)
    processor = mocker.Mock(return_value={"input_ids": unified})
    server = mocker.Mock(
        _moss_variant="local",
        uploaded_speakers={
            "speaker": {"embedding_source": "audio", "created_at": 123, "file_path": "/test.safetensors"}
        },
    )
    server._voice_created_at.return_value = 123
    request = OpenAICreateSpeechRequest(
        input="Target.",
        ref_text=ref_text,
        language="English",
        voice="Speaker",
        seed=0,
        max_new_tokens=2048,
        token_count=token_count,
    )
    adapter = MossTTSAdapter(SpeechServingContext(server=server))

    adapter._moss_variant = variant
    mocker.patch.object(adapter, "_get_moss_processor", return_value=processor)
    mocker.patch.object(
        adapter, "_encode_moss_references", new=mocker.AsyncMock(return_value=(reference, {0: "reference-key"}))
    )

    prepared = asyncio.run(adapter.build(request, [], has_inline_ref_audio=False))

    duration = {"tokens": token_count} if variant == "local" and token_count is not None else {}
    if mode == "continuation" and token_count is not None:
        duration["tokens"] = 67
    if mode == "continuation":
        assert prepared.tts_params["meta"] == {"ref_code_len": 3}
        processor.build_user_message.assert_called_once_with(text="Reference. Target.", language="English", **duration)
        processor.build_assistant_message.assert_called_once_with(audio_codes_list=reference)
        conversation = [processor.build_user_message.return_value, processor.build_assistant_message.return_value]
    else:
        assert "meta" not in prepared.tts_params
        processor.build_user_message.assert_called_once_with(
            text="Target.", language="English", reference=reference, **duration
        )
        processor.build_assistant_message.assert_not_called()
        conversation = [processor.build_user_message.return_value]
    processor.assert_called_once_with(conversations=[conversation], mode=mode)
    assert prepared.prompt["prompt_token_ids"] == unified[0, :, 0].tolist()
    assert torch.equal(prepared.tts_params["codes"]["ref"], unified[0, :, 1:])
    assert prepared.tts_params["max_new_frames"] == [2048]
    assert prepared.tts_params["ref_audio_cache_key"] == "reference-key"
    assert prepared.tts_params["voice_name"] == ["speaker"]
    assert prepared.tts_params["voice_created_at"] == [123]
    assert prepared.tts_params["seed"] == [0]
    assert prepared.prompt["cache_salt"]
    assert request.input == "Target."


def test_moss_code_grid_cache_salt():
    import torch

    pad = torch.full((1, 12), 1024)
    reference = torch.arange(36).reshape(3, 12)

    def grid(lead, tail, ref=reference):
        return torch.cat([pad.expand(lead, -1), ref, pad.expand(tail, -1)])

    salt = _code_grid_cache_salt(grid(12, 40))
    # Trailing padding follows the text length.
    assert _code_grid_cache_salt(grid(12, 7)) == salt
    # The reference codes and their rows are Talker inputs.
    assert _code_grid_cache_salt(grid(13, 40)) != salt
    assert _code_grid_cache_salt(grid(12, 40, reference + 1)) != salt


def test_moss_salt_shares_reference_across_texts(mocker):
    import torch

    def process(*, conversations, mode):
        message = conversations[0][0]
        tail = len(message["text"]) + len(message.get("language", ""))
        codes = torch.cat([torch.full((2, 12), 1024), message["reference"][0], torch.full((tail, 12), 1024)])
        return {"input_ids": [torch.cat([torch.zeros((len(codes), 1), dtype=torch.int64), codes], dim=1)]}

    processor = mocker.Mock(side_effect=process)
    processor.build_user_message.side_effect = lambda **kwargs: kwargs
    adapter = MossTTSAdapter(SpeechServingContext(server=mocker.Mock()))
    adapter._moss_variant = "local"
    mocker.patch.object(adapter, "_get_moss_processor", return_value=processor)

    def salt(reference, **fields):
        mocker.patch.object(
            adapter, "_encode_moss_references", new=mocker.AsyncMock(return_value=([reference], {0: "key"}))
        )
        request = OpenAICreateSpeechRequest(ref_audio="file:///reference.wav", **fields)
        return asyncio.run(adapter.build(request, [], has_inline_ref_audio=True)).prompt["cache_salt"]

    voice = torch.ones((3, 12), dtype=torch.int64)
    hello = salt(voice, input="Hello.")
    assert salt(voice, input="A longer target.", language="English") == hello
    assert salt(voice + 1, input="Hello.") != hello


def _moss_adapter_with_stage_configs(stage_configs, mocker, model="OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5"):
    engine_client = SimpleNamespace(
        model_config=SimpleNamespace(model=model),
        stage_configs=stage_configs,
    )
    server = mocker.Mock(api_server_shared_dir=None)  # one API process
    return MossTTSAdapter(SpeechServingContext(server=server, engine_client=engine_client))


def _moss_cuda_available(mocker, device_count=8):
    platform = mocker.patch("vllm_omni.platforms.current_omni_platform")
    platform.is_npu.return_value = False
    platform.get_device_count.return_value = device_count
    platform.device_type = "cuda"
    platform.get_torch_device.side_effect = lambda index: torch.device("cuda", index)


@pytest.mark.parametrize(
    "stage_configs,expected",
    [
        # Follows the code2wav stage's first device.
        (
            [
                SimpleNamespace(model_stage="moss_tts_local", runtime_config=SimpleNamespace(devices="0")),
                SimpleNamespace(model_stage="moss_tts_local_codec", runtime_config=SimpleNamespace(devices="3")),
            ],
            "cuda:3",
        ),
        # No codec-named stage: anchors on the last stage of the pipeline.
        (
            [
                SimpleNamespace(model_stage="talker", runtime_config=SimpleNamespace(devices="1")),
                SimpleNamespace(model_stage="decoder", runtime_config=SimpleNamespace(devices="2")),
            ],
            "cuda:2",
        ),
        # Multi-device codec stage pins replica 0 on the first device.
        (
            [
                SimpleNamespace(model_stage="moss_tts_local_codec", runtime_config=SimpleNamespace(devices="5,6")),
            ],
            "cuda:5",
        ),
        # No explicit pinning anywhere: stage worker defaults to cuda:0.
        (
            [SimpleNamespace(model_stage="moss_tts_local_codec", runtime_config=SimpleNamespace(devices=None))],
            "cuda:0",
        ),
    ],
)
def test_moss_ref_encoder_device_follows_codec_stage(stage_configs, expected, mocker):
    import torch

    _moss_cuda_available(mocker)
    adapter = _moss_adapter_with_stage_configs(stage_configs, mocker)
    assert adapter._resolve_ref_encoder_device() == torch.device(expected)


def test_moss_ref_encoder_device_accepts_dict_runtime(mocker):
    import torch

    _moss_cuda_available(mocker)
    adapter = _moss_adapter_with_stage_configs(
        [SimpleNamespace(model_stage="moss_tts_local_codec", runtime={"devices": "2"})],
        mocker,
    )
    assert adapter._resolve_ref_encoder_device() == torch.device("cuda:2")


def test_moss_ref_encoder_device_cpu_when_cuda_unavailable(mocker):
    import torch

    _moss_cuda_available(mocker, device_count=0)
    adapter = _moss_adapter_with_stage_configs(
        [SimpleNamespace(model_stage="moss_tts_local_codec", runtime_config=SimpleNamespace(devices="3"))],
        mocker,
    )
    assert adapter._resolve_ref_encoder_device() == torch.device("cpu")


def test_moss_ref_encoder_device_cpu_when_index_out_of_range(mocker):
    import torch

    _moss_cuda_available(mocker, device_count=2)
    adapter = _moss_adapter_with_stage_configs(
        [SimpleNamespace(model_stage="moss_tts_local_codec", runtime_config=SimpleNamespace(devices="5"))],
        mocker,
    )
    assert adapter._resolve_ref_encoder_device() == torch.device("cpu")


def test_moss_get_processor_places_audio_tokenizer_on_codec_stage_device(mocker):
    import torch

    _moss_cuda_available(mocker)
    adapter = _moss_adapter_with_stage_configs(
        [SimpleNamespace(model_stage="moss_tts_local_codec", runtime_config=SimpleNamespace(devices="3"))],
        mocker,
    )
    audio_tokenizer = mocker.Mock()
    audio_tokenizer.to.return_value = audio_tokenizer
    processor = SimpleNamespace(audio_tokenizer=audio_tokenizer)
    load_processor = mocker.patch(
        "vllm_omni.entrypoints.openai.tts_adapters.moss_tts.load_moss_processor", return_value=processor
    )

    assert adapter._get_moss_processor() is processor
    audio_tokenizer.to.assert_called_once_with(torch.device("cuda", 3))
    audio_tokenizer.eval.assert_called_once_with()
    # Lazy cache: no re-load / re-placement on the second call.
    assert adapter._get_moss_processor() is processor
    load_processor.assert_called_once()
    audio_tokenizer.to.assert_called_once()


@pytest.mark.parametrize(
    ("model", "class_reference"),
    [
        ("OpenMOSS-Team/MOSS-TTS", "processing_moss_tts.MossTTSDelayProcessor"),
        ("OpenMOSS-Team/MOSS-TTS-v1.5", "processing_moss_tts.MossTTSDelayProcessor"),
        ("OpenMOSS-Team/MOSS-TTSD-v1.0", "processing_moss_tts.MossTTSDelayProcessor"),
        ("OpenMOSS-Team/MOSS-SoundEffect", "processing_moss_tts.MossTTSDelayProcessor"),
        ("OpenMOSS-Team/MOSS-VoiceGenerator", "processing_moss_tts.MossTTSDelayProcessor"),
        ("OpenMOSS-Team/MOSS-TTS-Local-Transformer", "processing_moss_tts.MossTTSDelayProcessor"),
        ("OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5", "processing_moss_tts.MossTTSLocalProcessor"),
    ],
)
def test_moss_get_processor_loads_checkpoint_class_not_auto_processor(mocker, tmp_path, model, class_reference):
    # AutoProcessor passes these checkpoints a ``revision`` kwarg that they reject (#9717).
    adapter = _moss_adapter_with_stage_configs([], mocker, model=model)
    config_file = tmp_path / "processor_config.json"
    config_file.write_text(json.dumps({"auto_map": {"AutoProcessor": class_reference}}), encoding="utf-8")
    config_lookup = mocker.patch.object(moss_processor_loading, "cached_file", return_value=str(config_file))
    auto_processor = mocker.patch("transformers.AutoProcessor.from_pretrained")
    class_lookup = mocker.patch.object(moss_processor_loading, "get_class_from_dynamic_module")
    checkpoint_from_pretrained = class_lookup.return_value.from_pretrained
    processor = object()
    checkpoint_from_pretrained.return_value = processor

    assert adapter._get_moss_processor() is processor
    config_lookup.assert_called_once_with(model, "processor_config.json", _raise_exceptions_for_missing_entries=False)
    class_lookup.assert_called_once_with(class_reference, model)
    # Any other kwarg would reach ProcessorMixin.__init__ through the checkpoint's from_pretrained.
    checkpoint_from_pretrained.assert_called_once_with(model, trust_remote_code=True)
    auto_processor.assert_not_called()


@pytest.mark.parametrize(
    "variant,graphs_env,prepares",
    [("local", None, False), ("local", "1", True), ("local", "0", False), ("realtime", "1", False)],
)
def test_moss_warmup_prepares_the_reference_encoder(variant, graphs_env, prepares, mocker, monkeypatch):
    if graphs_env is None:
        monkeypatch.delenv("VLLM_OMNI_MOSS_REF_GRAPHS", raising=False)
    else:
        monkeypatch.setenv("VLLM_OMNI_MOSS_REF_GRAPHS", graphs_env)
    adapter = _moss_adapter_with_stage_configs([], mocker)
    adapter._moss_variant = variant
    encoder = mocker.Mock()
    mocker.patch.object(adapter, "_get_moss_ref_encoder", return_value=encoder)
    asyncio.run(adapter.warmup())
    assert encoder.prepare.called is prepares


def test_moss_warmup_failure_does_not_stop_startup(mocker, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_MOSS_REF_GRAPHS", "1")
    adapter = _moss_adapter_with_stage_configs([], mocker)
    encoder = mocker.Mock()
    encoder.prepare.side_effect = RuntimeError("capture failed")
    mocker.patch.object(adapter, "_get_moss_ref_encoder", return_value=encoder)
    asyncio.run(adapter.warmup())
    encoder.prepare.assert_called_once_with()


def test_moss_shared_encoder_startup_failure_stops_api_startup(mocker, monkeypatch):
    monkeypatch.setenv("VLLM_OMNI_MOSS_REF_GRAPHS", "1")
    from vllm_omni.model_executor.models.moss_tts.shared_reference_encoder import SharedReferenceEncoderStartupError

    adapter = _moss_adapter_with_stage_configs([], mocker)
    encoder = mocker.Mock()
    encoder.prepare.side_effect = SharedReferenceEncoderStartupError("still compiling")
    mocker.patch.object(adapter, "_get_moss_ref_encoder", return_value=encoder)
    with pytest.raises(SharedReferenceEncoderStartupError):
        asyncio.run(adapter.warmup())


def test_qwen3_tts_metadata():
    assert Qwen3TTSAdapter.backend == "ar"
    assert issubclass(Qwen3TTSAdapter, ARTTSAdapter)


def _qwen3_tts_warmup_adapter(variant, default_speaker=None):
    server = SimpleNamespace(
        model_name="test-qwen3-tts",
        _tts_stage=None,
        _generate_audio_bytes=AsyncMock(return_value=(b"wav", "audio/wav")),
        uploaded_speakers={},
        _max_instructions_length=4096,
        _validate_ref_audio_format=lambda _ref_audio: None,
        _get_available_speakers=lambda: {"alice"},
    )
    engine_client = SimpleNamespace(
        model_config=SimpleNamespace(
            model=f"/models/qwen3-tts-{variant.lower() if variant else 'unknown'}",
            hf_config=SimpleNamespace(
                tts_model_type=variant,
                talker_config=SimpleNamespace(hidden_size=8),
            ),
        )
    )
    server.engine_client = engine_client
    adapter = Qwen3TTSAdapter(SimpleNamespace(server=server, engine_client=engine_client))
    adapter.capabilities = TTSCapabilities(
        supported_speakers=frozenset({default_speaker} if default_speaker else set()),
        default_speaker=default_speaker,
    )
    original_generate = server._generate_audio_bytes

    async def validate_then_generate(request, request_id=None):
        error = adapter.validate(request)
        assert error is None, error
        return await original_generate(request, request_id=request_id)

    server._generate_audio_bytes = AsyncMock(side_effect=validate_then_generate)
    return adapter, server


def test_qwen3_tts_warmup_ref_audio_is_an_in_memory_wav():
    data_uri = qwen3_tts_module._make_warmup_ref_audio()
    prefix, payload = data_uri.split(",", 1)
    assert prefix == "data:audio/wav;base64"
    assert base64.b64decode(payload)[:4] == b"RIFF"


def test_qwen3_tts_base_warmup_skips_embedding_when_hidden_size_is_unavailable():
    adapter, server = _qwen3_tts_warmup_adapter("Base")
    server.engine_client.model_config.hf_config.talker_config = {"codec_language_id": {"english": 2050}}

    asyncio.run(adapter.warmup())

    server._generate_audio_bytes.assert_awaited_once()
    call = server._generate_audio_bytes.call_args
    assert call.kwargs["request_id"] == "qwen3-tts-warmup-ref-audio"


def test_qwen3_tts_base_warmup_covers_reference_and_embedding_paths(mocker):
    mocker.patch.object(
        qwen3_tts_module,
        "_make_warmup_ref_audio",
        return_value="data:audio/wav;base64,warmup",
    )
    adapter, server = _qwen3_tts_warmup_adapter("Base")

    asyncio.run(adapter.warmup())

    calls = server._generate_audio_bytes.call_args_list
    assert [call.kwargs["request_id"] for call in calls] == [
        "qwen3-tts-warmup-ref-audio",
        "qwen3-tts-warmup-speaker-embedding",
    ]
    requests = [call.args[0] for call in calls]
    assert requests[0].task_type == "Base"
    assert requests[0].ref_audio == "data:audio/wav;base64,warmup"
    assert requests[0].ref_text == "Warmup reference."
    assert requests[0].max_new_tokens == 2
    assert requests[1].task_type == "Base"
    assert len(requests[1].speaker_embedding) == 8
    assert requests[1].max_new_tokens == 2


@pytest.mark.parametrize("default_speaker", [None, "alice"])
def test_qwen3_tts_custom_voice_warmup_uses_default_speaker(default_speaker):
    adapter, server = _qwen3_tts_warmup_adapter("CustomVoice", default_speaker=default_speaker)

    asyncio.run(adapter.warmup())

    if default_speaker is None:
        server._generate_audio_bytes.assert_not_awaited()
        return
    server._generate_audio_bytes.assert_awaited_once()
    call = server._generate_audio_bytes.call_args
    request = call.args[0]
    assert call.kwargs["request_id"] == "qwen3-tts-warmup-custom-voice"
    assert request.task_type == "CustomVoice"
    assert request.voice is None


def test_qwen3_tts_voice_design_warmup_uses_instructions():
    adapter, server = _qwen3_tts_warmup_adapter("VoiceDesign")

    asyncio.run(adapter.warmup())

    server._generate_audio_bytes.assert_awaited_once()
    call = server._generate_audio_bytes.call_args
    request = call.args[0]
    assert call.kwargs["request_id"] == "qwen3-tts-warmup-voice-design"
    assert request.task_type == "VoiceDesign"
    assert request.instructions == "Speak clearly in a calm, natural voice."


def test_qwen3_tts_warmup_skips_unknown_variant():
    adapter, server = _qwen3_tts_warmup_adapter(None)

    asyncio.run(adapter.warmup())

    server._generate_audio_bytes.assert_not_awaited()


def test_qwen3_tts_warmup_failure_stops_startup():
    adapter, server = _qwen3_tts_warmup_adapter("VoiceDesign")
    server._generate_audio_bytes.side_effect = RuntimeError("warmup failed")

    with pytest.raises(RuntimeError, match="warmup failed"):
        asyncio.run(adapter.warmup())


def test_qwen3_tts_build_constructs_prepared_request():
    server = SimpleNamespace(_tts_executor=None, _tts_tokenizer=None, uploaded_speakers={})
    engine_client = SimpleNamespace(model_config=SimpleNamespace())
    adapter = Qwen3TTSAdapter(SimpleNamespace(server=server, engine_client=engine_client))
    adapter.capabilities = TTSCapabilities(
        supported_speakers=frozenset({"vivian", "alice"}),
        default_speaker="vivian",
    )

    async def estimate_prompt_len(_tts_params):
        return 3

    adapter._estimate_prompt_len_async = estimate_prompt_len
    request = OpenAICreateSpeechRequest(input="hello")

    prepared = asyncio.run(adapter.build(request, [], False))

    assert prepared.prompt["prompt_token_ids"] == [1, 1, 1]
    assert prepared.prompt["additional_information"] is prepared.tts_params
    assert prepared.tts_params["text"] == ["hello"]
    assert prepared.tts_params["speaker"] == ["vivian"]
    assert prepared.model_type == "CustomVoice"


class TestQwen3TTSIncrementalInput:
    """Adapter lifecycle and token delivery, using a small in-memory tokenizer."""

    @pytest.fixture
    def tokenizer(self):
        byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
        vocab = {token: index for index, token in enumerate(sorted(byte_level.alphabet()))}
        merges = []
        for text in ("assistant", "\n\n", "Hello", "自动驾驶"):
            encoded = byte_level.pre_tokenize_str(text)[0][0]
            left = encoded[0]
            for right in encoded[1:]:
                if left + right not in vocab:
                    merges.append((left, right))
                    vocab[left + right] = len(vocab)
                left += right
        backend = Tokenizer(BPE(vocab=vocab, merges=merges))
        backend.decoder = decoders.ByteLevel()
        backend.normalizer = normalizers.NFC()
        backend.pre_tokenizer = pre_tokenizers.Sequence(
            [pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated"), byte_level]
        )
        backend.add_special_tokens(
            [AddedToken(content, normalized=False, special=True) for content in ("<|im_start|>", "<|im_end|>")]
        )
        return PreTrainedTokenizerFast(tokenizer_object=backend)

    @pytest.fixture
    def adapter_context(self, tokenizer, mocker):
        server = SimpleNamespace(
            _tts_executor=None,
            _tts_tokenizer=tokenizer,
            _tts_stage=None,
            uploaded_speakers={},
            _voice_created_at=mocker.Mock(return_value=0),
            _count_usage_text_tokens=lambda text: len(tokenizer.encode(text, add_special_tokens=False)),
        )
        engine = SimpleNamespace(append_text=mocker.AsyncMock())
        adapter = Qwen3TTSAdapter(SpeechServingContext(server=server, engine_client=engine))
        adapter.capabilities = TTSCapabilities(
            supported_speakers=frozenset({"vivian"}),
            default_speaker="vivian",
        )

        mocker.patch.object(adapter, "_estimate_prompt_len_async", new=mocker.AsyncMock(return_value=3))
        request = OpenAICreateSpeechRequest(input="Hello ", voice="vivian", language="English")
        return SimpleNamespace(adapter=adapter, engine=engine, tokenizer=tokenizer, request=request)

    async def test_not_ready_build_preserves_text_across_initial_retries(self, adapter_context):
        model_input = await adapter_context.adapter.create_incremental_input(adapter_context.request)
        for candidate in ("自", "自动", "自动驾"):
            adapter_context.request.input = candidate
            with pytest.raises(IncrementalInputNotReadyError):
                await model_input.build(candidate, final=False)
        adapter_context.adapter._estimate_prompt_len_async.assert_not_awaited()
        adapter_context.engine.append_text.assert_not_awaited()
        adapter_context.request.input = "自动驾驶系统"
        prepared = await model_input.build(adapter_context.request.input, final=True)
        expected = adapter_context.tokenizer.encode(build_assistant_text("自动驾驶系统"), add_special_tokens=False)
        assert prepared.tts_params["input_stream"] == {"token_ids": expected[3:-5], "final": True}

    async def test_initial_build_preserves_prefill_length_and_generation_budget(self, adapter_context):
        adapter = adapter_context.adapter
        adapter_context.engine.model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                talker_config=SimpleNamespace(codec_language_id={"english": 2050}, spk_is_dialect={})
            )
        )
        adapter._estimate_prompt_len_async.side_effect = adapter._estimate_prompt_len
        text = "自动驾驶系统正在运行"
        adapter_context.request.input = text
        model_input = await adapter.create_incremental_input(adapter_context.request)
        prepared = await model_input.build(text, final=False)
        complete_body = adapter_context.tokenizer.encode(build_assistant_text(text), add_special_tokens=False)[3:-5]
        released = prepared.tts_params["input_stream"]["token_ids"]
        assert 0 < len(released) < len(complete_body)
        assert len(prepared.prompt["prompt_token_ids"]) == 3 + 6 + 1
        params = adapter.apply_sampling_overrides(
            [SamplingParams(max_tokens=1024)], adapter_context.request, prepared.prompt
        )
        assert params[0].max_tokens == 1024

    async def test_initial_build_checks_max_model_len_before_placeholders(self, adapter_context, mocker):
        adapter = adapter_context.adapter
        adapter_context.engine.model_config = SimpleNamespace(
            max_model_len=0,
            hf_config=SimpleNamespace(
                talker_config=SimpleNamespace(codec_language_id={"english": 2050}, spk_is_dialect={})
            ),
        )
        adapter._estimate_prompt_len_async.side_effect = adapter._estimate_prompt_len
        text = "自动驾驶系统正在运行"
        instruct = "Hello"
        adapter_context.request = OpenAICreateSpeechRequest(
            input=text,
            voice="vivian",
            language="English",
            instructions=instruct,
            text_lead=3,
        )
        instruct_len = len(adapter_context.tokenizer.encode(build_instruct_text(instruct), add_special_tokens=False))
        # Role (3) + English CustomVoice codec prefix (6) + instruction + lead (3) + first text row (1).
        expected_len = instruct_len + 3 + 6 + 3 + 1

        tokens_spy = mocker.spy(qwen3_tts_module, "tokens_input")
        adapter_context.engine.model_config.max_model_len = expected_len
        model_input = await adapter.create_incremental_input(adapter_context.request)
        with pytest.raises(ValueError, match="limit"):
            await model_input.build(text, final=False)
        tokens_spy.assert_not_called()
        assert not model_input._built

        adapter_context.engine.model_config.max_model_len = expected_len + 1
        prepared = await model_input.build(text, final=False)
        tokens_spy.assert_called_once()
        assert len(prepared.prompt["prompt_token_ids"]) == expected_len

    async def test_append_buffers_without_an_engine_update_and_flushes_at_eof(self, adapter_context):
        model_input = await adapter_context.adapter.create_incremental_input(adapter_context.request)
        prepared = await model_input.build("Hello ", final=False)
        await model_input.append("request", "自", final=False)
        adapter_context.engine.append_text.assert_not_awaited()
        await model_input.append("request", "", final=True)
        complete_body = adapter_context.tokenizer.encode(build_assistant_text("Hello 自"), add_special_tokens=False)[
            3:-5
        ]
        initial = prepared.tts_params["input_stream"]["token_ids"]
        adapter_context.engine.append_text.assert_awaited_once_with(
            "request", complete_body[len(initial) :], final=True
        )

    async def test_initial_template_ids_preserve_the_leading_newline(self, adapter_context):
        text = "\nHello "
        adapter_context.request.input = text
        model_input = await adapter_context.adapter.create_incremental_input(adapter_context.request)
        prepared = await model_input.build(text, final=False)
        await model_input.append("request", "world.", final=True)
        initial = prepared.tts_params[PRECOMPUTED_TEXT_IDS_KEY][0]
        body = initial[3:-5] + adapter_context.engine.append_text.await_args.args[1]
        expected = adapter_context.tokenizer.encode(build_assistant_text(text + "world."), add_special_tokens=False)
        assert initial[:3] + body + initial[-5:] == expected

    async def test_invalid_request_mode_is_not_reported_as_not_ready(self, adapter_context):
        adapter_context.request.non_streaming_mode = True
        model_input = await adapter_context.adapter.create_incremental_input(adapter_context.request)
        with pytest.raises(ValueError, match="interleaved prompt construction"):
            await model_input.build("Hello ", final=False)
        adapter_context.adapter._estimate_prompt_len_async.assert_not_awaited()
        adapter_context.engine.append_text.assert_not_awaited()

    async def test_inputs_keep_pending_text_independent(self, adapter_context):
        first_request = adapter_context.request.model_copy(update={"input": "自"})
        second_request = adapter_context.request.model_copy(update={"input": "Hello"})
        first = await adapter_context.adapter.create_incremental_input(first_request)
        second = await adapter_context.adapter.create_incremental_input(second_request)
        with pytest.raises(IncrementalInputNotReadyError):
            await first.build("自", final=False)
        prepared = await second.build("Hello", final=True)
        assert prepared.tts_params[PRECOMPUTED_TEXT_IDS_KEY][0] == adapter_context.tokenizer.encode(
            build_assistant_text("Hello"), add_special_tokens=False
        )
        first_request.input = "自动驾驶"
        prepared = await first.build(first_request.input, final=True)
        assert (
            prepared.tts_params["input_stream"]["token_ids"]
            == adapter_context.tokenizer.encode(build_assistant_text("自动驾驶"), add_special_tokens=False)[3:-5]
        )


def test_covo_audio_build_constructs_tokenized_prompt():
    class FakeTokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert messages[-1] == {"role": "user", "content": "hello"}
            assert tokenize is True
            assert add_generation_prompt is True
            return [11, 12, 13]

    adapter = CovoAudioAdapter(SimpleNamespace(server=SimpleNamespace(), engine_client=SimpleNamespace()))
    adapter._tokenizer = FakeTokenizer()

    prepared = asyncio.run(adapter.build(OpenAICreateSpeechRequest(input="hello"), [], False))

    assert prepared.prompt == {"prompt_token_ids": [11, 12, 13]}
    assert prepared.tts_params == {}
    assert prepared.model_type == "covo_audio"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("limit", [None, 7, 8192])
def test_covo_audio_request_budget_reaches_engine(limit, stream):
    server = object.__new__(OmniOpenAIServingSpeech)
    default = SamplingParams(max_tokens=256, temperature=0.8, extra_args={"sentinel": 17})
    decoder_default = SamplingParams(max_tokens=1)
    seen = []

    def record_generate(**kwargs):
        seen.append(kwargs)
        return iter(())

    server._diffusion_mode = False
    server._tts_model_type = "covo_audio"
    server.model_config = SimpleNamespace(async_chunk=True)
    server.engine_client = SimpleNamespace(
        errored=False, default_sampling_params_list=[default, decoder_default], generate=record_generate
    )
    server._adapter = CovoAudioAdapter(SpeechServingContext(server=server, engine_client=server.engine_client))
    server._adapter._tokenizer = SimpleNamespace(apply_chat_template=lambda *_args, **_kwargs: [11, 12, 13])
    server._refresh_uploaded_speakers = lambda: None
    server._validate_speech_sample_rate = lambda _request: None
    server._log_request = lambda *_args: None
    server._speech_output_policies = {}
    server.request_logger = None

    asyncio.run(
        server._prepare_speech_generation(
            OpenAICreateSpeechRequest(input="Hello", max_new_tokens=limit, stream=stream, response_format="pcm"),
            request_id="covo-budget",
        )
    )

    assert len(seen) == 1
    observed = seen[0]["sampling_params_list"]
    assert observed[0].max_tokens == (limit if limit is not None else 256)
    assert observed[0].temperature == 0.8 and observed[0].extra_args == {"sentinel": 17}
    assert observed[1].max_tokens == 1
    assert seen[0]["prompt"]["prompt_token_ids"] == [11, 12, 13]
    assert default.max_tokens == 256 and default.extra_args == {"sentinel": 17}
    assert decoder_default.max_tokens == 1


@pytest.mark.parametrize("voice", [None, "DB30"])
def test_ming_flash_omni_build_constructs_prepared_request(voice):
    server = SimpleNamespace(uploaded_speakers={})
    adapter = MingFlashOmniTTSAdapter(SimpleNamespace(server=server, engine_client=SimpleNamespace()))
    request = OpenAICreateSpeechRequest(input="hello", voice=voice)
    assert adapter.validate(request) is None

    prepared = asyncio.run(adapter.build(request, [], False))

    assert prepared.prompt["prompt_token_ids"] == [0]
    info = prepared.prompt["additional_information"]
    assert info["ming_task"] == "instruct"
    assert info["text"] == "hello"
    assert info["voice_name"] == voice
    assert json.loads(info["instruction"])["audio_sequence"][0]["IP"] is None
    assert "speaker_conditioning" not in info
    assert "prompt_audio_mode" not in info
    assert prepared.model_type == "ming_flash_omni_tts"


def test_ming3_build_passes_base64_reference_audio():
    class FakeServer:
        uploaded_speakers = {}

        async def _resolve_ref_audio_array(self, uri):
            self.uri = uri
            return [0.1, -0.1], 16000, "cache-key"

    server = FakeServer()
    adapter = Ming3AudioTTSAdapter(SimpleNamespace(server=server, engine_client=SimpleNamespace()))
    encoded = base64.b64encode(b"RIFFfakeWAVE").decode()
    request = OpenAICreateSpeechRequest(input="hello", ref_audio=encoded)

    assert adapter.validate(request) is None
    prepared = asyncio.run(adapter.build(request, [], True))

    assert server.uri == f"data:audio/wav;base64,{encoded}"
    info = prepared.prompt["additional_information"]
    reference = unpack_reference_audio(info)[0]
    assert reference["sample_rate"] == 16000
    assert reference["samples"].tolist() == pytest.approx([0.1, -0.1])
    assert info["speaker_conditioning"] == "prompt"
    assert info["prompt_audio_mode"] == "speaker_only"
    assert info["instruction"] is None


@pytest.mark.parametrize(
    "count,samples,fetches", [(17, [0.1], 0), (2, [float("nan")], 1)], ids=["too-many-clips", "invalid-first-clip"]
)
def test_ming3_build_rejects_invalid_references_before_further_io(mocker, count, samples, fetches):
    resolve = mocker.AsyncMock(return_value=(samples, 16000, "cache-key"))
    adapter = Ming3AudioTTSAdapter(SpeechServingContext(server=SimpleNamespace(_resolve_ref_audio_array=resolve)))
    request = OpenAICreateSpeechRequest(input="hello", ref_audio=["AA=="] * count)

    with pytest.raises(ValueError, match="Reference audio"):
        asyncio.run(adapter.build(request, [], True))

    assert resolve.await_count == fetches


def test_ming3_rejects_mixed_ip_and_reference():
    adapter = Ming3AudioTTSAdapter(SimpleNamespace(server=SimpleNamespace(), engine_client=SimpleNamespace()))
    request = OpenAICreateSpeechRequest(input="hello", voice="灵小柔", ref_audio="data:audio/wav;base64,AA==")
    assert "either" in adapter.validate(request)


def test_ming2_rejects_new_reference_api():
    adapter = MingFlashOmniTTSAdapter(SpeechServingContext(server=SimpleNamespace()))
    request = OpenAICreateSpeechRequest(input="hello", ref_audio="data:audio/wav;base64,AA==")
    assert "not yet supported" in adapter.validate(request)


def test_ming3_tts_does_not_reinterpret_ip_voice_as_ming2_preset():
    adapter = Ming3AudioTTSAdapter(SpeechServingContext(server=SimpleNamespace(uploaded_speakers={})))
    request = OpenAICreateSpeechRequest(input="hello", voice="TEST_VOICE_A")
    assert adapter.validate(request) is None
    prepared = asyncio.run(adapter.build(request, [], False))
    info = prepared.prompt["additional_information"]
    assert info["voice_name"] is None
    assert json.loads(info["instruction"])["audio_sequence"][0]["IP"] == "TEST_VOICE_A"
    assert info["speaker_conditioning"] == "mute"
    assert prepared.model_type == "ming3_audio_tts"


@pytest.mark.parametrize(
    "instructions,expected_system",
    [(None, "以自然的语速读出下面的文字。"), ("Read warmly.", "Read warmly.")],
)
def test_step_audio2_build_constructs_open_assistant_turn(instructions, expected_system):
    adapter = StepAudio2Adapter(SimpleNamespace(server=SimpleNamespace(), engine_client=SimpleNamespace()))
    request = OpenAICreateSpeechRequest(input="hello", instructions=instructions)

    prepared = asyncio.run(adapter.build(request, [], False))

    assert prepared.prompt["prompt"] == (
        f"<|BOT|>system\n{expected_system}<|EOT|><|BOT|>human\nhello<|EOT|><|BOT|>assistant\n<tts_start>"
    )
    assert prepared.tts_params == {}
    assert prepared.model_type == "step_audio2"


@pytest.mark.parametrize("limit", [None, 7, 8192])
def test_step_audio2_request_budget_reaches_engine(limit):
    server = object.__new__(OmniOpenAIServingSpeech)
    default = SamplingParams(max_tokens=256)
    decoder_default = SamplingParams(max_tokens=1)
    seen = []

    def record_generate(**kwargs):
        seen.append(kwargs)
        return iter(())

    server._diffusion_mode = False
    server._tts_model_type = "step_audio2"
    server.model_config = SimpleNamespace(async_chunk=True)
    server.engine_client = SimpleNamespace(
        errored=False, default_sampling_params_list=[default, decoder_default], generate=record_generate
    )
    server._adapter = StepAudio2Adapter(SpeechServingContext(server=server, engine_client=server.engine_client))
    server._refresh_uploaded_speakers = lambda: None
    server._validate_speech_sample_rate = lambda _request: None
    server._log_request = lambda *_args: None
    server._speech_output_policies = {}
    server.request_logger = None
    request = OpenAICreateSpeechRequest(input="Hello", max_new_tokens=limit)

    asyncio.run(server._prepare_speech_generation(request, request_id="step-budget"))

    assert len(seen) == 1
    observed = seen[0]["sampling_params_list"]
    assert observed[0].max_tokens == (limit if limit is not None else 256)
    assert observed[1].max_tokens == 1
    assert default.max_tokens == 256
    assert decoder_default.max_tokens == 1


def _step_audio2_engine(variant, encode=None):
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(step_audio2_variant=variant)),
        get_tokenizer=AsyncMock(return_value=SimpleNamespace(encode=encode)),
    )


def test_step_audio2_base_encodes_upstream_segments():
    encode = Mock(side_effect=[[11], [22, 33]])
    adapter = StepAudio2Adapter(SimpleNamespace(engine_client=_step_audio2_engine("base", encode)))

    prepared = asyncio.run(adapter.build(OpenAICreateSpeechRequest(input="hello", instructions="Read."), [], False))

    assert prepared.prompt == {"prompt_token_ids": [11, 22, 33]}
    assert encode.call_args_list == [
        call("Read.\n", add_special_tokens=False),
        call("hello<tts_start>", add_special_tokens=False),
    ]
    assert prepared.model_type == "step_audio2"


def test_step_audio2_rejects_think_variant():
    adapter = StepAudio2Adapter(SimpleNamespace(engine_client=_step_audio2_engine("think")))
    with pytest.raises(ValueError, match=r"think.*chat/completions"):
        asyncio.run(adapter.build(OpenAICreateSpeechRequest(input="hello"), [], False))


def test_step_audio2_rejects_unknown_variant():
    adapter = StepAudio2Adapter(SimpleNamespace(engine_client=_step_audio2_engine("unknown")))
    with pytest.raises(ValueError, match="unknown"):
        asyncio.run(adapter.build(OpenAICreateSpeechRequest(input="hello"), [], False))


def test_voxtral_prompt_builder_is_sync():
    ctx = SimpleNamespace(
        server=SimpleNamespace(_tts_executor=None),
        engine_client=SimpleNamespace(),
    )
    adapter = VoxtralTTSAdapter(ctx)

    assert not asyncio.iscoroutinefunction(adapter._build_prompt)


@pytest.mark.parametrize(
    ("task_type", "text_tokens", "request_cap", "expected_cap"),
    [
        ("Base", 0, None, 4096),
        ("Base", 10, None, 192),
        ("Base", 23, None, 276),
        ("Base", 23, 128, 128),
        ("Base", 23, 512, 512),
        ("Base", 400, None, 4096),
        ("CustomVoice", 0, None, 4096),
        ("CustomVoice", 6, None, 400),
        ("CustomVoice", 23, None, 920),
        ("CustomVoice", 200, None, 4096),
        ("CustomVoice", 10, 256, 256),
        ("CustomVoice", 10, 4096, 4096),
        ("VoiceDesign", 23, None, 920),
        ("VoiceDesign", 23, 1000, 1000),
    ],
)
def test_qwen3_tts_applies_text_scaled_codec_safety_limit(task_type, text_tokens, request_cap, expected_cap, mocker):
    server = mocker.Mock()
    server._count_usage_text_tokens.return_value = text_tokens
    adapter = Qwen3TTSAdapter(SpeechServingContext(server=server))
    stage_defaults = [SamplingParams(max_tokens=4096, min_tokens=2)]
    request = OpenAICreateSpeechRequest(
        input="test text",
        task_type=task_type,
        max_new_tokens=request_cap,
    )
    prompt: dict[str, Any] = {"additional_information": {}}

    overridden = adapter.apply_sampling_overrides(stage_defaults, request, prompt)

    assert overridden[0].max_tokens == expected_cap
    assert stage_defaults[0].max_tokens == 4096
    if request_cap is not None:
        # The explicit caller budget bypasses text-token counting entirely.
        server._count_usage_text_tokens.assert_not_called()


def _qwen3_server_with_stage_config(mocker, additional_config, *, legacy=False):
    server = mocker.Mock()
    server._count_usage_text_tokens.return_value = 23
    if legacy:
        server._tts_stage = SimpleNamespace(engine_args=SimpleNamespace(additional_config=additional_config))
    else:
        server._tts_stage = SimpleNamespace(runtime_config=SimpleNamespace(additional_config=additional_config))
    return server


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize(
    ("additional_config", "expected_cap"),
    [
        # 20 * 23 = 460 frames.
        ({"codec_budget_frames_per_text_token": 20, "codec_budget_min_frames": 100}, 460),
        # The floor wins for short inputs.
        ({"codec_budget_frames_per_text_token": 2.5, "codec_budget_min_frames": 300}, 300),
        # The task's default floor still applies (CustomVoice: 400 frames).
        ({"codec_budget_frames_per_text_token": 7.01}, 400),
        ({"codec_budget_frames_per_text_token": 9.5, "codec_budget_min_frames": 1}, 219),
        # Unrelated stage options keep the defaults (CustomVoice: 40 * 23).
        ({"talker_stream_decode": True}, 920),
        # Per-task mappings override only the named task.
        ({"codec_budget_frames_per_text_token": {"CustomVoice": 20}}, 460),
        ({"codec_budget_frames_per_text_token": {"Base": 20}}, 920),
        ({"codec_budget_min_frames": {"CustomVoice": 1000}}, 1000),
        # 0 disables the text budget and keeps the configured stage limit.
        ({"codec_budget_frames_per_text_token": 0}, 4096),
    ],
)
def test_qwen3_tts_codec_budget_reads_talker_additional_config(legacy, additional_config, expected_cap, mocker):
    server = _qwen3_server_with_stage_config(mocker, additional_config, legacy=legacy)
    adapter = Qwen3TTSAdapter(SpeechServingContext(server=server))
    request = OpenAICreateSpeechRequest(input="test text", task_type="CustomVoice")
    prompt: dict[str, Any] = {"additional_information": {}}

    overridden = adapter.apply_sampling_overrides([SamplingParams(max_tokens=4096, min_tokens=2)], request, prompt)

    assert overridden[0].max_tokens == expected_cap

    # An explicit request budget still wins over the configured coefficients.
    explicit = OpenAICreateSpeechRequest(input="test text", task_type="CustomVoice", max_new_tokens=64)
    assert adapter.apply_sampling_overrides([SamplingParams(max_tokens=4096)], explicit)[0].max_tokens == 64


@pytest.mark.parametrize(
    "additional_config",
    [
        {"codec_budget_frames_per_text_token": -1},
        {"codec_budget_frames_per_text_token": "fast"},
        {"codec_budget_frames_per_text_token": float("inf")},
        {"codec_budget_min_frames": 0},
        {"codec_budget_min_frames": 12.5},
        {"codec_budget_min_frames": True},
        {"codec_budget_frames_per_text_token": {"Custom": 20}},
    ],
)
def test_qwen3_tts_codec_budget_rejects_invalid_config(additional_config, mocker):
    server = _qwen3_server_with_stage_config(mocker, additional_config)
    with pytest.raises(ValueError, match="codec_budget"):
        Qwen3TTSAdapter(SpeechServingContext(server=server))


def test_qwen3_tts_codec_budget_follows_prompt_task_type(mocker):
    """Stored voices dispatch as Base in the built prompt; the Base budget applies."""
    server = mocker.Mock()
    server._count_usage_text_tokens.return_value = 23
    adapter = Qwen3TTSAdapter(SpeechServingContext(server=server))
    request = OpenAICreateSpeechRequest(input="test text", voice="stored")
    prompt: dict[str, Any] = {"additional_information": {"task_type": ["Base"]}}

    overridden = adapter.apply_sampling_overrides([SamplingParams(max_tokens=4096)], request, prompt)

    assert overridden[0].max_tokens == 276


@pytest.mark.parametrize("architecture", ["Ming3TTSForConditionalGeneration", "LingV3TTSForConditionalGeneration"])
def test_detects_ming3_by_architecture(architecture):
    assert detect_tts_model_type("llm", architecture) == "ming3_tts"


@pytest.mark.parametrize("cuda", [False, True])
def test_ming3_build_accepts_resolver_cache_key(mocker, cuda):
    mocker.patch.object(ming3_tts_module.current_platform, "is_cuda", return_value=cuda)
    server = SimpleNamespace(
        _tts_tokenizer=object(),
        engine_client=SimpleNamespace(model_config=SimpleNamespace(model="/model")),
    )
    samples = np.array([0.1, 0.2], dtype=np.float32)
    server._resolve_ref_audio_array = mocker.AsyncMock(return_value=(samples, 24000, "cache-key"))
    server._get_resolved_ref_audio_artifact_key = mocker.Mock(return_value="artifact-key")
    embedding = torch.ones(1, 192)
    extract = mocker.patch.object(ming3_tts_module, "_extract_speaker_embeddings", return_value=embedding)
    build_prompt = mocker.patch.object(
        ming3_tts_module,
        "build_ming3_prompt",
        return_value={
            "prompt_token_ids": [1],
            "prompt": "prompt",
            "text": "hello",
            "additional_information": {},
        },
    )
    request = OpenAICreateSpeechRequest(
        input="hello",
        ref_audio="file:///reference.wav",
        ref_text=None,
        max_new_tokens=200,
    )

    prepared = asyncio.run(Ming3TTSAdapter(SpeechServingContext(server=server)).build(request, [], False))

    server._resolve_ref_audio_array.assert_awaited_once_with(request.ref_audio)
    server._get_resolved_ref_audio_artifact_key.assert_called_once_with("cache-key")
    # The cached array is copied, never aliased.
    [waveform] = build_prompt.call_args.kwargs["reference_waveform"]
    assert waveform.tolist() == [samples.tolist()] and waveform.data_ptr() != samples.ctypes.data
    assert prepared.prompt["additional_information"]["speaker_audio_keys"] == ["artifact-key"]
    assert prepared.model_type == "ming3_tts"
    if cuda:
        # Stage 0 embeds the reference clip on the GPU.
        extract.assert_not_called()
        assert build_prompt.call_args.kwargs["speaker_embedding"] is None
        return
    # Without CUDA, CAM++ runs in the API process; Stage 0 receives the embedding directly.
    assert extract.call_args.args[1] == [waveform]
    assert extract.call_args.args[0] == "/model"
    assert extract.call_args.args[2:] == ([24000], ["artifact-key"])
    assert build_prompt.call_args.kwargs["speaker_embedding"] is embedding


def test_ming3_api_speaker_embeddings_reuse_artifact_keys(mocker):
    extractor = mocker.Mock()
    extractor.extract_from_waveform.side_effect = lambda waveform, rate: torch.full((192,), float(rate))
    factory = mocker.patch(
        "vllm_omni.model_executor.models.common.ming.speaker_extractor.SpeakerEmbeddingExtractor",
        return_value=extractor,
    )
    mocker.patch.dict(ming3_tts_module._speaker_extractors, clear=True)
    mocker.patch.dict(ming3_tts_module._speaker_embeddings, clear=True)
    waveform = torch.zeros(1, 8)

    first = ming3_tts_module._extract_speaker_embeddings("/model", [waveform, waveform], [16000, 24000], ["a", None])
    second = ming3_tts_module._extract_speaker_embeddings("/model", [waveform], [16000], ["a"])

    assert first.shape == (2, 192)
    assert torch.equal(second[0], first[0])
    assert factory.call_count == 1
    # The keyed clip is extracted once; the unkeyed clip is never cached.
    assert extractor.extract_from_waveform.call_count == 2


def test_ming3_warmup_loads_tokenizer_and_speaker_extractor(mocker):
    is_cuda = mocker.patch.object(ming3_tts_module.current_platform, "is_cuda", return_value=False)
    server = SimpleNamespace(
        _tts_tokenizer=None,
        engine_client=SimpleNamespace(model_config=SimpleNamespace(model="/model", trust_remote_code=False)),
    )
    tokenizer = object()
    load = mocker.patch.object(ming3_tts_module.AutoTokenizer, "from_pretrained", return_value=tokenizer)
    extract = mocker.patch.object(ming3_tts_module, "_extract_speaker_embeddings")
    adapter = Ming3TTSAdapter(SpeechServingContext(server=server))

    asyncio.run(adapter.warmup())

    assert server._tts_tokenizer is tokenizer
    assert adapter._tokenizer() is tokenizer and load.call_count == 1
    assert extract.call_args.args[0] == "/model" and extract.call_args.args[2:] == ([16000], [None])

    # A missing CAM++ asset leaves extraction to the requests.
    extract.side_effect = RuntimeError("missing campplus.onnx")
    asyncio.run(adapter.warmup())

    # On CUDA the API process does not run CAM++.
    is_cuda.return_value = True
    extract.reset_mock()
    asyncio.run(adapter.warmup())
    extract.assert_not_called()


def test_ming3_sampling_overrides_attach_request_rng_state(mocker):
    server = mocker.Mock()
    server.engine_client.model_config.hf_config.tts_config = {}
    adapter = Ming3TTSAdapter(SpeechServingContext(server=server))
    defaults = [SamplingParams(max_tokens=801)]
    prompt: dict[str, Any] = {"additional_information": {}}
    request = OpenAICreateSpeechRequest(input="hello", max_new_tokens=200, seed=1234)

    overridden = adapter.apply_sampling_overrides(defaults, request, prompt, "request-1")

    assert overridden[0].max_tokens == 201
    assert prompt["additional_information"] == {
        "ming3_request_id": "request-1",
        "tts_local_seed": 1234,
    }


def test_ming3_rejects_transcript_without_reference_audio():
    request = OpenAICreateSpeechRequest(input="hello", ref_text="Reference transcript.")
    server = SimpleNamespace(_apply_uploaded_speaker=lambda request: None)
    adapter = Ming3TTSAdapter(SpeechServingContext(server=server))

    assert adapter.validate(request) == "'ref_text' requires reference audio"


def test_ming3_accepts_audio_backed_uploaded_voice(mocker):
    def resolve_uploaded_voice(request):
        request.ref_audio = "data:audio/wav;base64,AA=="
        request.ref_text = "Reference transcript."
        return None

    server = SimpleNamespace(
        _apply_uploaded_speaker=mocker.Mock(side_effect=resolve_uploaded_voice),
        _validate_ref_audio_format=lambda ref_audio: None,
    )
    request = OpenAICreateSpeechRequest(
        input="hello",
        voice="alice",
        ref_audio=None,
        ref_text=None,
        instructions=None,
        speaker_embedding=None,
        max_new_tokens=None,
    )

    assert Ming3TTSAdapter(SpeechServingContext(server=server)).validate(request) is None
    server._apply_uploaded_speaker.assert_called_once_with(request)
    assert request.ref_audio == "data:audio/wav;base64,AA=="
    assert request.ref_text == "Reference transcript."


def test_indextts_adapters_are_versioned():
    assert resolve_adapter("indextts2") is IndexTTS2Adapter
    assert resolve_adapter("indextts2_5") is IndexTTS25Adapter
    assert IndexTTS25Adapter.stage_keys == frozenset({"indextts2_5_talker"})
    assert detect_tts_model_type("indextts2_5_talker", None) == "indextts2_5"


@pytest.mark.parametrize("adapter_cls", [IndexTTS2Adapter, IndexTTS25Adapter])
def test_indextts_adapters_declare_the_native_sample_rate(adapter_cls):
    assert adapter_cls.supported_output_sample_rates == frozenset({22050})


def test_indextts25_validates_explicit_language():
    adapter = IndexTTS25Adapter(type("Context", (), {"server": object()})())

    assert adapter._validate_extra_params({"lang": "ja"}) is None
    assert "Unsupported IndexTTS 2.5 language" in adapter._validate_extra_params({"lang": "xx-invalid"})


def _indextts25_adapter_and_request(*, speed: float):
    server = SimpleNamespace(
        uploaded_speakers={},
        _validate_ref_audio_format=lambda ref_audio: None,
    )
    adapter = IndexTTS25Adapter(SimpleNamespace(server=server))
    request = SimpleNamespace(
        input="hello",
        voice="alloy",
        ref_audio=object(),
        max_new_tokens=None,
        extra_params=None,
        speed=speed,
    )
    return adapter, request


def test_indextts25_uses_native_speed_control_duration_factor():
    adapter, fast_request = _indextts25_adapter_and_request(speed=2.0)
    _, slow_request = _indextts25_adapter_and_request(speed=0.5)

    assert adapter.native_speed_control is True
    assert adapter.validate(fast_request) is None
    assert adapter.validate(slow_request) is None
    assert asyncio.run(adapter._build_params(fast_request))["duration_factor"] == [0.5]
    assert asyncio.run(adapter._build_params(slow_request))["duration_factor"] == [2.0]


@pytest.mark.parametrize("speed", [0.49, 2.01])
def test_indextts25_rejects_out_of_range_native_speed(speed):
    adapter, request = _indextts25_adapter_and_request(speed=speed)

    assert adapter.validate(request) == "IndexTTS 2.5 speed must be between 0.5 and 2.0"


def test_indextts25_speed_does_not_change_conditioning_cache_salt():
    adapter, fast_request = _indextts25_adapter_and_request(speed=2.0)
    _, slow_request = _indextts25_adapter_and_request(speed=0.5)
    slow_request.ref_audio = fast_request.ref_audio

    fast_params = asyncio.run(adapter._build_params(fast_request))
    slow_params = asyncio.run(adapter._build_params(slow_request))

    assert indextts2_conditioning_cache_salt(
        fast_request,
        fast_params,
    ) == indextts2_conditioning_cache_salt(slow_request, slow_params)


def test_indextts2_conditioning_cache_salt_changes_with_ref_audio_cache_key():
    request = SimpleNamespace(input="hello", ref_audio="file:///data/spk.wav")
    salt_a = indextts2_conditioning_cache_salt(request, {"ref_audio_cache_key": ["key_aaa"]})
    salt_b = indextts2_conditioning_cache_salt(request, {"ref_audio_cache_key": ["key_bbb"]})
    assert salt_a != salt_b


@pytest.mark.parametrize(
    ("hf_config", "expected_tokenizer_file"),
    [
        (SimpleNamespace(tokenizer_file="custom-tokenizer.tiktoken"), "custom-tokenizer.tiktoken"),
        (SimpleNamespace(), INDEXTTS25_TOKENIZER_FILE),
    ],
)
def test_indextts25_build_uses_configured_tokenizer_file(
    monkeypatch,
    hf_config,
    expected_tokenizer_file,
):
    from vllm_omni.model_executor.models.indextts2 import text_processing_v2_5, tokenizer_v2_5

    hf_config.gpt = {"max_text_tokens": 600}
    monkeypatch.setattr(text_processing_v2_5, "normalize_indextts25_text", lambda text, **kwargs: text)
    monkeypatch.setattr(tokenizer_v2_5, "encode_indextts25_text", lambda text, **kwargs: [42])
    captured = {}

    def fake_estimate(*args, **kwargs):
        captured.update(kwargs)
        return 4

    async def fake_build_params(request):
        return {"lang": ["en"], "text_normalization": [True]}

    monkeypatch.setattr(
        prompt_utils,
        "estimate_indextts2_prefill_prompt_len",
        fake_estimate,
    )
    server = SimpleNamespace(
        engine_client=SimpleNamespace(
            model_config=SimpleNamespace(
                model="/model",
                hf_config=hf_config,
            )
        )
    )
    adapter = IndexTTS25Adapter(SimpleNamespace(server=server))
    monkeypatch.setattr(adapter, "_build_params", fake_build_params)
    request = SimpleNamespace(input="hello", ref_audio=None)

    prepared = asyncio.run(adapter.build(request, [], False))

    assert prepared.prompt["prompt_token_ids"] == [1] * 4
    assert captured["tokenizer_file"] == expected_tokenizer_file


@pytest.mark.parametrize("normalized, expected", [("ONE.TWO.THREE.", ["ONE.", "TWO.", "THREE."]), ("ONE.", ["ONE."])])
def test_indextts25_segments_normalize_once_and_preserve_conditioning(monkeypatch, mocker, normalized, expected):
    from vllm_omni.model_executor.models.indextts2 import text_processing_v2_5, tokenizer_v2_5
    from vllm_omni.model_executor.models.indextts2.configuration_indextts2 import IndexTTS25Config

    calls = []
    voice = [[0.1, 0.2], 22050]
    shared_params = {
        "text": ["original"],
        "lang": ["en"],
        "text_normalization": [True],
        "voice": [voice],
        "duration_factor": [0.5],
        "emo_alpha": [0.8],
    }

    async def build_params(request):
        calls.append("resolve_reference")
        return shared_params

    def normalize(text, *, lang, text_normalization):
        assert text == "original"
        assert lang == "en"
        assert text_normalization is True
        calls.append("normalize")
        return normalized

    def encode(text, *, model_dir, tokenizer_file):
        assert model_dir == "/model"
        assert tokenizer_file == "custom.tiktoken"
        return [ord(char) + 2 for char in text]

    monkeypatch.setattr(text_processing_v2_5, "normalize_indextts25_text", normalize)
    monkeypatch.setattr(text_processing_v2_5, "encode_indextts25_text", encode)
    monkeypatch.setattr(tokenizer_v2_5, "encode_indextts25_text", encode)
    server = mocker.Mock()
    server.engine_client.model_config.model = "/model"
    server.engine_client.model_config.hf_config = IndexTTS25Config(
        tokenizer_file="custom.tiktoken", gpt={"max_text_tokens": 13}
    )
    adapter = IndexTTS25Adapter(SpeechServingContext(server=server))
    monkeypatch.setattr(adapter, "_build_params", build_params)
    request = OpenAICreateSpeechRequest(input="original")

    prepared = asyncio.run(adapter.build_segments(request))

    assert calls == ["resolve_reference", "normalize"]
    assert [item.tts_params["text"][0] for item in prepared] == expected
    assert len({item.prompt["cache_salt"] for item in prepared}) == len(expected)
    for item in prepared:
        params = item.tts_params
        assert params is not shared_params
        assert params["voice"] is shared_params["voice"]
        assert params["duration_factor"] == [0.5]
        assert params["emo_alpha"] == [0.8]
        assert params["_indextts25_text_preprocessed"] == [True]
        assert item.prompt["additional_information"] is params
        # Language-prefixed text + 2 wrappers + 3 conditioning + 1 start-mel.
        assert len(item.prompt["prompt_token_ids"]) == len("<|en|> " + params["text"][0]) + 6
    assert shared_params["text"] == ["original"]
    assert "_indextts25_text_preprocessed" not in shared_params


def test_indextts25_preprocessing_mode_changes_cache_salt():
    request = OpenAICreateSpeechRequest(input="hello")
    params = {"text": ["hello"]}
    assert indextts2_conditioning_cache_salt(request, params) != indextts2_conditioning_cache_salt(
        request, dict(params, _indextts25_text_preprocessed=[True])
    )


@pytest.mark.parametrize("mode", ["stream", "timestamps", "plain"])
def test_indextts25_long_request_response_scope(mocker, mode):
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
    from vllm_omni.entrypoints.openai.tts_adapters.base import PreparedRequest

    adapter = IndexTTS25Adapter(SpeechServingContext(server=mocker.Mock()))
    mocker.patch.object(
        adapter,
        "build_segments",
        new=mocker.AsyncMock(
            return_value=[
                PreparedRequest(prompt={"part": 0}),
                PreparedRequest(prompt={"part": 1}),
            ]
        ),
    )
    request = OpenAICreateSpeechRequest(input="text", stream=mode == "stream", word_timestamps=mode == "timestamps")
    if mode == "plain":
        prepared = asyncio.run(adapter.build(request, [], False))
        assert prepared.additional_prompts == [{"part": 1}]
    else:
        with pytest.raises(ValueError, match="non-streaming"):
            asyncio.run(adapter.build(request, [], False))


@pytest.mark.parametrize("emotion_text", [None, "", "happy"])
def test_indextts25_prepares_off_loop_and_preserves_full_emotion_text(mocker, emotion_text):
    import threading

    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
    from vllm_omni.entrypoints.openai.tts_adapters.base import PreparedRequest

    loop_thread = threading.get_ident()
    adapter = IndexTTS25Adapter(SpeechServingContext(server=mocker.Mock()))
    params = {"use_emo_text": [True], "emo_text": [emotion_text]}
    mocker.patch.object(adapter, "_build_params", new=mocker.AsyncMock(return_value=params))
    prepared = [PreparedRequest(prompt={"prompt_token_ids": [1]})]

    def prepare(request, params):
        assert threading.get_ident() != loop_thread
        assert params["emo_text"] == [request.input if emotion_text is None else emotion_text]
        return prepared

    mocker.patch.object(adapter, "_prepare_segments", side_effect=prepare)
    request = OpenAICreateSpeechRequest(input="The entire input, before splitting.")
    assert asyncio.run(adapter.build_segments(request)) is prepared


def test_diffusion_adapter_extra_body_params_fallback():
    class _DiffAdapter(DiffusionTTSAdapter):
        name = "diff_probe"

        async def build(self, request, sampling_params_list, has_inline_ref_audio):  # pragma: no cover
            raise NotImplementedError

    assert _DiffAdapter.extra_body_params() == frozenset()


@pytest.mark.asyncio
async def test_omnivoice_diffusion_adapter_request_preparation():
    server = SimpleNamespace(
        _apply_uploaded_speaker=lambda request: None,
        _get_normalized_voice=lambda voice: voice,
        _validate_ref_audio_format=lambda ref_audio: None,
        _resolve_ref_audio=None,
        uploaded_speakers={"alice": {}},
        _voice_created_at=lambda voice: 123,
    )
    adapter = OmniVoiceAdapter(SpeechServingContext(server=server, diffusion_engine=object()))
    request = OpenAICreateSpeechRequest(
        input="Hello",
        voice="alice",
        language="English",
        instructions="男, american accent",
    )

    adapter.normalize(request)
    assert adapter.validate(request) is None
    prepared = await adapter.build(request, [], False)

    assert prepared.model_type == "omnivoice"
    assert prepared.prompt == {
        "input": "Hello",
        "voice_name": "alice",
        "voice_created_at": 123,
        "lang": "English",
        "instruct": "male, american accent",
    }


def test_omnivoice_diffusion_adapter_ref_audio_validation():
    server = SimpleNamespace(
        _apply_uploaded_speaker=lambda request: None,
        _get_normalized_voice=lambda voice: voice,
        _validate_ref_audio_format=lambda ref_audio: "unsupported reference audio",
    )
    adapter = OmniVoiceAdapter(SpeechServingContext(server=server, diffusion_engine=object()))
    request = OpenAICreateSpeechRequest(input="Hello", ref_audio="unsupported")

    adapter.normalize(request)

    assert adapter.validate(request) == "unsupported reference audio"


def _higgs_v2_adapter() -> HiggsAudioV2Adapter:
    server = SimpleNamespace(
        _apply_uploaded_speaker=lambda request: None,
        uploaded_speakers={},
    )
    return HiggsAudioV2Adapter(SimpleNamespace(server=server))


def _higgs_v2_request(**overrides: Any) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "input": "Hello world.",
        "ref_audio": None,
        "ref_text": None,
        "voice": None,
        "x_vector_only_mode": None,
        "speaker_embedding": None,
        "instructions": None,
        "task_type": None,
        "language": None,
        "speed": None,
        "max_new_tokens": None,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.parametrize(
    "overrides, err_substr",
    [
        pytest.param({"ref_audio": "data:audio/wav;base64,AA=="}, "ref_text", id="ref_audio_without_ref_text"),
        pytest.param({"ref_text": "some transcript"}, "ref_audio", id="ref_text_without_ref_audio"),
        pytest.param({"task_type": "Base"}, "task_type", id="task_type"),
        pytest.param({"language": "Chinese"}, "language", id="language_override"),
        pytest.param({"input": "[SPEAKER0] hi"}, "multi-speaker", id="multi_speaker_tag"),
        pytest.param({"input": "   "}, "empty", id="input_whitespace_only"),
    ],
)
def test_higgs_audio_v2_validate_rejects_out_of_scope_fields(overrides: dict[str, object], err_substr: str) -> None:
    """Adapter-only policy checks formerly covered by invalid_param e2e on a live V2 server."""
    adapter = _higgs_v2_adapter()
    err = adapter.validate(_higgs_v2_request(**overrides))
    assert err is not None
    assert err_substr.lower() in err.lower()


def test_higgs_audio_v2_validate_accepts_plain_text_and_paired_clone() -> None:
    adapter = _higgs_v2_adapter()
    assert adapter.validate(_higgs_v2_request()) is None
    assert (
        adapter.validate(_higgs_v2_request(ref_audio="data:audio/wav;base64,AA==", ref_text="some transcript")) is None
    )


@pytest.mark.parametrize(
    "spk_id_config,expected_default,expected_supported",
    [
        ({"charlie": 3, "alice": 1, "bob": 2}, "charlie", frozenset({"alice", "bob", "charlie"})),
        ({"vivian": 1}, "vivian", frozenset({"vivian"})),
        ({}, None, frozenset()),
        (None, None, frozenset()),
    ],
)
def test_default_speaker_is_first_in_config(spk_id_config, expected_default, expected_supported):
    """Default speaker is the first from config order, not alphabetical (PR #5814)."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_omni.entrypoints.openai.tts_adapters.base import TTSModelAdapter

    mock_ctx = Mock()
    mock_ctx.engine_client.model_config.hf_config.talker_config = (
        SimpleNamespace(spk_id=spk_id_config) if spk_id_config is not None else None
    )

    class TestAdapter(TTSModelAdapter):
        MODEL_TYPE = "test"

        def validate(self, request):
            return None

        async def build(self, request, server):
            pass

    caps = TestAdapter(mock_ctx).load_capabilities()
    assert caps.default_speaker == expected_default
    assert caps.supported_speakers == expected_supported


@pytest.mark.parametrize(
    "default_speaker,expected_speaker",
    [
        ("alice", ["alice"]),
        (None, None),
    ],
)
def test_qwen3_custom_voice_uses_default_speaker(default_speaker, expected_speaker):
    """Qwen3-TTS CustomVoice uses default_speaker, not hardcoded Vivian (PR #5814)."""
    from unittest.mock import Mock

    from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext, TTSCapabilities
    from vllm_omni.entrypoints.openai.tts_adapters.qwen3_tts import Qwen3TTSAdapter

    mock_server = Mock()
    mock_server.uploaded_speakers = {}
    ctx = SpeechServingContext(server=mock_server)
    adapter = Qwen3TTSAdapter(ctx)
    adapter.capabilities = TTSCapabilities(
        supported_speakers=frozenset({"alice", "bob"}) if default_speaker else frozenset(),
        default_speaker=default_speaker,
    )

    request = SimpleNamespace(
        input="Hello world",
        task_type=None,
        language=None,
        voice=None,
        instructions=None,
        ref_text=None,
        ref_audio=None,
        speaker_embedding=None,
        x_vector_only_mode=None,
        sample_rate=None,
        max_new_tokens=None,
        initial_codec_chunk_frames=None,
        non_streaming_mode=None,
    )
    params = adapter._build_tts_params(request)
    assert params.get("speaker") == expected_speaker


def test_qwen3_validate_rejects_no_voice_no_default_then_accepts():
    """Omitted voice with no default_speaker is rejected; setting a default accepts."""
    from unittest.mock import Mock

    mock_server = Mock()
    mock_server.uploaded_speakers = {"uploaded_voice": {"ref_text": "hi"}}
    mock_server._get_available_speakers = Mock(return_value={"uploaded_voice"})
    ctx = SpeechServingContext(server=mock_server)
    adapter = Qwen3TTSAdapter(ctx)
    adapter.capabilities = TTSCapabilities(
        supported_speakers=frozenset(),
        default_speaker=None,
    )

    request = OpenAICreateSpeechRequest(input="hello")
    err = adapter.validate(request)
    assert err is not None
    assert "voice" in err.lower()

    adapter.capabilities = TTSCapabilities(
        supported_speakers=frozenset({"uploaded_voice"}),
        default_speaker="uploaded_voice",
    )
    request2 = OpenAICreateSpeechRequest(input="hello")
    assert adapter.validate(request2) is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_registered_voice_salt_does_not_materialize_audio():
    from vllm_omni.entrypoints.openai.tts_adapters.base import conditioning_cache_salt

    class NoRepr(str):
        def __repr__(self):
            raise AssertionError("Uploaded audio must not be serialized on the hot path")

    request = OpenAICreateSpeechRequest(input="Target.", voice="speaker").model_copy(
        update={"ref_audio": NoRepr("data:audio/wav;base64,AAAA")}
    )
    salt = conditioning_cache_salt(request, registered_voice=("speaker", 123))
    assert salt
    with pytest.raises(AssertionError, match="must not be serialized"):
        conditioning_cache_salt(request)


@pytest.mark.parametrize(
    "field, value",
    [("input", "Different target."), ("ref_text", "Different reference."), ("language", "Chinese")],
)
def test_registered_voice_salt_preserves_request_conditioning(field, value):
    from vllm_omni.entrypoints.openai.tts_adapters.base import conditioning_cache_salt

    request = OpenAICreateSpeechRequest(input="Target.", voice="speaker")
    salt = conditioning_cache_salt(request, registered_voice=("speaker", 123))
    changed = request.model_copy(update={field: value})
    assert conditioning_cache_salt(changed, registered_voice=("speaker", 123)) != salt


@pytest.mark.parametrize("key", ["ref_audio_2_cache_key", "task_type", "ref_text"])
def test_registered_voice_salt_preserves_resolved_conditioning(key):
    from vllm_omni.entrypoints.openai.tts_adapters.base import conditioning_cache_salt

    request = OpenAICreateSpeechRequest(input="Target.", voice="speaker")
    first = conditioning_cache_salt(request, {key: "a"}, registered_voice=("speaker", 123))
    second = conditioning_cache_salt(request, {key: "b"}, registered_voice=("speaker", 123))
    assert first != second


def test_ming3_tts_defaults_to_ip_voice_without_reference():
    adapter = Ming3AudioTTSAdapter(SpeechServingContext(server=SimpleNamespace(uploaded_speakers={})))
    request = OpenAICreateSpeechRequest(input="hello")
    assert adapter.validate(request) is None
    assert request.voice == "灵小柔"
    prepared = asyncio.run(adapter.build(request, [], False))
    info = prepared.prompt["additional_information"]
    assert json.loads(info["instruction"])["audio_sequence"][0]["IP"] == "灵小柔"
    assert info["prompt_audio_mode"] == "none"
    assert info["speaker_conditioning"] == "mute"
    assert "reference_audio" not in info


@pytest.mark.parametrize("budget", [None, 1, 2000, 4096])
def test_phonon_forwards_request_budget(mocker, budget):
    from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech
    from vllm_omni.entrypoints.openai.tts_adapters.phonon import PhononAdapter

    mocker.patch.object(PhononAdapter, "_load_assets", return_value=(SimpleNamespace(encode=lambda text: [1, 2]), 3))
    defaults = [SamplingParams(max_tokens=1500)]
    server = mocker.Mock()
    server.engine_client = SimpleNamespace(
        errored=False, default_sampling_params_list=defaults, generate=mocker.Mock(return_value=object())
    )
    server.model_config = SimpleNamespace(async_chunk=True)
    server._tts_model_type = "phonon"
    server._validate_speech_sample_rate.return_value = None
    server.request_logger = None
    server._speech_output_policies = {}
    adapter = PhononAdapter(SpeechServingContext(server=server, engine_client=server.engine_client))
    server._get_tts_adapter.return_value = adapter
    request = OpenAICreateSpeechRequest(input="Hello", voice="default", max_new_tokens=budget)
    asyncio.run(OmniOpenAIServingSpeech._prepare_speech_generation(server, request, request_id="test"))
    forwarded = server.engine_client.generate.call_args.kwargs["sampling_params_list"]
    assert forwarded[0].max_tokens == (1500 if budget is None else budget)
    assert defaults[0].max_tokens == 1500


@pytest.mark.parametrize("budget", [0, 4097])
def test_phonon_rejects_invalid_request_budget(budget):
    from vllm_omni.entrypoints.openai.tts_adapters.phonon import PhononAdapter

    adapter = PhononAdapter.__new__(PhononAdapter)
    request = SimpleNamespace(
        input="Hello", voice="default", ref_audio=None, speaker_embedding=None, max_new_tokens=budget
    )
    assert "max_new_tokens" in adapter.validate(request)


def _yue2_request(**overrides: Any) -> OpenAICreateSpeechRequest:
    fields: dict[str, Any] = {
        "input": "[Verse]\nTwinkle, twinkle, little star",
        "instructions": "gentle acoustic folk, 90 BPM",
    }
    fields.update(overrides)
    return OpenAICreateSpeechRequest(**fields)


@pytest.mark.parametrize(
    "overrides, err_substr",
    [
        pytest.param({"duration_seconds": 30.0}, "max_new_tokens", id="duration_seconds"),
        pytest.param({"token_count": 250}, "token_count", id="token_count"),
        pytest.param({"speaker_embedding": [0.1] * 16}, "speaker_embedding", id="speaker_embedding"),
        pytest.param({"x_vector_only_mode": True}, "x_vector_only_mode", id="x_vector_only_mode"),
        pytest.param({"ambient_sound": "rain"}, "ambient_sound", id="ambient_sound"),
        pytest.param({"initial_codec_chunk_frames": 10}, "initial_codec_chunk_frames", id="initial_codec_chunk_frames"),
        pytest.param({"non_streaming_mode": False}, "non_streaming_mode", id="non_streaming_mode"),
        pytest.param({"ref_audio_2": "data:audio/wav;base64,AA=="}, "ref_audio_2", id="ref_audio_2"),
        pytest.param(
            {"extra_params": {"cot": "off", "yue2_max_audio_frames": 500}},
            "yue2_max_audio_frames",
            id="extra_params_unknown_key",
        ),
        pytest.param(
            {"extra_params": {"temperature": 0.3, "foo": 1}},
            "fixed sampling",
            id="extra_params_sampling_key_reported_first",
        ),
    ],
)
def test_yue2_validate_rejects_unused_fields(overrides: dict[str, object], err_substr: str) -> None:
    err = Yue2Adapter(SimpleNamespace()).validate(_yue2_request(**overrides))
    assert err is not None
    assert err_substr in err


def test_yue2_validate_accepts_supported_request() -> None:
    adapter = Yue2Adapter(SimpleNamespace())
    assert adapter.validate(_yue2_request()) is None
    full = _yue2_request(max_new_tokens=400, seed=7, extra_params={"cot": "full", "abc": "X:1\nK:C\nCDEF|"})
    assert adapter.validate(full) is None
    assert adapter.validate(_yue2_request(extra_params={"cot": "off", "foo": None})) is None


@pytest.mark.parametrize(
    "extra", [{"abc_max_tokens": 512}, {"cfg_scale": 1.5}, {"abc_max_tokens": 512, "cfg_scale": 1.5}]
)
def test_yue2_accepts_abc_budget_and_guidance(extra: dict[str, int | float]) -> None:
    request = _yue2_request(extra_params={"cot": "full", **extra})
    assert Yue2Adapter(SimpleNamespace()).validate(request) is None

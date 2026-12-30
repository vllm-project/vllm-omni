# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression coverage for Breeze's public speech request compatibility."""

from concurrent.futures import Executor
from dataclasses import dataclass
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from pydantic import ValidationError
from vllm import SamplingParams

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext
from vllm_omni.entrypoints.openai.tts_adapters.breeze_tts_2 import BreezeTTS2Adapter
from vllm_omni.model_executor.models.breeze_tts_2.prompt import DEFAULT_INSTRUCTION
from vllm_omni.utils.speaker_cache import SpeakerEmbeddingCache

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
REFERENCE = "data:audio/wav;base64,cHVibGljLXRlc3QtZGF0YQ=="


@dataclass
class ModelConfigStub:
    max_model_len: int


@dataclass
class EngineStub:
    model_config: ModelConfigStub


@dataclass
class ServerStub:
    _tts_executor: Executor | None
    _validate_ref_audio_format: Mock
    _resolve_ref_audio_array: AsyncMock
    uploaded_speakers: dict[str, dict]
    _apply_uploaded_speaker: Mock
    _voice_created_at: Mock
    _speaker_cache: SpeakerEmbeddingCache


@pytest.fixture
def adapter():
    engine = EngineStub(model_config=ModelConfigStub(max_model_len=32))
    server = ServerStub(
        _tts_executor=None,
        _validate_ref_audio_format=Mock(return_value=None),
        _resolve_ref_audio_array=AsyncMock(return_value=(np.ones(1920, dtype=np.float32), 24000, "key")),
        uploaded_speakers={},
        _apply_uploaded_speaker=Mock(return_value=None),
        _voice_created_at=Mock(return_value=17),
        _speaker_cache=SpeakerEmbeddingCache(max_bytes=1 << 20),
    )
    result = BreezeTTS2Adapter(SpeechServingContext(server=server, engine_client=engine))
    result.tokenizer = Mock()
    result.tokenizer.encode.side_effect = lambda text, **kwargs: list(text.encode("utf-8"))
    return result


@pytest.mark.parametrize("voice,tag", [(None, "S0"), ("default", "S0"), ("", "S0"), ("S9", "S9"), ("[S2]", "S2")])
def test_speaker_tags_reach_the_conditioning_prompt(adapter, voice, tag):
    request = OpenAICreateSpeechRequest(input="Hello.", voice=voice)
    assert adapter.validate(request) is None
    prompt = adapter._build_prompt(request, SamplingParams(), None)
    target = bytes(prompt["additional_information"]["breeze_prompt"]["target_ids"]).decode()
    assert target == f"[{tag}]<ins_bos>{DEFAULT_INSTRUCTION}<ins_eos>Hello."


def test_explicit_empty_instruction_remains_empty(adapter):
    request = OpenAICreateSpeechRequest(input="Hello.", instructions="")
    prompt = adapter._build_prompt(request, SamplingParams(), None)
    target = bytes(prompt["additional_information"]["breeze_prompt"]["target_ids"]).decode()
    assert target == "[S0]<ins_bos><ins_eos>Hello."


@pytest.mark.parametrize(
    "extra,expected",
    [({"cfg_scale": 4.0}, 4.0), ({"guidance_scale": 2.0, "cfg_scale": 4.0}, 2.0)],
)
def test_cfg_alias_and_explicit_guidance_precedence(adapter, extra, expected):
    request = OpenAICreateSpeechRequest(input="Hello.", extra_params=extra)
    assert adapter.validate(request) is None
    prompt = adapter._build_prompt(request, SamplingParams(), None)
    assert prompt["additional_information"]["breeze_prompt"]["guidance_scale"] == expected
    assert prompt["additional_information"]["cfg_group"]["role"] == "cond"


@pytest.mark.parametrize("reference", [None, REFERENCE, [REFERENCE]])
def test_custom_voice_and_false_x_vector_are_compatible(adapter, reference):
    request = OpenAICreateSpeechRequest(
        input="Hello.",
        task_type="CustomVoice",
        x_vector_only_mode=False,
        ref_audio=reference,
        ref_text="Reference words." if reference is not None else None,
    )
    assert adapter.validate(request) is None
    if reference is not None:
        adapter.ctx.server._validate_ref_audio_format.assert_called_once_with(REFERENCE)


@pytest.mark.asyncio
async def test_single_reference_list_is_resolved_once_and_preserved_in_prompt(adapter):
    request = OpenAICreateSpeechRequest(
        input="New words.", voice="S1", ref_audio=[REFERENCE], ref_text="Reference words.", task_type="Base"
    )
    assert adapter.validate(request) is None
    prepared = await adapter.build(request, [SamplingParams()], has_inline_ref_audio=True)
    adapter.ctx.server._resolve_ref_audio_array.assert_awaited_once_with(REFERENCE)
    info = prepared.prompt["additional_information"]
    assert bytes(info["breeze_prompt"]["reference_ids"]).decode() == "[S1]Reference words."
    assert info["breeze_prompt"]["reference_frames"] == 1
    np.testing.assert_array_equal(info["reference_waveform"].numpy(), np.ones(1920, dtype=np.float32))


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"input": " \n"}, "empty"),
        ({"speed": 1.2}, "speed"),
        ({"language": "English"}, "language"),
        ({"ref_audio_2": REFERENCE}, "one reference"),
        ({"speaker_embedding": [0.1, 0.2]}, "one reference"),
        ({"x_vector_only_mode": True}, "x_vector_only_mode"),
        ({"ref_audio": [REFERENCE, REFERENCE], "ref_text": "words"}, "exactly one"),
        ({"ref_audio": REFERENCE}, "transcript"),
        ({"ref_audio": REFERENCE, "ref_text": " "}, "transcript"),
        ({"ref_text": "words"}, "requires ref_audio"),
        ({"task_type": "Base"}, "VoiceDesign"),
        ({"ref_audio": REFERENCE, "ref_text": "words", "task_type": "VoiceDesign"}, "Base"),
        ({"extra_params": {"unknown": 1}}, "Unsupported"),
        ({"extra_params": {"cfg_scale": float("inf")}}, "finite number"),
        ({"extra_params": {"cfg_scale": 0}}, "positive"),
        ({"extra_params": {"guidance_scale": 0, "cfg_scale": 4}}, "positive"),
        ({"extra_params": {"top_p": 0}}, "top_p"),
        ({"extra_params": {"top_p": 1.1}}, "top_p"),
        ({"extra_params": {"top_k": 1.5}}, "top_k"),
        ({"extra_params": {"top_k": -2}}, "top_k"),
    ],
)
def test_unsupported_or_invalid_inputs_fail_before_build(adapter, kwargs, fragment):
    request = OpenAICreateSpeechRequest(**{"input": "Hello.", **kwargs})
    error = adapter.validate(request)
    assert error is not None and fragment in error
    adapter.ctx.server._resolve_ref_audio_array.assert_not_awaited()


@pytest.mark.parametrize(
    "key,value",
    [
        ("temperature", True),
        ("temperature", float("nan")),
        ("repetition_penalty", 0),
        ("temperature", -0.1),
    ],
)
def test_invalid_sampling_overrides_are_rejected_by_request_schema(key, value):
    with pytest.raises(ValidationError, match=rf"extra_params\.{key}"):
        OpenAICreateSpeechRequest(input="Hello.", extra_params={key: value})


def test_empty_reference_list_is_rejected_by_request_schema():
    with pytest.raises(ValidationError, match="list cannot be empty"):
        OpenAICreateSpeechRequest(input="Hello.", ref_audio=[])


def test_reference_format_validation_error_is_preserved(adapter):
    adapter.ctx.server._validate_ref_audio_format.return_value = "Unsupported reference format"
    request = OpenAICreateSpeechRequest(input="Hello.", ref_audio=[REFERENCE], ref_text="words")
    assert adapter.validate(request) == "Unsupported reference format"


@pytest.mark.parametrize("requested,expected", [(None, 9), (4, 4), (200, 9)])
def test_sampling_override_clones_defaults_and_caps_remaining_context(adapter, requested, expected):
    defaults = [SamplingParams(max_tokens=20, top_k=50), SamplingParams(max_tokens=100)]
    request = OpenAICreateSpeechRequest(
        input="Hello.", max_new_tokens=requested, extra_params={"repetition_penalty": 1.7}
    )
    result = adapter.apply_sampling_overrides(defaults, request, {"prompt_token_ids": [0] * 23})
    assert result is not defaults and result[0] is not defaults[0]
    assert result[0].max_tokens == expected
    assert result[0].repetition_penalty == 1.7
    assert (defaults[0].max_tokens, defaults[0].repetition_penalty) == (20, 1.0)
    assert result[1].max_tokens == defaults[1].max_tokens == 100


def test_sampling_override_normalizes_disabled_top_k_without_mutating_default(adapter):
    default = SamplingParams(max_tokens=20)
    default.top_k = 0
    result = adapter.apply_sampling_overrides([default], OpenAICreateSpeechRequest(input="Hello."))
    assert result[0].top_k == -1
    assert default.top_k == 0


@pytest.mark.parametrize("prompt_length", [32, 33])
def test_filled_context_is_rejected_without_mutating_sampling_defaults(adapter, prompt_length):
    default = SamplingParams(max_tokens=20)
    request = OpenAICreateSpeechRequest(input="Hello.", max_new_tokens=4)
    with pytest.raises(ValueError, match="fills the model context"):
        adapter.apply_sampling_overrides([default], request, {"prompt_token_ids": [0] * prompt_length})
    assert default.max_tokens == 20


@pytest.fixture
def uploaded(adapter):
    server = adapter.ctx.server
    server.uploaded_speakers["clara"] = {"ref_text": "Stored words.", "file_path": "clara.safetensors"}

    def apply(request):
        if request.ref_audio is None:
            request.ref_audio = REFERENCE
            request.ref_text = request.ref_text or server.uploaded_speakers["clara"]["ref_text"]

    server._apply_uploaded_speaker.side_effect = apply
    return adapter


@pytest.mark.asyncio
async def test_uploaded_voice_uses_its_recording_and_identity_not_its_name_as_a_tag(uploaded):
    request = OpenAICreateSpeechRequest(input="New words.", voice="Clara")
    assert uploaded.validate(request) is None
    prepared = await uploaded.build(request, [SamplingParams()], has_inline_ref_audio=False)
    conditioning = prepared.prompt["additional_information"]["breeze_prompt"]
    assert bytes(conditioning["reference_ids"]).decode() == "[S0]Stored words."
    assert bytes(conditioning["target_ids"]).decode().startswith("[S0]<ins_bos>")
    assert (conditioning["voice_name"], conditioning["voice_created_at"]) == ("clara", 17)


@pytest.mark.asyncio
async def test_inline_reference_never_borrows_an_uploaded_identity(uploaded):
    request = OpenAICreateSpeechRequest(input="Hi.", voice="clara", ref_audio=REFERENCE, ref_text="Other words.")
    assert uploaded.validate(request) is None
    prepared = await uploaded.build(request, [SamplingParams()], has_inline_ref_audio=True)
    assert "voice_name" not in prepared.prompt["additional_information"]["breeze_prompt"]


def test_uploaded_voice_without_transcript_is_rejected(uploaded):
    uploaded.ctx.server.uploaded_speakers["clara"]["ref_text"] = None
    assert "no transcript" in uploaded.validate(OpenAICreateSpeechRequest(input="Hi.", voice="clara"))


@pytest.mark.parametrize("voice", ["af_bella", "Sam", "S", "[clara]", "S10", "[S10]", "[S1", "S1]"])
def test_unknown_voice_name_is_rejected(adapter, voice):
    assert "Unknown voice" in adapter.validate(OpenAICreateSpeechRequest(input="Hi.", voice=voice))


@pytest.mark.parametrize("voice", ["s10", "S10"])
def test_upload_named_like_an_out_of_range_tag_is_used_in_any_case(uploaded, voice):
    server = uploaded.ctx.server
    server.uploaded_speakers["s10"] = server.uploaded_speakers["clara"]
    request = OpenAICreateSpeechRequest(input="Hi.", voice=voice)
    assert uploaded.validate(request) is None
    assert request._registered_voice_reference.name == "s10"


def test_speaker_tag_wins_over_an_upload_with_the_same_name(uploaded):
    server = uploaded.ctx.server
    server.uploaded_speakers["s1"] = server.uploaded_speakers["clara"]
    request = OpenAICreateSpeechRequest(input="Hi.", voice="S1")
    assert uploaded.validate(request) is None
    assert request.ref_audio is None and request._registered_voice_reference is None


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["replace", "delete"])
async def test_request_keeps_the_upload_it_started_with(uploaded, change):
    server = uploaded.ctx.server
    recording = np.full(1920, 0.25, dtype=np.float32)

    async def change_voice_while_resolving(audio):
        if change == "replace":
            server._voice_created_at.return_value = 18
        else:
            server._voice_created_at.return_value = 0
            del server.uploaded_speakers["clara"]
        return recording, 24000, "key"

    server._resolve_ref_audio_array.side_effect = change_voice_while_resolving
    request = OpenAICreateSpeechRequest(input="Hi.", voice="clara")
    assert uploaded.validate(request) is None
    prepared = await uploaded.build(request, [SamplingParams()], has_inline_ref_audio=False)
    info = prepared.prompt["additional_information"]
    conditioning = info["breeze_prompt"]
    assert (conditioning["voice_name"], conditioning["voice_created_at"]) == ("clara", 17)
    assert bytes(conditioning["target_ids"]).decode().startswith("[S0]<ins_bos>")
    np.testing.assert_array_equal(info["reference_waveform"].numpy(), recording)
    assert uploaded.validate(request) is None
    assert server._speaker_cache.memory_bytes() == 0


@pytest.mark.asyncio
async def test_uploaded_recording_is_prepared_once_until_its_voice_is_cleared(uploaded):
    server = uploaded.ctx.server
    server._resolve_ref_audio_array.return_value = (np.sin(np.arange(44100, dtype=np.float32) / 40), 44100, "key")

    async def waveform(**kwargs):
        request = OpenAICreateSpeechRequest(input="Hi.", **kwargs)
        inline = request.ref_audio is not None
        assert uploaded.validate(request) is None
        prepared = await uploaded.build(request, [SamplingParams()], has_inline_ref_audio=inline)
        return prepared.prompt["additional_information"]["reference_waveform"].numpy()

    inline = await waveform(ref_audio=REFERENCE, ref_text="Stored words.")
    assert server._speaker_cache.memory_bytes() == 0
    server._resolve_ref_audio_array.reset_mock()
    for _ in range(2):
        np.testing.assert_array_equal(await waveform(voice="clara"), inline)
    server._resolve_ref_audio_array.assert_awaited_once()
    server._speaker_cache.clear("clara")
    await waveform(voice="clara")
    assert server._resolve_ref_audio_array.await_count == 2


@pytest.mark.asyncio
async def test_uploaded_voice_works_with_the_speaker_cache_disabled(uploaded):
    server = uploaded.ctx.server
    server._speaker_cache = SpeakerEmbeddingCache(max_bytes=0)
    for _ in range(2):
        request = OpenAICreateSpeechRequest(input="Hi.", voice="clara")
        assert uploaded.validate(request) is None
        prepared = await uploaded.build(request, [SamplingParams()], has_inline_ref_audio=False)
        assert prepared.prompt["additional_information"]["breeze_prompt"]["voice_name"] == "clara"
    assert server._resolve_ref_audio_array.await_count == 2
    assert server._speaker_cache.memory_bytes() == 0

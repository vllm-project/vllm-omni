# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU coverage for the Reverb-TTS speech request adapter."""

import asyncio

import numpy as np
import pytest
from huggingface_hub import HfApi
from vllm.config import ModelConfig

from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech
from vllm_omni.entrypoints.openai.tts_adapters import detect_tts_model_type, resolve_adapter, reverb
from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext
from vllm_omni.entrypoints.openai.tts_adapters.reverb import ReverbAdapter

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
REFERENCE = "data:audio/wav;base64,cHVibGljLXRlc3QtZGF0YQ=="


@pytest.fixture(autouse=True)
def verbalis(monkeypatch):
    """Verbalis is optional: the tests run with or without it."""
    monkeypatch.setattr(reverb, "verbalis_available", lambda: True)


async def _resolve_ref_audio(ref_audio):
    return np.zeros(4, dtype=np.float32), 24000, None


def _engine(mocker, model="software-mansion/Reverb-TTS", revision=None, stage_model_config=False):
    model_config = mocker.Mock(spec=ModelConfig, model=model, revision=None)
    engine = mocker.Mock(spec=AsyncOmni, model=model, model_config=model_config, stage_configs=[])
    if stage_model_config:
        stage_config = mocker.Mock(spec=ModelConfig, model=model, revision=revision)
        engine.stage_configs = [mocker.Mock(spec=["model_config"], model_config=stage_config)]
    return engine


def _adapter(mocker, model="software-mansion/Reverb-TTS", uploaded=None, engine=None) -> ReverbAdapter:
    uploaded = {} if uploaded is None else uploaded

    def apply_uploaded_speaker(request):
        if request.voice in uploaded and request.ref_audio is None:
            request.ref_audio = REFERENCE

    server = mocker.Mock(spec=OmniOpenAIServingSpeech, uploaded_speakers=uploaded)
    server._apply_uploaded_speaker.side_effect = apply_uploaded_speaker
    server._validate_ref_audio_format.return_value = None
    server._resolve_ref_audio.side_effect = _resolve_ref_audio
    server._voice_created_at.return_value = 7
    engine = engine if engine is not None else _engine(mocker, model)
    return ReverbAdapter(SpeechServingContext(server=server, diffusion_engine=engine))


def _hub(mocker, snapshot_download):
    api = mocker.Mock(spec=HfApi)
    api.snapshot_download.side_effect = snapshot_download
    mocker.patch("vllm_omni.transformers_utils.repo_utils.hf_api", return_value=api)


def _build(adapter, request):
    has_inline_ref_audio = request.ref_audio is not None
    assert adapter.validate(request) is None
    return asyncio.run(adapter.build(request, [], has_inline_ref_audio))


def test_resolves_by_name_and_architecture():
    assert resolve_adapter("reverb_tts") is ReverbAdapter
    assert detect_tts_model_type("dit", "ReverbPipeline") == "reverb_tts"
    assert detect_tts_model_type("dit", "OmniVoicePipeline") == "omnivoice"


def test_lists_presets_and_languages_from_a_local_checkpoint(mocker, tmp_path):
    (tmp_path / "voices").mkdir()
    for name in ("en_male_narrator_1.json", "de_female_standard.json", "notes.txt"):
        (tmp_path / "voices" / name).write_text("{}")

    capabilities = _adapter(mocker, model=str(tmp_path)).load_capabilities()

    assert capabilities.supported_speakers == {"de_female_standard", "en_male_narrator_1"}
    assert {"en", "English", "pl", "Polish"} <= capabilities.supported_languages
    assert "zh" not in capabilities.supported_languages


def test_lists_no_presets_when_the_hub_is_unreachable(mocker):
    _hub(mocker, OSError("offline"))
    assert _adapter(mocker).load_capabilities().supported_speakers == frozenset()


@pytest.mark.parametrize(("served", "downloaded"), [(None, "v1.0.0"), ("main", "main")])
def test_lists_the_presets_of_the_served_revision(mocker, tmp_path, served, downloaded):
    """Presets come from the revision the pipeline loads: the served one, else the release tag."""
    (tmp_path / "voices").mkdir()
    (tmp_path / "voices" / "pl_male_standard.json").write_text("{}")
    revisions = []

    def snapshot_download(model, revision, allow_patterns):
        revisions.append(revision)
        return str(tmp_path)

    _hub(mocker, snapshot_download)
    engine = _engine(mocker, revision=served, stage_model_config=True)

    assert _adapter(mocker, engine=engine).load_capabilities().supported_speakers == {"pl_male_standard"}
    assert revisions == [downloaded]


def test_text_preparation_needs_verbalis_unless_turned_off(mocker, monkeypatch):
    monkeypatch.setattr(reverb, "verbalis_available", lambda: False)
    request = OpenAICreateSpeechRequest(input="I have 3 cats.", voice="en_male_narrator_1")
    assert "vllm-omni[reverb]" in _adapter(mocker).validate(request)

    request = OpenAICreateSpeechRequest(
        input="I have three cats.", voice="en_male_narrator_1", extra_params={"prepare_text": False}
    )
    assert _adapter(mocker).validate(request) is None


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"instructions": "whisper"}, "does not take instructions"),
        ({"language": "Chinese"}, "does not support language"),
        ({"voice": "en_male_narrator_1", "ref_audio": REFERENCE}, "either a preset voice or a reference"),
        ({"input": "  "}, "cannot be empty"),
    ],
)
def test_rejects_requests_the_model_cannot_serve(mocker, fields, error):
    request = OpenAICreateSpeechRequest(**{"input": "Hello.", **fields})
    assert error in _adapter(mocker).validate(request)


def test_a_preset_voice_reaches_the_pipeline(mocker):
    request = OpenAICreateSpeechRequest(input="Hello.", voice="en_male_narrator_1", language="en")
    prepared = _build(_adapter(mocker), request)
    assert prepared.model_type == "reverb_tts"
    assert prepared.prompt == {"input": "Hello.", "voice": "en_male_narrator_1", "lang": "en"}


def test_an_uploaded_voice_is_a_reference_not_a_preset(mocker):
    request = OpenAICreateSpeechRequest(input="Hello.", voice="alice", ref_text="Hi there.")
    prepared = _build(_adapter(mocker, uploaded={"alice": {}}), request)
    assert "voice" not in prepared.prompt
    assert prepared.prompt["voice_name"] == "alice"
    assert prepared.prompt["ref_text"] == "Hi there."
    assert prepared.prompt["ref_audio"][1] == 24000


def test_an_inline_reference_clones_the_recording(mocker):
    request = OpenAICreateSpeechRequest(input="Hello.", ref_audio=REFERENCE, language="Polish")
    prepared = _build(_adapter(mocker), request)
    assert set(prepared.prompt) == {"input", "ref_audio", "lang"}
    assert prepared.prompt["lang"] == "Polish"

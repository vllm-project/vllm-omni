# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from types import SimpleNamespace

import pytest

from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext
from vllm_omni.entrypoints.openai.tts_adapters.voxtream2 import Voxtream2Adapter
from vllm_omni.model_executor.models.voxtream2 import voxtream2_utils

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def request(**overrides):
    values = {
        "input": "Hello from Voxtream2",
        "ref_audio": None,
        "stream": False,
        "speed": None,
        "task_type": None,
        "language": None,
        "voice": None,
        "ref_text": None,
        "instructions": None,
        "x_vector_only_mode": None,
        "speaker_embedding": None,
        "max_new_tokens": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_validate_requires_reference_audio():
    adapter = Voxtream2Adapter(SpeechServingContext(server=SimpleNamespace()))

    assert adapter.validate(request()) == "Voxtream2 requires 'ref_audio' (reference audio for voice cloning)"


def test_build_uses_local_audio_and_native_speed(tmp_path, monkeypatch):
    audio_path = tmp_path / "reference.wav"
    audio_path.write_bytes(b"RIFF")
    server = SimpleNamespace(
        uploaded_speakers_dir=tmp_path,
        _allowed_local_media_path=str(tmp_path),
        _validate_ref_audio_format=lambda ref_audio: None,
    )
    adapter = Voxtream2Adapter(SpeechServingContext(server=server))
    monkeypatch.setenv("VOXTREAM2_ALLOWED_LOCAL_MEDIA_PATH", str(tmp_path))

    prepared = asyncio.run(adapter.build(request(ref_audio=audio_path.as_uri(), speed=1.25), [], False))

    additional = prepared.prompt["additional_information"]
    assert additional["text"] == ["Hello from Voxtream2"]
    assert additional["ref_audio_path"] == str(audio_path)
    assert additional["spk_rate"] == 1.25
    assert prepared.tts_params["_voxtream2_temp_ref_audio"] is None
    assert prepared.output_policy.accumulate_nonstreaming


def test_remote_reference_audio_is_owned_and_cleaned(tmp_path):
    async def resolve_ref_audio(ref_audio):
        return [0.0, 0.1, -0.1, 0.0], 16_000, None

    server = SimpleNamespace(
        uploaded_speakers_dir=tmp_path,
        _allowed_local_media_path=None,
        _validate_ref_audio_format=lambda ref_audio: None,
        _resolve_ref_audio=resolve_ref_audio,
    )
    adapter = Voxtream2Adapter(SpeechServingContext(server=server))

    prepared = asyncio.run(adapter.build(request(ref_audio="https://example.com/ref.wav"), [], False))
    temporary_audio = prepared.tts_params["_voxtream2_temp_ref_audio"]

    assert temporary_audio.path.is_file()
    temporary_audio.close()
    assert not temporary_audio.path.exists()


def test_failed_reference_audio_write_is_cleaned(tmp_path, monkeypatch):
    def fail_write(path, *args, **kwargs):
        with open(path, "wb") as output:
            output.write(b"partial")
        raise OSError("partial write")

    async def resolve_ref_audio(ref_audio):
        return [0.0, 0.1, -0.1, 0.0], 16_000

    monkeypatch.setattr(voxtream2_utils.sf, "write", fail_write)
    with pytest.raises(OSError, match="partial write"):
        asyncio.run(
            voxtream2_utils.prepare_voxtream2_ref_audio_path(
                "https://example.com/ref.wav",
                resolve_ref_audio=resolve_ref_audio,
                uploaded_speakers_dir=tmp_path,
            )
        )

    assert list(tmp_path.iterdir()) == []

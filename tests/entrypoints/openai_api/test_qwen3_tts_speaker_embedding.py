# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""
E2E tests for speaker_embedding API parameter.

Tests Base models (0.6B-Base and 1.7B-Base) which support voice cloning
via pre-computed ECAPA-TDNN embeddings, bypassing ref_audio extraction.

Invalid combinations (mutually exclusive with ref_audio, empty embedding,
wrong embedding dimensions) live in
``tests/dfx/reliability/http_invalid/test_invalid_audio_speech.py``.
"""

import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import struct

import httpx
import pytest

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path

MODEL_BASE = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
MODEL_BASE_1_7B = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

# A synthetic 1024-dim speaker embedding (all 0.1 — not a real voice, but
# exercises the full code path through Qwen3TTSPromptEmbedsBuilder.build_prompt_embeds).
DUMMY_EMBEDDING_1024 = [0.1] * 1024
DUMMY_EMBEDDING_2048 = [0.1] * 2048

SYN_TEXT = "Hello."
MIN_AUDIO_BYTES = 2000
_CODEC_EOS_MISS = "did not emit codec EOS"


base_server_params = [
    pytest.param(
        OmniServerParams(
            model=MODEL_BASE,
            stage_config_path=get_deploy_config_path("qwen3_tts.yaml"),
            server_args=[
                "--trust-remote-code",
                "--stage-overrides",
                '{"0": {"enforce_eager": true}, "1": {"enforce_eager": true}}',
                "--disable-log-stats",
            ],
        ),
        id="qwen3-tts-0.6b-base",
    )
]

base_1_7b_server_params = [
    pytest.param(
        OmniServerParams(
            model=MODEL_BASE_1_7B,
            stage_config_path=get_deploy_config_path("qwen3_tts.yaml"),
            server_args=[
                "--trust-remote-code",
                "--stage-overrides",
                '{"0": {"enforce_eager": true}, "1": {"enforce_eager": true}}',
                "--disable-log-stats",
            ],
        ),
        id="qwen3-tts-1.7b-base",
    )
]


def verify_wav_audio(content: bytes) -> bool:
    if len(content) < 44:
        return False
    return content[:4] == b"RIFF" and content[8:12] == b"WAVE"


def assert_not_silence(pcm_bytes: bytes):
    """Assert PCM16 samples are not all identical (e.g. all-silence)."""
    samples = struct.unpack(f"<{len(pcm_bytes) // 2}h", pcm_bytes)
    unique = set(samples)
    assert len(unique) > 1, f"All-silence detected: {len(samples)} samples, unique values: {unique}"


def _is_codec_eos_miss(response: httpx.Response) -> bool:
    return response.status_code == 500 and _CODEC_EOS_MISS in response.text


def post_audio_speech(url: str, payload: dict, *, extra_retries: int = 0) -> httpx.Response:
    """POST /v1/audio/speech, optionally retrying the whole request on miss-EOS.

    Non-streaming Base serving already discards an incomplete generation and
    retries once when the caller omits ``max_new_tokens``. Raw PCM streams
    cannot retry inside serving, so CI uses ``extra_retries=1`` on that path.
    """
    last_response: httpx.Response | None = None
    for attempt in range(extra_retries + 1):
        try:
            with httpx.Client(timeout=120.0) as client:
                last_response = client.post(url, json=payload)
        except httpx.RemoteProtocolError:
            if attempt >= extra_retries:
                raise
            continue
        if attempt < extra_retries and _is_codec_eos_miss(last_response):
            continue
        return last_response
    assert last_response is not None
    return last_response


# ── 0.6B-Base model tests ──


@pytest.mark.parametrize("omni_server", base_server_params, indirect=True)
class TestSpeakerEmbeddingBase:
    """Speaker embedding tests against the 0.6B-Base model (supports Base task)."""

    @pytest.mark.advanced_model
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_speaker_embedding_produces_audio(self, omni_server) -> None:
        """speaker_embedding with Base task produces valid WAV audio."""
        url = f"http://{omni_server.host}:{omni_server.port}/v1/audio/speech"
        payload = {
            "model": omni_server.model,
            "input": SYN_TEXT,
            "task_type": "Base",
            "speaker_embedding": DUMMY_EMBEDDING_1024,
            "x_vector_only_mode": True,
            "response_format": "wav",
        }
        response = post_audio_speech(url, payload)

        assert response.status_code == 200, f"Request failed: {response.text}"
        assert response.headers.get("content-type") == "audio/wav"
        assert verify_wav_audio(response.content), "Response is not valid WAV"
        assert len(response.content) > MIN_AUDIO_BYTES, f"Audio too small: {len(response.content)} bytes"

    @pytest.mark.advanced_model
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_speaker_embedding_pcm_not_silence(self, omni_server) -> None:
        """speaker_embedding PCM output contains real audio, not all-silence."""
        url = f"http://{omni_server.host}:{omni_server.port}/v1/audio/speech"
        payload = {
            "model": omni_server.model,
            "input": SYN_TEXT,
            "task_type": "Base",
            "speaker_embedding": DUMMY_EMBEDDING_1024,
            "x_vector_only_mode": True,
            "response_format": "pcm",
        }
        response = post_audio_speech(url, payload)

        assert response.status_code == 200, f"Request failed: {response.text}"
        assert len(response.content) > MIN_AUDIO_BYTES
        assert_not_silence(response.content)

    @pytest.mark.advanced_model
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_speaker_embedding_streaming(self, omni_server) -> None:
        """speaker_embedding works with streaming PCM output."""
        url = f"http://{omni_server.host}:{omni_server.port}/v1/audio/speech"
        payload = {
            "model": omni_server.model,
            "input": SYN_TEXT,
            "task_type": "Base",
            "speaker_embedding": DUMMY_EMBEDDING_1024,
            "x_vector_only_mode": True,
            "response_format": "pcm",
            "stream": True,
            "stream_format": "audio",
        }
        # Raw PCM streams cannot retry inside serving; retry the whole request once.
        response = post_audio_speech(url, payload, extra_retries=1)

        assert response.status_code == 200, f"Request failed: {response.text}"
        assert "audio/pcm" in response.headers.get("content-type", "")
        assert len(response.content) > MIN_AUDIO_BYTES
        assert_not_silence(response.content)


# ── 1.7B-Base model tests (2048-dim embeddings) ──


@pytest.mark.parametrize("omni_server", base_1_7b_server_params, indirect=True)
class TestSpeakerEmbedding1_7B:
    """Speaker embedding tests against the 1.7B-Base model (2048-dim embeddings)."""

    @pytest.mark.advanced_model
    @pytest.mark.tts
    @hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
    def test_2048_dim_embedding_produces_audio(self, omni_server) -> None:
        """2048-dim speaker_embedding with 1.7B-Base model produces valid WAV audio."""
        url = f"http://{omni_server.host}:{omni_server.port}/v1/audio/speech"
        payload = {
            "model": omni_server.model,
            "input": SYN_TEXT,
            "task_type": "Base",
            "speaker_embedding": DUMMY_EMBEDDING_2048,
            "x_vector_only_mode": True,
            "response_format": "wav",
        }
        response = post_audio_speech(url, payload)

        assert response.status_code == 200, f"Request failed: {response.text}"
        assert response.headers.get("content-type") == "audio/wav"
        assert verify_wav_audio(response.content), "Response is not valid WAV"
        assert len(response.content) > MIN_AUDIO_BYTES, f"Audio too small: {len(response.content)} bytes"


class _FakeSpeechResponse:
    def __init__(self, status_code: int, text: str = "") -> None:
        self.status_code = status_code
        self.text = text


def _patch_speech_client(mocker, *, side_effect=None, return_value=None):
    client = mocker.MagicMock()
    client.__enter__.return_value = client
    client.__exit__.return_value = False
    if side_effect is not None:
        client.post.side_effect = side_effect
    else:
        client.post.return_value = return_value
    mocker.patch("httpx.Client", return_value=client)
    return client


@pytest.mark.core_model
@pytest.mark.cpu
def test_post_audio_speech_retries_remote_protocol_error(mocker) -> None:
    ok = _FakeSpeechResponse(200)
    client = _patch_speech_client(mocker, side_effect=[httpx.RemoteProtocolError("incomplete chunked read"), ok])

    response = post_audio_speech("http://example/v1/audio/speech", {}, extra_retries=1)

    assert response is ok
    assert client.post.call_count == 2


@pytest.mark.core_model
@pytest.mark.cpu
def test_post_audio_speech_retries_codec_eos_http_500(mocker) -> None:
    miss = _FakeSpeechResponse(500, "Qwen3-TTS Base did not emit codec EOS before its token budget")
    ok = _FakeSpeechResponse(200)
    client = _patch_speech_client(mocker, side_effect=[miss, ok])

    response = post_audio_speech("http://example/v1/audio/speech", {}, extra_retries=1)

    assert response is ok
    assert client.post.call_count == 2


@pytest.mark.core_model
@pytest.mark.cpu
def test_post_audio_speech_does_not_retry_unrelated_http_500(mocker) -> None:
    boom = _FakeSpeechResponse(500, "engine dead")
    client = _patch_speech_client(mocker, return_value=boom)

    response = post_audio_speech("http://example/v1/audio/speech", {}, extra_retries=1)

    assert response is boom
    assert client.post.call_count == 1


@pytest.mark.core_model
@pytest.mark.cpu
def test_post_audio_speech_without_extra_retries_raises(mocker) -> None:
    client = _patch_speech_client(mocker, side_effect=httpx.RemoteProtocolError("incomplete chunked read"))

    with pytest.raises(httpx.RemoteProtocolError):
        post_audio_speech("http://example/v1/audio/speech", {}, extra_retries=0)
    assert client.post.call_count == 1

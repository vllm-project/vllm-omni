# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for audio output format handling in chat completions.

Covers:
- #4716: audio.format parameter must be respected, not hardcoded to WAV
- Format validation rejects unsupported formats
- pcm16 is mapped to pcm for soundfile compatibility
- Default format is WAV when not specified
- create_audio encodes correctly for each supported format
"""

from __future__ import annotations

import base64
import json
from io import BytesIO

import numpy as np
import pytest
import soundfile
import torch
import torchaudio

from vllm_omni.entrypoints.openai.audio_utils_mixin import AudioMixin, StreamingAudioResampler
from vllm_omni.entrypoints.openai.protocol.audio import (
    DEFAULT_AUDIO_FORMAT,
    SUPPORTED_AUDIO_FORMATS,
    SUPPORTED_CHAT_AUDIO_FORMATS,
    CreateAudio,
)
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.mm_outputs import MultimodalCompletionOutput, MultimodalPayload

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class TestAudioFormatConstants:
    def test_default_format_is_wav(self):
        assert DEFAULT_AUDIO_FORMAT == "wav"

    def test_supported_formats_no_aac(self):
        assert "aac" not in SUPPORTED_AUDIO_FORMATS

    def test_chat_formats_include_pcm16(self):
        assert "pcm16" in SUPPORTED_CHAT_AUDIO_FORMATS

    def test_chat_formats_superset_of_audio_formats(self):
        assert SUPPORTED_AUDIO_FORMATS <= SUPPORTED_CHAT_AUDIO_FORMATS


class TestCreateAudio:
    @pytest.fixture
    def mixin(self):
        return AudioMixin()

    @pytest.fixture
    def audio_tensor(self):
        return np.sin(np.linspace(0, 2 * np.pi, 24000)).astype(np.float32)

    @pytest.mark.parametrize(
        ("fmt", "media_type", "magic_prefix", "forbidden_prefix"),
        [
            ("wav", "audio/wav", b"RIFF", None),
            ("mp3", "audio/mpeg", None, b"RIFF"),
            ("flac", "audio/flac", b"fLaC", None),
            ("opus", None, None, None),
            ("pcm", None, None, None),
        ],
        ids=["wav", "mp3", "flac", "opus", "pcm"],
    )
    def test_create_audio_supported_formats(self, mixin, audio_tensor, fmt, media_type, magic_prefix, forbidden_prefix):
        audio_obj = CreateAudio(
            audio_tensor=audio_tensor,
            sample_rate=24000,
            response_format=fmt,
            speed=1.0,
            base64_encode=False,
        )
        response = mixin.create_audio(audio_obj)
        assert len(response.audio_data) > 0
        assert response.audio_metadata is not None
        assert response.audio_metadata.model_dump() == {
            "format": fmt,
            "sample_rate_hz": 24000,
            "frame_count": 24000,
            "channels": 1,
        }

        if media_type is not None:
            assert response.media_type == media_type
        if magic_prefix is not None:
            assert response.audio_data.startswith(magic_prefix)
        if forbidden_prefix is not None:
            assert not response.audio_data.startswith(forbidden_prefix)

    @pytest.mark.parametrize("channels", [1, 2])
    @pytest.mark.parametrize("sample_rate", [22050, 44100])
    def test_opus_resamples_unsupported_rates(self, mixin, sample_rate, channels):
        tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sample_rate) / sample_rate)).astype(np.float32)
        response = mixin.create_audio(
            CreateAudio(
                audio_tensor=tone if channels == 1 else np.stack((tone, tone)),
                sample_rate=sample_rate,
                response_format="opus",
                speed=1.0,
                base64_encode=False,
            )
        )

        assert response.media_type == "audio/ogg"
        assert response.audio_metadata is not None
        assert response.audio_metadata.sample_rate_hz == 48000
        assert response.audio_metadata.frame_count == 48000
        assert response.audio_metadata.channels == channels
        with soundfile.SoundFile(BytesIO(response.audio_data)) as audio_file:
            assert audio_file.subtype == "OPUS"
            assert audio_file.samplerate == 48000
            decoded = audio_file.read(dtype="float32", always_2d=True)
        assert decoded.shape[1] == channels
        assert decoded.shape[0] == pytest.approx(48000, abs=960)
        spectrum = np.abs(np.fft.rfft(decoded[:, 0]))
        assert np.argmax(spectrum) * 48000 / decoded.shape[0] == pytest.approx(440, abs=5)

    def test_unsupported_format_falls_back_to_default(self, mixin, audio_tensor):
        audio_obj = CreateAudio(
            audio_tensor=audio_tensor,
            sample_rate=24000,
            response_format="aac",
            speed=1.0,
            base64_encode=False,
        )
        response = mixin.create_audio(audio_obj)
        assert response.audio_data[:4] == b"RIFF"
        assert response.media_type == "audio/wav"
        assert response.audio_metadata.format == "wav"

    def test_base64_encoding(self, mixin, audio_tensor):
        audio_obj = CreateAudio(
            audio_tensor=audio_tensor,
            sample_rate=24000,
            response_format="wav",
            speed=1.0,
            base64_encode=True,
        )
        response = mixin.create_audio(audio_obj)
        decoded = base64.b64decode(response.audio_data)
        assert decoded[:4] == b"RIFF"

    @pytest.mark.parametrize(
        "channels,speed,frame_count",
        [(1, 1.0, 8000), (2, 2.0, 4000)],
        ids=["mono-resampled", "stereo-resampled-faster"],
    )
    def test_metadata_matches_transformed_waveform(self, mixin, audio_tensor, channels, speed, frame_count):
        response = mixin.create_audio(
            CreateAudio(
                audio_tensor=audio_tensor if channels == 1 else np.stack((audio_tensor, audio_tensor)),
                sample_rate=24000,
                output_sample_rate=8000,
                response_format="wav",
                speed=speed,
                base64_encode=False,
            )
        )

        with soundfile.SoundFile(BytesIO(response.audio_data)) as audio_file:
            assert audio_file.samplerate == 8000
            assert audio_file.frames == frame_count
            assert audio_file.channels == channels
            assert response.audio_metadata.model_dump() == {
                "format": "wav",
                "sample_rate_hz": audio_file.samplerate,
                "frame_count": audio_file.frames,
                "channels": audio_file.channels,
            }


class TestStreamingAudioResampler:
    @staticmethod
    def _resample(waveform):
        resampler = StreamingAudioResampler(24000, 8000)
        return np.concatenate(
            (
                resampler.process(waveform),
                resampler.process(np.empty(0), final=True),
            )
        )

    def test_chunk_boundaries_do_not_change_output(self):
        waveform = np.sin(np.linspace(0, 200 * np.pi, 24000, endpoint=False)).astype(np.float32)

        expected = self._resample(waveform)

        chunked = StreamingAudioResampler(24000, 8000)
        pieces = [chunked.process(chunk) for chunk in np.split(waveform, [137, 2048, 9001, 17003])]
        # Bounded FIR history must own its data, not retain the last large chunk.
        assert chunked._history.base is None
        pieces.append(chunked.process(np.empty(0), final=True))
        actual = np.concatenate(pieces)

        assert actual.shape == (8000,)
        np.testing.assert_allclose(actual, expected, atol=1e-6)

        reference = torchaudio.functional.resample(torch.from_numpy(waveform), 24000, 8000).numpy()
        np.testing.assert_allclose(actual[100:-100], reference[100:-100], atol=2e-3, rtol=1e-3)

    def test_integer_downsampling_with_single_sample_chunks_after_reset(self):
        waveform = np.random.default_rng(0).standard_normal(257).astype(np.float32)
        expected = self._resample(waveform)
        resampler = StreamingAudioResampler(24000, 8000)
        resampler.process(waveform[:19], final=True)
        resampler.reset()

        pieces = [resampler.process(chunk) for chunk in np.split(waveform, waveform.size)]
        pieces.append(resampler.process(np.empty(0), final=True))
        np.testing.assert_array_equal(np.concatenate(pieces), expected)

    def test_preserves_passband_signal(self):
        samples = np.arange(24000, dtype=np.float32)
        waveform = np.sin(2 * np.pi * 3000 * samples / 24000).astype(np.float32)

        output = self._resample(waveform)

        input_rms = np.sqrt(np.mean(waveform**2))
        output_rms = np.sqrt(np.mean(output[100:-100] ** 2))
        assert output_rms == pytest.approx(input_rms, rel=0.02)

    @pytest.mark.parametrize("frequency", [6000, 10000])
    def test_attenuates_aliasing_frequencies(self, frequency):
        samples = np.arange(24000, dtype=np.float32)
        waveform = np.sin(2 * np.pi * frequency * samples / 24000).astype(np.float32)

        output = self._resample(waveform)

        input_rms = np.sqrt(np.mean(waveform**2))
        output_rms = np.sqrt(np.mean(output[100:-100] ** 2))
        assert output_rms < input_rms * 0.01

    def test_supports_rational_downsampling_ratio(self):
        waveform = np.sin(np.linspace(0, 200 * np.pi, 24000, endpoint=False)).astype(np.float32)
        resampler = StreamingAudioResampler(24000, 16000)

        output = resampler.process(waveform, final=True)
        reference = torchaudio.functional.resample(torch.from_numpy(waveform), 24000, 16000).numpy()

        assert output.shape == (16000,)
        np.testing.assert_allclose(output[100:-100], reference[100:-100], atol=2e-3, rtol=1e-3)

    def test_rejects_multichannel_audio(self):
        resampler = StreamingAudioResampler(24000, 8000)

        with pytest.raises(ValueError, match="only supports mono audio"):
            resampler.process(np.zeros((2, 240), dtype=np.float32))


class TestResolveAudioFormat:
    """Test _resolve_audio_format via the serving chat class."""

    @pytest.fixture
    def serving_chat(self):
        from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

        return object.__new__(OmniOpenAIServingChat)

    def _make_request(self, audio_params=None):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

        req = ChatCompletionRequest(
            model="test-model",
            messages=[{"role": "user", "content": "hello"}],
        )
        if audio_params is not None:
            req.audio = audio_params
        return req

    def test_default_format_when_no_audio_params(self, serving_chat):
        request = self._make_request()
        result = serving_chat._resolve_audio_format(request)
        assert result == "wav"

    def test_extracts_mp3_format(self, serving_chat):
        request = self._make_request({"format": "mp3", "voice": "alloy"})
        result = serving_chat._resolve_audio_format(request)
        assert result == "mp3"

    def test_pcm16_mapped_to_pcm(self, serving_chat):
        request = self._make_request({"format": "pcm16", "voice": "alloy"})
        result = serving_chat._resolve_audio_format(request)
        assert result == "pcm"

    def test_invalid_format_returns_error(self, serving_chat):
        from vllm.entrypoints.serve.engine.protocol import ErrorResponse

        request = self._make_request({"format": "aac", "voice": "alloy"})
        result = serving_chat._resolve_audio_format(request)
        assert isinstance(result, ErrorResponse)
        assert "aac" in result.error.message

    def test_all_supported_formats_accepted(self, serving_chat):
        from vllm.entrypoints.serve.engine.protocol import ErrorResponse

        for fmt in SUPPORTED_CHAT_AUDIO_FORMATS:
            request = self._make_request({"format": fmt, "voice": "alloy"})
            result = serving_chat._resolve_audio_format(request)
            assert not isinstance(result, ErrorResponse), f"Format {fmt} should be accepted"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("fmt", ["pcm", "wav"])
def test_chat_audio_metadata_survives_response_serialization(stream, fmt):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse, UsageInfo

    from vllm_omni.entrypoints.openai.protocol.chat_completion import (
        OmniChatCompletionResponse,
        OmniChatCompletionStreamResponse,
    )
    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    serving_chat = object.__new__(OmniOpenAIServingChat)
    output = MultimodalCompletionOutput(
        index=0,
        text="",
        token_ids=[],
        cumulative_logprob=None,
        logprobs=None,
        multimodal_output=MultimodalPayload.from_dict(
            {"audio": [torch.zeros(17), torch.zeros(23)], "sr": torch.tensor(22050)}
        ),
        finish_reason="stop",
        stop_reason=None,
    )
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        audio={"format": fmt, "voice": "alloy"},
    )
    choices = serving_chat._create_audio_choice(
        OmniRequestOutput(outputs=[output], final_output_type="audio"), "assistant", request, stream=stream
    )
    assert not isinstance(choices, ErrorResponse)
    response_type = OmniChatCompletionStreamResponse if stream else OmniChatCompletionResponse
    response = response_type(
        id="chatcmpl-audio-metadata",
        created=0,
        model="test-model",
        choices=choices,
        usage=UsageInfo(prompt_tokens=0, completion_tokens=0, total_tokens=0),
    )

    serialized = json.loads(response.model_dump_json(exclude_unset=True))
    choice = serialized["choices"][0]
    frame_count = 23 if stream else 40
    assert choice["audio_metadata"] == {
        "format": fmt,
        "sample_rate_hz": 22050,
        "frame_count": frame_count,
        "channels": 1,
    }
    audio = choice["delta"]["content"] if stream else choice["message"]["audio"]["data"]
    raw = base64.b64decode(audio)
    if fmt == "wav":
        with soundfile.SoundFile(BytesIO(raw)) as audio_file:
            assert audio_file.frames == frame_count
            assert audio_file.samplerate == 22050
    else:
        assert len(raw) == frame_count * 2


@pytest.mark.parametrize("layout", ["mono", "interleaved", "planar", "strided"])
def test_float32_pcm_fast_path_matches_soundfile(layout):
    from vllm_omni.entrypoints.openai.audio_utils_mixin import _float32_to_pcm16_bytes

    rng = np.random.default_rng(0)
    audio = np.concatenate(
        [
            rng.uniform(-1.2, 1.2, 4096),
            np.array([-1.0, 1.0, 0.0, -0.0, 32767 / 32768, -1 / 32768, 0.5 / 32768, -0.5 / 32768]),
            np.array([np.nan, np.inf, -np.inf, np.nextafter(np.float32(1 / 32768), np.float32(0))]),
        ]
    ).astype(np.float32)
    if layout != "mono":
        audio = np.stack((audio, audio[::-1])).T  # Non-contiguous, channels-last stereo.
        if layout == "interleaved":
            audio = np.ascontiguousarray(audio)
        elif layout == "strided":
            audio = audio[::2]
    original = audio.copy()
    with BytesIO() as buffer:
        soundfile.write(buffer, audio, 24000, format="RAW", subtype="PCM_16")
        expected = buffer.getvalue()
    assert _float32_to_pcm16_bytes(audio) == expected
    np.testing.assert_array_equal(audio, original)


def test_float32_pcm_path_matches_soundfile_across_scales():
    from vllm_omni.entrypoints.openai.audio_utils_mixin import _float32_to_pcm16_bytes

    def reference(audio):
        with BytesIO() as buffer:
            soundfile.write(buffer, audio, 24000, format="RAW", subtype="PCM_16")
            return buffer.getvalue()

    rng = np.random.default_rng(1)
    for exponent in range(-40, 39, 3):
        audio = (rng.standard_normal(4096) * 10.0**exponent).astype(np.float32)
        with np.errstate(over="ignore", invalid="ignore"):
            assert _float32_to_pcm16_bytes(audio) == reference(audio)
    stereo = rng.uniform(-1.1, 1.1, (2, 4096)).astype(np.float32).T  # non-contiguous view
    assert _float32_to_pcm16_bytes(stereo) == reference(stereo)


@pytest.mark.parametrize("encoded", [False, True])
def test_streamed_mono_wav_is_byte_identical_to_soundfile(encoded):
    values = np.r_[np.linspace(-1.2, 1.2, 1024), np.nan, -np.inf, np.inf].astype(np.float32)
    expected = BytesIO()
    soundfile.write(expected, values, 24000, format="WAV")
    response = AudioMixin().create_audio(
        CreateAudio(audio_tensor=values, sample_rate=24000, response_format="wav", speed=1.0, base64_encode=encoded)
    )
    actual = base64.b64decode(response.audio_data) if encoded else response.audio_data
    assert actual == expected.getvalue()

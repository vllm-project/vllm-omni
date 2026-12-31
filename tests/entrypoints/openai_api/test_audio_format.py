# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for audio output format handling in chat completions.

Covers:
- #4716: audio.format parameter must be respected, not hardcoded to WAV
- Format validation rejects unsupported formats
- pcm16 is mapped to pcm for soundfile compatibility
- Default format is WAV when not specified
- create_audio encodes correctly for each supported format
- Streaming WAV clients decode PCM chunks and keep choices separate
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
        "audio_layout,channels,frame_count",
        [(None, 2, 1), ("channels_first", 2, 1), ("channels_last", 1, 2)],
        ids=["legacy-stereo", "explicit-stereo", "explicit-mono"],
    )
    def test_explicit_layout_disambiguates_short_audio(self, mixin, audio_layout, channels, frame_count):
        waveform = np.array([[0.25], [-0.5]], dtype=np.float32)
        layout_args = {} if audio_layout is None else {"audio_layout": audio_layout}
        response = mixin.create_audio(
            CreateAudio(audio_tensor=waveform, response_format="wav", base64_encode=False, **layout_args)
        )

        decoded, sample_rate = soundfile.read(BytesIO(response.audio_data), dtype="float32", always_2d=True)
        assert sample_rate == 24000
        assert decoded.shape == (frame_count, channels)
        assert response.audio_metadata.frame_count == frame_count
        assert response.audio_metadata.channels == channels
        np.testing.assert_array_equal(decoded, waveform if channels == 1 else waveform.T)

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
@pytest.mark.parametrize("fmt", ["pcm", "wav", "flac"])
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
    choices, header_emitted_indices = serving_chat._create_audio_choice(
        OmniRequestOutput(outputs=[output], final_output_type="audio"), "assistant", request, stream=stream
    )
    assert not isinstance(choices, ErrorResponse)
    assert header_emitted_indices == ({0} if stream and fmt == "wav" else set())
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
    if fmt in ("wav", "flac"):
        with soundfile.SoundFile(BytesIO(raw)) as audio_file:
            assert audio_file.frames == frame_count
            assert audio_file.samplerate == 22050
            assert audio_file.channels == 1
    else:
        assert len(raw) == frame_count * 2


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "shape,channels,audio_layout",
    [
        ((7,), 1, None),
        ((1, 7), 1, "channels_first"),
        ((7, 1), 1, "channels_last"),
        ((1, 1, 7), 1, "channels_first"),
        ((1, 1), 1, "channels_first"),
        ((2, 7), 2, "channels_first"),
        ((7, 2), 2, "channels_last"),
        ((1, 2, 7), 2, "channels_first"),
        ((2, 1), 2, "channels_first"),
        ((2, 1), 2, None),
        ((2, 1), 1, "channels_last"),
        ((1, 2), 2, "channels_last"),
    ],
    ids=[
        "mono",
        "mono-channel-first",
        "mono-channel-last",
        "mono-batched",
        "mono-single-sample",
        "stereo-channel-first",
        "stereo-channel-last",
        "stereo-batched",
        "stereo-single-frame",
        "stereo-single-frame-default-layout",
        "mono-channel-last-two-frames",
        "stereo-channel-last-single-frame",
    ],
)
def test_chat_wav_preserves_channels_and_samples(stream, shape, channels, audio_layout):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse

    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    frame_count = int(np.prod(shape)) // channels
    left = np.linspace(-0.5, 0.5, frame_count, dtype=np.float32)
    expected = left[:, None]
    if channels == 2:
        right = np.linspace(0.25, -0.25, frame_count, dtype=np.float32)
        expected = np.stack((left, right), axis=-1)
    waveform = expected if audio_layout == "channels_last" else expected.T
    mm_output = {"audio": torch.from_numpy(waveform.reshape(shape).copy()), "sr": 22050}
    if audio_layout is not None:
        mm_output["audio_layout"] = audio_layout
    output = MultimodalCompletionOutput(
        index=0,
        text="",
        token_ids=[],
        cumulative_logprob=None,
        logprobs=None,
        multimodal_output=MultimodalPayload.from_dict(mm_output),
        finish_reason="stop",
        stop_reason=None,
    )
    result = OmniRequestOutput(outputs=[output], final_output_type="audio")
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        audio={"format": "wav", "voice": "alloy"},
    )
    serving_chat = object.__new__(OmniOpenAIServingChat)
    choices, emitted = serving_chat._create_audio_choice(result, "assistant", request, stream=stream)
    assert not isinstance(choices, ErrorResponse)
    assert emitted == ({0} if stream else set())
    assert choices[0].audio_metadata.model_dump() == {
        "format": "wav",
        "sample_rate_hz": 22050,
        "frame_count": frame_count,
        "channels": channels,
    }
    audio = choices[0].delta.content if stream else choices[0].message.audio.data
    raw = base64.b64decode(audio)
    if stream:
        later, emitted = serving_chat._create_audio_choice(
            result, "assistant", request, stream=True, wav_header_sent={0}
        )
        assert not isinstance(later, ErrorResponse)
        assert emitted == set()
        later_pcm = base64.b64decode(later[0].delta.content)
        assert len(raw) == 44 + frame_count * channels * 2
        assert len(later_pcm) == frame_count * channels * 2
        assert raw[44:] == later_pcm
        raw += later_pcm
        expected = np.concatenate((expected, expected))
    decoded, sample_rate = soundfile.read(BytesIO(raw), dtype="float32", always_2d=True)
    assert sample_rate == 22050
    assert decoded.shape == expected.shape
    np.testing.assert_allclose(decoded, expected, rtol=0, atol=1 / 32768)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("shape", [(7,), (7, 1), (1, 7, 1)], ids=["flat", "channels-last", "batched"])
def test_chat_channels_last_mono_chunks_preserve_time_axis(stream, shape):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse

    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    expected = np.array([0.25, -0.5, 0.125, -0.25, 0.5, -0.125, 0], dtype=np.float32)
    waveform = torch.from_numpy(expected.reshape(shape))
    time_axis = -2 if waveform.ndim > 1 else -1
    chunks = list(torch.split(waveform, [2, 5], dim=time_axis))
    audio_steps = [([chunks[0]], 2), ([chunks[1]], 5)] if stream else [(chunks, 7)]
    request = ChatCompletionRequest(
        model="test-model",
        messages=[{"role": "user", "content": "hello"}],
        audio={"format": "wav", "voice": "alloy"},
    )
    serving_chat = object.__new__(OmniOpenAIServingChat)
    header_sent: set[int] = set()
    packets = []
    for audio_data, frame_count in audio_steps:
        output = MultimodalCompletionOutput(
            index=0,
            text="",
            token_ids=[],
            cumulative_logprob=None,
            logprobs=None,
            multimodal_output=MultimodalPayload.from_dict(
                {"audio": audio_data, "sr": 22050, "audio_layout": "channels_last"}
            ),
            finish_reason="stop",
            stop_reason=None,
        )
        choices, emitted = serving_chat._create_audio_choice(
            OmniRequestOutput(outputs=[output], final_output_type="audio"),
            "assistant",
            request,
            stream=stream,
            wav_header_sent=header_sent,
        )
        assert not isinstance(choices, ErrorResponse)
        assert emitted == ({0} if stream and not header_sent else set())
        header_sent.update(emitted)
        assert choices[0].audio_metadata.model_dump() == {
            "format": "wav",
            "sample_rate_hz": 22050,
            "frame_count": frame_count,
            "channels": 1,
        }
        audio = choices[0].delta.content if stream else choices[0].message.audio.data
        packets.append(base64.b64decode(audio))
    if stream:
        assert len(packets[0]) == 44 + 2 * 2
        assert len(packets[1]) == 5 * 2
    decoded, sample_rate = soundfile.read(BytesIO(b"".join(packets)), dtype="float32", always_2d=True)
    assert sample_rate == 22050
    np.testing.assert_array_equal(decoded, expected[:, None])


@pytest.mark.parametrize("stream", [False, True])
def test_chat_invalid_audio_layout_returns_error(stream):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.serve.engine.protocol import ErrorResponse

    from vllm_omni.entrypoints.openai.serving_chat import OmniOpenAIServingChat

    output = MultimodalCompletionOutput(
        index=0,
        text="",
        token_ids=[],
        cumulative_logprob=None,
        logprobs=None,
        multimodal_output=MultimodalPayload.from_dict({"audio": torch.ones(2, 1), "audio_layout": "unknown"}),
        finish_reason="stop",
        stop_reason=None,
    )
    serving_chat = object.__new__(OmniOpenAIServingChat)
    choices, emitted = serving_chat._create_audio_choice(
        OmniRequestOutput(outputs=[output], final_output_type="audio"),
        "assistant",
        ChatCompletionRequest(model="test-model", messages=[{"role": "user", "content": "hello"}]),
        stream=stream,
    )
    assert isinstance(choices, ErrorResponse)
    assert "Invalid audio layout" in choices.error.message
    assert emitted == set()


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


@pytest.fixture
def chat_wav_stream():
    from vllm.entrypoints.generate.base.protocol import DeltaMessage
    from vllm.entrypoints.serve.engine.protocol import UsageInfo

    from vllm_omni.entrypoints.openai.audio_utils_mixin import create_wav_header
    from vllm_omni.entrypoints.openai.protocol.chat_completion import (
        OmniChatCompletionResponseStreamChoice,
        OmniChatCompletionStreamResponse,
    )

    def build(channels):
        waveforms = {}
        for index in (1, 0):
            left = np.array([1000, -2000, 3000, -4000, 5000], dtype="<i2") + index * 1000
            waveforms[index] = np.column_stack((left, -left)) if channels == 2 else left[:, None]

        def event(index, content, modality="audio"):
            return OmniChatCompletionStreamResponse(
                id="chatcmpl-client-test",
                created=0,
                model="test-model",
                modality=modality,
                choices=[OmniChatCompletionResponseStreamChoice(index=index, delta=DeltaMessage(content=content))],
            )

        chunks = [event(index, "") for index in (1, 0)]
        for start, end in [(0, 2), (2, 5)]:
            for index in (1, 0):
                pcm = waveforms[index][start:end].astype("<i2").tobytes()
                if start == 0:
                    pcm = create_wav_header(22050 + index * 1950, channels) + pcm
                chunks.append(event(index, base64.b64encode(pcm).decode()))
                if start == 0:
                    chunks.append(event(index, f"choice-{index}", modality="text"))
        chunks.append(
            OmniChatCompletionStreamResponse(
                id="chatcmpl-client-test",
                created=0,
                model="test-model",
                choices=[],
                usage=UsageInfo(prompt_tokens=3, completion_tokens=5, total_tokens=8),
            )
        )
        return chunks, waveforms

    return build


def test_online_client_decodes_wav_stream_without_mixing_choices(chat_wav_stream):
    import time

    from tests.helpers.client import OnlineOmniClient

    chunks, waveforms = chat_wav_stream(channels=2)
    client = OnlineOmniClient(port=8091, log_stats=False)
    for _ in range(2):
        result = client._process_stream_omni_response(iter(chunks), wall_start=time.perf_counter())
        assert result.success
        assert result.audio_bytes is not None
        decoded, sr = soundfile.read(BytesIO(result.audio_bytes), dtype="float32", always_2d=True)
        assert sr == 22050
        np.testing.assert_array_equal(decoded, waveforms[0].astype(np.float32) / 32768)
        assert result.text_content == "choice-0"
        assert result.prompt_tokens == 3
        assert result.request_id == "chatcmpl-client-test"


@pytest.mark.parametrize("demo_name", ["qwen2_5_omni", "qwen3_omni"])
@pytest.mark.parametrize("channels", [1, 2])
def test_gradio_chat_stream_outputs_audio_once_and_resets_next_request(
    demo_name, channels, chat_wav_stream, monkeypatch, mocker
):
    import os
    import random
    import sys
    from importlib import import_module
    from types import ModuleType

    from openai import OpenAI

    # Run the API generator without starting Gradio or seeding devices.
    gradio = ModuleType("gradio")
    monkeypatch.setattr(gradio, "skip", lambda: {"__type__": "update"}, raising=False)
    monkeypatch.setitem(sys.modules, "gradio", gradio)
    mocker.patch.object(random, "seed")
    mocker.patch.object(np.random, "seed")
    mocker.patch.object(torch, "manual_seed")
    mocker.patch.object(torch.cuda, "manual_seed")
    mocker.patch.object(torch.cuda, "manual_seed_all")
    for name in ("deterministic", "benchmark"):
        monkeypatch.setattr(torch.backends.cudnn, name, getattr(torch.backends.cudnn, name))
    for name in ("PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG"):
        monkeypatch.setenv(name, os.environ.get(name, ""))
    demo = import_module(f"examples.online_serving.{demo_name}.gradio_demo")
    monkeypatch.setattr(demo, "gr", gradio)

    chunks, waveforms = chat_wav_stream(channels)
    client = OpenAI(api_key="EMPTY", base_url="http://127.0.0.1:8091/v1")
    completion = mocker.patch.object(client.chat.completions, "create")
    skip_update = {"__type__": "update"}
    audio_value = None

    def apply_audio_updates(updates):
        nonlocal audio_value
        for _, audio in updates:
            # Gradio retains the previous component value for gr.skip().
            if not isinstance(audio, dict) or audio != skip_update:
                audio_value = audio

    for _ in range(2):
        completion.reset_mock()
        completion.return_value = iter(chunks)
        audio_stream = demo.run_inference_api(client, "test-model", [], "Hello", output_modalities="audio", stream=True)
        initial_update = next(audio_stream)
        assert initial_update == ("", None)
        completion.assert_not_called()
        updates = [initial_update, *audio_stream]

        assert all("failed" not in text.lower() for text, _ in updates)
        audio_updates = [audio for _, audio in updates if isinstance(audio, tuple)]
        expected_chunks = [(index, start, end) for start, end in [(0, 2), (2, 5)] for index in (1, 0)]
        assert len(audio_updates) == len(expected_chunks)
        for (sr, decoded), (index, start, end) in zip(audio_updates, expected_chunks):
            assert sr == 22050 + index * 1950
            expected = waveforms[index][start:end].astype(np.float32) / 32768
            if channels == 1:
                expected = expected[:, 0]
            np.testing.assert_array_equal(decoded, expected)

        # Text updates and completion must not send the previous audio chunk again.
        assert updates[-1][1] == skip_update
        assert all(audio == skip_update for _, audio in updates[1:] if not isinstance(audio, tuple))
        apply_audio_updates(updates)
        assert isinstance(audio_value, tuple)

        # A later text-only request must clear the persistent audio component
        # before calling the server, then preserve that empty state.
        completion.reset_mock()
        completion.return_value = iter(chunk for chunk in chunks if getattr(chunk, "modality", None) == "text")
        text_stream = demo.run_inference_api(client, "test-model", [], "Hello", output_modalities="text", stream=True)
        initial_update = next(text_stream)
        assert initial_update == ("", None)
        completion.assert_not_called()
        apply_audio_updates([initial_update])
        assert audio_value is None

        text_updates = list(text_stream)
        assert text_updates[-1][0] == "choice-1choice-0"
        assert all(audio == skip_update for _, audio in text_updates)
        apply_audio_updates(text_updates)
        assert audio_value is None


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

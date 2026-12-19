# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import io
import json
import wave
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from tests.helpers import assertions
from tests.helpers.assertions import (
    _assert_transcript_matches,
    _resolve_audio_transcript,
    assert_audio_speech_response,
    assert_http_error,
)
from tests.helpers.client import OmniResponse

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_short_transcript_repeat_passes_containment_fallback():
    _assert_transcript_matches(
        " How... how are you?",
        audio_bytes=None,
        expected_text="how are you",
        threshold=0.9,
    )


def test_short_transcript_unrelated_text_still_fails():
    with pytest.raises(AssertionError, match="Transcript doesn't match input"):
        _assert_transcript_matches(
            " I don't know, sorry.",
            audio_bytes=None,
            expected_text="how are you",
            threshold=0.9,
        )


def test_streamed_chat_audio_mismatch_preserves_failure_and_asr_input(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_OMNI_FAILED_SPEECH_AUDIO_DIR", str(tmp_path))
    response = OmniResponse(
        success=True,
        text_content="The lighthouse stood on the far side of the island.",
        audio_content="A different sentence about horses running in a field.",
        audio_bytes=b"streamed audio",
    )
    with pytest.raises(AssertionError, match=assertions.AUDIO_MISMATCH_MESSAGE):
        assertions.assert_omni_response(response, {"stream": True}, "full_model")

    (clip,) = tmp_path.glob("*.wav")
    assert clip.read_bytes() == response.audio_bytes
    evidence = json.loads(clip.with_suffix(".json").read_text(encoding="utf-8"))
    assert evidence["transcript"] == response.audio_content
    assert evidence["expected_text"] == response.text_content


def _capture_transcribe(monkeypatch) -> dict:
    captured: dict = {}

    def fake_convert(raw_bytes, model_size="small", language=None):
        captured["model_size"] = model_size
        captured["language"] = language
        return "London"

    monkeypatch.setattr(assertions, "convert_audio_bytes_to_text", fake_convert)
    return captured


def test_resolve_transcript_honors_declared_language(monkeypatch):
    captured = _capture_transcribe(monkeypatch)
    response = SimpleNamespace(audio_content=None, audio_bytes=b"fake-wav")

    _resolve_audio_transcript(
        response,
        {"modalities": ["text", "audio"], "transcript_language": "en"},
        "full_model",
        speech_api=False,
    )

    assert captured["language"] == "en"


def test_resolve_transcript_leaves_language_unset_by_default(monkeypatch):
    captured = _capture_transcribe(monkeypatch)
    response = SimpleNamespace(audio_content=None, audio_bytes=b"fake-wav")

    _resolve_audio_transcript(
        response,
        {"modalities": ["text", "audio"]},
        "full_model",
        speech_api=False,
    )

    assert captured["language"] is None
    assert captured["model_size"] == "small"


def test_resolve_transcript_uses_configured_primary_model(monkeypatch):
    captured = _capture_transcribe(monkeypatch)
    response = OmniResponse(audio_content=None, audio_bytes=b"fake-wav")

    _resolve_audio_transcript(
        response,
        {
            "input": "你好",
            "response_format": "wav",
            "transcript_language": "zh",
            "transcript_model": "large-v3",
        },
        "advanced_model",
        speech_api=True,
    )

    assert captured["model_size"] == "large-v3"
    assert captured["language"] == "zh"


@pytest.mark.parametrize("audio_bytes", [None, b""])
def test_speech_rejects_empty_audio(audio_bytes):
    response = OmniResponse(success=True, audio_bytes=audio_bytes, audio_format="audio/wav")
    with pytest.raises(AssertionError, match="Expected non-empty audio bytes"):
        assert_audio_speech_response(response, {"response_format": "wav"}, "core_model")


@pytest.mark.parametrize(
    ("request_config", "expected_text"),
    [
        ({"input": "spoken words"}, "spoken words"),
        (
            {
                "input": "<|style:whispering|>spoken words",
                "transcript_expected_text": "spoken words",
            },
            "spoken words",
        ),
    ],
)
def test_speech_transcript_expected_text(monkeypatch, request_config, expected_text):
    captured: dict = {}

    monkeypatch.setattr(assertions, "convert_audio_bytes_to_text", lambda *_args, **_kwargs: "spoken words")

    def capture_match(_transcript, _audio_bytes, expected_text, **_kwargs):
        captured["expected_text"] = expected_text

    monkeypatch.setattr(assertions, "_assert_transcript_matches", capture_match)
    response = SimpleNamespace(success=True, audio_bytes=b"fake-wav", audio_format="audio/wav")
    request_config["response_format"] = "wav"

    assert_audio_speech_response(
        response,
        request_config,
        "advanced_model",
    )

    assert captured["expected_text"] == expected_text


def test_escalated_transcript_keeps_declared_language(monkeypatch):
    # The escalated pass must honour the same language, otherwise a request that
    # pins one silently falls back to auto-detection on retry.
    captured = _capture_transcribe(monkeypatch)

    with pytest.raises(AssertionError, match="after ASR escalation"):
        _assert_transcript_matches(
            "totally different words",
            audio_bytes=b"fake-wav",
            expected_text="how are you",
            threshold=0.9,
            escalation_model="large-v3",
            language="en",
        )

    assert captured["model_size"] == "large-v3"
    assert captured["language"] == "en"


def _pcm_sine(*, sample_rate: int = 24_000, frequency_hz: float = 220.0, duration_s: float = 0.5) -> bytes:
    samples = np.arange(round(sample_rate * duration_s), dtype=np.float32) / sample_rate
    waveform = 0.35 * np.sin(2 * np.pi * frequency_hz * samples)
    return np.rint(waveform * np.iinfo(np.int16).max).astype("<i2").tobytes()


def _interleave_stereo(pcm_bytes: bytes) -> bytes:
    mono = np.frombuffer(pcm_bytes, dtype="<i2")
    return np.repeat(mono, 2).astype("<i2").tobytes()


def _assert_wav_wraps_pcm(wav_bytes: bytes, pcm_bytes: bytes, sample_rate: int, channels: int = 1) -> None:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav_file:
        assert wav_file.getnchannels() == channels
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == sample_rate
        assert wav_file.readframes(wav_file.getnframes()) == pcm_bytes


@pytest.mark.parametrize("run_level", ["advanced_model", "full_model"])
@pytest.mark.parametrize("sample_rate", [16_000, 24_000])
def test_pcm_transcript_opt_in_wraps_raw_int16_as_declared_rate_wav(monkeypatch, capsys, run_level, sample_rate):
    pcm_bytes = _pcm_sine(sample_rate=sample_rate)
    transcriptions: list[tuple[bytes, str, str | None]] = []

    def transcribe(audio_bytes, model_size="small", language=None):
        transcriptions.append((audio_bytes, model_size, language))
        return "hello from raw pcm"

    monkeypatch.setattr(assertions, "convert_audio_bytes_to_text", transcribe)

    assert_audio_speech_response(
        OmniResponse(success=True, audio_bytes=pcm_bytes, audio_format="audio/pcm"),
        {
            "input": "hello from raw pcm",
            "response_format": "pcm",
            "transcript_pcm_sample_rate": sample_rate,
        },
        run_level,
    )

    assert len(transcriptions) == 1
    wav_bytes, model_size, language = transcriptions[0]
    assert model_size == "small"
    assert language is None
    _assert_wav_wraps_pcm(wav_bytes, pcm_bytes, sample_rate)
    assert f"sr={sample_rate}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("run_level", "request_config"),
    [
        ("core_model", {"input": "hello", "response_format": "pcm", "transcript_pcm_sample_rate": 24_000}),
        ("advanced_model", {"input": "hello", "response_format": "pcm"}),
        ("full_model", {"input": "hello", "response_format": "pcm"}),
    ],
)
def test_pcm_asr_remains_disabled_without_opt_in_or_at_core_level(monkeypatch, run_level, request_config):
    monkeypatch.setattr(
        assertions,
        "convert_audio_bytes_to_text",
        lambda *_args, **_kwargs: pytest.fail("PCM ASR should not run for this request"),
    )

    assert_audio_speech_response(
        OmniResponse(success=True, audio_bytes=_pcm_sine(), audio_format="audio/pcm"),
        request_config,
        run_level,
    )


def test_pcm_transcript_escalation_uses_same_valid_wav_and_rejects_two_wrong_transcripts(monkeypatch):
    pcm_bytes = _pcm_sine()
    transcriptions: list[tuple[bytes, str, str | None]] = []

    def transcribe(audio_bytes, model_size="small", language=None):
        transcriptions.append((audio_bytes, model_size, language))
        return "this is unrelated speech"

    monkeypatch.setattr(assertions, "convert_audio_bytes_to_text", transcribe)

    with pytest.raises(AssertionError, match="after ASR escalation"):
        assert_audio_speech_response(
            OmniResponse(success=True, audio_bytes=pcm_bytes, audio_format="audio/pcm"),
            {
                "input": "please transcribe this requested sentence",
                "response_format": "pcm",
                "transcript_pcm_sample_rate": 24_000,
                "transcript_escalation_model": "large-v3",
                "transcript_language": "en",
            },
            "full_model",
        )

    assert [(model_size, language) for _, model_size, language in transcriptions] == [
        ("small", "en"),
        ("large-v3", "en"),
    ]
    for wav_bytes, _, _ in transcriptions:
        _assert_wav_wraps_pcm(wav_bytes, pcm_bytes, 24_000)


@pytest.mark.parametrize("response_format", ["wav", "pcm"])
@pytest.mark.parametrize("escalation_model", [None, "large-v3"])
def test_failed_speech_capture_retains_exact_asr_input_and_original_failure(
    monkeypatch, tmp_path, response_format, escalation_model
):
    pcm_bytes = _pcm_sine()
    wav = io.BytesIO()
    with wave.open(wav, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(24_000)
        writer.writeframes(pcm_bytes)
    audio_bytes = wav.getvalue() if response_format == "wav" else pcm_bytes
    transcribed = []

    def transcribe(audio_bytes, **kwargs):
        transcribed.append(audio_bytes)
        return "this is unrelated speech"

    directory = tmp_path / "failed_audio"
    monkeypatch.setenv("VLLM_OMNI_FAILED_SPEECH_AUDIO_DIR", str(directory))
    monkeypatch.setattr(assertions, "convert_audio_bytes_to_text", transcribe)
    config = {
        "input": "please read this requested sentence accurately",
        "response_format": response_format,
        "transcript_pcm_sample_rate": 24_000,
        "transcript_escalation_model": escalation_model,
    }
    response = OmniResponse(success=True, audio_bytes=audio_bytes, audio_format=f"audio/{response_format}")
    with pytest.raises(AssertionError, match="Transcript doesn't match input") as error:
        assert_audio_speech_response(response, config, "full_model")

    clips = list(directory.glob("*.wav"))
    assert len(clips) == 1
    assert all(clip == clips[0].read_bytes() for clip in transcribed)
    _assert_wav_wraps_pcm(clips[0].read_bytes(), pcm_bytes, 24_000)
    metadata = json.loads(clips[0].with_suffix(".json").read_text())
    assert metadata["expected_text"] == config["input"]
    assert metadata["transcript"] == "this is unrelated speech"
    assert metadata["assertion"] == str(error.value)


@pytest.mark.parametrize("capture_enabled", [False, True])
@pytest.mark.parametrize("content_failure", [False, True])
def test_speech_capture_is_opt_in_and_does_not_write_successes(monkeypatch, tmp_path, capture_enabled, content_failure):
    directory = tmp_path / "failed_audio"
    if capture_enabled:
        monkeypatch.setenv("VLLM_OMNI_FAILED_SPEECH_AUDIO_DIR", str(directory))
    else:
        monkeypatch.delenv("VLLM_OMNI_FAILED_SPEECH_AUDIO_DIR", raising=False)
    expected = "please read this requested sentence accurately"
    monkeypatch.setattr(
        assertions,
        "convert_audio_bytes_to_text",
        lambda *_args, **_kwargs: "this is unrelated speech" if content_failure else expected,
    )
    with pytest.raises(AssertionError, match="Transcript doesn't match input") if content_failure else nullcontext():
        assert_audio_speech_response(
            OmniResponse(success=True, audio_bytes=b"audio", audio_format="audio/wav"),
            {"input": expected, "response_format": "wav"},
            "full_model",
        )
    assert directory.exists() is (capture_enabled and content_failure)
    assert len(list(tmp_path.rglob("*.wav"))) == int(capture_enabled and content_failure)


def test_speech_capture_io_failure_does_not_mask_content_failure(monkeypatch, tmp_path):
    directory = tmp_path / "blocked"
    directory.write_text("a file cannot be an output directory")
    monkeypatch.setenv("VLLM_OMNI_FAILED_SPEECH_AUDIO_DIR", str(directory))
    monkeypatch.setattr(assertions, "convert_audio_bytes_to_text", lambda *_args, **_kwargs: "this is unrelated speech")
    with pytest.raises(AssertionError, match="Transcript doesn't match input"):
        assert_audio_speech_response(
            OmniResponse(success=True, audio_bytes=b"audio", audio_format="audio/wav"),
            {"input": "please read this requested sentence accurately", "response_format": "wav"},
            "full_model",
        )


@pytest.mark.parametrize("capture_mode", ["enabled", "disabled", "unwritable"])
def test_failed_pcm_capture_preserves_bytes_rate_and_original_hnr_failure(monkeypatch, tmp_path, capture_mode):
    directory = tmp_path / "failed_audio"
    if capture_mode == "disabled":
        monkeypatch.delenv("VLLM_OMNI_FAILED_SPEECH_AUDIO_DIR", raising=False)
    else:
        monkeypatch.setenv("VLLM_OMNI_FAILED_SPEECH_AUDIO_DIR", str(directory))
    if capture_mode == "unwritable":
        directory.write_text("not a directory")
    original_error = AssertionError("PCM speech HNR is below the configured floor")

    def fail_hnr(audio_bytes, min_hnr_db, sr, channels):
        assert (audio_bytes, min_hnr_db, sr, channels) == (b"\x00\x00" * 100, -1.0, 24_000, 1)
        raise original_error

    monkeypatch.setattr(assertions, "_assert_pcm_int16_speech_hnr", fail_hnr)
    with pytest.raises(AssertionError) as error:
        assert_audio_speech_response(
            OmniResponse(success=True, audio_bytes=b"\x00\x00" * 100, audio_format="audio/pcm"),
            {"input": "expected speech", "response_format": "pcm", "min_hnr_db": -1.0},
            "full_model",
        )
    assert error.value is original_error
    clips = list(tmp_path.rglob("*.pcm"))
    assert len(clips) == int(capture_mode == "enabled")
    if clips:
        assert clips[0].read_bytes() == b"\x00\x00" * 100
        metadata = json.loads(clips[0].with_suffix(".json").read_text())
        assert metadata["sample_rate"] == 24_000
        assert metadata["audio_format"] == "pcm"
        assert metadata["assertion"] == str(original_error)


@pytest.mark.parametrize(
    "pcm_bytes",
    [
        pytest.param(b"\x00\x00" * 12_000, id="silence"),
        pytest.param(np.full(12_000, 3_000, dtype="<i2").tobytes(), id="constant_signal"),
    ],
)
@pytest.mark.parametrize("min_hnr_db", [0, -1, -5])
def test_pcm_unvoiced_audio_fails_even_when_the_hnr_floor_is_lowered(pcm_bytes, min_hnr_db):
    with pytest.raises(AssertionError, match="HNR"):
        assert_audio_speech_response(
            OmniResponse(success=True, audio_bytes=pcm_bytes, audio_format="audio/pcm"),
            {"response_format": "pcm", "min_hnr_db": min_hnr_db},
            "advanced_model",
        )


@pytest.mark.parametrize("min_hnr_db", [1.0, -1.0])
def test_pcm_white_noise_fails_the_speech_hnr_gate(min_hnr_db):
    rng = np.random.default_rng(0)
    noise = rng.integers(np.iinfo(np.int16).min, np.iinfo(np.int16).max, 24_000, dtype=np.int16).astype("<i2")

    with pytest.raises(AssertionError, match="HNR"):
        assert_audio_speech_response(
            OmniResponse(success=True, audio_bytes=noise.tobytes(), audio_format="audio/pcm"),
            {"response_format": "pcm", "min_hnr_db": min_hnr_db},
            "advanced_model",
        )


def test_pcm_voiced_signal_passes_the_default_speech_hnr_gate():
    assert_audio_speech_response(
        OmniResponse(success=True, audio_bytes=_pcm_sine(), audio_format="audio/pcm"),
        {"response_format": "pcm"},
        "advanced_model",
    )


@pytest.mark.parametrize("sample_rate", [16_000, 24_000, 48_000])
@pytest.mark.parametrize("frequency", [80, 100, 200, 400])
@pytest.mark.parametrize("snr_db", [10, 20])
def test_pcm_hnr_recovers_known_noise_ratio_across_pitch(sample_rate, frequency, snr_db):
    time = np.arange(sample_rate) / sample_rate
    tone = 0.4 * np.sin(2 * np.pi * frequency * time + 0.31)
    noise_std = 0.4 / np.sqrt(2) * 10 ** (-snr_db / 20)
    signal = tone + np.random.default_rng(0).normal(0, noise_std, sample_rate)

    # The ratio is set by the signal powers, independently of the estimator.
    # Finite-window normalization must not penalize low-pitched voices.
    measured = assertions._compute_pcm_hnr_db(signal, sr=sample_rate)
    assert measured == pytest.approx(snr_db, abs=1.0)


@pytest.mark.parametrize("corruption", ["noise_dominant", "shuffled"])
def test_pcm_hnr_rejects_corrupted_periodic_audio(corruption):
    sample_rate = 24_000
    time = np.arange(sample_rate) / sample_rate
    signal = 0.1 * np.sin(2 * np.pi * 100 * time)
    rng = np.random.default_rng(0)
    if corruption == "noise_dominant":
        signal += rng.normal(0, 0.1 / np.sqrt(2) * 10 ** (6 / 20), sample_rate)
    else:
        rng.shuffle(signal)
    pcm = (signal * 32767).astype("<i2").tobytes()

    with pytest.raises(AssertionError, match="HNR"):
        assertions._assert_pcm_int16_speech_hnr(pcm, min_hnr_db=-2.0, sr=sample_rate)


@pytest.mark.parametrize("sample_rate", [None, 0, -1, True, 24000.5, "not-a-rate"])
def test_pcm_transcript_opt_in_rejects_invalid_declared_sample_rate(sample_rate):
    with pytest.raises(AssertionError, match="transcript_pcm_sample_rate"):
        assert_audio_speech_response(
            OmniResponse(success=True, audio_bytes=_pcm_sine(), audio_format="audio/pcm"),
            {
                "input": "hello",
                "response_format": "pcm",
                "transcript_pcm_sample_rate": sample_rate,
            },
            "advanced_model",
        )


def test_stereo_pcm_transcript_wraps_interleaved_frames_as_two_channel_wav(monkeypatch):
    pcm_bytes = _interleave_stereo(_pcm_sine(sample_rate=48_000))
    transcriptions: list[bytes] = []

    def transcribe(audio_bytes, model_size="small", language=None):
        transcriptions.append(audio_bytes)
        return "hello from stereo pcm"

    monkeypatch.setattr(assertions, "convert_audio_bytes_to_text", transcribe)

    assert_audio_speech_response(
        OmniResponse(success=True, audio_bytes=pcm_bytes, audio_format="audio/pcm"),
        {
            "input": "hello from stereo pcm",
            "response_format": "pcm",
            "expected_sample_rate": 48_000,
            "transcript_pcm_sample_rate": 48_000,
            "transcript_pcm_channels": 2,
        },
        "advanced_model",
    )

    assert len(transcriptions) == 1
    _assert_wav_wraps_pcm(transcriptions[0], pcm_bytes, 48_000, channels=2)


def test_stereo_pcm_hnr_matches_the_mono_signal(capsys):
    mono = _pcm_sine(sample_rate=48_000)
    for audio_bytes, channels in ((mono, 1), (_interleave_stereo(mono), 2)):
        assert_audio_speech_response(
            OmniResponse(success=True, audio_bytes=audio_bytes, audio_format="audio/pcm"),
            {"response_format": "pcm", "expected_sample_rate": 48_000, "transcript_pcm_channels": channels},
            "advanced_model",
        )
    hnr_lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("PCM speech HNR")]
    assert len(hnr_lines) == 2
    assert hnr_lines[0] == hnr_lines[1]


@pytest.mark.parametrize("channels", [0, -1, True, 2.0, "2"])
def test_pcm_rejects_invalid_channel_count(channels, monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_OMNI_FAILED_SPEECH_AUDIO_DIR", str(tmp_path))
    with pytest.raises(AssertionError, match="transcript_pcm_channels"):
        assert_audio_speech_response(
            OmniResponse(success=True, audio_bytes=_pcm_sine(), audio_format="audio/pcm"),
            {"input": "hello", "response_format": "pcm", "transcript_pcm_channels": channels},
            "advanced_model",
        )
    assert not list(tmp_path.iterdir())


def test_stereo_pcm_hnr_rejects_partial_frame():
    pcm_bytes = _interleave_stereo(_pcm_sine(sample_rate=48_000)) + bytes(2)
    with pytest.raises(AssertionError, match="aligned to int16 frames"):
        assertions._assert_pcm_int16_speech_hnr(pcm_bytes, sr=48_000, channels=2)


def test_stereo_pcm_frame_failure_retains_original_audio(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_OMNI_FAILED_SPEECH_AUDIO_DIR", str(tmp_path))
    pcm_bytes = _interleave_stereo(_pcm_sine(sample_rate=48_000)) + bytes(2)
    response = OmniResponse(success=True, audio_bytes=pcm_bytes, audio_format="audio/pcm")

    with pytest.raises(AssertionError, match="aligned to int16 frames"):
        assert_audio_speech_response(
            response,
            {"response_format": "pcm", "expected_sample_rate": 48_000, "transcript_pcm_channels": 2},
            "advanced_model",
        )

    (retained_audio,) = tmp_path.glob("*.pcm")
    assert retained_audio.read_bytes() == pcm_bytes
    metadata = json.loads(retained_audio.with_suffix(".json").read_text())
    assert metadata["sample_rate"] == 48_000
    assert metadata["audio_format"] == "pcm"
    assert "aligned to int16 frames" in metadata["assertion"]


def test_stereo_pcm_transcript_rejects_partial_frame():
    with pytest.raises(AssertionError, match="aligned to int16 frames"):
        assert_audio_speech_response(
            OmniResponse(success=True, audio_bytes=_pcm_sine()[:-2], audio_format="audio/pcm"),
            {
                "input": "hello",
                "response_format": "pcm",
                "transcript_pcm_sample_rate": 24_000,
                "transcript_pcm_channels": 2,
            },
            "advanced_model",
        )


def test_pcm_transcript_and_hnr_rates_must_agree():
    with pytest.raises(AssertionError, match="transcript_pcm_sample_rate must match expected_sample_rate"):
        assert_audio_speech_response(
            OmniResponse(success=True, audio_bytes=_pcm_sine(), audio_format="audio/pcm"),
            {"response_format": "pcm", "transcript_pcm_sample_rate": 24_000, "expected_sample_rate": 16_000},
            "full_model",
        )


def test_pcm_rejects_odd_length_int16_payload():
    with pytest.raises(AssertionError, match="aligned to int16"):
        assert_audio_speech_response(
            OmniResponse(success=True, audio_bytes=b"\x00\x01\x02", audio_format="audio/pcm"),
            {"response_format": "pcm"},
            "advanced_model",
        )


def test_bounded_tail_after_complete_answer_passes():
    # The exact shape from the #6815 nightly failure: the full answer is spoken
    # verbatim, then a two-word unrelated tail trips the cosine gate.
    assert assertions._transcript_has_bounded_tail(
        "The squares in this image are black. nack shit.",
        "The squares in this image are black.",
    )


def test_minicpmo_mix_runaway_repetition_still_fails():
    # #7630, Buildkite 15299 lines 1472-1475: 49 copies in the answer,
    # 112 in the transcript. This is not a bounded noise tail and must not
    # be hidden by relaxing the shared audio/text similarity gate.
    prefix = "A black background with some colorful patterns appears, accompanied by a voice saying "
    expected = prefix + '"' + " ".join(["test"] * 49)
    transcript = prefix + ", ".join(["test"] * 112)
    response = OmniResponse(success=True, text_content=expected, audio_content=transcript)

    assert assertions.cosine_similarity_text(transcript, expected) == pytest.approx(0.675451892050252)
    assert not assertions._transcript_has_bounded_tail(transcript, expected)
    with pytest.raises(AssertionError, match=assertions.AUDIO_MISMATCH_MESSAGE):
        assertions.assert_omni_response(response, {"modalities": ["text", "audio"]}, "advanced_model")


def test_bounded_tail_exact_match_passes():
    assert assertions._transcript_has_bounded_tail(
        "The squares in this image are black.",
        "The squares in this image are black.",
    )


def test_bounded_tail_rejects_different_content():
    assert not assertions._transcript_has_bounded_tail(
        "The circles in this picture are black and white.",
        "The squares in this image are black.",
    )


def test_bounded_tail_rejects_long_tail():
    # Eight expected words allow at most max(2, ceil(0.2 * 8)) = 2 tail words.
    assert not assertions._transcript_has_bounded_tail(
        "The squares in this image are black and some extra words follow here",
        "The squares in this image are black.",
    )


def test_bounded_tail_rejects_word_boundary_split():
    assert not assertions._transcript_has_bounded_tail(
        "The squares in this image are blacks.",
        "The squares in this image are black.",
    )


def test_bounded_tail_allows_ratio_bound_for_long_answers():
    expected = " ".join(["word"] * 20)
    four_word_tail = expected + " one two three four"
    five_word_tail = expected + " one two three four five"
    # Twenty expected words allow up to max(2, ceil(0.2 * 20)) = 4 tail words.
    assert assertions._transcript_has_bounded_tail(four_word_tail, expected)
    assert not assertions._transcript_has_bounded_tail(five_word_tail, expected)


def test_speech_timestamp_header_is_required_and_decoded():
    import time

    import httpx
    from openai._legacy_response import HttpxBinaryResponseContent

    from tests.helpers.client import OnlineOmniClient

    client = object.__new__(OnlineOmniClient)
    request = {"word_timestamps": True}
    for headers in ({}, {"X-Word-Timestamps": '[{"word":"Hello","start_ms":0,"end_ms":300}]'}):
        response = client._process_non_stream_audio_speech_response(
            HttpxBinaryResponseContent(httpx.Response(200, content=b"audio", headers=headers)),
            wall_start=time.perf_counter(),
        )
        if headers:
            assert_audio_speech_response(response, request)
            assert response.word_timestamps == [{"word": "Hello", "start_ms": 0, "end_ms": 300}]
        else:
            with pytest.raises(AssertionError, match="X-Word-Timestamps"):
                assert_audio_speech_response(response, request)


def test_http_200_err_code_uses_json_error_code():
    failed = SimpleNamespace(
        status_code=200,
        json_body={"status": "failed", "error": {"code": 500, "message": "CUDA out of memory"}},
        error_message=None,
    )
    assert_http_error(failed, err_code=500)

    queued = SimpleNamespace(status_code=200, json_body={"status": "queued"}, error_message=None)
    with pytest.raises(AssertionError):
        assert_http_error(queued, err_code=500)

    sync_error = SimpleNamespace(
        status_code=500,
        json_body={"error": {"code": 500, "message": "engine dead"}},
        error_message=None,
    )
    assert_http_error(sync_error, err_code=500)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Appends of one input stream are resampled as if the client had sent them in one piece."""

import numpy as np
import pybase64 as base64
import pytest

from vllm_omni.protocol.realtime import RealtimeInputDefaults, decode_audio_append, resample_pcm16_mono
from vllm_omni.protocol.realtime.audio import PCM16InputStream, encode_g711_alaw, encode_g711_ulaw

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

LSB = 1 / 32768
IRREGULAR_RATE = 8_001


def _tone(rate: int, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(round(rate * seconds)) / rate
    return (6000 * np.sin(2 * np.pi * 440 * t) + 3000 * np.sin(2 * np.pi * 1900 * t)).astype("<i2")


def _append(stream: PCM16InputStream | None, audio: np.ndarray, rate: int, fmt: str = "pcm16") -> np.ndarray:
    encoded = base64.b64encode(audio.tobytes()).decode("ascii")
    event = {"audio": encoded, "sample_rate_hz": rate, "format": fmt}
    decoded = decode_audio_append(event, defaults=RealtimeInputDefaults(), stream=stream)
    assert (decoded.format, decoded.sample_rate_hz) == ("pcm_f32le", 16_000)
    return np.frombuffer(decoded.audio, dtype="<f4")


@pytest.mark.parametrize("rate", [8_000, 22_050, 24_000, 44_100, 48_000, IRREGULAR_RATE])
@pytest.mark.parametrize("append_samples", [137, 160, 1024])
def test_the_result_does_not_depend_on_where_the_client_splits_its_audio(rate: int, append_samples: int) -> None:
    tone = _tone(rate)
    stream = PCM16InputStream()
    pieces = [_append(stream, tone[i : i + append_samples], rate) for i in range(0, tone.size, append_samples)]

    np.testing.assert_allclose(np.concatenate(pieces), _append(PCM16InputStream(), tone, rate), atol=LSB, rtol=0)


@pytest.mark.parametrize(("fmt", "encode"), [("g711_ulaw", encode_g711_ulaw), ("g711_alaw", encode_g711_alaw)])
def test_g711_appends_are_one_stream_too(fmt: str, encode) -> None:
    speech = np.frombuffer(encode(_tone(8_000).tobytes()), dtype=np.uint8)
    stream = PCM16InputStream()
    pieces = [_append(stream, speech[i : i + 160], 8_000, fmt) for i in range(0, speech.size, 160)]

    np.testing.assert_allclose(
        np.concatenate(pieces), _append(PCM16InputStream(), speech, 8_000, fmt), atol=LSB, rtol=0
    )


@pytest.mark.parametrize("rate", [8_000, 22_050, 24_000, 44_100, 48_000, IRREGULAR_RATE])
def test_carried_samples_are_all_that_an_append_holds_of_the_one_before(rate: int) -> None:
    stream = PCM16InputStream()
    _append(stream, np.full(rate, 8000, dtype="<i2"), rate)
    assert stream.carried_samples == 0

    silent = _append(stream, np.zeros(rate, dtype="<i2"), rate)

    assert 1 <= stream.carried_samples - np.flatnonzero(silent).max() <= 3


@pytest.mark.parametrize("rate", [8_000, 24_000, 48_000])
def test_the_stream_is_the_resampled_clip_at_most_20_samples_late(rate: int) -> None:
    tone = _tone(rate)
    clip = np.frombuffer(resample_pcm16_mono(tone.tobytes(), source_rate_hz=rate, target_rate_hz=16_000), dtype="<i2")
    delay = 20 if rate == 8_000 else 10

    streamed = _append(PCM16InputStream(), tone, rate) / LSB

    np.testing.assert_array_equal(streamed[delay:], clip[:-delay])


@pytest.mark.parametrize("rate", [8_000, 22_050, 24_000, 44_100, 48_000, IRREGULAR_RATE])
def test_one_second_of_input_is_one_second_of_output_from_the_first_append_on(rate: int) -> None:
    stream = PCM16InputStream()

    assert [_append(stream, _tone(rate), rate).size for _ in range(3)] == [16_000] * 3


@pytest.mark.parametrize(("rate", "append_samples"), [(48_000, 4096), (44_100, 1024)])
def test_uneven_appends_do_not_stretch_the_timeline(rate: int, append_samples: int) -> None:
    stream = PCM16InputStream()
    minute = np.zeros(rate * 60, dtype="<i2")

    sizes = [_append(stream, minute[i : i + append_samples], rate).size for i in range(0, minute.size, append_samples)]

    assert sum(sizes) == 16_000 * 60


def test_one_millisecond_appends_are_judged_whole() -> None:
    stream = PCM16InputStream()

    def is_speech(level: int) -> bool:
        audio = base64.b64encode(np.full(24, level, dtype="<i2").tobytes()).decode("ascii")
        event = {"audio": audio, "sample_rate_hz": 24_000}
        return decode_audio_append(event, defaults=RealtimeInputDefaults(), stream=stream).is_speech

    assert [is_speech(level) for level in (8000, 8000, 0, 0, 0)] == [True, True, True, False, False]


def test_an_append_shorter_than_one_output_sample_still_carries_audio() -> None:
    stream = PCM16InputStream()

    assert [_append(stream, np.array([100], dtype="<i2"), 48_000).size for _ in range(6)] == [1] * 6


@pytest.mark.parametrize("next_rate", [48_000, 16_000])
def test_a_rate_change_starts_a_new_stream(next_rate: int) -> None:
    stream = PCM16InputStream()
    for _ in range(2):
        _append(stream, _tone(24_000), 24_000)

    np.testing.assert_array_equal(_append(stream, np.zeros(next_rate, dtype="<i2"), next_rate), np.zeros(16_000))
    assert stream.carried_samples == 0
    np.testing.assert_array_equal(_append(stream, np.zeros(480, dtype="<i2"), 24_000), np.zeros(320))


def test_an_append_that_needs_no_conversion_ends_the_stream() -> None:
    stream = PCM16InputStream()
    for _ in range(2):
        _append(stream, _tone(24_000), 24_000)
    _append(stream, np.zeros(320, dtype="<f4"), 16_000, "pcm_f32le")

    assert stream.carried_samples == 0
    np.testing.assert_array_equal(_append(stream, np.zeros(480, dtype="<i2"), 24_000), np.zeros(320))


def test_audio_without_a_stream_is_a_complete_clip() -> None:
    tone = _tone(24_000, 0.02)

    np.testing.assert_array_equal(
        _append(None, tone, 24_000) / LSB,
        np.frombuffer(resample_pcm16_mono(tone.tobytes(), source_rate_hz=24_000, target_rate_hz=16_000), dtype="<i2"),
    )

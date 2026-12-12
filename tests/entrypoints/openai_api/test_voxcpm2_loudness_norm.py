# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for the VoxCPM2 non-streaming loudness normalization.

Pure numpy on the CPU: no model, no NPU. The function under test is the
module-level ``_loudness_normalize_audio`` in ``serving_speech.py`` and its
``VLLM_OMNI_SPEECH_LOUDNESS_NORM``-gated wrapper.
"""

import io

import numpy as np
import pytest
import soundfile as sf

from vllm_omni.entrypoints.openai.audio_utils_mixin import AudioMixin
from vllm_omni.entrypoints.openai.protocol.audio import CreateAudio
from vllm_omni.entrypoints.openai.serving_speech import (
    _LOUDNESS_MAX_GAIN,
    _LOUDNESS_MIN_GAIN,
    _LOUDNESS_MIN_INPUT_RMS,
    _LOUDNESS_PEAK_CEIL,
    _LOUDNESS_TARGET_RMS,
    _loudness_norm_enabled_from_env,
    _loudness_normalize_audio,
    _voxcpm2_finalize_encoder_inputs,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _sine(amplitude: float, seconds: float = 1.0, rate: int = 48000) -> np.ndarray:
    t = np.arange(int(seconds * rate), dtype=np.float32) / rate
    return (amplitude * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)


def _rms(audio: np.ndarray) -> float:
    flat = np.asarray(audio, dtype=np.float64).reshape(-1)
    return float(np.sqrt(np.mean(flat * flat)))


def _peak(audio: np.ndarray) -> float:
    return float(np.abs(np.asarray(audio).reshape(-1)).max())


def test_quiet_clip_is_boosted_to_the_target_rms():
    audio = _sine(0.028)  # rms ~0.0198, well below the 0.09 target
    normalized, gain = _loudness_normalize_audio(audio)
    assert gain > 1.0
    assert _rms(normalized) == pytest.approx(_LOUDNESS_TARGET_RMS, abs=2e-3)
    # The boost never drives the peak near full scale for normal speech.
    assert _peak(normalized) < _LOUDNESS_PEAK_CEIL


def test_noise_only_clip_is_never_boosted():
    # The review's headline case: a nonzero noise-floor clip (RMS ~1e-5) must
    # not be amplified ~9000x to the target — scalar gain does not improve the
    # speech-to-noise ratio, so hiss stays at its recorded level.
    rng = np.random.default_rng(7)
    noise = (rng.standard_normal(48000) * 1e-5).astype(np.float32)
    assert 0.0 < _rms(noise) < 1e-4
    normalized, gain = _loudness_normalize_audio(noise)
    assert gain == 1.0
    np.testing.assert_array_equal(normalized, noise)


def test_clip_below_the_non_speech_floor_is_untouched():
    # The badcase guard's silence boundary (~0.004): below it the clip is
    # silence or noise, never speech — leave it untouched instead of
    # amplifying it blindly.
    audio = _sine(0.004 / np.sqrt(2.0) * 0.9)  # rms ~0.0036 < floor
    assert _rms(audio) < _LOUDNESS_MIN_INPUT_RMS
    normalized, gain = _loudness_normalize_audio(audio)
    assert gain == 1.0
    np.testing.assert_array_equal(normalized, audio)


def test_gain_ceiling_bounds_amplification_of_borderline_clips():
    # A clip just above the non-speech floor wants ~20x gain to reach the
    # target; the ceiling caps it at 15x so amplification stays bounded.
    audio = _sine(_LOUDNESS_MIN_INPUT_RMS * np.sqrt(2.0) * 1.05)  # rms ~0.0042
    assert _LOUDNESS_TARGET_RMS / _rms(audio) > _LOUDNESS_MAX_GAIN
    normalized, gain = _loudness_normalize_audio(audio)
    assert gain == _LOUDNESS_MAX_GAIN
    assert _rms(normalized) == pytest.approx(_rms(audio) * _LOUDNESS_MAX_GAIN, abs=2e-3)
    assert _peak(normalized) < _LOUDNESS_PEAK_CEIL


def test_healthy_clip_is_untouched_and_never_attenuated():
    audio = _sine(0.28)  # rms ~0.198 >= target
    normalized, gain = _loudness_normalize_audio(audio)
    assert gain == 1.0
    np.testing.assert_array_equal(normalized, audio)


def test_gain_is_capped_by_the_peak_ceiling():
    # Crest-heavy clip: rms 0.03 wants gain ~3.0, but peak 0.5 caps it at
    # 0.95 / 0.5 = 1.9 so the boosted clip cannot clip on int16 conversion.
    audio = np.zeros(48000, dtype=np.float32)
    audio[::200] = np.float32(0.5)
    audio[1:48000:200] = np.float32(-0.05)
    audio = (audio / np.sqrt(np.mean(audio * audio)) * 0.03).astype(np.float32)
    normalized, gain = _loudness_normalize_audio(audio)
    assert gain == pytest.approx(_LOUDNESS_PEAK_CEIL / _peak(audio))
    # float32 rounding may put the boosted peak an epsilon above the ceiling;
    # the ceiling is an anti-clipping guard (full scale = 1.0), so a 1e-6
    # tolerance is the honest assertion here.
    assert _peak(normalized) <= _LOUDNESS_PEAK_CEIL + 1e-6


def test_boost_below_the_min_gain_threshold_is_skipped():
    # rms just under target: the implied gain is <= 1.01, so the clip passes
    # through untouched rather than getting a sub-audible 0.8% boost.
    amplitude = float(_LOUDNESS_TARGET_RMS * np.sqrt(2.0)) / 1.005
    audio = _sine(amplitude)
    assert _rms(audio) < _LOUDNESS_TARGET_RMS
    assert _LOUDNESS_TARGET_RMS / _rms(audio) <= _LOUDNESS_MIN_GAIN
    normalized, gain = _loudness_normalize_audio(audio)
    assert gain == 1.0
    np.testing.assert_array_equal(normalized, audio)


def test_silence_and_empty_input_are_untouched():
    silence, gain = _loudness_normalize_audio(np.zeros(48000, dtype=np.float32))
    assert gain == 1.0
    np.testing.assert_array_equal(silence, np.zeros(48000, dtype=np.float32))
    empty, gain = _loudness_normalize_audio(np.zeros(0, dtype=np.float32))
    assert gain == 1.0
    assert empty.size == 0


def test_input_array_is_not_mutated():
    audio = _sine(0.028)
    before = audio.copy()
    _loudness_normalize_audio(audio)
    np.testing.assert_array_equal(audio, before)


def test_non_float_input_is_converted_and_boosted():
    # Non-float32 input is normalized to float32 first (the production call
    # site always passes float32); a float16 clip must still come back as
    # float32 rather than losing the boost to float16 rounding.
    audio = _sine(0.028).astype(np.float16)
    normalized, gain = _loudness_normalize_audio(audio)
    assert gain > 1.0
    assert normalized.dtype == np.float32
    assert _rms(normalized) == pytest.approx(_LOUDNESS_TARGET_RMS, abs=2e-3)


@pytest.mark.parametrize("falsy", ["0", "false", "no", "off", "FALSE", " No ", "OFF"])
def test_falsy_spellings_keep_the_encoder_inputs_untouched(monkeypatch, falsy, caplog):
    monkeypatch.setenv("VLLM_OMNI_SPEECH_LOUDNESS_NORM", falsy)
    assert _loudness_norm_enabled_from_env() is False
    audio = _sine(0.028)
    out, rate, speed = _voxcpm2_finalize_encoder_inputs(audio, 48000, None, 1.0, enabled=False)
    np.testing.assert_array_equal(out, audio)
    assert rate == 48000 and speed == 1.0
    # Flag off: no gain log, ever.
    assert not any("loudness normalized" in r.message for r in caplog.records)


def test_default_unset_keeps_the_wrapper_off(monkeypatch):
    # Opt-in by default (review P2): the boost stays off until explicitly
    # enabled, so an unset environment never changes serving output.
    monkeypatch.delenv("VLLM_OMNI_SPEECH_LOUDNESS_NORM", raising=False)
    assert _loudness_norm_enabled_from_env() is False
    audio = _sine(0.028)
    out, rate, speed = _voxcpm2_finalize_encoder_inputs(audio, 48000, None, 1.0, enabled=False)
    np.testing.assert_array_equal(out, audio)
    assert rate == 48000 and speed == 1.0


@pytest.mark.parametrize("truthy", ["1", "true", "yes", "on", "TRUE", " yes "])
def test_truthy_spellings_turn_the_finalize_on(monkeypatch, truthy):
    monkeypatch.setenv("VLLM_OMNI_SPEECH_LOUDNESS_NORM", truthy)
    assert _loudness_norm_enabled_from_env() is True
    audio = _sine(0.028)
    normalized, rate, speed = _voxcpm2_finalize_encoder_inputs(audio, 48000, None, 1.0, enabled=True)
    assert _rms(normalized) == pytest.approx(_LOUDNESS_TARGET_RMS, abs=2e-3)
    assert rate == 48000 and speed == 1.0


class _EncoderHarness(AudioMixin):
    """The real encoder path (create_audio) with no engine dependencies."""


def _encode_via_mixin(audio, sample_rate, speed, output_sample_rate):
    """One pass through the real ``AudioMixin.create_audio``."""
    harness = _EncoderHarness()
    audio_obj = CreateAudio(
        audio_tensor=audio,
        sample_rate=sample_rate,
        output_sample_rate=output_sample_rate,
        response_format="wav",
        speed=speed,
        base64_encode=False,
    )
    return harness.create_audio(audio_obj).audio_data


def test_boosted_request_emits_the_gain_log(monkeypatch, caplog):
    """One production normalization path: the finalize logs the applied gain.

    The serving hook calls this same function, so a boosted request emits
    the INFO line the smoke evidence quotes — not just the tests.
    """
    monkeypatch.setenv("VLLM_OMNI_SPEECH_LOUDNESS_NORM", "1")
    audio = _sine(0.03)
    with caplog.at_level("INFO"):
        out, rate, speed = _voxcpm2_finalize_encoder_inputs(audio, 48000, None, 1.0, enabled=True)
    gain_lines = [r for r in caplog.records if "loudness normalized" in r.message]
    assert len(gain_lines) == 1, [r.message for r in caplog.records]
    gain = float(gain_lines[0].getMessage().split("gain ")[1])
    assert gain > 1.0
    assert _rms(out) == pytest.approx(_LOUDNESS_TARGET_RMS, abs=2e-3)
    assert rate == 48000 and speed == 1.0


def test_flag_off_stays_silent(monkeypatch, caplog):
    monkeypatch.delenv("VLLM_OMNI_SPEECH_LOUDNESS_NORM", raising=False)
    audio = _sine(0.03)
    with caplog.at_level("INFO"):
        _voxcpm2_finalize_encoder_inputs(audio, 48000, None, 1.0, enabled=False)
    assert not any("loudness normalized" in r.message for r in caplog.records)


def test_flag_off_encoder_inputs_are_byte_parity_with_the_legacy_path(monkeypatch):
    """Flag off: the finalize step must not touch audio, rate, or speed.

    The disabled path hands the encoder exactly the pre-feature inputs, so
    the encoded WAV is byte-identical with what the legacy order (speed,
    then resample) always produced — the switch stays a pure opt-in.
    """
    monkeypatch.delenv("VLLM_OMNI_SPEECH_LOUDNESS_NORM", raising=False)
    audio = _sine(0.5)
    out, rate, speed = _voxcpm2_finalize_encoder_inputs(audio, 48000, 16000, 1.5, enabled=False)
    assert rate == 48000 and speed == 1.5
    np.testing.assert_array_equal(out, audio)
    # The encoder then runs its own legacy order — byte-identical WAV.
    wav_ours = _encode_via_mixin(out, rate, speed, 16000)
    wav_legacy = _encode_via_mixin(audio, 48000, 1.5, 16000)
    assert wav_ours == wav_legacy


def test_flag_on_boost_runs_last_on_the_delivered_grid(monkeypatch):
    """Flag on: speed then resample replicate the legacy order, boost last.

    The encoder receives matched rates and speed pinned to 1.0 (nothing
    left to apply), so the peak cap computed here holds on the encoded
    bytes even though real-clip sinc overshoot reaches +0.09 at 48k→16k.
    """
    monkeypatch.setenv("VLLM_OMNI_SPEECH_LOUDNESS_NORM", "1")
    audio = _sine(0.03)  # rms ~0.021, a quiet-but-valid clip
    out, rate, speed = _voxcpm2_finalize_encoder_inputs(audio, 48000, 16000, 1.5, enabled=True)
    assert rate == 16000 and speed == 1.0
    wav = _encode_via_mixin(out, rate, speed, None)
    samples, sr = sf.read(io.BytesIO(wav), dtype="float32")
    assert sr == 16000
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    assert rms == pytest.approx(_LOUDNESS_TARGET_RMS, abs=2e-3)
    assert float(np.abs(samples).max()) < 1.0
    assert int((np.abs(samples) >= 1.0).sum()) == 0

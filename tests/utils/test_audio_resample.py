# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for StreamingAudioResampler."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vllm_omni.utils.audio_resample import StreamingAudioResampler

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _reference_polyphase_fir_resample(
    audio: np.ndarray,
    source_rate: int,
    target_rate: int,
) -> np.ndarray:
    """Independent direct FIR polyphase resampling reference.

    Computes each output sample k directly from the prototype Kaiser-windowed
    sinc low-pass filter h[k * down - n * up] without sharing phase folding,
    _phase_first_j0, sliding_window_view, or _render_outputs logic.
    """
    x = np.ascontiguousarray(audio, dtype=np.float32)
    rate_gcd = math.gcd(source_rate, target_rate)
    up = target_rate // rate_gcd
    down = source_rate // rate_gcd
    if up == down:
        return x.copy()

    max_rate = max(up, down)
    half_len = 10 * max_rate
    offsets: np.ndarray = np.arange(-half_len, half_len + 1, dtype=np.float64)
    cutoff = 1.0 / max_rate
    taps: np.ndarray = np.asarray(cutoff * np.sinc(cutoff * offsets), dtype=np.float64)
    taps *= np.kaiser(taps.size, 5.0)
    taps /= np.sum(taps)
    taps *= up
    taps_f32: np.ndarray = np.ascontiguousarray(taps, dtype=np.float32)

    total_outputs = -(-x.size * up // down)
    k: np.ndarray = np.arange(total_outputs, dtype=np.int64)
    max_span = (2 * half_len) // up + 1
    n_start: np.ndarray = np.maximum(0, (k * down - half_len + up - 1) // up)
    j: np.ndarray = np.arange(max_span, dtype=np.int64)
    n = n_start[:, None] + j[None, :]
    valid = (n >= 0) & (n < x.size) & (np.abs(k[:, None] * down - n * up) <= half_len)
    n_safe = np.where(valid, n, 0)
    x_vals = np.where(valid, x[n_safe], np.float32(0.0))
    tap_idx = np.where(valid, k[:, None] * down - n * up + half_len, half_len)
    h_vals = np.where(valid, taps_f32[tap_idx], np.float32(0.0))
    return np.sum(x_vals * h_vals, axis=1, dtype=np.float32)


@pytest.mark.parametrize(
    ("source_rate", "target_rate"),
    [
        (24000, 8000),
        (24000, 16000),
        (16000, 24000),
        (48000, 16000),
        (16000, 48000),
        (44100, 48000),
        (48000, 44100),
        (24000, 24000),
    ],
)
def test_chunk_boundary_invariance_and_filter_accuracy(source_rate: int, target_rate: int):
    """Streaming output must be bit-identical across chunk sizes and match full-buffer resampling."""
    rng = np.random.default_rng(7)
    waveform = rng.standard_normal(3000).astype(np.float32)

    full_resampler = StreamingAudioResampler(source_rate, target_rate)
    expected = full_resampler.process(waveform, final=True)

    chunked_resampler = StreamingAudioResampler(source_rate, target_rate)
    pieces = [chunked_resampler.process(chunk) for chunk in np.array_split(waveform, 19)]
    assert chunked_resampler._history.base is None
    pieces.append(chunked_resampler.process(np.empty(0, dtype=np.float32), final=True))
    actual = np.concatenate(pieces)

    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    ("source_rate", "target_rate"),
    [
        (24000, 8000),
        (24000, 16000),
        (16000, 24000),
        (48000, 16000),
        (16000, 48000),
        (44100, 48000),
        (48000, 44100),
    ],
)
def test_matches_reference_after_reset_and_single_sample_chunks(source_rate: int, target_rate: int):
    """Reset and single-sample streaming must produce bit-identical output."""
    rng = np.random.default_rng(11)
    waveform = rng.standard_normal(257).astype(np.float32)

    resampler = StreamingAudioResampler(source_rate, target_rate)
    resampler.process(waveform[:31], final=True)
    resampler.reset()

    pieces = [resampler.process(chunk) for chunk in np.split(waveform, waveform.size)]
    pieces.append(resampler.process(np.empty(0, dtype=np.float32), final=True))
    chunked = np.concatenate(pieces)

    reference = StreamingAudioResampler(source_rate, target_rate).process(waveform, final=True)
    np.testing.assert_array_equal(chunked, reference)


def test_phase_grouped_path_matches_single_shot_when_half_len_not_divisible_by_up():
    """Non-integer-downsampling ratios with half_len % up != 0 must match across phase-grouped chunks."""
    rng = np.random.default_rng(19)
    waveform = rng.standard_normal(16000).astype(np.float32)
    expected = StreamingAudioResampler(48000, 44100).process(waveform, final=True)

    resampler = StreamingAudioResampler(48000, 44100)
    pieces = [
        resampler.process(waveform[:333]),
        resampler.process(waveform[333:700]),
        resampler.process(waveform[700:]),
    ]
    pieces.append(resampler.process(np.empty(0, dtype=np.float32), final=True))
    actual = np.concatenate(pieces)

    assert actual.shape == expected.shape
    np.testing.assert_array_equal(actual, expected)


def test_identity_passthrough_does_not_alias_input():
    """Identity-rate resampling must return an owned float32 copy independent of caller mutations."""
    resampler = StreamingAudioResampler(24000, 24000)
    chunk = np.array([0.25, -0.5, 0.75], dtype=np.float32)
    out = resampler.process(chunk, final=False)
    assert np.array_equal(out, chunk)
    assert out is not chunk
    chunk[0] = 99.0
    assert out[0] == pytest.approx(0.25)


@pytest.mark.parametrize(
    ("source_rate", "target_rate"),
    [
        (0, 16000),
        (16000, 0),
        (-16000, 16000),
        (True, 16000),
        (16000, False),
        (16000.0, 24000),
        (16000, 24000.0),
    ],
)
def test_rejects_invalid_sample_rates(source_rate, target_rate):
    """Non-positive, boolean, or non-integer sample rates must raise ValueError."""
    with pytest.raises(ValueError, match="positive integers"):
        StreamingAudioResampler(source_rate, target_rate)  # type: ignore[arg-type]


def test_rejects_processing_after_finalize_until_reset():
    """Calling process after final=True must raise until reset() is called."""
    resampler = StreamingAudioResampler(24000, 16000)
    resampler.process(np.ones(64, dtype=np.float32), final=True)
    with pytest.raises(RuntimeError, match="finalized"):
        resampler.process(np.ones(64, dtype=np.float32), final=False)
    resampler.reset()
    out = resampler.process(np.ones(64, dtype=np.float32), final=False)
    assert out.dtype == np.float32


@pytest.mark.parametrize(
    ("source_rate", "target_rate", "num_samples", "large_chunk_samples"),
    [
        # Non-integer downsampling with half_len % up != 0 (1600 % 147 == 130);
        # large_chunk_samples=12000 emits ~11025 >= 48 * 147 = 7056 outputs.
        (48000, 44100, 16000, 12000),
        # Non-integer downsampling with half_len % up != 0 (4410 % 320 == 250).
        (22050, 16000, 4096, 1024),
        # Integer decimation (up == 1).
        (48000, 16000, 4096, 2048),
        # Identity passthrough (up == down == 1).
        (16000, 16000, 2048, 1024),
        # Integer upsampling (up == 3) crossing 48 * up = 144 outputs.
        (16000, 48000, 1024, 512),
    ],
)
def test_matches_independent_fir_convolution_reference(
    source_rate: int,
    target_rate: int,
    num_samples: int,
    large_chunk_samples: int,
):
    """Single-shot and chunked streaming must match an independent direct FIR convolution."""
    rng = np.random.default_rng(29)
    waveform = rng.standard_normal(num_samples).astype(np.float32)
    reference = _reference_polyphase_fir_resample(waveform, source_rate, target_rate)

    single_resampler = StreamingAudioResampler(source_rate, target_rate)
    if (source_rate, target_rate) in ((48000, 44100), (22050, 16000)):
        assert single_resampler._half_len % single_resampler._up != 0
    single_shot = single_resampler.process(waveform, final=True)
    assert single_shot.shape == reference.shape
    np.testing.assert_allclose(single_shot, reference, atol=2e-6, rtol=0.0)

    stream_resampler = StreamingAudioResampler(source_rate, target_rate)
    first_chunk_len = 32 if (source_rate, target_rate) == (16000, 48000) else 256
    chunks = [
        waveform[:first_chunk_len],
        waveform[first_chunk_len : first_chunk_len + large_chunk_samples],
        waveform[first_chunk_len + large_chunk_samples :],
    ]
    outputs = [stream_resampler.process(chunk, final=False) for chunk in chunks]
    if target_rate > source_rate:
        threshold = StreamingAudioResampler._adaptive_phase_chunk_factor * stream_resampler._up
        assert outputs[0].size < threshold
        assert outputs[1].size >= threshold
    outputs.append(stream_resampler.process(np.empty(0, dtype=np.float32), final=True))
    streamed = np.concatenate(outputs)

    assert streamed.shape == reference.shape
    np.testing.assert_allclose(streamed, reference, atol=2e-6, rtol=0.0)


def test_44100_to_48000_cross_adaptive_threshold_bit_exact():
    """44.1k -> 48k (up=160) chunks crossing 48 * up must be bit-exact against single-shot."""
    rng = np.random.default_rng(41)
    # 10,000 samples at 44.1k -> ~10,884 outputs at 48k (up=160, 48 * up = 7,680).
    waveform = rng.standard_normal(10_000).astype(np.float32)
    reference = _reference_polyphase_fir_resample(waveform, 44100, 48000)
    single_shot = StreamingAudioResampler(44100, 48000).process(waveform, final=True)

    resampler = StreamingAudioResampler(44100, 48000)
    threshold = StreamingAudioResampler._adaptive_phase_chunk_factor * resampler._up
    assert resampler._up == 160
    assert resampler._up > StreamingAudioResampler._adaptive_phase_min_up

    chunks = [waveform[:500], waveform[500:8500], waveform[8500:]]
    outputs = [resampler.process(chunk, final=False) for chunk in chunks]
    # First and third chunks take the small-chunk gather+einsum path;
    # the middle 8,000-sample chunk emits ~8,707 >= 7,680 outputs and takes the phase-grouped path.
    assert outputs[0].size < threshold
    assert outputs[1].size >= threshold
    assert outputs[2].size < threshold
    outputs.append(resampler.process(np.empty(0, dtype=np.float32), final=True))
    streamed = np.concatenate(outputs)

    assert streamed.shape == single_shot.shape
    np.testing.assert_array_equal(streamed, single_shot)
    np.testing.assert_allclose(streamed, reference, atol=2e-6, rtol=0.0)

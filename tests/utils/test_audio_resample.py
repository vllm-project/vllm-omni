# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for StreamingAudioResampler."""

from __future__ import annotations

import numpy as np
import pytest

from vllm_omni.utils.audio_resample import StreamingAudioResampler

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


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

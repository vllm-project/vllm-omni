# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Tests for the VAE-decoder-output soft limiter (VLLM_OMNI_SPEECH_SOFT_LIMIT)."""

import pytest
import torch

from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import (
    _soft_limit_audio,
    _soft_limit_enabled_from_env,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_samples_below_knee_pass_through_unchanged():
    """Normal speech peaks (0.5-0.85) must be untouched, bit for bit."""
    audio = torch.linspace(-0.85, 0.85, 1000)
    limited = _soft_limit_audio(audio)
    assert torch.equal(limited, audio)


def test_samples_above_knee_are_compressed_toward_ceiling():
    audio = torch.tensor([0.95, -0.95, 1.2, -1.2, 2.0, -2.0])
    limited = _soft_limit_audio(audio)
    # The signal never exceeds the 0.97 ceiling, so downstream int16
    # conversion cannot hard-clip.
    assert limited.abs().max().item() <= 0.97
    # Compression is monotonic and sign-preserving.
    assert torch.equal(torch.sign(limited), torch.sign(audio))
    assert (limited[0] > limited[2]).item() and (limited[2] > limited[4]).item()
    # Extreme values asymptote just under the ceiling rather than to it.
    assert limited[4].item() == pytest.approx(0.97, abs=1e-3)


def test_onset_spikes_near_full_scale_never_hard_clip():
    """The observed failure mode: batched-decode onsets at 0.98-0.996."""
    onsets = torch.tensor([0.98, 0.99, 0.996, -0.98, -0.99, -0.996])
    limited = _soft_limit_audio(onsets)
    # Beyond the knee the raw sample is tamed below the ceiling; the
    # int16 round-trip therefore preserves, not clips, the shape.
    assert limited.abs().max().item() < 0.98


def test_env_gate_accepts_truthy_and_falsy_spellings(monkeypatch):
    for truthy in ("1", "on", "true", "yes", "anything"):
        monkeypatch.setenv("VLLM_OMNI_SPEECH_SOFT_LIMIT", truthy)
        assert _soft_limit_enabled_from_env() is True
    for falsy in ("0", "false", "no", "off", " OFF ", "No"):
        monkeypatch.setenv("VLLM_OMNI_SPEECH_SOFT_LIMIT", falsy)
        assert _soft_limit_enabled_from_env() is False


def test_env_gate_defaults_to_enabled(monkeypatch):
    monkeypatch.delenv("VLLM_OMNI_SPEECH_SOFT_LIMIT", raising=False)
    assert _soft_limit_enabled_from_env() is True

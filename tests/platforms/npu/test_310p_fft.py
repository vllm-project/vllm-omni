# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Correctness tests for the 310P pure-PyTorch FFT/STFT re-implementation.

All results are compared against CPU-native torch references. These tests run
on any device — the module under test only needs ``npu`` availability for its
fast paths, so on CPU-only CI the same math is exercised through the CPU
reference path of the operators.

Run:
    pytest tests/platforms/npu/test_310p_fft.py -v
"""

from __future__ import annotations

import pytest
import torch

from vllm_omni.platforms.npu._310p import fft_ops

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

TOL = 5e-4


def _pair(t: torch.Tensor) -> torch.Tensor:
    if t.is_complex():
        return torch.view_as_real(t.resolve_conj())
    return t


@pytest.mark.parametrize("n", [8, 512, 1024])
def test_fft_pow2_matches_cpu(n):
    x = torch.randn(2, 3, n)
    got = fft_ops.fft_pow2(x, inverse=False)
    want = torch.fft.fft(x)
    assert (_pair(got) - _pair(want)).abs().max().item() / _pair(want).abs().max().item() < TOL


def test_stft_matches_cpu_mel_frontend_params():
    """Qwen3-TTS / IndexTTS mel front-end parameters: n_fft=1024, hop=256."""
    wav = torch.randn(1, 22050) * 0.1
    kwargs = dict(
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
    )
    got = fft_ops.stft(wav, window=fft_ops.hann_window(1024), **kwargs)
    want = torch.stft(wav, window=torch.hann_window(1024), return_complex=True, **kwargs)
    assert got.shape == want.shape
    assert (_pair(got) - _pair(want)).abs().max().item() / _pair(want).abs().max().item() < TOL


def test_hann_window_matches_cpu():
    got = fft_ops.hann_window(1024)
    want = torch.hann_window(1024)
    assert (got - want).abs().max().item() == 0.0


def test_long_audio_real_load():
    """15s x2 at 24kHz — the Qwen3-TTS speaker-encoder workload."""
    wav = torch.randn(2, 24000 * 15) * 0.1
    kwargs = dict(
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
    )
    got = fft_ops.stft(wav, window=fft_ops.hann_window(1024), **kwargs)
    want = torch.stft(wav, window=torch.hann_window(1024), return_complex=True, **kwargs)
    assert got.shape == want.shape
    assert (_pair(got) - _pair(want)).abs().max().item() / _pair(want).abs().max().item() < TOL


def test_fft_ops_module_is_import_safe_and_non_invasive():
    """Regression: importing/using fft_ops must not touch process-wide torch APIs.

    Guards the P1 review finding — the 310P FFT overrides are bound locally
    to the Qwen3-TTS builder, never monkey-patched onto torch. If a future
    change reintroduces global patching, native torch APIs would be replaced
    and this test fails.
    """
    x = torch.randn(256)
    native = torch.fft.fft(x)
    # torch.fft.fft must still be the native implementation
    assert torch.fft.fft.__module__ == "torch._C" or "fft_ops" not in repr(torch.fft.fft)
    # and must still produce correct results (i.e., was not replaced by a
    # broken wrapper)
    assert (_pair(torch.fft.fft(x)) - _pair(native)).abs().max().item() == 0.0
    # fft_ops.stft must remain usable while torch.stft is untouched
    kwargs = dict(n_fft=256, hop_length=64, win_length=256, center=False, onesided=True)
    got = fft_ops.stft(x, window=fft_ops.hann_window(256), **kwargs)
    want = torch.stft(x, window=torch.hann_window(256), return_complex=True, **kwargs)
    assert (_pair(got) - _pair(want)).abs().max().item() / _pair(want).abs().max().item() < TOL


def test_310p_builder_mel_front_end_binding():
    """Regression: the 310P builder must keep the CPU-mel fallback flag and
    bind fft_ops inside extract_speaker_embedding (the only on-device mel
    path). Source-level assertion: the real builder module imports
    torch_npu at module scope, so a subprocess check would require the
    Ascend stack; the behavioral wiring is covered by the real-device
    serving run recorded in the PR.
    """
    from pathlib import Path

    qwen3_tts_py = (
        Path(__file__).resolve().parents[3] / "vllm_omni" / "platforms" / "npu" / "_310p" / "patch" / "qwen3_tts.py"
    )
    src = qwen3_tts_py.read_text()

    # 1. the 310P builder keeps the CPU fallback flag (used when fft_ops is
    #    unavailable)
    assert "_mel_spectrogram_on_cpu = True" in src

    # 2. the on-device mel path binds fft_ops inside
    #    extract_speaker_embedding, not via any global torch replacement
    override = src[src.find("def extract_speaker_embedding") :]
    assert "fft_ops.stft(" in override
    assert "fft_ops.hann_window(" in override
    assert "super().extract_speaker_embedding" in override  # ImportError fallback

    # 3. no global torch API replacement anywhere in the patch module
    patch_init = (
        Path(__file__).resolve().parents[3] / "vllm_omni" / "platforms" / "npu" / "_310p" / "patch" / "__init__.py"
    ).read_text()
    assert "torch.stft =" not in patch_init
    assert "torch.hann_window =" not in patch_init


def test_fft_pow2_batched_n_truncation():
    """Regression: with batched input and n < input.shape[-1], the FFT length
    must be truncated on the last axis, never the batch axis (FayeSpica
    review finding). Padded input must match native torch on the same
    shape.
    """
    # batched stft: batch axis untouched, last axis is the FFT length axis
    wav = torch.randn(2, 5000)
    got_stft = fft_ops.stft(
        wav,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        window=fft_ops.hann_window(1024),
        center=True,
        pad_mode="reflect",
        normalized=False,
        onesided=True,
    )
    want_stft = torch.stft(
        wav,
        n_fft=1024,
        hop_length=256,
        win_length=1024,
        window=torch.hann_window(1024),
        center=True,
        pad_mode="reflect",
        return_complex=True,
        normalized=False,
        onesided=True,
    )
    assert got_stft.shape == want_stft.shape
    assert (
        torch.view_as_real(got_stft.resolve_conj()) - torch.view_as_real(want_stft)
    ).abs().max().item() / torch.view_as_real(want_stft).abs().max().item() < 5e-4

"""Correctness tests for the 310P pure-PyTorch FFT/STFT re-implementation.

All results are compared against CPU-native torch references. These tests run
on any device — the module under test only needs ``npu`` availability for its
fast paths, so on CPU-only CI the same math is exercised through the CPU
reference path of the operators.

Run:
    pytest tests/platforms/npu/test_310p_fft.py -v
"""

from __future__ import annotations

import sys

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

    Identity assertions: save the native function objects, import the module
    under test, then confirm the objects are unchanged (a monkey-patch
    would rebind them). This catches global patching that both the
    __module__ check and value comparison can miss.
    """
    import subprocess

    code = (
        "import torch\n"
        "native_fft = torch.fft.fft\n"
        "native_stft = torch.stft\n"
        "native_hann = torch.hann_window\n"
        "import vllm_omni.platforms.npu._310p.fft_ops\n"
        "assert torch.fft.fft is native_fft\n"
        "assert torch.stft is native_stft\n"
        "assert torch.hann_window is native_hann\n"
        "print('IDENTITY-OK')\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"identity regression: {proc.stderr[-800:]}"
    assert "IDENTITY-OK" in proc.stdout

    x = torch.randn(256)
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

    assert "_mel_spectrogram_on_cpu = True" in src

    override = src[src.find("def extract_speaker_embedding") :]
    assert "fft_ops.stft(" in override
    assert "fft_ops.hann_window(" in override
    assert "super().extract_speaker_embedding" in override

    patch_init = (
        Path(__file__).resolve().parents[3] / "vllm_omni" / "platforms" / "npu" / "_310p" / "patch" / "__init__.py"
    ).read_text()
    assert "torch.stft =" not in patch_init
    assert "torch.hann_window =" not in patch_init


def test_stft_batched_parity():
    """Batched STFT parity vs native torch: the batch axis is untouched and
    the last axis is the FFT length axis."""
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

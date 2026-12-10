# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression checks for Audio VAE benchmark input and execution validation."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
import torch

from benchmarks.diffusion import minimax_h3_audio_vae as benchmark

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_duplicate_waveform_stems_are_rejected_before_initialization(monkeypatch, tmp_path, capsys):
    first = tmp_path / "a" / "sample.wav"
    second = tmp_path / "b" / "sample.wav"
    output = tmp_path / "results"
    for path in (first, second):
        path.parent.mkdir()
        sf.write(path, np.zeros(16, dtype=np.float32), 32000)
    select_device = Mock(side_effect=AssertionError("selected an NPU before validating input names"))
    monkeypatch.setattr(torch, "device", select_device)
    monkeypatch.setattr(
        "sys.argv", ["benchmark", "--model", "unused", "--waveform", str(first), str(second), "--output", str(output)]
    )
    with pytest.raises(SystemExit) as exc:
        benchmark.main()
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert str(first) in error and str(second) in error
    select_device.assert_not_called()
    assert not output.exists()


def test_partial_fir_hit_cannot_enter_measurements(monkeypatch, tmp_path):
    waveform = tmp_path / "sample.wav"
    sf.write(waveform, np.zeros(16, dtype=np.float32), 32000)
    native, packed = object(), object()
    fir = [SimpleNamespace(forward=packed, _h3_fir_original=native) for _ in range(254)]
    stages = [SimpleNamespace(forward=packed, _h3_stage_original_forward=native) for _ in range(7)]
    decoder = SimpleNamespace(modules=lambda: [*fir, *stages])

    def decode(_latent):
        if fir[0].forward is packed:
            for module in fir[:-1]:
                module._h3_fir_c16_calls = getattr(module, "_h3_fir_c16_calls", 0) + 1
            fir[-1]._h3_fir_fallback_calls = 1
        return torch.zeros(1, 2, 16)

    model = SimpleNamespace(
        model=SimpleNamespace(decoder=decoder),
        encode_waveform=lambda *_: (torch.zeros(2, 32), 1),
        decode_latent=decode,
        sample_rate=32000,
    )
    monkeypatch.setattr(torch.Tensor, "to", lambda value, _device: value)
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)
    with pytest.raises(RuntimeError, match=r"fir: .*253.*254"):
        benchmark._measure(model, waveform, tmp_path / "results", warmups=0, repeats=1, optimized=True)

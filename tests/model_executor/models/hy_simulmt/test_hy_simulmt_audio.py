# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import numpy as np
import pytest
import torch
from transformers import WhisperFeatureExtractor

from vllm_omni.model_executor.models.hy_simulmt.audio import FrameStackAdapter, audio_token_count, extract_mel

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("samples", "frames", "tokens"),
    [(1, 1, 1), (16000, 100, 7), (128000, 800, 52), (128001, 801, 53), (160000, 1000, 65), (480000, 3000, 195)],
)
def test_mel_and_token_geometry(samples, frames, tokens):
    extractor = WhisperFeatureExtractor(feature_size=128)
    mel = extract_mel(np.zeros(samples, dtype=np.float32), 16000, 480000, extractor)
    assert mel.shape == (128, frames)
    assert audio_token_count(mel.shape[-1], {"n_window": 50, "fsk_size": 2}) == tokens


@pytest.mark.parametrize("samples", [0, 480001])
def test_invalid_duration(samples):
    with pytest.raises(ValueError, match="nonempty audio of at most 30 seconds"):
        extract_mel(np.zeros(samples, dtype=np.float32), 16000, 480000, WhisperFeatureExtractor())


def test_odd_tail_and_checkpoint_adapter_layout():
    adapter = FrameStackAdapter(4, 4, 2)
    frames = torch.arange(12, dtype=torch.float32).view(3, 4)
    expected_input = torch.cat([frames, torch.zeros(1, 4)]).view(2, 8)
    torch.testing.assert_close(adapter(frames), adapter.layers(expected_input))
    assert isinstance(adapter.layers[1], torch.nn.SiLU)
    assert isinstance(adapter.layers[4], torch.nn.LayerNorm)
    assert set(adapter.state_dict()) == {f"layers.{idx}.{param}" for idx in (0, 3, 4) for param in ("weight", "bias")}

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checkpoint-free SenseVoiceSmall CPU tests."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn
from torchaudio.compliance.kaldi import fbank

from vllm_omni.model_executor.models.sensevoice import SenseVoiceASR, validate_audio
from vllm_omni.model_executor.models.sensevoice.model import (
    FIRST_TAG_ID,
    _features,
    _Layer,
    _load_cmvn,
    _SenseVoiceSmall,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_frontend_stacks_seven_frames_before_cmvn(tmp_path):
    path = tmp_path / "am.mvn"
    path.write_text("<LearnRateCoef> 0 [ " + "-1 " * 560 + "]\n<LearnRateCoef> 0 [ " + "3 " * 560 + "]\n")
    waveform = torch.sin(torch.arange(16000) * 0.2)
    frames = fbank(waveform[None] * 32768, num_mel_bins=80, window_type="hamming")
    indices = torch.arange(0, len(frames), 6)[:, None] + torch.arange(-3, 4)
    stacked = frames[indices.clamp(0, len(frames) - 1)].flatten(1)
    torch.testing.assert_close(_features(waveform.numpy(), _load_cmvn(path)), (stacked - 1) * 3)
    path.write_text("<LearnRateCoef> 0 [ 1 ]\n")
    with pytest.raises(ValueError, match="560"):
        _load_cmvn(path)


@torch.inference_mode()
def test_mixed_language_encoder_matches_serial_in_both_orders():
    with torch.device("meta"):
        model = _SenseVoiceSmall()
    assert len(model.encoder.encoders) == 49
    assert len(model.encoder.tp_encoders) == 20
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model.embed = nn.Embedding(16, 560)
        model.encoder.encoders0 = nn.ModuleList([_Layer(560)])
        model.encoder.encoders = nn.ModuleList([_Layer()])
        model.encoder.tp_encoders = nn.ModuleList([_Layer()])
        model.encoder.after_norm = nn.LayerNorm(512)
        model.encoder.tp_norm = nn.LayerNorm(512)
        model.ctc["ctc_lo"] = nn.Linear(512, 32)
        short, long = torch.randn(1, 560), torch.randn(12, 560)
    serial = model([short], [7]) + model([long], [12])
    assert [len(row) for row in serial] == [5, 16]
    assert model([short, long], [7, 12]) == serial
    assert model([long, short], [12, 7]) == serial[::-1]

    skewed = [short, long.repeat(30, 1), long, short]
    languages = [7, 3, 12, 11]
    expected = [model([row], [lang])[0] for row, lang in zip(skewed, languages, strict=True)]
    assert model(skewed, languages) == expected


def test_silence_keeps_its_slot_and_ctc_repeats_reset_at_row_boundaries():
    model = Mock(return_value=[[FIRST_TAG_ID, 4, 4, 0, 4], [4, 5, 5, FIRST_TAG_ID + 1]])
    tokenizer = Mock()
    tokenizer.decode.side_effect = lambda ids: "".join(map(str, ids))
    asr = SenseVoiceASR(model, tokenizer, torch.stack((torch.zeros(560), torch.ones(560))))
    clip = np.linspace(-0.2, 0.2, 400, dtype=np.float32)
    silence = np.zeros_like(clip)
    assert asr.transcribe_batch([clip, silence, clip], [None, "en", "ja"]) == ["44", "", "45"]
    assert model.call_args.args[1] == [0, 11]
    assert asr.transcribe_batch([silence], ["zh"]) == [""]
    assert asr.transcribe_batch([], []) == []
    model.assert_called_once()


@pytest.mark.parametrize(
    ("clip", "language"),
    [
        (np.zeros(399), None),
        (np.zeros(480001), None),
        (np.zeros((2, 400)), None),
        (np.full(400, np.nan), None),
        (np.full(400, 1e37), None),
        (np.zeros(400), "fr"),
    ],
)
def test_invalid_utterance_rejected_before_batching(clip, language):
    with pytest.raises(ValueError):
        validate_audio(clip, language)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import numpy as np
import pytest
import torch

from examples.offline_inference.text_to_speech.breeze_tts_2.end2end import extract_audio as breeze_audio
from examples.offline_inference.text_to_speech.higgs_audio_v2.end2end import _extract_pcm as higgs_v2_audio
from examples.offline_inference.text_to_speech.higgs_audio_v3.end2end import _extract_pcm as higgs_v3_audio
from examples.offline_inference.text_to_speech.voxcpm2.end2end import extract_audio as voxcpm2_audio

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(params=[breeze_audio, voxcpm2_audio, higgs_v2_audio, higgs_v3_audio], ids=["breeze", "vox", "v2", "v3"])
def extract_audio(request):
    return request.param


def test_chunked_waveform_uses_model_outputs(extract_audio):
    sample = torch.tensor([[0.25, 0.5]], requires_grad=True)
    output = extract_audio({"model_outputs": [sample, None, np.array([[1]])], "audio": torch.zeros(3)})
    torch.testing.assert_close(output, torch.tensor([0.25, 0.5, 1.0]))
    output.sum().backward()
    torch.testing.assert_close(sample.grad, torch.ones_like(sample))


def test_legacy_audio_and_missing_chunks(extract_audio):
    output = extract_audio({"model_outputs": None, "audio": torch.tensor([[2, 3]])})
    torch.testing.assert_close(output, torch.tensor([2.0, 3.0]))
    with pytest.raises(ValueError, match="(?i)no audio key"):
        extract_audio({})
    for chunks in ([], [None, None]):
        with pytest.raises(ValueError, match="(?i)audio list is empty"):
            extract_audio({"model_outputs": chunks, "audio": torch.ones(1)})

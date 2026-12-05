# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""_codes_from_runtime_info must accept both payload layouts the fish
async-chunk processor ships: 2-D [num_codebooks, frames] (tensor-codes mode)
and codebook-major flat 1-D (the default), which is the flattening of the
same [q, frames] tensor the prompt-ids path reshapes.
"""

import pytest
import torch

from vllm_omni.model_executor.models.fish_speech.fish_speech_dac_decoder import FishSpeechDACDecoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def decoder():
    dec = FishSpeechDACDecoder.__new__(FishSpeechDACDecoder)
    dec._num_codebooks = 4
    return dec


def _codes_qf():
    return torch.arange(4 * 5, dtype=torch.long).reshape(4, 5)


def test_tensor_codes_2d_pass_through(decoder):
    codes_qf = _codes_qf()
    out = decoder._codes_from_runtime_info({"codes": {"audio": codes_qf.clone()}}, torch.device("cpu"))
    assert torch.equal(out, codes_qf)


def test_flat_codes_reshape_to_codebook_major(decoder):
    codes_qf = _codes_qf()
    flat = codes_qf.reshape(-1)
    out = decoder._codes_from_runtime_info({"codes": {"audio": flat.clone()}}, torch.device("cpu"))
    assert torch.equal(out, codes_qf)


def test_flat_codes_not_divisible_are_rejected(decoder):
    out = decoder._codes_from_runtime_info({"codes": {"audio": torch.arange(7, dtype=torch.long)}}, torch.device("cpu"))
    assert out is None


def test_non_codebook_major_2d_is_rejected(decoder):
    out = decoder._codes_from_runtime_info(
        {"codes": {"audio": torch.zeros(5, 4, dtype=torch.long)}}, torch.device("cpu")
    )
    assert out is None


def test_missing_or_empty_codes_return_none(decoder):
    assert decoder._codes_from_runtime_info(None, torch.device("cpu")) is None
    assert decoder._codes_from_runtime_info({}, torch.device("cpu")) is None
    assert (
        decoder._codes_from_runtime_info({"codes": {"audio": torch.zeros(0, dtype=torch.long)}}, torch.device("cpu"))
        is None
    )

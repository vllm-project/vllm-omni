# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from vllm import SamplingParams

from vllm_omni.model_executor.models.zonos3.sampling import EOA, NUM_CODEBOOKS, PAD, RequestAudio

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def sampling_params(**overrides):
    return SamplingParams(
        **(
            dict(temperature=0.0, top_k=1, top_p=1.0, min_p=0.0, repetition_penalty=1.0, seed=7, extra_args={})
            | overrides
        )
    )


@pytest.mark.parametrize("temperature", [0.0, 1e-7])
def test_top_one_is_greedy_and_never_samples_pad(temperature):
    state = RequestAudio(sampling_params(temperature=temperature), has_audio_prefix=True)
    logits = torch.randn(NUM_CODEBOOKS, PAD + 1, generator=torch.Generator().manual_seed(12))
    logits[:, PAD] = torch.inf

    state.step(logits)
    torch.testing.assert_close(state.last_row, logits[:, :PAD].argmax(dim=-1).int())


def test_repetition_penalty_only_applies_to_recent_codes_and_configured_codebooks():
    params = sampling_params(repetition_penalty=2.0, extra_args={"repetition_window": 2, "repetition_codebooks": 2})
    state = RequestAudio(params, has_audio_prefix=True)
    logits = torch.full((NUM_CODEBOOKS, PAD + 1), -10.0)
    logits[:, 1:5] = torch.tensor([6.0, 5.0, 4.0, 3.5])

    for expected in (1, 2, 3, 1):
        state.step(logits)
        assert state.last_row.tolist() == [expected] * 2 + [1] * (NUM_CODEBOOKS - 2)


@pytest.mark.parametrize("has_audio_prefix", [False, True])
def test_cold_start_pads_only_delayed_codebooks(has_audio_prefix):
    state = RequestAudio(sampling_params(), has_audio_prefix=has_audio_prefix)
    logits = torch.zeros(NUM_CODEBOOKS, PAD + 1)
    logits[:, 1] = 1.0

    for active in range(1, NUM_CODEBOOKS + 1):
        state.step(logits)
        width = NUM_CODEBOOKS if has_audio_prefix else active
        assert state.last_row.tolist() == [1] * width + [PAD] * (NUM_CODEBOOKS - width)


def test_eos_countdown_includes_first_eos_row():
    state = RequestAudio(sampling_params(extra_args={"min_frames": 1}), has_audio_prefix=True)
    logits = torch.zeros(NUM_CODEBOOKS, PAD + 1)
    logits[:, 1] = 1.0
    logits[2, EOA] = 2.0

    for _ in range(3):
        assert not state.step(logits)
        assert state.last_row[2] == 1
    for row in range(NUM_CODEBOOKS + 1):
        assert state.step(logits).item() == (row == NUM_CODEBOOKS)
        assert state.last_row[2] == EOA

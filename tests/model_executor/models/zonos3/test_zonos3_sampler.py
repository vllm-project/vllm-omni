# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams

from vllm_omni.model_executor.models.zonos3.sampling import (
    EOA,
    NUM_CODEBOOKS,
    PAD,
    RequestAudio,
    sample_row,
)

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
    state = RequestAudio(sampling_params(temperature=temperature), primer_frames=NUM_CODEBOOKS)
    logits = torch.randn(NUM_CODEBOOKS, PAD + 1, generator=torch.Generator().manual_seed(12))
    logits[:, PAD] = torch.inf

    state.step(logits)
    torch.testing.assert_close(state.last_row, logits[:, :PAD].argmax(dim=-1).int())


def test_repetition_penalty_only_applies_to_recent_codes_and_configured_codebooks():
    params = sampling_params(repetition_penalty=2.0, extra_args={"repetition_window": 2, "repetition_codebooks": 2})
    state = RequestAudio(params, primer_frames=NUM_CODEBOOKS)
    logits = torch.full((NUM_CODEBOOKS, PAD + 1), -10.0)
    logits[:, 1:5] = torch.tensor([6.0, 5.0, 4.0, 3.5])

    for expected in (1, 2, 3, 1):
        state.step(logits)
        assert state.last_row.tolist() == [expected] * 2 + [1] * (NUM_CODEBOOKS - 2)


@pytest.mark.parametrize("primer_frames", [0, 3, NUM_CODEBOOKS])
def test_cold_start_pads_only_delayed_codebooks(primer_frames):
    state = RequestAudio(sampling_params(), primer_frames=primer_frames)
    logits = torch.zeros(NUM_CODEBOOKS, PAD + 1)
    logits[:, 1] = 1.0

    for generated in range(NUM_CODEBOOKS):
        state.step(logits)
        width = min(NUM_CODEBOOKS, primer_frames + generated + 1)
        assert state.last_row.tolist() == [1] * width + [PAD] * (NUM_CODEBOOKS - width)


@pytest.mark.parametrize(("book", "starts_countdown"), [(3, True), (4, False), (9, False)])
def test_only_active_codebooks_start_the_eos_countdown(book, starts_countdown):
    state = RequestAudio(sampling_params(), primer_frames=3)
    ordinary = torch.zeros(NUM_CODEBOOKS, PAD + 1)
    ordinary[:, 1] = 1.0
    early = ordinary.clone()
    early[book, EOA] = 2.0

    stops = [state.step(early if step == 0 else ordinary).item() for step in range(2 * NUM_CODEBOOKS)]

    assert any(stops) == starts_countdown


def test_eos_countdown_includes_first_eos_row():
    state = RequestAudio(sampling_params(extra_args={"min_frames": 1}), primer_frames=NUM_CODEBOOKS)
    logits = torch.zeros(NUM_CODEBOOKS, PAD + 1)
    logits[:, 1] = 1.0
    logits[2, EOA] = 2.0

    for _ in range(3):
        assert not state.step(logits)
        assert state.last_row[2] == 1
    for row in range(NUM_CODEBOOKS + 1):
        assert state.step(logits).item() == (row == NUM_CODEBOOKS)
        assert state.last_row[2] == EOA


@pytest.mark.parametrize("overrides", [dict(temperature=0.0, top_k=0), dict(temperature=1.0, top_k=1)])
@pytest.mark.parametrize("seed", [None, 1, 2])
def test_greedy_breaks_ties_without_sampling(monkeypatch, overrides, seed):
    def fail(*args, **kwargs):
        raise AssertionError("greedy rows must not call multinomial")

    monkeypatch.setattr(torch, "multinomial", fail)
    logits = torch.zeros(NUM_CODEBOOKS, PAD + 1)
    logits[:, [3, 9, 27]] = 5.0
    state = RequestAudio(sampling_params(**overrides, seed=seed), primer_frames=NUM_CODEBOOKS)

    for _ in range(3):
        state.step(logits)
        assert state.last_row.tolist() == [3] * NUM_CODEBOOKS


def test_repetition_penalty_below_one_favours_recent_codes():
    state = RequestAudio(sampling_params(repetition_penalty=0.5), primer_frames=NUM_CODEBOOKS)
    logits = torch.full((NUM_CODEBOOKS, PAD + 1), -10.0)
    logits[:, 1:3] = torch.tensor([3.0, 4.0])
    state.history.append(torch.ones(NUM_CODEBOOKS, dtype=torch.int32))

    state.step(logits)

    assert state.last_row.tolist() == [1] * 6 + [2] * (NUM_CODEBOOKS - 6)


@pytest.mark.parametrize("top_k", [0, -1])
def test_disabled_top_k_keeps_every_candidate(monkeypatch, top_k):
    seen = []
    multinomial = torch.multinomial

    def record(probs, *args, **kwargs):
        seen.append((probs > 0).sum(-1))
        return multinomial(probs, *args, **kwargs)

    monkeypatch.setattr(torch, "multinomial", record)
    params = SimpleNamespace(temperature=1.0, top_k=top_k, top_p=1.0, min_p=0.0, repetition_penalty=1.0)
    logits = torch.linspace(0.0, 1.0, PAD + 1).repeat(NUM_CODEBOOKS, 1)

    sample_row(logits, params, None, 0, 0, 0, torch.Generator().manual_seed(0))

    assert seen[0].tolist() == [EOA + 1] * NUM_CODEBOOKS

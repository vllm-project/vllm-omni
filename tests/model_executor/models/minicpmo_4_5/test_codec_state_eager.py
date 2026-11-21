# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Eager codec-state twins used by backends without Triton (e.g. Ascend 310P)."""

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5 import codec_state
from vllm_omni.model_executor.models.minicpmo_4_5.codec_state import CodecState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _reference_update(
    state,
    history,
    code,
    decode,
    *,
    eos,
    cadence,
    boundary,
    classes,
    silent_frames,
    quiet_stop_frames,
):
    """Loop restatement of ``_update_codec_state`` for one row."""
    window = len(history)
    step, finished, limit, minimum, drain = (int(value) for value in state)
    valid = bool(decode) and not finished and code != eos
    if valid:
        step += 1
    done = finished or (decode and code == eos) or step >= limit
    updated = [
        (code if offset == window - 1 else history[min(offset + 1, window - 1)]) if valid else history[offset]
        for offset in range(window)
    ]
    current = [offset >= window - step for offset in range(window)]
    silent = [
        (classes[code_] & 1) != 0 and current[offset] and offset >= window - silent_frames
        for offset, code_ in enumerate(updated)
    ]
    quiet = [
        (classes[code_] & 2) != 0 and current[offset] and offset >= window - quiet_stop_frames
        for offset, code_ in enumerate(updated)
    ]
    settled = sum(silent) == silent_frames
    until_silent = drain == 2
    done = done or (until_silent and sum(quiet) == quiet_stop_frames)
    at_boundary = drain == 1 and step >= cadence and (step % cadence) < boundary
    masked = not done and (step < minimum or at_boundary or (until_silent and not settled))
    return (step, int(done), limit, minimum, drain), updated, valid, done, masked


@pytest.mark.parametrize("drain", [0, 1, 2])
def test_update_matches_reference_kernel(monkeypatch, drain):
    monkeypatch.setattr(codec_state, "HAS_TRITON", False)
    window = 8
    eos, cadence, boundary = 9, 3, 1
    silent_frames, quiet_stop_frames = 2, 2
    classes = [0] * 10 + [0]
    classes[1], classes[2], classes[3] = 1, 2, 1 | 2
    table = torch.tensor(classes, dtype=torch.int8)
    codes = [3, 4, 2, 1, 3, 9, 3]

    codec = CodecState(torch.device("cpu"), vocab_size=10, capacity=1, window=window)
    request = {"step": 0, "max_tokens": 6, "min_tokens": 1, "turn_end_drain": drain}
    rows = [("request", request, torch.zeros((), dtype=torch.long))]
    state = (0, 0, 5, 1, drain)
    history = [10] * window
    for code in codes:
        _, valid, done, masked = codec.update(
            rows,
            torch.tensor([code]),
            eos=eos,
            cadence=cadence,
            boundary=boundary,
            code_classes=table,
            silent_frames=silent_frames,
            quiet_stop_frames=quiet_stop_frames,
        )
        state, history, ref_valid, ref_done, ref_masked = _reference_update(
            state,
            history,
            code,
            True,
            eos=eos,
            cadence=cadence,
            boundary=boundary,
            classes=classes,
            silent_frames=silent_frames,
            quiet_stop_frames=quiet_stop_frames,
        )
        assert codec.state[0].tolist() == list(state)
        assert codec.history[0].tolist() == history
        assert valid.tolist() == [ref_valid]
        assert done.tolist() == [ref_done]
        assert masked.tolist() == [ref_masked]


def test_mask_logits_eager_matches_forced_and_masked_rows(monkeypatch):
    monkeypatch.setattr(codec_state, "HAS_TRITON", False)
    logits = torch.zeros(3, 4)
    out = codec_state.mask_logits(logits, torch.tensor([True, False, False]), torch.tensor([False, True, False]), 2)
    assert out[0].tolist() == [0.0, 0.0, 0.0, 0.0]
    assert out[1, 2] == float("-inf")
    assert out[2].tolist() == [0.0, 0.0, 0.0, 0.0]


def test_window_penalty_eager_matches_sign_and_counts(monkeypatch):
    monkeypatch.setattr(codec_state, "HAS_TRITON", False)
    # ``alpha`` is ``penalty ** count`` with counts [0, 2, 1, 1]: positive
    # logits divide by it, negative logits multiply, as the kernel does.
    logits = torch.tensor([[1.0, -1.0, 2.0, 0.0]])
    histories = torch.tensor([[1, 1, 2, 3]])
    out = codec_state.apply_window_penalty(logits, histories, torch.tensor([2.0]))
    assert out[0].tolist() == pytest.approx([1.0, -4.0, 1.0, 0.0])

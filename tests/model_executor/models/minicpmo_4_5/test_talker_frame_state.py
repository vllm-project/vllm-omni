# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare fused codec-frame transitions with the eager implementation."""

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.minicpmo_4_5.ops import talker_frame_state
from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import (
    HISTORY_WINDOW,
    VOCAB_SIZE,
    TalkerCudaKStepState,
)

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.skipif(not HAS_TRITON, reason="Triton is unavailable"),
    *hardware_marks(res={"cuda": "L4"}, num_cards=1),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is not None, reason="fused frame-state kernels need CUDA"
    ),
]
EOS = VOCAB_SIZE - 1
STOP_IDS = (3, 9, 17)
_FIELDS = ("tokens", "emits", "stops", "steps", "finished", "last_tokens", "history")


def _make_state(rows, frames, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    state = TalkerCudaKStepState.allocate(rows, frames, torch.device("cuda"))
    fills = {
        "history": torch.randint(-1, VOCAB_SIZE, (rows, HISTORY_WINDOW), generator=generator, dtype=torch.long),
        "steps": torch.randint(0, 40, (rows,), generator=generator, dtype=torch.long),
        "max_tokens": torch.randint(1, 60, (rows,), generator=generator, dtype=torch.long),
        "last_tokens": torch.randint(0, VOCAB_SIZE, (rows,), generator=generator, dtype=torch.long),
        "finished": torch.rand(rows, generator=generator) < 0.25,
    }
    for name, value in fills.items():
        getattr(state, name).copy_(value)
    state.stop_mask.zero_()
    state.stop_mask[:, list(STOP_IDS)] = True
    return state


def _same(actual, expected):
    for name in _FIELDS:
        assert torch.equal(getattr(actual, name), getattr(expected, name)), name


def _sampled(rows, seed, frame):
    generator = torch.Generator(device="cpu").manual_seed(seed * 131 + frame)
    sampled = torch.randint(0, VOCAB_SIZE, (rows,), generator=generator, dtype=torch.long)
    sampled[::5] = EOS
    sampled[1::5] = STOP_IDS[0]
    return sampled.cuda()


def _pair(rows, frames, seed=0):
    assert talker_frame_state.warmup_frame_state(VOCAB_SIZE, torch.device("cuda"), EOS, torch.float32), (
        "the fused kernels did not compile on a GPU host"
    )
    reference, fused = _make_state(rows, frames, seed), _make_state(rows, frames, seed)
    fused.fused_advance = talker_frame_state.advance_supported(fused)
    assert fused.fused_advance
    return reference, fused


@pytest.mark.parametrize("rows,frames", [(1, 1), (7, 3), (16, 25), (64, 25)])
def test_fused_advance_matches_eager(rows, frames):
    reference, fused = _pair(rows, frames)
    for frame in range(frames):
        sampled = _sampled(rows, 0, frame)
        reference.advance(sampled, frame, EOS)
        fused.advance(sampled, frame, EOS)
        _same(fused, reference)


def test_stop_sources_freeze_finished_rows():
    reference, fused = _pair(5, 2)
    for state in (reference, fused):
        state.steps.zero_()
        state.max_tokens.fill_(5)
        state.max_tokens[2] = 1
        state.finished.zero_()
        state.finished[3] = True
    history = fused.history.clone()
    for frame, ids in enumerate(([EOS, STOP_IDS[1], 42, 42, 42], [22] * 5)):
        sampled = torch.tensor(ids, device="cuda")
        reference.advance(sampled, frame, EOS)
        fused.advance(sampled, frame, EOS)
        _same(fused, reference)
        assert fused.stops[frame].tolist() == [True, True, True, True, False]
        assert fused.emits[frame].tolist() == [False, False, False, False, True]
    assert fused.steps.tolist() == [1, 1, 1, 0, 2]
    assert torch.equal(fused.history[:4], history[:4])


def test_fused_advance_under_graph_capture():
    reference, fused = _pair(16, 4, 7)
    sampled = _sampled(16, 4, 0)
    push = torch.zeros_like(sampled)
    before = fused.snapshot()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        talker_frame_state.advance_frame(fused, push, 0, EOS)
    fused.restore(before)
    push.copy_(sampled)
    for _ in range(2):
        graph.replay()
        reference.advance(sampled, 0, EOS)
        _same(fused, reference)


@pytest.mark.parametrize(
    "field,value",
    [
        ("steps", torch.zeros(2, dtype=torch.long)),
        ("max_tokens", torch.zeros(2, dtype=torch.long)),
        ("emits", torch.zeros((1, 3), dtype=torch.bool)),
        ("stops", torch.zeros((3, 2), dtype=torch.bool)),
        ("history", torch.full((3, HISTORY_WINDOW - 1), -1, dtype=torch.long)),
        ("stop_mask", torch.zeros((2, VOCAB_SIZE), dtype=torch.bool)),
        ("stop_mask", torch.zeros((3, VOCAB_SIZE - 1), dtype=torch.bool)),
    ],
)
def test_advance_supported_rejects_one_mismatched_field(field, value):
    _, state = _pair(3, 2)
    setattr(state, field, value.cuda())
    assert not talker_frame_state.advance_supported(state)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stop_rows_match_the_eager_fill_and_scatter(dtype):
    assert talker_frame_state.warmup_frame_state(VOCAB_SIZE, torch.device("cuda"), EOS, dtype), (
        "the fused stop-row kernel did not compile on a GPU host"
    )
    hidden = torch.zeros((13, 8), dtype=dtype, device="cuda")
    stops = torch.zeros((3, 13), dtype=torch.bool, device="cuda")
    stops[1, ::2] = True
    assert talker_frame_state.stop_rows_supported(hidden, stops, 1)
    expected = hidden.new_full((13, 2), float("-inf"))
    expected.scatter_(1, stops[1, :, None].long(), 0.0)
    actual = talker_frame_state.build_stop_rows(hidden, stops, 1)
    assert torch.equal(actual, expected) and actual.dtype is hidden.dtype

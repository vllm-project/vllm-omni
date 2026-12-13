# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Equivalence of the fused codec-frame transition with the eager chain.

Both sides drive ``TalkerCudaKStepState``: the reference is the untouched eager
``advance`` chain (``fused_advance=False``) and the subject is the same object
with the Triton kernel armed, so nothing here re-implements a transition the
model already contains. A GPU host with Triton whose kernels do not compile is a
failure, not a skip.
"""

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


def _snapshot(state):
    return {name: getattr(state, name).clone() for name in _FIELDS}


def _same(actual, expected, label):
    for name in _FIELDS:
        assert torch.equal(getattr(actual, name), expected[name]), f"{label}: {name} diverged"


def _sampled(rows, seed, frame):
    """A frame's draw mixing ordinary codes, EOS and the masked stop ids."""
    generator = torch.Generator(device="cpu").manual_seed(seed * 131 + frame)
    sampled = torch.randint(0, VOCAB_SIZE, (rows,), generator=generator, dtype=torch.long)
    sampled[::5] = EOS
    sampled[1::5] = STOP_IDS[0]
    return sampled.cuda()


def _pair(rows, frames, seed=0):
    if not HAS_TRITON:
        pytest.skip("Triton is unavailable")
    assert talker_frame_state.warmup_frame_state(VOCAB_SIZE, torch.device("cuda"), EOS, torch.float32), (
        "the fused kernels did not compile on a GPU host"
    )
    reference, fused = _make_state(rows, frames, seed), _make_state(rows, frames, seed)
    fused.fused_advance = talker_frame_state.advance_supported(fused)
    assert fused.fused_advance, "warmed workspace must accept the fused transition"
    return reference, fused


@pytest.mark.parametrize("rows,frames", [(1, 1), (7, 3), (16, 25), (64, 25)])
@pytest.mark.parametrize("seed", [0, 3])
def test_fused_advance_matches_eager(rows, frames, seed):
    reference, fused = _pair(rows, frames, seed)
    for frame in range(frames):
        sampled = _sampled(rows, seed, frame)
        reference.advance(sampled, frame, EOS)
        fused.advance(sampled, frame, EOS)
        _same(fused, _snapshot(reference), f"frame={frame}")


def test_fused_advance_holds_every_stop_source():
    """EOS, a masked stop id and the condition ceiling each stop their row once."""
    reference, fused = _pair(6, 1, 11)
    for state in (reference, fused):
        state.steps.copy_(torch.tensor([0, 0, 0, 1, 1, 0], dtype=torch.long, device="cuda"))
        state.max_tokens.copy_(torch.tensor([9, 9, 9, 2, 9, 1], dtype=torch.long, device="cuda"))
        state.finished.zero_()
    # rows: EOS, masked stop id, ordinary, next step at the ceiling, ordinary,
    # first step at the ceiling of 1.
    sampled = torch.tensor([EOS, STOP_IDS[1], 42, 42, 42, 42], dtype=torch.long, device="cuda")
    reference.advance(sampled, 0, EOS)
    fused.advance(sampled, 0, EOS)
    _same(fused, _snapshot(reference), "stop sources")
    assert fused.stops[0].tolist() == [True, True, False, True, False, True]
    assert fused.emits[0].tolist() == [False, False, True, False, True, False]
    # A row that stopped only on its transition still records that step.
    assert fused.steps.tolist() == [1, 1, 1, 2, 2, 1]


def test_fused_advance_keeps_the_step_counter_at_the_ceiling():
    """A row that stopped at the ceiling neither replays nor re-emits."""
    reference, fused = _pair(2, 1, 2)
    for state in (reference, fused):
        state.steps.fill_(4)
        state.max_tokens.fill_(5)
        state.finished.zero_()
        state.history.fill_(-1)
        state.last_tokens.zero_()
    sampled = torch.tensor([21, 22], dtype=torch.long, device="cuda")
    for _ in range(3):
        reference.advance(sampled, 0, EOS)
        fused.advance(sampled, 0, EOS)
        _same(fused, _snapshot(reference), "ceiling")
    assert fused.steps.tolist() == [5, 5]
    assert bool(fused.stops[0].all()) and not bool(fused.emits[0].any())


def test_finished_rows_never_advance_again():
    reference, fused = _pair(4, 2, 11)
    for state in (reference, fused):
        state.finished.fill_(True)
    before = _snapshot(fused)
    sampled = _sampled(4, 5, 0)
    reference.advance(sampled, 0, EOS)
    fused.advance(sampled, 0, EOS)
    _same(fused, _snapshot(reference), "finished")
    assert torch.equal(fused.steps, before["steps"]) and torch.equal(fused.history, before["history"])


def test_fused_advance_under_graph_capture():
    reference, fused = _pair(16, 4, 7)
    sampled = _sampled(16, 4, 0)
    push = torch.zeros_like(sampled)
    # Capture runs the kernel once; restore the pre-capture state so the two
    # replays below are exactly the two transitions the reference performs.
    before = fused.snapshot()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        talker_frame_state.advance_frame(fused, push, 0, EOS)
    fused.restore(before)
    push.copy_(sampled)
    for replay in range(2):
        graph.replay()
        reference.advance(sampled, 0, EOS)
        _same(fused, _snapshot(reference), f"replay={replay}")


@pytest.mark.parametrize(
    "field,value",
    [
        ("steps", torch.zeros(2, dtype=torch.long)),
        ("max_tokens", torch.zeros(2, dtype=torch.long)),
        ("emits", torch.zeros((1, 3), dtype=torch.bool)),
        ("stops", torch.zeros((3, 2), dtype=torch.bool)),
        ("history", torch.full((3, HISTORY_WINDOW - 1), -1, dtype=torch.long)),
        ("stop_mask", torch.zeros((2, VOCAB_SIZE), dtype=torch.bool)),
    ],
)
def test_advance_supported_rejects_one_mismatched_field(field, value):
    """A short 1-D row field, a narrow window, or a frame/row mismatch declines."""
    if not HAS_TRITON:
        pytest.skip("Triton is unavailable")
    assert talker_frame_state.warmup_frame_state(VOCAB_SIZE, torch.device("cuda"), EOS, torch.float32)
    state = _make_state(3, 2, 5)
    assert talker_frame_state.advance_supported(state)  # the baseline layout is accepted
    setattr(state, field, value.cuda())
    assert not talker_frame_state.advance_supported(state)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stop_rows_match_the_eager_fill_and_scatter(dtype):
    if not HAS_TRITON:
        pytest.skip("Triton is unavailable")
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

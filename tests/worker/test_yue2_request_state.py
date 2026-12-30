# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""YuE2's worker-side sampler follows retained engine outputs on recompute."""

from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.request import RequestStatus

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters.yue2 import Yue2Adapter
from vllm_omni.model_executor.models.yue2 import yue2 as y
from vllm_omni.model_executor.models.yue2.request import phase_params
from vllm_omni.model_executor.models.yue2.runtime import Yue2SchedulerBase
from vllm_omni.request import OmniRequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def model(mocker):
    """Run real state/sampling control flow with CPU staging and fixed draws."""
    model = object.__new__(y.Yue2Backbone)
    torch.nn.Module.__init__(model)
    model._states = {}
    model._legacy_draws = {}
    model._step_rows = []
    model._step_discard = None
    model._decode_t0 = {}
    model._synthesis = mocker.Mock()
    mocker.patch.object(model, "_finish_request_safely")
    mocker.patch.object(model, "_sampler_graph", return_value=None)
    # CPU copies complete synchronously; this replaces only CUDA completion.
    event = mocker.Mock(spec=torch.Event)
    mocker.patch.object(y.torch, "Event", return_value=event)
    mocker.patch.object(y, "sample_rows", return_value=(torch.tensor([y.CODEC_OFFSET + 7]), torch.tensor([False])))
    constants = y._RowConstants("r", "semantic", 1.0, 0.9, 100, 1.1, 2, 1, 3, 17, False)
    model._states["r"] = y._RequestState("r", constants, prompt_len=3, prefix_ids=[1, 2, 3])
    return model


def _sample_with_runner_history(model, logits, *, consume=True):
    rows = model._step_rows
    tokens = [
        model._states[rid].prefix_ids
        + model._states[rid].history[: max(0, comp + span - model._states[rid].prompt_len)]
        for rid, comp, span in rows
    ]
    lengths = torch.tensor([len(row) for row in tokens], dtype=torch.long)
    width = max((len(row) for row in tokens), default=0)
    history = torch.tensor([row + [0] * (width - len(row)) for row in tokens], dtype=torch.long).reshape(
        len(rows), width
    )
    slots = torch.arange(len(rows))
    sampled = model.sample(logits, None, device_history=(history, slots, lengths, torch.zeros_like(slots)))
    if consume:
        model.commit_legacy_draws(
            model.take_legacy_draws(),
            SimpleNamespace(req_ids=[rid for rid, _, _ in rows], sampled_token_ids=sampled.sampled_token_ids.tolist()),
        )
    return sampled


@pytest.mark.parametrize("phase,end", [("abc", y.ABC_END), ("semantic", y.MUSIC_END)])
def test_skip_synthesis_finishes_without_acoustic_handoff(model, phase, end):
    state = model._states["r"]
    state.constants.phase = phase
    state.constants.skip_synthesis = True
    model._step_rows = [("r", 0, 3)]
    y.sample_rows.return_value = (torch.tensor([end]), torch.tensor([False]))
    output = _sample_with_runner_history(model, torch.zeros(1, y.VOCAB_SIZE), consume=False)
    tokens = output.sampled_token_ids[0].tolist()
    assert tokens == [end] and not state.history
    assert not model.take_legacy_draws()
    model._finish_request_safely.assert_not_called()
    y.torch.Event.assert_not_called()

    params = SamplingParams(
        max_tokens=8,
        stop_token_ids=[y.ABC_END] if phase == "abc" else list(y.STOP_TOKEN_IDS),
        extra_args={y.KEY_PHASE: phase, y.KEY_PREFIX_IDS: state.prefix_ids, y.KEY_SKIP_SYNTHESIS: True},
    )
    request = OmniRequest("r", state.prefix_ids, params, None)
    scheduler = object.__new__(Yue2SchedulerBase)
    scheduler.max_model_len = 64
    assert scheduler._update_request_with_output(request, tokens) == ([end], True)
    assert request.status == RequestStatus.FINISHED_STOPPED
    assert getattr(request, "yue2_acoustic_phase", None) is None


@pytest.mark.parametrize(
    "phase,boundary,expected",
    [("abc", y.ABC_END, y.MUSIC_START), ("semantic", y.MUSIC_END, y.MUSIC_END)],
)
def test_lookahead_uses_device_phase_boundary(model, phase, boundary, expected):
    state = model._states["r"]
    state.scheduler_managed = True
    state.constants.phase = phase
    previous = 42 if phase == "abc" else y.CODEC_OFFSET
    history = torch.tensor([[1, 2, 3, previous, boundary, 0]])
    slots = torch.tensor([0])
    logits = torch.zeros(1, y.VOCAB_SIZE)

    def sample(position):
        model._step_rows = [("r", position, 1)]
        device_history = (history, slots, torch.tensor([position + 1]), history[:, position])
        return model.sample(logits, None, device_history=device_history).sampled_token_ids[:, 0]

    token = sample(4)
    assert token.tolist() == [expected]
    if phase == "abc":
        history[:, 5] = token
        state.constants.phase = "semantic"
        state.prompt_len = 6
        assert sample(5).tolist() == [y.CODEC_OFFSET + 7]
        assert y.sample_rows.call_args.kwargs["window_cols"].tolist() == [[y.PHASE_VOCAB["semantic"].num_cols] * 2]
    assert not model.take_legacy_draws()
    y.torch.Event.assert_not_called()


def test_pending_draw_is_discarded_after_chunked_recompute(model) -> None:
    """A preempted in-flight draw never advances history or the frame limit."""
    logits = torch.zeros((1, y.VOCAB_SIZE))
    model._step_rows = [("r", 0, 3)]
    _sample_with_runner_history(model, logits)
    state = model._states["r"]
    # Other requests run while r waits for KV space. Resolving the host copy
    # may resolve a tentative token, but the resumed row must roll it back.
    model._step_rows = []
    _sample_with_runner_history(model, logits[:0])
    # A partial recompute must neither accept the pending draw nor draw again.
    model._step_rows = [("r", 0, 2)]
    model._step_discard = [True]
    _sample_with_runner_history(model, logits)
    # Completing recompute has retained zero outputs: discard the old draw.
    model._step_rows = [("r", 2, 1)]
    model._step_discard = [False]
    _sample_with_runner_history(model, logits)
    assert state.history == [y.CODEC_OFFSET + 7]
    # Only this new draw is retained in the next decode input.
    model._step_rows = [("r", 3, 1)]
    _sample_with_runner_history(model, logits)
    assert state.history == [y.CODEC_OFFSET + 7] * 2
    assert not state.finish_ready and not state.truncated


@pytest.mark.parametrize("token", [y.MUSIC_END, y.CODEC_OFFSET + 7])
def test_discarded_terminal_draw_does_not_start_synthesis(model, mocker, token: int) -> None:
    """Dropped EOS/frame-limit draws cannot prematurely finish a song."""
    state = model._states["r"]
    state.history = [y.CODEC_OFFSET + 2] * 2
    mocker.patch.object(y, "sample_rows", return_value=(torch.tensor([token]), torch.tensor([False])))
    logits = torch.zeros((1, y.VOCAB_SIZE))
    model._step_rows = [("r", 4, 1)]
    _sample_with_runner_history(model, logits)
    model._step_rows = []
    _sample_with_runner_history(model, logits[:0])
    model._step_rows = [("r", 0, 5)]
    replayed = _sample_with_runner_history(model, logits, consume=False)
    assert state.history == [y.CODEC_OFFSET + 2] * 2
    assert not state.finish_ready and not state.truncated and not state.end_drawn
    assert not state.finished
    model._finish_request_safely.assert_not_called()

    # Only the resumed worker output may commit the terminal draw.
    model.commit_legacy_draws(
        model.take_legacy_draws(),
        SimpleNamespace(req_ids=["r"], sampled_token_ids=replayed.sampled_token_ids.tolist()),
    )
    assert state.finish_ready
    assert state.end_drawn is (token == y.MUSIC_END)
    assert state.truncated is (token != y.MUSIC_END)


def test_recompute_clears_terminal_state(model):
    state = model._states["r"]
    state.history = [y.CODEC_OFFSET + 2] * 2
    state.end_drawn = state.finished = state.finish_ready = True
    state.end_len = 6
    model._reconcile_history(state, 2)
    assert not state.finished and not state.finish_ready and not state.truncated and not state.end_drawn
    assert state.end_len is None


def test_accepted_draw_still_reaches_frame_limit(model) -> None:
    """Confirmed codec frames retain the existing delayed finish behavior."""
    logits = torch.zeros((1, y.VOCAB_SIZE))
    for comp, span in ((0, 3), (3, 1), (4, 1)):
        model._step_rows = [("r", comp, span)]
        _sample_with_runner_history(model, logits)
    state = model._states["r"]
    assert len(state.history) == 3
    model._reconcile_history(state, 3)
    assert len(state.history) == 3
    assert state.finish_ready and state.truncated


@pytest.mark.parametrize("frames", [200, 250, 9000])
def test_adapter_does_not_reserve_hold_tokens(frames: int) -> None:
    prompt = {
        "prompt_token_ids": [1, 2],
        "additional_information": {
            "yue2_song_sampling": phase_params([1, 2], "semantic", 42, frames).extra_args,
        },
    }
    adapter = object.__new__(Yue2Adapter)
    request = OpenAICreateSpeechRequest(model="m-a-p/YuE2-3B", input="lyrics", max_new_tokens=frames)
    params = adapter.apply_sampling_overrides([SamplingParams()], request, prompt)[0]
    assert params.max_tokens == frames + 2

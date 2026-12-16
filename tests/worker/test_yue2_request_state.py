# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""YuE2's worker-side sampler follows retained engine outputs on recompute."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams

from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
from vllm_omni.entrypoints.openai.tts_adapters.yue2 import Yue2Adapter
from vllm_omni.model_executor.models.yue2 import yue2 as y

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


def test_mixed_discard_and_live_rows_scatter_only_live_token(model, mocker):
    """A batch mixing a discarded prefill row with a live decode row must
    scatter only the live row's token.

    Regression: the plans tuple changed,
    but the non-contiguous scatter path still unpacked six elements.
    """
    model._states["s"] = y._RequestState("s", model._states["r"].constants, prompt_len=3, prefix_ids=[1, 2, 3])
    model._step_rows = [("r", 0, 2), ("s", 3, 1)]
    model._step_discard = [True, False]
    mocker.patch.object(
        y,
        "sample_rows",
        return_value=(torch.tensor([y.CODEC_OFFSET + 7]), torch.tensor([False])),
    )
    out = _sample_with_runner_history(model, torch.zeros((2, y.VOCAB_SIZE)))
    assert out.sampled_token_ids.tolist() == [[0], [y.CODEC_OFFSET + 7]]


@pytest.mark.parametrize("window", [-1, 0, 2])
def test_runner_managed_sampler_returns_device_token_without_pending_copy(model, window):
    model._states["r"].scheduler_managed = True
    model._step_rows = [("r", 3, 1)]
    model._states["r"].constants.penalty_window = window
    history = torch.tensor([[1, 2, 3, y.CODEC_OFFSET + 2, 0]])
    result = model.sample(
        torch.zeros((1, y.VOCAB_SIZE)),
        None,
        device_history=(history, torch.tensor([0]), torch.tensor([4]), torch.tensor([y.CODEC_OFFSET + 2])),
    )
    assert result.sampled_token_ids.tolist() == [[y.CODEC_OFFSET + 7]]
    vocab = y.PHASE_VOCAB["semantic"]
    width = window if window > 0 else history.shape[1]
    expected = [vocab.num_cols] * width
    if window >= 0:
        expected[-1] = vocab.col(y.CODEC_OFFSET + 2)
    assert y.sample_rows.call_args.kwargs["window_cols"].tolist() == [expected]
    assert not model._states["r"].history and not model._legacy_draws
    y.torch.Event.assert_not_called()


def test_runner_managed_sampler_uses_device_eos_for_lookahead(model):
    model._states["r"].scheduler_managed = True
    model._step_rows = [("r", 3, 1)]
    history = torch.tensor([[1, 2, 3, y.MUSIC_END]])
    result = model.sample(
        torch.zeros((1, y.VOCAB_SIZE)),
        None,
        device_history=(history, torch.tensor([0]), torch.tensor([4]), history[:, -1]),
    )
    assert result.sampled_token_ids.tolist() == [[y.MUSIC_END]]
    assert not model._legacy_draws


@pytest.mark.parametrize("phase,end", [("abc", y.ABC_END), ("semantic", y.MUSIC_END)])
def test_skip_synthesis_returns_terminal_token_without_host_history(model, phase, end):
    state = model._states["r"]
    state.constants.phase = phase
    state.constants.skip_synthesis = True
    model._step_rows = [("r", 0, 3)]
    y.sample_rows.return_value = (torch.tensor([end]), torch.tensor([False]))
    output = _sample_with_runner_history(model, torch.zeros(1, y.VOCAB_SIZE), consume=False)
    assert output.sampled_token_ids.tolist() == [[end]]
    assert not model.take_legacy_draws()
    model._finish_request_safely.assert_not_called()
    y.torch.Event.assert_not_called()


def test_abc_lookahead_hands_off_music_start_to_semantic_sampler(model):
    state = model._states["r"]
    state.scheduler_managed = True
    state.constants.phase = "abc"
    model._step_rows = [("r", 4, 1)]
    history = torch.tensor([[1, 2, 3, 42, y.ABC_END, 0]])
    slots = torch.tensor([0])
    logits = torch.zeros(1, y.VOCAB_SIZE)
    bridge = model.sample(logits, None, device_history=(history, slots, torch.tensor([5]), history[:, 4]))
    assert bridge.sampled_token_ids.tolist() == [[y.MUSIC_START]]
    history[:, 5] = bridge.sampled_token_ids[:, 0]
    state.constants.phase = "semantic"
    state.prompt_len = 6
    model._step_rows = [("r", 5, 1)]
    semantic = model.sample(logits, None, device_history=(history, slots, torch.tensor([6]), history[:, 5]))
    assert semantic.sampled_token_ids.tolist() == [[y.CODEC_OFFSET + 7]]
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
    from vllm_omni.model_executor.models.yue2.request import phase_params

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


def test_sampler_copies_each_groups_graph_output_before_replay(model, mocker):
    constants = replace(model._states["r"].constants, request_id="managed")
    model._states["managed"] = y._RequestState(
        "managed", constants, prompt_len=3, prefix_ids=[1, 2, 3], scheduler_managed=True
    )
    model._step_rows = [("r", 0, 3), ("managed", 0, 3)]
    ids = torch.empty(1, dtype=torch.long)
    draws = iter((y.CODEC_OFFSET + 1, y.CODEC_OFFSET + 2))

    def replay(*args):
        ids.fill_(next(draws))
        return ids, torch.zeros(1, dtype=torch.bool)

    model._sampler_graph.return_value = replay
    output = _sample_with_runner_history(model, torch.zeros((2, y.VOCAB_SIZE)))
    assert output.sampled_token_ids.tolist() == [[y.CODEC_OFFSET + 1], [y.CODEC_OFFSET + 2]]
    assert model._states["r"].history == [y.CODEC_OFFSET + 1]

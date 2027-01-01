# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Local E/PD handoff: no speculative state advance or stale reuse."""

from concurrent.futures import Future
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import numpy as np
import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.epd import EncoderLookahead
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    EncoderRequestError,
    MiniCPMO45Stage0DuplexRuntime,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(params=[MiniCPMO45Stage0DuplexRuntime, MiniCPMO55Stage0DuplexRuntime], ids=["4.5", "5.5"])
def pipeline(request, monkeypatch):
    runtime_cls = request.param
    helper = runtime_cls.__new__(runtime_cls)
    helper._early_vision_frames_lock = Lock()
    helper._early_vision_frames = {}
    helper._reuse_running_vision = True
    helper.sessions = {}
    helper.prefetch_vision_cpu = MagicMock()
    helper.stage_model = MagicMock()
    helper.stage_model._minicpmo45_duplex_request_session_map.return_value = {"r1": "a", "r2": "b"}
    helper._decode_audio_payload = lambda p: np.array(p["audio"], dtype=np.float32)
    helper._streaming_chunk_size = lambda p: 3
    helper._streaming_audio_feature = MagicMock()
    helper._stage_audio_embeddings_batch = MagicMock(side_effect=lambda batch: [MagicMock() for _ in batch])
    helper._encode_processed_vision_batch = MagicMock(side_effect=lambda frames: [[MagicMock()] for _ in frames])
    monkeypatch.setattr(torch, "Stream", MagicMock())
    monkeypatch.setattr(torch.accelerator, "current_stream", MagicMock())
    helper.lookahead = EncoderLookahead(helper, limit=2)
    return helper.lookahead


def _input(pipeline, session="a", frames=()):
    state = SimpleNamespace(
        session_id=session,
        encoder_error=None,
        audio_encoder_chunk_idx=2,
        streaming_processor=object(),
        prepared_append_identity=(5, 2),
        attempted_append_identity=(5, 2),
        audio_buffer=np.array([1], dtype=np.float32),
    )
    pipeline.runtime.sessions[session] = state
    if frames:
        future: Future[list[str]] = Future()
        future.set_result(list(frames))
        pipeline.runtime._early_vision_frames[session, 5, 3] = (tuple(frames), future, Event())
    payload = {"audio": [2, 3], "video_frames": list(frames)}
    duplex = dict(session_id=session, data_plane=True, epoch=5, seq=3, payload=payload, perf_chunk=[5, 3])
    return {"duplex": duplex}


def test_lookahead_batches_and_joins_once(pipeline):
    helper = pipeline.runtime
    a, b = _input(pipeline, frames=["x", "y"]), _input(pipeline, "b")
    pipeline.select([("r1", a), ("r1", a), ("r2", b)])
    assert not helper._streaming_audio_feature.called
    pipeline.launch()
    helper._encode_processed_vision_batch.assert_called_once_with(["x", "y"])
    assert len(helper._stage_audio_embeddings_batch.call_args.args[0]) == 2
    assert not helper._early_vision_frames
    pipeline.select([("r1", a), ("r2", b)])
    assert not pipeline.selected
    unit = pipeline.pending["a"]
    kw = helper.frame_kwargs(a["duplex"], a["duplex"]["payload"])
    assert kw["encoded_frames"] is unit.vision
    first_audio = pipeline.consume(unit.state, (5, 3), np.array([2, 3]), encoded_frames=kw["encoded_frames"])
    assert first_audio == (3, unit.audio)
    owner = torch.accelerator.current_stream.return_value
    owner.wait_event.assert_called_once_with(unit.ready)
    unit.audio.record_stream.assert_called_once_with(owner)
    unit.vision[1][0].record_stream.assert_called_once_with(owner)
    assert unit.work.spans
    helper.release_encoder_state("b")
    assert not pipeline.pending


@pytest.mark.parametrize("consume_current", [True, False])
def test_lookahead_refills_only_slots_freed_by_current_prefill(pipeline, consume_current):
    pipeline.limit = 1
    first = _input(pipeline)
    following = _input(pipeline, "b", frames=["next"])
    pipeline.select([("r1", first)])
    pipeline.launch()
    current = pipeline.pending["a"]

    pipeline.select([("r2", following)])
    if consume_current:
        pipeline.consume(current.state, (5, 3), current.waveform)
    pipeline.launch()

    if consume_current:
        assert set(pipeline.pending) == {"b"}
        assert pipeline.runtime._streaming_audio_feature.call_count == 2
        assert pipeline.vision(following["duplex"]) is not None
    else:
        assert pipeline.pending == {"a": current}
        assert pipeline.runtime._streaming_audio_feature.call_count == 1
        assert ("b", 5, 3) in pipeline.runtime._early_vision_frames


def test_partial_refill_keeps_the_next_camera_job_for_later(pipeline):
    helper = pipeline.runtime
    owners = helper.stage_model._minicpmo45_duplex_request_session_map()
    owners["r3"] = "c"
    pipeline.select([("r1", _input(pipeline))])
    pipeline.launch()

    b = _input(pipeline, "b", frames=["first"])
    c = _input(pipeline, "c", frames=["second"])
    pipeline.select([("r2", b), ("r3", c)])
    pipeline.launch()
    assert set(pipeline.pending) == {"a", "b"}
    assert ("c", 5, 3) in helper._early_vision_frames
    assert helper._streaming_audio_feature.call_count == 2

    unit = pipeline.pending["a"]
    pipeline.select([("r3", c)])
    pipeline.consume(unit.state, unit.identity, unit.waveform)
    pipeline.launch()
    assert set(pipeline.pending) == {"b", "c"}
    assert not helper._early_vision_frames
    assert helper._streaming_audio_feature.call_count == 3


@pytest.mark.parametrize("cause", ["epoch", "seq", "pcm", "frames"])
def test_mismatch_never_replays_advanced_audio(pipeline, cause):
    buf = _input(pipeline, frames=["x"])
    pipeline.select([("r1", buf)])
    pipeline.launch()
    state = pipeline.runtime.sessions["a"]
    if cause == "frames":
        buf["duplex"]["payload"]["video_frames"] = ["z"]
    encoded_frames = pipeline.vision(buf["duplex"])
    identity = (6 if cause == "epoch" else 5, 4 if cause == "seq" else 3)
    first_audio = pipeline.consume(
        state,
        identity,
        np.array([2, 8 if cause == "pcm" else 3]),
        encoded_frames=encoded_frames,
    )
    assert state.encoder_error and first_audio is None and not pipeline.pending


@pytest.mark.parametrize("cause", ["first", "interrupt", "partial", "wrong_owner", "gap", "jpeg", "vision"])
def test_unsafe_inputs_stay_on_scheduled_path(pipeline, cause):
    buf = _input(pipeline, frames=["x"])
    helper = pipeline.runtime
    discarded = Event()
    if cause == "first":
        helper.sessions["a"].audio_encoder_chunk_idx = 0
    elif cause == "interrupt":
        buf["duplex"]["payload"]["duplex_interruption"] = True
    elif cause == "partial":
        buf["duplex"]["payload"]["audio"] = [2]
    elif cause == "gap":
        buf["duplex"]["seq"] = 7
    elif cause == "jpeg":
        helper._early_vision_frames["a", 5, 3] = (("x",), Future(), discarded)
    elif cause == "vision":
        helper._encode_processed_vision_batch.side_effect = lambda _: None
    pipeline.select([("r2" if cause == "wrong_owner" else "r1", buf)])
    pipeline.launch()
    assert not pipeline.pending and not helper._streaming_audio_feature.called
    if cause == "jpeg":
        assert ("a", 5, 3) in helper._early_vision_frames and not discarded.is_set()


def test_reused_session_does_not_get_previous_embeddings(pipeline):
    buf = _input(pipeline, frames=["x"])
    pipeline.select([("r1", buf)])
    pipeline.launch()
    _input(pipeline, frames=["x"])
    assert pipeline.vision(buf["duplex"]) is None
    state = pipeline.runtime.sessions["a"]
    first_audio = pipeline.consume(state, (5, 3), np.array([2, 3]))
    assert first_audio is None and not state.encoder_error


def test_refresh_evicted_frames_before_forward(pipeline):
    buf = _input(pipeline, frames=["x"])
    helper = pipeline.runtime
    key = ("a", 5, 3)
    evicted = helper._early_vision_frames.pop(key)
    helper.prefetch_vision_cpu.side_effect = lambda _: helper._early_vision_frames.update({key: evicted})
    pipeline.select([("r1", buf), ("r1", buf)])
    helper.prefetch_vision_cpu.assert_called_once_with(buf)
    pipeline.launch()
    assert pipeline.vision(buf["duplex"]) is not None


def test_slow_camera_does_not_advance_audio_or_evict_future(pipeline):
    buf = _input(pipeline, frames=["x"])
    helper = pipeline.runtime
    future: Future[list[str]] = Future()
    future.set_running_or_notify_cancel()
    helper._early_vision_frames["a", 5, 3] = (("x",), future, Event())
    pipeline.select([("r1", buf)])
    pipeline.launch()
    assert not pipeline.pending and not helper._streaming_audio_feature.called
    assert ("a", 5, 3) in helper._early_vision_frames
    future.set_result(["x"])
    reused = helper._take_early_vision_frames(("a", 5, 3), ("x",))
    assert reused is future and reused.result() == ["x"]


def test_audio_encoder_error_is_scoped_to_session(pipeline):
    buf = _input(pipeline)
    helper = pipeline.runtime
    helper._stage_audio_embeddings_batch.side_effect = EncoderRequestError("audio failure")
    pipeline.select([("r1", buf)])
    pipeline.launch()
    assert not pipeline.pending
    assert helper.sessions["a"].encoder_error == "audio failure"


def test_dispatch_selected_batch_after_logits(pipeline):
    model = MiniCPMO45OmniForConditionalGeneration.__new__(MiniCPMO45OmniForConditionalGeneration)
    torch.nn.Module.__init__(model)
    events = MagicMock()
    model.model = events.thinker
    model._minicpmo45_duplex_data_plane_helper = pipeline.runtime
    pipeline.launch = events.launch
    hidden = torch.ones(1)
    assert model.compute_logits(hidden) is events.thinker.compute_logits.return_value
    assert events.mock_calls == [call.thinker.compute_logits(hidden)]
    events.reset_mock()
    pipeline.select([("r1", _input(pipeline))])
    assert model.compute_logits(hidden) is events.thinker.compute_logits.return_value
    assert events.mock_calls == [call.thinker.compute_logits(hidden), call.launch()]

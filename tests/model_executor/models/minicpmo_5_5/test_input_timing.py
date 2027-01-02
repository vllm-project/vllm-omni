# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the same deferred readout with deterministic device timestamps."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_omni.model_executor.models.minicpmo_5_5.duplex.timing import InputTiming, timed_encoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class Event:
    def __init__(self, value):
        self.value = value
        self.ready = False

    def record(self):
        pass

    def query(self):
        return self.ready

    def synchronize(self):
        self.ready = True

    def elapsed_time(self, other):
        assert self.ready and other.ready
        return other.value - self.value


def setup_step(times, flags=(True,), capacity=128):
    events = [Event(t) for t in times]
    timer = InputTiming(Mock(side_effect=events), capacity)
    ids = list("ab"[: len(flags)])
    batch = SimpleNamespace(
        num_reqs=len(ids),
        req_ids=ids,
        idx_mapping_np=list(reversed(range(len(ids)))),
        is_prefilling_np=flags,
        num_scheduled_tokens=[1] * len(ids),
    )
    buffers = [dict(req_id=i, duplex=dict(session_id=i, epoch=2, seq=7, perf_chunk=[2, -1])) for i in reversed(ids)]
    state = SimpleNamespace(intermediate_buffer=SimpleNamespace(buffers=buffers))
    sessions = {i: SimpleNamespace(prepared_append_identity=(2, 7)) for i in ids}
    model = SimpleNamespace(
        _minicpmo45_duplex_data_plane_helper=SimpleNamespace(sessions=sessions), duplex_input_timing=timer
    )
    timer.begin(batch, state)
    return timer, events, batch, state, model


@pytest.fixture
def records(monkeypatch):
    rows = []

    def capture(message, payload):
        if message == "DuplexInputTiming %s":
            rows.append(json.loads(payload))

    monkeypatch.setattr("vllm_omni.model_executor.models.minicpmo_5_5.duplex.timing.logger.info", capture)
    return rows


@pytest.mark.parametrize(("vision", "overlap", "total"), [(5, 5, 17), (10, 0, 22), (12, 0, 22)])
def test_parallel_encoders_share_one_timeline(records, vision, overlap, total):
    timer, events, batch, state, model = setup_step([0, 10, vision, vision + 10, 25, 27], (True, False))
    for phase in ("audio", "vision"):
        assert timed_encoder(phase, lambda self: 42)(model) == 42
    timer.finish(timer.mark(), model)
    # Slot reassignment while the GPU is still working must not move the sample.
    state.intermediate_buffer.buffers.clear()
    model._minicpmo45_duplex_data_plane_helper.sessions.clear()
    for e in events:
        e.ready = True
    events[3].ready = False
    timer.poll()
    assert not records and not events[3].ready
    timer.close()
    assert len(records) == 1
    assert [m["session_id"] for m in records[0]["members"]] == ["a", "b"]
    assert records[0]["members"][0]["perf_chunk"] == [2, -1]
    assert records[0]["ms"] == dict(
        audio=10, vision=10, encoder_overlap=overlap, mixed=2, prefill=None, decode=None, measured_union=total
    )


@pytest.mark.parametrize("phase", ["prefill", "decode"])
def test_one_token_phase_from_scheduler_not_token_count(records, phase):
    timer, events, _, _, model = setup_step([0, 0, 1, 4], (phase == "prefill",))
    timer.stop("audio", timer.mark())
    timer.finish(timer.mark(), model)
    timer.close()
    timer.close()
    assert len(records) == 1
    ms = records[0]["ms"]
    assert ms["audio"] == 0 and ms["vision"] is None and ms["encoder_overlap"] is None
    assert ms[phase] == ms["measured_union"] == 3


def test_stale_append_does_not_poison_other_session(records):
    timer, _, _, _, model = setup_step([0, 1], (False, False))
    model._minicpmo45_duplex_data_plane_helper.sessions["a"].prepared_append_identity = (3, 7)
    timer.finish(timer.mark(), model)
    timer.close()
    a, b = records[0]["members"]
    assert a["chunk_seq"] is None and a["perf_chunk"] is None
    assert (b["epoch"], b["chunk_seq"]) == (2, 7)
    assert timer.counts["unmatched_rows"] == 1


def test_overflow_and_aborted_step(records):
    timer, events, batch, state, model = setup_step([1, 3, 4, 7, 9], capacity=1)
    timer.mark()
    timer.begin(batch, state)
    timer.finish(timer.mark(), model)
    timer.begin(batch, state)
    assert timer.mark() is None
    for event in events:
        event.ready = True
    timer.begin(batch, state)
    timer.finish(timer.mark(), model)
    timer.close()
    assert [r["step"] for r in records] == [2, 4]
    assert timer.counts == dict(offered=4, incomplete=1, overflow=1, reported=2)


def test_invalid_clock_and_device_failure_do_not_stop_next_step(records):
    timer, _, batch, state, model = setup_step([3, 1, 10, 14])
    timer.finish(timer.mark(), model)
    timer.begin(batch, state)
    timer.finish(timer.mark(), model)
    timer.begin(batch, state)
    # Device event creation fails. The encoder must still run exactly once.
    fn = Mock(return_value=42)
    assert timed_encoder("audio", fn)(model) == 42
    fn.assert_called_once_with(model)
    timer.close()
    assert [r["step"] for r in records] == [2]
    assert timer.counts == dict(offered=3, incomplete=1, failed=1, reported=1)


def test_disabled_and_model_exception():
    fn = Mock(side_effect=ValueError("encoder"))
    with pytest.raises(ValueError, match="encoder"):
        timed_encoder("audio", fn)(SimpleNamespace())
    fn.assert_called_once()


@pytest.mark.parametrize(
    ("mode", "enabled", "active"), [("turn", True, False), ("duplex", False, False), ("duplex", True, True)]
)
def test_config_and_encoder_calls(monkeypatch, records, mode, enabled, active):
    import torch

    from vllm_omni.model_executor.models.minicpmo_5_5 import thinker

    inner = object.__new__(thinker.DuplexThinker)
    torch.nn.Module.__init__(inner)
    inner.weight = torch.nn.Parameter(torch.zeros(1))
    inner.make_empty_intermediate_tensors = Mock()
    monkeypatch.setattr(thinker, "DuplexThinker", Mock(return_value=inner))
    monkeypatch.setattr(thinker, "MiniCPMO55Stage0DuplexRuntime", Mock())
    monkeypatch.setattr(thinker, "UnitSampler", Mock())
    monkeypatch.setattr(thinker, "SlotDecoder", Mock())
    mc = SimpleNamespace(session_mode=mode, hf_config=None, multimodal_config=None, enforce_eager=True, model="unused")
    config = SimpleNamespace(
        model_config=mc,
        parallel_config=SimpleNamespace(world_size=1),
        quant_config=None,
        compilation_config=SimpleNamespace(cudagraph_mode=None),
        additional_config={"minicpmo_duplex_input_timing": enabled},
    )
    model = thinker.MiniCPMO55OmniForConditionalGeneration(vllm_config=config)
    assert hasattr(model, "duplex_input_timing") == active
    assert hasattr(inner, "duplex_input_timing") == active
    if not active:
        return
    timer = model.duplex_input_timing
    assert timer is inner.duplex_input_timing
    _, events, batch, state, owner = setup_step([0, 2, 1, 4, 5, 7])
    timer.event_factory = Mock(side_effect=events)
    timer.begin(batch, state)
    inner.apm = None
    assert inner.get_audio_embedding_streaming({}) == []
    monkeypatch.setattr(thinker.MiniCPMO5_5, "get_vision_hidden_states", Mock(return_value=123))
    assert inner.get_vision_hidden_states({"pixel_values": []}) == 123
    timer.finish(timer.mark(), owner)
    timer.close()
    assert records[0]["ms"]["measured_union"] == 6
    assert records[0]["ms"]["encoder_overlap"] == 1


def test_slot_reassigned_before_snapshot(records):
    timer, events, batch, state, model = setup_step([1, 2])
    state.intermediate_buffer.buffers[0]["req_id"] = "replacement"
    timer.begin(batch, state)
    timer.finish(timer.mark(), model)
    timer.close()
    assert records[0]["members"][0]["session_id"] is None
    assert timer.counts["unmatched_rows"] == 1


def test_broken_sink_does_not_lose_following_sample(monkeypatch):
    timer, events, batch, state, model = setup_step([0, 2, 3, 4])
    sink = Mock(side_effect=[OSError("unavailable"), None, None])
    monkeypatch.setattr("vllm_omni.model_executor.models.minicpmo_5_5.duplex.timing.logger.info", sink)
    for event in events:
        event.ready = True
    timer.finish(timer.mark(), model)
    timer.begin(batch, state)
    timer.finish(timer.mark(), model)
    timer.close()
    assert timer.counts == dict(offered=2, failed=1, reported=1)
    assert not timer.pending


@pytest.mark.parametrize("prefix", ["_warmup_", "_v2_mixed_warmup_"])
def test_startup_steps_are_not_client_inputs(prefix, records):
    timer, events, batch, state, model = setup_step([0, 1])
    timer.finish(timer.mark(), model)
    batch.req_ids = [prefix + "0"]
    timer.begin(batch, state)
    assert timer.mark() is None
    timer.close()
    assert len(records) == 1
    assert timer.counts == dict(offered=1, reported=1)

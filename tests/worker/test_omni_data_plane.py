# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Lifecycle contracts for OmniRunnerDataPlane/NativeOutputWorker."""

import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Queue
from types import SimpleNamespace
from typing import Any

import msgspec
import pytest
import torch
from vllm import SamplingParams

from vllm_omni.core.sched.output import OmniChunkRecvHandle
from vllm_omni.distributed.omni_connectors.connectors import mooncake_transfer_engine_connector as mooncake
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.engine.serialization import serialize_additional_information
from vllm_omni.outputs import OmniConnectorOutput, OmniModelRunnerOutput
from vllm_omni.worker.delivery import DeliveryCancelledError, DeliveryState, OmniDeliveryManager
from vllm_omni.worker.native_output_worker import NativeOutputWorker
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _complete(plane, payloads, token=21, req="internal"):
    return plane.complete_outputs(
        req_ids=[req], inter_stage_outputs=payloads, sampled_token_ids=[[token]] * len(payloads)
    )


def _new_request(req_id="internal", external_req_id="external"):
    return SimpleNamespace(
        req_id=req_id,
        external_req_id=external_req_id,
        prompt_token_ids=[10, 11],
        num_computed_tokens=2,
        resumable=True,
        additional_information=SimpleNamespace(entries={}),
        sampling_params=SimpleNamespace(stop_token_ids=[2150]),
    )


def _bare_plane(*, delivery_timeout_s=1.0, shutdown_timeout_s=1.0):
    plane = object.__new__(OmniRunnerDataPlane)
    plane.__dict__.update(
        _native_requests={},
        _native_output_lock=threading.RLock(),
        _native_send_lock=threading.Lock(),
        _native_state_lock=threading.Lock(),
        _native_failed_send_req_ids=set(),
        _native_output_error=None,
        _native_output_error_lock=threading.Lock(),
        _native_output_closed=False,
        _native_outputs_in_flight=defaultdict(int),
        _native_terminal_pending=set(),
        _local_stage_payload_cache={},
        _native_resumable=False,
        _uncommitted_payloads={},
        _paused_chunk_receivers=set(),
        _chunk_receiver_handles={},
        _pending_streaming_prefills={},
        _deferred_shm_releases=set(),
        _async_chunk=True,
        _can_send=True,
        _pending_full_payload_send={},
        _put_req_chunk=defaultdict(int),
        _ramp_chunk_count=defaultdict(int),
        _delivery_manager=OmniDeliveryManager(
            delivery_timeout_s=delivery_timeout_s, shutdown_timeout_s=shutdown_timeout_s
        ),
    )
    return plane


def _make_plane(replace_send):
    p = _bare_plane()
    p.record = SimpleNamespace(batches=[], cleaned=[])
    if replace_send:
        p.send_chunks = lambda entries, **_kw: p.record.batches.append(entries) or len(entries)
    p.get_omni_connector_output, p.cleanup_finished_request = (lambda: None), p.record.cleaned.append
    return p


@pytest.fixture
def raw_plane():  # keeps the real connector send path
    p = _make_plane(replace_send=False)
    yield p
    if getattr(p, "_native_output_worker", None) is not None:
        p._stop_output_worker()


@pytest.fixture
def plane():
    p = _make_plane(replace_send=True)
    yield p
    if getattr(p, "_native_output_worker", None) is not None:
        p._stop_output_worker()


@pytest.mark.parametrize("skip", [True, False])
def test_skip_flag_is_control_only(raw_plane, skip):
    raw_plane._model_mode = "ar"
    payload = {"meta": {"skip_generation": skip}}
    assert not raw_plane._payload_is_consumable(payload)
    assert raw_plane._extract_scheduling_metadata_update(payload) is None
    payload["meta"]["finished"] = torch.tensor(True)
    assert not raw_plane._payload_is_consumable(payload)
    update = raw_plane._extract_scheduling_metadata_update(payload)
    assert update.input_terminal and update.skip_generation is skip


@pytest.mark.parametrize("can_send, connected", [(True, True), (False, True), (True, False)])
def test_terminal_skip_relays_without_a_model_slot(monkeypatch, can_send, connected):
    marker = {"meta": {"finished": torch.tensor(True), "skip_generation": True}}
    packets = []
    sent = []

    def broadcast(packet, src):
        if packet is not None:
            packets.append(packet)
        return packets[0]

    for rank in (0, 1):
        plane = _bare_plane()
        plane.init_omni_connectors(SimpleNamespace(stage_id=1, async_chunk=True), SimpleNamespace(), synchronous=True)
        plane._omni_connector = object() if connected else None
        plane._can_send = can_send
        group = SimpleNamespace(world_size=2, rank_in_group=rank, broadcast_object=broadcast)
        monkeypatch.setattr(plane, "_get_local_tp_group", lambda group=group: group)
        plane._request_ids_mapping["internal"] = "external"
        plane._chunk_receiver_handles["internal"] = OmniChunkRecvHandle("internal", "external")
        if rank == 0:
            plane._local_stage_payload_cache["internal"] = {**marker, "ids": {"output": [42]}}
            plane._chunk_finished_req_ids.add("internal")
            plane._local_request_metadata["internal"] = plane._extract_scheduling_metadata_update(marker)

        def enqueue(request, payload, **kwargs):
            sent.append((plane._resolve_external_req_id(request, request.req_id), payload))
            return True, None

        monkeypatch.setattr(plane, "_enqueue_chunk_payload", enqueue)
        update = plane.get_omni_connector_output().request_metadata["internal"]
        assert update.input_terminal and update.skip_generation
        assert plane.get_local_stage_payload("internal") is not None
        assert plane.request_terminal({"internal"}) == int(can_send and connected and rank == 0)
        assert "internal" not in plane._local_stage_payload_cache
        assert "internal" not in plane._chunk_receiver_handles
        assert "internal" not in plane._request_ids_mapping
        assert plane.request_terminal({"internal"}) == 0
    assert sent == ([("external", marker)] if can_send and connected else [])


@pytest.mark.parametrize("payload", [torch.ones(2), {"meta": None}, {"meta": {"skip_generation": True}}])
def test_terminal_ignores_incomplete_skip_marker(raw_plane, payload):
    raw_plane._can_send = False
    raw_plane._local_stage_payload_cache["internal"] = payload
    assert raw_plane.request_terminal({"internal"}) == 0
    assert not raw_plane.record.cleaned


def test_deferred_frame_keeps_other_requests_and_terminal_flush(plane):
    deferred = []

    def defer(manager, key, payload):
        deferred.append(key)
        return True

    plane._custom_process_func = SimpleNamespace(_defer_frame=defer)
    first = _new_request()
    first.resumable = False
    plane.register_request(first)
    plane.register_request(_new_request("stream", "other"))
    plane.complete_outputs(
        req_ids=["internal", "stream"],
        inter_stage_outputs=[{"codes.audio": [1]}, {"codes.audio": [2]}],
        sampled_token_ids=[[21], [22]],
    )
    assert deferred == ["external"]
    [(snapshot, _)] = plane.record.batches[0]
    assert snapshot.external_req_id == "other"
    assert _complete(plane, [{"codes.audio": [3]}], token=2150) == 0
    assert plane.request_terminal({"internal"}) == 1
    [(snapshot, payload)] = plane.record.batches[1]
    assert payload is None
    assert snapshot.is_finished() and snapshot.external_req_id == "external"
    assert deferred == ["external", "external"]


def test_full_payload_waits_for_terminal_and_last_deferred_frame(plane):
    plane._async_chunk = False
    plane._full_payload_replace_keys_cached = frozenset({"codes.ref"})
    request = _new_request()
    request.resumable = False
    plane.register_request(request)
    first = torch.tensor([[1, 2]])
    last = torch.tensor([[3, 4]])
    ref = torch.tensor([[5, 6]])
    plane.reserve_outputs(["internal"])
    assert _complete(plane, [{"codes.audio": first, "codes.ref": ref}], token=21) == 0
    assert not plane.record.batches

    plane.reserve_outputs(["internal"])
    assert plane.request_terminal({"internal"}) == 0
    assert not plane.record.cleaned
    assert _complete(plane, [{"codes.audio": last, "codes.ref": ref}], token=2150) == 1

    [(snapshot, payload)] = plane.record.batches[0]
    assert snapshot.is_finished()
    assert snapshot.aborted is False
    assert snapshot.output_token_ids == [21, 2150]
    torch.testing.assert_close(payload["codes.audio"], torch.cat([first, last]))
    torch.testing.assert_close(payload["codes.ref"], ref)
    assert plane.record.cleaned == ["internal"]
    assert not plane._pending_full_payload_send
    assert plane.request_terminal({"internal"}) == 0


def test_full_payload_abort_discards_partial_and_late_outputs(plane):
    plane._async_chunk = False
    plane._full_payload_replace_keys_cached = frozenset()
    plane.register_request(_new_request())
    assert _complete(plane, [{"codes.audio": torch.tensor([[1, 2]])}]) == 0
    plane.reserve_outputs(["internal"])
    assert plane.abort_requests({"internal"}) == 1
    [(snapshot, payload)] = plane.record.batches[0]
    assert snapshot.is_finished() and payload is None
    assert snapshot.aborted is True
    assert _complete(plane, [{"codes.audio": torch.tensor([[3, 4]])}]) == 0
    assert len(plane.record.batches) == 1
    assert not plane._pending_full_payload_send


@pytest.mark.parametrize("async_chunk", [False, True])
@pytest.mark.parametrize("stop", ["token", "length"])
def test_non_resumable_output_stops_before_scheduler_terminal(plane, async_chunk, stop):
    plane._async_chunk = async_chunk
    plane._full_payload_replace_keys_cached = frozenset()
    request = _new_request()
    request.resumable = False
    request.sampling_params = SamplingParams(stop_token_ids=[2150], max_tokens=2 if stop == "length" else 10)
    plane.register_request(request)
    first, last, stale = (torch.tensor([[value]]) for value in (1, 2, 99))
    plane.reserve_outputs(["internal"])
    _complete(plane, [{"codes.audio": first}], token=21)
    plane.reserve_outputs(["internal"])
    _complete(plane, [{"codes.audio": last}], token=2150 if stop == "token" else 22)
    plane.reserve_outputs(["internal"])
    assert plane.request_terminal({"internal"}) == 0
    _complete(plane, [{"codes.audio": stale}], token=23)

    payloads = [
        payload["codes"]["audio"] if async_chunk else payload["codes.audio"]
        for batch in plane.record.batches
        for _, payload in batch
        if payload
    ]
    torch.testing.assert_close(torch.cat(payloads), torch.cat([first, last]))
    terminal, _ = plane.record.batches[-1][0]
    assert terminal.is_finished()
    assert terminal.output_token_count == 2
    assert plane.record.cleaned == ["internal"]
    assert not plane._native_outputs_in_flight and not plane._native_terminal_pending


@pytest.mark.parametrize("stop", ["token", "length"])
@pytest.mark.parametrize("text_tokens", [[21], [21, 22, 23]])
def test_qwen3_full_payload_preserves_last_text_embedding(plane, stop, text_tokens):
    """A sampled stop has no input embedding; keep the last spoken input row."""
    from vllm_omni.model_executor.stage_input_processors import qwen3_omni as q3

    plane._async_chunk = False
    plane._full_payload_replace_keys_cached = frozenset()
    request = _new_request()
    request.resumable = False
    request.sampling_params = SamplingParams(
        stop_token_ids=[2150], max_tokens=len(text_tokens) + 1 if stop == "length" else 10
    )
    plane.register_request(request)
    embeddings = torch.arange((len(request.prompt_token_ids) + len(text_tokens)) * 2).reshape(-1, 2).float()
    hidden = embeddings + 100

    def emit(start, end, sampled):
        plane.reserve_outputs(["internal"])
        _complete(
            plane,
            [{"hidden_states.layer_0": embeddings[start:end], "hidden_states.layer_24": hidden[start:end]}],
            token=sampled,
        )

    prompt_len = len(request.prompt_token_ids)
    emit(0, prompt_len, text_tokens[0])
    for i in range(len(text_tokens)):
        sampled = text_tokens[i + 1] if i + 1 < len(text_tokens) else (2150 if stop == "token" else 24)
        emit(prompt_len + i, prompt_len + i + 1, sampled)
    # A forward already in flight after the sampled stop must remain excluded.
    emit(0, 1, 99)
    plane.request_terminal({"internal"})
    [(snapshot, accumulated)] = plane.record.batches[0]
    plane._get_model_config = lambda: SimpleNamespace(
        use_v2_model_runner=True,
        hf_config=SimpleNamespace(talker_config=SimpleNamespace(accept_hidden_layer=24)),
    )
    payload = q3.thinker2talker_full_payload(plane, accumulated, snapshot)

    assert payload is not None
    torch.testing.assert_close(payload["embed"]["prefill"], embeddings)
    torch.testing.assert_close(payload["hidden_states"]["output"], hidden)
    assert payload["ids"]["all"] == request.prompt_token_ids + text_tokens + [sampled]


@pytest.mark.parametrize("ignore_eos", [False, True])
def test_native_output_honors_ignore_eos_and_min_tokens(plane, ignore_eos):
    request = _new_request()
    request.resumable = False
    request.sampling_params = SamplingParams(ignore_eos=ignore_eos, min_tokens=2, max_tokens=10)
    request.sampling_params.update_from_generation_config({}, eos_token_id=99)
    plane.register_request(request)
    for token in (99, 99, 21):
        _complete(plane, [{"codes.audio": torch.tensor([[token]])}], token=token)
    state = plane._native_requests["internal"]
    assert state.output_token_ids == ([99, 99, 21] if ignore_eos else [99, 99])
    assert len(plane.record.batches) == (3 if ignore_eos else 2)


def test_resumable_output_keeps_scheduler_owned_segment_boundary(plane):
    plane.register_request(_new_request())
    for token in (21, 2150, 22):
        _complete(plane, [{"codes.audio": torch.tensor([[token]])}], token=token)
    assert plane._native_requests["internal"].output_token_ids == [21, 2150, 22]
    assert len(plane.record.batches) == 3


@pytest.mark.parametrize("reserve_output", [True, False])
def test_native_resumable_publishes_only_scheduler_commits(plane, reserve_output):
    from vllm_omni.core.sched.output import OmniChunkCommit

    plane._native_resumable = True
    plane._code_prompt_token_ids = {"external": [torch.tensor([[10]])]}
    plane._ramp_chunk_count["external"] = 1
    plane.register_request(_new_request())

    for sampled in (21, 22):
        if reserve_output:
            plane.reserve_outputs(["internal"])
        output = OmniModelRunnerOutput(
            req_ids=["internal"],
            sampled_token_ids=[[sampled, 99]],
            prompt_logprobs_dict={},
            inter_stage_outputs=[{"codes.audio": torch.tensor([[sampled]])}],
        )
        plane.publish_output(output)
        assert output.inter_stage_outputs is None
    assert plane.record.batches == []

    plane.commit_resumable_outputs(
        [OmniChunkCommit("internal", [21], segment_finished=True), OmniChunkCommit("internal", [], discard=True)]
    )
    [(request, payload)] = plane.record.batches[0]
    assert request.sampled_token_ids == [21] and request.is_segment_finished
    assert payload["codes"]["audio"].tolist() == [[21]]
    assert "external" not in plane._code_prompt_token_ids
    assert "external" not in plane._ramp_chunk_count
    assert "internal" not in plane._native_outputs_in_flight
    assert len(plane.record.batches) == 1

    assert plane.request_terminal({"internal"}) == 1
    [(terminal, terminal_payload)] = plane.record.batches[-1]
    assert terminal.is_finished()
    assert terminal_payload is None


def test_native_resumable_stage_final_skips_send_and_still_cleans_up(plane):
    from vllm_omni.core.sched.output import OmniChunkCommit

    plane._native_resumable = True
    plane._code_prompt_token_ids = {"asr-ext": [torch.tensor([[10]])]}
    plane._ramp_chunk_count["asr-ext"] = 1
    request = _final_stage_request("asr", "asr-ext", final_stage_id=0)
    request.resumable = True
    plane.register_request(request)

    plane.reserve_outputs(["asr"])
    output = OmniModelRunnerOutput(
        req_ids=["asr"],
        sampled_token_ids=[[21]],
        prompt_logprobs_dict={},
        inter_stage_outputs=[{"codes.audio": torch.tensor([[21]])}],
    )
    plane.publish_output(output)
    assert output.inter_stage_outputs is None
    assert plane.record.batches == []

    plane.commit_resumable_outputs([OmniChunkCommit("asr", [21], segment_finished=True, request_finished=True)])
    assert plane.record.batches == []
    assert "asr-ext" not in plane._code_prompt_token_ids
    assert "asr-ext" not in plane._ramp_chunk_count
    assert "asr" not in plane._native_outputs_in_flight
    assert plane.record.cleaned == ["asr"]
    assert "asr" not in plane._native_requests


def test_tp_follower_does_not_hold_resumable_outputs(raw_plane):
    from vllm_omni.core.sched.output import OmniChunkCommit

    raw_plane._native_resumable = True
    raw_plane._local_tp_group = SimpleNamespace(world_size=2, rank_in_group=1)
    raw_plane._omni_connector = object()
    request = _new_request()
    req_id = request.req_id
    raw_plane.register_request(request)

    # A non-replying worker executes the step without materializing its output.
    raw_plane.reserve_outputs([req_id])
    raw_plane.commit_resumable_outputs([OmniChunkCommit(req_id, [21], segment_finished=True)])

    assert req_id in raw_plane._native_requests
    assert req_id not in raw_plane._uncommitted_payloads
    assert req_id not in raw_plane._native_outputs_in_flight

    raw_plane.request_terminal({req_id})
    assert req_id not in raw_plane._native_requests
    assert not raw_plane._native_terminal_pending
    assert raw_plane.record.cleaned == [req_id]


def test_full_payload_qwen_builder_receives_complete_codec(raw_plane, monkeypatch):
    from vllm_omni.model_executor.stage_input_processors.qwen3_tts import talker2code2wav_full_payload

    raw_plane._async_chunk = False
    raw_plane._omni_connector = object()
    raw_plane._request_ids_mapping = {}
    raw_plane._custom_process_func = talker2code2wav_full_payload
    raw_plane._custom_process_batch_func = None
    monkeypatch.setattr(raw_plane, "is_data_transfer_rank", lambda: True)
    sent = []

    def publish(entries, **kwargs):
        sent.extend(entries)
        return len(entries)

    monkeypatch.setattr(raw_plane, "_publish_chunk_cohort", publish)
    raw_plane.register_request(_new_request())
    for token in (21, 22, 2150):
        _complete(raw_plane, [{"codes.audio": torch.full((1, 16), token)}], token=token)
    assert not sent
    assert raw_plane.request_terminal({"internal"}) == 1
    [(request, payload)] = sent
    assert request.output_token_ids == [21, 22, 2150]
    assert payload["meta"]["finished"].item()
    # EOS is filtered, and the two remaining frames are codebook-major.
    assert payload["codes"]["audio"].tolist() == [21, 22] * 16


def _gated_connector():
    # put() blocks its first call until released (or forever without release).
    conn = SimpleNamespace(
        put_keys=[], put_started=threading.Event(), release=threading.Event(), close_called=threading.Event()
    )

    def put(**kwargs):
        conn.put_keys.append(kwargs["put_key"])
        if len(conn.put_keys) == 1:
            conn.put_started.set()
            assert conn.release.wait(timeout=2)
        return True, 1, None

    conn.put, conn.close = put, conn.close_called.set
    return conn


def _start_save_thread(plane, connector):
    plane.__dict__.update(
        _omni_connector=connector,
        _stage_id=0,
        _next_stage_id=1,
        _lock=threading.Lock(),
        _pending_save_reqs={},
        _pending_save_counts=defaultdict(int),
        _deferred_send_cleanup=set(),
        _request_ids_mapping={},
        _cached_ic={},
        _send_side_request_payload={},
        _code_prompt_token_ids=defaultdict(list),
        _work_available=threading.Event(),
        _save_work_available=threading.Event(),
        _stop_event=threading.Event(),
        _MAX_SEND_RETRIES=0,
        _can_send=True,
        _recv_thread=None,
        _custom_process_batch_func=lambda **kwargs: kwargs["pooling_outputs"],
        is_data_transfer_rank=lambda: True,
        _connector_send_error_sink=plane._record_output_error,
    )
    plane._save_thread = threading.Thread(target=plane._save_loop, daemon=True)
    plane._save_thread.start()


def _stop_save_thread(plane):
    plane._stop_event.set()
    plane._save_work_available.set()
    plane._save_thread.join(timeout=2)
    assert not plane._save_thread.is_alive()


class _Output:
    copy_event = None

    def __init__(self, rid="internal", gate=None, started=None, error=None, payload=None, token=1):
        self.rid, self.gate, self.started = rid, gate, started
        self.error, self.payload, self.token = error, payload, token

    def get_output(self):
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            assert self.gate.wait(timeout=3)
        if self.error is not None:
            raise self.error
        return OmniModelRunnerOutput(
            req_ids=[self.rid],
            prompt_logprobs_dict={},
            inter_stage_outputs=[self.payload] if self.payload is not None else None,
            sampled_token_ids=[[self.token]],
        )


def test_emit_cohort_one_batch_and_trims_non_resumable_history(plane):
    plane.send_chunk = lambda *_a, **_kw: pytest.fail("must not fall back to per-request send_chunk")
    plane.register_request(_new_request("r0", "ext-0"))
    plane.register_request(_new_request("r1", "ext-1"))
    emitted = plane.emit_chunks(
        req_ids=["r0", "r1"],
        inter_stage_outputs=[{"codes.audio": "c0"}, {"codes.audio": "c1"}],
        sampled_token_ids=[[21]],
        terminal_req_ids={"r1"},
    )
    assert emitted == 2 and len(plane.record.batches) == 1  # the whole step cohort goes out in one batch
    (req0, _), (req1, _) = plane.record.batches[0]
    assert (
        req0.all_token_ids == [10, 11, 21]
        and not req0.is_finished()
        and req1.is_finished()
        and plane.record.cleaned == ["r1"]
    )
    # A non-resumable request omits token history after its first chunk.
    plane.register_request(_new_request("r2", "ext-2"))
    state = plane._native_requests["r2"]
    state.resumable, state.output_token_ids, plane._put_req_chunk["ext-2"] = False, list(range(1024)), 1
    plane.emit_chunks(
        req_ids=["r2"], inter_stage_outputs=[{"h": "d"}], sampled_token_ids=[[1024]], terminal_req_ids={"r2"}
    )
    request, _ = plane.record.batches[1][0]
    assert request.output_token_count == 1025 and request.all_token_ids == []


def _final_stage_request(
    req_id: str,
    external_req_id: str,
    *,
    final_stage_id: int,
    return_stage_payload: bool = False,
) -> SimpleNamespace:
    info = {"omni_final_stage_id": final_stage_id, "omni_return_stage_payload": return_stage_payload}
    request = _new_request(req_id, external_req_id)
    request.resumable = False
    request.additional_information = serialize_additional_information(info)
    return request


def test_stage_final_request_skips_downstream_chunks_and_still_cleans_up(plane):
    request = _final_stage_request("asr", "asr-ext", final_stage_id=0)
    plane.register_request(request)
    emitted = plane.emit_chunks(
        req_ids=["asr"],
        inter_stage_outputs=[{"codes.audio": "should-not-send"}],
        sampled_token_ids=[[21]],
        terminal_req_ids=set(),
    )
    assert emitted == 0 and plane.record.batches == []
    assert "asr" in plane._native_requests
    assert plane.request_terminal({"asr"}) == 0
    assert plane.record.batches == []
    assert plane.record.cleaned == ["asr"]
    assert "asr" not in plane._native_requests


def test_stage_final_mixed_batch_sends_only_non_final(plane):
    plane.register_request(_final_stage_request("asr", "asr-ext", final_stage_id=0))
    plane.register_request(_final_stage_request("tts", "tts-ext", final_stage_id=1))
    emitted = plane.emit_chunks(
        req_ids=["asr", "tts"],
        inter_stage_outputs=[{"codes.audio": "asr"}, {"codes.audio": "tts"}],
        sampled_token_ids=[[21], [22]],
        terminal_req_ids={"asr", "tts"},
    )
    assert emitted == 1
    [(snapshot, payload)] = plane.record.batches[0]
    assert snapshot.external_req_id == "tts-ext"
    assert payload == {"codes": {"audio": "tts"}}
    assert plane.record.cleaned == ["asr", "tts"]


@pytest.mark.parametrize(
    "additional_information,stage_id",
    [
        (None, 0),
        ({}, 0),
        ({"omni_final_stage_id": "nope"}, 0),
        ({"omni_final_stage_id": True}, 0),
        ({"omni_final_stage_id": False}, 0),
        (serialize_additional_information({"omni_final_stage_id": False}), 0),
        (object(), 0),
        ({"omni_final_stage_id": True}, 1),
    ],
    ids=[
        "missing",
        "empty",
        "malformed",
        "bool_true",
        "bool_false",
        "serialized_bool_false",
        "non_mapping",
        "bool_true_stage1",
    ],
)
def test_missing_or_malformed_final_stage_metadata_keeps_sending(plane, additional_information: object, stage_id: int):
    plane._stage_id = stage_id
    request = _new_request()
    request.resumable = False
    request.additional_information = additional_information
    plane.register_request(request)
    assert (
        plane.emit_chunks(
            req_ids=["internal"],
            inter_stage_outputs=[{"codes.audio": 1}],
            sampled_token_ids=[[21]],
            terminal_req_ids=set(),
        )
        == 1
    )
    assert len(plane.record.batches) == 1


@pytest.mark.parametrize("final_stage_id", [0, 1])
@pytest.mark.parametrize("serialized", [False, True])
def test_stage_final_skip_matches_nonzero_stage_id(plane, final_stage_id: int, serialized: bool):
    plane._stage_id = 1
    request = _final_stage_request("tts", "tts-ext", final_stage_id=final_stage_id)
    if not serialized:
        request.additional_information = {"omni_final_stage_id": final_stage_id}
    continues = _final_stage_request("next", "next-ext", final_stage_id=2)
    plane.register_request(request)
    plane.register_request(continues)
    emitted = plane.emit_chunks(
        req_ids=["tts", "next"],
        inter_stage_outputs=[{"codes.audio": "should-not-send"}, {"codes.audio": "send"}],
        sampled_token_ids=[[21], [22]],
        terminal_req_ids={"tts", "next"},
    )
    assert emitted == 1
    [(snapshot, payload)] = plane.record.batches[0]
    assert snapshot.external_req_id == "next-ext"
    assert payload == {"codes": {"audio": "send"}}
    assert plane.record.cleaned == ["tts", "next"]


def test_return_stage_payload_still_sends_at_final_stage(plane):
    request = _final_stage_request("dbg", "dbg-ext", final_stage_id=0, return_stage_payload=True)
    plane.register_request(request)
    assert (
        plane.emit_chunks(
            req_ids=["dbg"],
            inter_stage_outputs=[{"codes.audio": 1}],
            sampled_token_ids=[[21]],
            terminal_req_ids=set(),
        )
        == 1
    )
    assert plane.record.batches[0][0][0].external_req_id == "dbg-ext"


def test_full_payload_stage_final_skip_and_return_stage_payload(plane):
    plane._async_chunk = False
    plane.register_request(_final_stage_request("asr", "asr-ext", final_stage_id=0))
    plane.register_request(_final_stage_request("dbg", "dbg-ext", final_stage_id=0, return_stage_payload=True))
    audio = torch.tensor([[1, 2]])
    emitted = plane.emit_chunks(
        req_ids=["asr", "dbg"],
        inter_stage_outputs=[{"codes.audio": audio}, {"codes.audio": audio}],
        sampled_token_ids=[[21], [22]],
        terminal_req_ids={"asr", "dbg"},
    )
    assert emitted == 1
    [(snapshot, payload)] = plane.record.batches[0]
    assert snapshot.external_req_id == "dbg-ext"
    torch.testing.assert_close(payload["codes.audio"], audio)
    assert plane.record.cleaned == ["asr", "dbg"]


def test_audex_zero_codec_terminal_does_not_kill_native_send(plane):
    from vllm_omni.model_executor.stage_input_processors.audex import thinker2code2wav_async_chunk

    plane._custom_process_func = thinker2code2wav_async_chunk
    plane._omni_connector = SharedMemoryConnector({"extra": {"codec_chunk_frames": 2}})
    plane.request_payload = {}
    payloads = []

    def send_chunks(entries, **_kw):
        for snapshot, model_output in entries:
            payloads.append(
                plane._build_custom_process_payload(
                    snapshot.external_req_id, snapshot, model_output, propagate_errors=True
                )
            )
        return len(entries)

    plane.send_chunks = send_chunks
    request = _new_request()
    request.resumable = False
    plane.register_request(request)
    plane.emit_chunks(
        req_ids=["internal"],
        inter_stage_outputs=None,
        sampled_token_ids=[[1, 2, 3]],
        terminal_req_ids=set(),
    )
    plane.request_terminal({"internal"})
    assert len(payloads) == 2 and payloads[0] is None
    assert payloads[-1] is not None
    assert payloads[-1].codes.audio.shape == (0, 1)
    assert bool(payloads[-1].meta.finished)

    # An aborted request with zero codec tokens returns None instead of logging an error.
    aborted = _new_request("req-abort", "ext-abort")
    aborted.resumable = False
    plane.register_request(aborted)
    plane.abort_requests({"req-abort"})
    assert payloads[-1] is None


@pytest.mark.parametrize("model_type", ["ming3", "cosyvoice3", "audex", "step_audio2", "nemotron_voicechat"])
@pytest.mark.parametrize("terminal", [False, True])
def test_async_token_producer_opts_into_full_token_history(plane, model_type, terminal):
    from vllm_omni.model_executor.stage_input_processors.audex import thinker2code2wav_async_chunk
    from vllm_omni.model_executor.stage_input_processors.cosyvoice3 import talker2code2wav_async_chunk
    from vllm_omni.model_executor.stage_input_processors.ming3_audio import thinker2talker_async_chunk
    from vllm_omni.model_executor.stage_input_processors.nemotron_voicechat import (
        thinker2talker_async_chunk as nemotron_thinker2talker_async_chunk,
    )
    from vllm_omni.model_executor.stage_input_processors.step_audio2 import thinker2token2wav_async_chunk

    plane._custom_process_func = {
        "ming3": thinker2talker_async_chunk,
        "cosyvoice3": talker2code2wav_async_chunk,
        "audex": thinker2code2wav_async_chunk,
        "step_audio2": thinker2token2wav_async_chunk,
        "nemotron_voicechat": nemotron_thinker2talker_async_chunk,
    }[model_type]
    request = _new_request()
    request.resumable = False
    plane.register_request(request)
    plane._put_req_chunk["external"] = 1

    plane.emit_chunks(
        req_ids=["internal"],
        inter_stage_outputs=None,
        sampled_token_ids=[[21]],
        terminal_req_ids={"internal"} if terminal else set(),
    )
    [(snapshot, payload)] = plane.record.batches[0]
    assert payload is None
    assert snapshot.all_token_ids == [10, 11, 21]
    assert snapshot.is_finished() is terminal


@pytest.mark.parametrize("model_type", ["audex", "step_audio2", "nemotron_voicechat"])
def test_native_token_only_chunks_preserve_later_tokens_and_terminal_tail(plane, model_type):
    from vllm_omni.model_executor.stage_input_processors.audex import thinker2code2wav_async_chunk
    from vllm_omni.model_executor.stage_input_processors.nemotron_voicechat import thinker2talker_async_chunk
    from vllm_omni.model_executor.stage_input_processors.step_audio2 import thinker2token2wav_async_chunk

    processor, tokens, expected = {
        "audex": (
            thinker2code2wav_async_chunk,
            list(range(131077, 131084)),
            [[0, 1], [2, 3], [4, 5], [6]],
        ),
        "step_audio2": (
            thinker2token2wav_async_chunk,
            list(range(151696, 151757)),
            [list(range(28)), list(range(25, 53)), list(range(50, 61))],
        ),
        "nemotron_voicechat": (
            thinker2talker_async_chunk,
            [31, 32, 33],
            [[12, 31], [12, 31, 32], [12, 31, 32, 33], [12, 31, 32, 33]],
        ),
    }[model_type]
    plane._custom_process_func = processor
    plane._omni_connector = SharedMemoryConnector({"extra": {"codec_chunk_frames": 2}})
    plane.request_payload = {}
    plane._code_prompt_token_ids = defaultdict(list)
    payloads = []

    def send_chunks(entries, **_kw):
        for snapshot, model_output in entries:
            payload = plane._build_custom_process_payload(
                snapshot.external_req_id, snapshot, model_output, propagate_errors=True
            )
            if payload is not None:
                payloads.append(payload)
                plane._put_req_chunk[snapshot.external_req_id] += 1
        return len(entries)

    plane.send_chunks = send_chunks
    request = _new_request()
    request.resumable = False
    plane.register_request(request)
    for token in tokens:
        plane.emit_chunks(
            req_ids=[request.req_id],
            inter_stage_outputs=None,
            sampled_token_ids=[[token]],
            terminal_req_ids=set(),
        )
    plane.request_terminal({request.req_id})
    plane._omni_connector.close()

    actual = [
        payload.ids.all if model_type == "nemotron_voicechat" else payload.codes.audio.reshape(-1).tolist()
        for payload in payloads
    ]
    assert actual == expected
    assert [bool(payload.meta.finished) for payload in payloads] == [False] * (len(expected) - 1) + [True]


@pytest.mark.parametrize(
    "processor",
    [
        lambda transfer_manager, request, pooling_output: pooling_output,
        lambda transfer_manager, request, multimodal_output: multimodal_output,
        lambda transfer_manager, request, pooling_output=None, **kwargs: pooling_output,
        lambda transfer_manager, request, multimodal_output=None, **kwargs: multimodal_output,
        lambda **kwargs: kwargs["pooling_output"],
        lambda multimodal_output=None, **kwargs: multimodal_output,
    ],
)
def test_connector_dispatch_prefers_explicit_payload_argument(plane, processor):
    plane._custom_process_func = processor
    model_output = {"codes": {"audio": torch.ones(1, 8, dtype=torch.long)}}
    payload = plane._build_custom_process_payload("external", _new_request(), model_output, propagate_errors=True)
    assert payload is model_output


@pytest.mark.parametrize("model", ["nemotron", "higgs", "voxtral", "miso"])
@pytest.mark.parametrize("total_frames", [0, 1, 5, 13, 15, 25, 26, 50, 53])
@pytest.mark.parametrize("terminal_in_flight", [False, True])
def test_native_codec_chunks_deliver_each_frame_once(plane, model, total_frames, terminal_in_flight):
    from vllm_omni.model_executor.stage_input_processors.higgs_audio_v2 import (
        talker2code2wav_async_chunk as higgs,
    )
    from vllm_omni.model_executor.stage_input_processors.miso_tts import talker2mimi_async_chunk as miso
    from vllm_omni.model_executor.stage_input_processors.nemotron_voicechat import (
        talker2code2wav_async_chunk as nemotron,
    )
    from vllm_omni.model_executor.stage_input_processors.voxtral_tts import (
        generator2tokenizer_async_chunk as voxtral,
    )

    plane._custom_process_func = {"nemotron": nemotron, "higgs": higgs, "voxtral": voxtral, "miso": miso}[model]
    plane._omni_connector = SharedMemoryConnector(
        {
            "extra": {
                "codec_chunk_frames": 13 if model == "nemotron" else 25,
                "codec_chunk_frames_at_begin": 5,
                "codec_left_context_frames": 25,
            }
        }
    )
    plane.request_payload = {}
    plane._code_prompt_token_ids = defaultdict(list)
    payloads = []

    def send_chunks(entries, **_kw):
        for snapshot, model_output in entries:
            payload = plane._build_custom_process_payload(
                snapshot.external_req_id, snapshot, model_output, propagate_errors=True
            )
            if payload is not None:
                payloads.append(payload)
                plane._put_req_chunk[snapshot.external_req_id] += 1
        return len(entries)

    plane.send_chunks = send_chunks
    request = _new_request()
    request.resumable = False
    plane.register_request(request)
    num_codebooks = {"nemotron": 31, "miso": 32}.get(model, 8)
    prompt_len = 3
    expected = torch.arange(total_frames).reshape(-1, 1).expand(-1, num_codebooks)
    if model == "miso":
        expected = expected + 1
    input_rows = expected
    if model == "higgs" and total_frames:
        positions = torch.arange(total_frames + num_codebooks + 1)[:, None] - torch.arange(num_codebooks) - 1
        input_rows = positions.masked_fill(positions < 0, 1024).masked_fill(positions >= total_frames, 1025)
    try:
        for count in range(1, len(input_rows) + 1):
            model_output: dict
            if model == "nemotron":
                # Nemotron supplies cumulative timeline rows, including prompt
                # context. The independent EOF has neither codes nor metadata.
                codes = torch.cat([torch.full((prompt_len - 1, num_codebooks), -1), expected[:count]])
                model_output = {"codes": {"audio": codes}, "meta": {"nvc_logical_prompt_len": prompt_len}}
            else:
                model_output = {"codes": {"audio": input_rows[count - 1 : count]}}
                if model == "miso":
                    model_output["done"] = [count == len(input_rows)]
            plane.reserve_outputs([request.req_id])
            if terminal_in_flight and count == len(input_rows):
                assert plane.request_terminal({request.req_id}) == 0
            _complete(plane, [model_output])
            if count < len(input_rows):
                # A wake without a new frame must not replay a chunk boundary.
                emitted = len(payloads)
                plane.reserve_outputs([request.req_id])
                _complete(plane, [{}])
                assert len(payloads) == emitted
        plane.request_terminal({request.req_id})
    finally:
        plane._omni_connector.close()

    emitted_frames = []
    for payload in payloads:
        codes = payload.codes.audio
        if codes.numel() == 0:
            continue
        if model == "voxtral":
            context, new_frames = codes[:2].tolist()
            frames = codes[2:].reshape(-1, num_codebooks)
            assert frames.shape[0] == context + new_frames
        else:
            context = int(payload.meta.left_context_size or 0)
            frames = codes if model == "nemotron" else codes.reshape(num_codebooks, -1).T
        emitted_frames.append(frames[context:])
    actual = torch.cat(emitted_frames) if emitted_frames else torch.empty((0, num_codebooks), dtype=torch.long)
    torch.testing.assert_close(actual, expected)
    assert [bool(payload.meta.finished) for payload in payloads] == [False] * (len(payloads) - 1) + [True]
    assert plane.record.cleaned == [request.req_id]


def test_terminal_reserved_abort_and_cleanup_lifecycle(plane):
    batches, cleaned = plane.record.batches, plane.record.cleaned
    plane.register_request(_new_request())
    plane.reserve_outputs(["internal"])
    plane.reserve_outputs(["internal"])
    # The terminal defers while reservations are in flight, and is idempotent.
    assert plane.request_terminal({"internal"}) == 0
    assert plane.request_terminal({"internal"}) == 0 and batches == []
    assert _complete(plane, [{"codes.audio": "c0"}]) == 1 and not batches[0][0][0].is_finished()
    assert _complete(plane, [{"codes.audio": "c1"}], token=22) == 2  # data chunk, then the released terminal
    chunk, terminal = batches[1][0], batches[2][0]
    assert chunk[1] == {"codes": {"audio": "c1"}} and chunk[0].output_token_ids == [21, 22]
    assert terminal[1] is None and terminal[0].is_finished() and cleaned == ["internal"]
    # Stale terminal/complete after cleanup are no-ops; cleanup ran exactly once.
    assert plane.request_terminal({"internal"}) == 0 and _complete(plane, [{"codes.audio": "stale"}]) == 0
    # Abort emits exactly one terminal and silently drops the stale deferred output.
    plane.register_request(_new_request("ra"))
    plane.reserve_outputs(["ra"])
    plane.request_terminal({"ra"})
    assert plane.abort_requests({"ra"}) == 1
    request, payload = batches[-1][0]
    assert request.is_finished() and payload is None and cleaned == ["internal", "ra"]
    assert (
        plane.abort_requests({"ra"}) == 0 and _complete(plane, [{"s": 1}], req="ra") == 0
    )  # duplicate abort, stale output
    assert sum(b[0][0].request_id == "ra" for b in batches) == 1  # terminal exactly once


def test_abort_cannot_overtake_committed_output(plane):
    in_lock, release, sent = threading.Event(), threading.Event(), threading.Event()

    def gated(entries, _orig=plane._send_chunk_entries, **kw):
        terminal = entries[0][0].is_finished()
        if not terminal:
            in_lock.set()
            assert release.wait(timeout=2)  # hold the committed data send inside _native_send_lock
        result = _orig(entries, **kw)
        if terminal:
            sent.set()
        return result

    plane._send_chunk_entries = gated
    plane.register_request(_new_request())
    plane.reserve_outputs(["internal"])
    threads = [
        threading.Thread(target=lambda: _complete(plane, [{"c": 0}])),
        threading.Thread(target=plane.abort_requests, args=({"internal"},)),
    ]
    threads[0].start()
    try:
        assert in_lock.wait(timeout=2)
        threads[1].start()
        overtook = sent.wait(timeout=0.1)  # the terminal must not pass the committed data send
    finally:
        release.set()
        for t in threads:
            if t.ident is not None:
                t.join(timeout=2)
                assert not t.is_alive()
    assert not overtook


def test_output_worker_fifo_and_scheduler_not_blocked(plane):
    batches, send_started, release_send = [], threading.Event(), threading.Event()

    def send_chunks(entries, **_kw):
        if not entries[0][0].is_finished():
            send_started.set()
            assert release_send.wait(timeout=2)
        batches.append(entries)
        return len(entries)

    plane.send_chunks = send_chunks
    plane._start_output_worker(max_pending_batches=2)
    plane.register_request(_new_request())
    plane.reserve_outputs(["internal"])
    plane.enqueue_outputs(req_ids=["internal"], inter_stage_outputs=[{"c": 0}], sampled_token_ids=[[21]])
    assert send_started.wait(timeout=2)
    # A stuck deferred send must not block the scheduler path.
    assert plane.request_terminal({"internal"}) == 0 and batches == []
    release_send.set()
    plane.drain_outputs()
    assert [e[0].is_finished() for batch in batches for e in batch] == [False, True]


def test_worker_failure_surfaces_and_close_drains_in_order(plane):
    events = []
    plane.send_chunks = lambda _e, **_kw: (_ for _ in ()).throw(RuntimeError("enqueue failed"))
    plane.shutdown_omni_connectors = lambda: events.append("shutdown")
    plane._start_output_worker(max_pending_batches=2)
    plane.register_request(_new_request())
    plane.enqueue_outputs(req_ids=["internal"], inter_stage_outputs=[{"c": 0}], sampled_token_ids=[[21]])
    with pytest.raises(RuntimeError, match="enqueue failed"):
        plane.drain_outputs()
    with pytest.raises(RuntimeError, match="enqueue failed"):  # an errored worker rejects new submissions
        plane.enqueue_outputs(req_ids=["internal"], inter_stage_outputs=[{"c": 1}], sampled_token_ids=[[22]])
    # close() drains pending batches before shutting connectors down.
    plane._native_output_error = None

    def send_chunks(entries, **_kw):
        events.append("send")
        return len(entries)

    plane.send_chunks = send_chunks
    plane.enqueue_outputs(req_ids=["internal"], inter_stage_outputs=[{"c": 1}], sampled_token_ids=[[22]])
    plane.close()
    assert events == ["send", "shutdown"]


def test_permanent_put_failure_fails_request_without_quarantine(raw_plane):
    puts = []

    def put(**_kw):
        puts.append(1)
        return False, 0, None

    connector = SimpleNamespace(put=put, close=lambda: None)
    _start_save_thread(raw_plane, connector)
    raw_plane.register_request(_new_request())
    raw_plane.reserve_outputs(["internal"])
    raw_plane.request_terminal({"internal"})
    raw_plane.complete_outputs(req_ids=["internal"], inter_stage_outputs=[{"c": 0}], sampled_token_ids=[[21]])
    assert puts  # the failed put is attempted, then given up
    assert raw_plane._native_output_error is None
    assert not raw_plane._delivery_manager.is_quarantined
    failures = raw_plane._permanent_send_failure_map()
    assert "external" in failures
    assert "send failed permanently" in failures["external"][1]
    raw_plane._delivery_manager.create_ticket(request_id="other", put_key="other_0_0")
    _stop_save_thread(raw_plane)


def test_delivery_timeout_drops_queued_ticket(raw_plane):
    raw_plane._delivery_manager = OmniDeliveryManager(delivery_timeout_s=0.05, shutdown_timeout_s=0.5)
    connector = _gated_connector()
    _start_save_thread(raw_plane, connector)
    req = SimpleNamespace(request_id="external")
    _, first = raw_plane._enqueue_chunk_payload(req, {"c": 1}, wait_for_delivery=True)
    _, second = raw_plane._enqueue_chunk_payload(req, {"c": 2}, wait_for_delivery=True)
    assert connector.put_started.wait(timeout=1)
    with pytest.raises(TimeoutError, match="delivery timed out"):
        first.wait()
    assert raw_plane._delivery_manager.is_quarantined
    connector.release.set()
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline and "external" in raw_plane._pending_save_counts:  # the save loop drops it
        time.sleep(0.001)
    # After quarantine the queued ticket is never put and is marked FAILED.
    assert connector.put_keys == [first.put_key] and second.state is DeliveryState.FAILED
    assert "external" not in raw_plane._pending_save_counts and "external" not in raw_plane._pending_save_reqs
    _stop_save_thread(raw_plane)


def test_close_cancels_waiting_delivery_once_and_shutdown_stays_bounded():
    # A queued delivery waiter is cancelled exactly once on shutdown.
    manager = OmniDeliveryManager(delivery_timeout_s=30.0, shutdown_timeout_s=0.5)
    ticket = manager.create_ticket(request_id="r", put_key="k")
    manager.shutdown(RuntimeError("close"))
    manager.shutdown(RuntimeError("again"))  # idempotent: cancelled at most once
    with pytest.raises(DeliveryCancelledError, match="cancelled"):
        ticket.wait()
    # A connector put() that cannot be cancelled must not hang shutdown.
    plane = _bare_plane(delivery_timeout_s=0.05, shutdown_timeout_s=0.2)
    connector = _gated_connector()
    _start_save_thread(plane, connector)
    assert plane._enqueue_chunk_payload(SimpleNamespace(request_id="external"), {"c": 0}, wait_for_delivery=True)[0]
    assert connector.put_started.wait(timeout=1)
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="shutdown exceeded"):
        plane.shutdown_omni_connectors()
    assert time.monotonic() - start < 1.5 and connector.close_called.is_set()
    connector.release.set()
    _stop_save_thread(plane)


@pytest.mark.parametrize("abort", [False, True])
def test_materialization_fences_terminal_and_abort(plane, abort):
    batches, cleaned, gate, started = plane.record.batches, plane.record.cleaned, threading.Event(), threading.Event()
    plane._start_output_worker(max_pending_batches=2)
    materializer = NativeOutputWorker(2)
    try:
        plane.register_request(_new_request())
        plane.reserve_outputs(["internal"])
        output = materializer.submit(
            _Output(gate=gate, started=started, payload={"codes.audio": "c0"}, token=21), plane
        )
        assert started.wait(timeout=3)
        assert plane.request_terminal({"internal"}) == 0  # fenced behind the in-flight materialization
        assert not abort or plane.abort_requests({"internal"}) == 1
        gate.set()
        output.get_output()
        materializer.close()
        plane.drain_outputs()
        assert cleaned == ["internal"] and len(batches) == (1 if abort else 2)
        assert abort or (batches[0][0][1] == {"codes": {"audio": "c0"}} and not batches[0][0][0].is_finished())
        assert batches[-1][0][0].is_finished()
    finally:
        gate.set()
        materializer.close()


def test_native_worker_fifo_thread_affinity_and_signals():
    owner, gate = threading.get_ident(), threading.Event()
    calls: list[tuple[Any, ...]] = []

    def get_signals():
        calls.append(("signals", threading.get_ident()))
        return "ready"

    plane = _bare_plane()
    plane.enqueue_outputs = lambda **kw: calls.append(("publish", kw["req_ids"], threading.get_ident()))
    plane.get_omni_connector_output = get_signals
    worker = NativeOutputWorker(2)
    try:
        a = worker.submit(_Output("a", gate=gate, payload={"v": 1}), plane)
        b = worker.submit(_Output("b", payload={"v": 1}), plane)
        gate.set()
        b.get_output()  # publication of b implies a already published (FIFO, single worker thread)
        publishes = [c for c in calls if c[0] == "publish"]
        assert [c[1] for c in publishes] == [["a"], ["b"]]
        assert all(c[2] != owner for c in publishes)  # published on the worker thread
        result = a.get_output()
        assert a.get_output() is result and result.inter_stage_outputs is None  # resolution is cached
        assert result.omni_connector_output == "ready"
        assert calls[-2:] == [("signals", owner)] * 2  # signals resolve lazily on the caller thread
    finally:
        gate.set()
        worker.close()


def test_native_worker_capacity_error_cache_and_tp_gates():
    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

    plane = _bare_plane()
    plane.enqueue_outputs = lambda **kw: None
    plane.get_omni_connector_output = lambda: None
    worker, gate = NativeOutputWorker(1), threading.Event()
    try:
        first = worker.submit(_Output("a", gate=gate), plane)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(worker.submit, _Output("b"), plane)
            time.sleep(0.05)
            assert not future.done()  # capacity 1: pending materialization is bounded
            gate.set()
            second = future.result(3)
        assert first.get_output().req_ids == ["a"] and second.get_output().req_ids == ["b"]
        bad = worker.submit(_Output("x", error=ValueError("crash")), plane)
    finally:
        gate.set()
        worker.close()
    # A failed materialization is cached: repeated reads raise the same error.
    for _ in range(2):
        with pytest.raises(ValueError, match="crash"):
            bad.get_output()
    runner = SimpleNamespace(
        _omni_data_plane=object(), vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(tensor_parallel_size=2))
    )
    assert OmniGPUModelRunner._uses_native_output_materializer(runner) is False  # TP>1 keeps TP consumers
    runner.vllm_config.parallel_config.tensor_parallel_size = 1
    assert OmniGPUModelRunner._uses_native_output_materializer(runner) is True


@pytest.mark.parametrize(
    "publication,can_send",
    [
        ("worker", True),
        ("worker", False),
        ("inline", True),
        ("inline", False),
        ("direct", True),
        ("direct", False),
        ("legacy", False),
    ],
)
@pytest.mark.parametrize("pooler_kind", ["alias", "shallow_copy", "independent"])
def test_native_publication_omits_only_transported_pooler_payload(
    plane, monkeypatch, publication, can_send, pooler_kind
):
    from vllm.v1.request import Request

    from vllm_omni.core.sched.omni_scheduler_mixin import OmniSchedulerMixin
    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

    plane._async_chunk = False
    plane._can_send = can_send
    plane._full_payload_replace_keys_cached = frozenset()
    plane._start_output_worker(max_pending_batches=2)
    plane.register_request(_new_request())
    plane.reserve_outputs(["internal"])
    hidden = torch.arange(12).reshape(3, 4)
    payloads = [{"hidden": hidden}]
    pooler = {
        "alias": payloads,
        "shallow_copy": list(payloads),
        "independent": [{"embedding": torch.ones(1, 4)}],
    }[pooler_kind]
    client = [{"audio": torch.tensor([0.25])}]
    output = OmniModelRunnerOutput(
        req_ids=["internal"],
        sampled_token_ids=[[21]],
        prompt_logprobs_dict={},
        pooler_output=pooler,
        inter_stage_outputs=payloads,
        multimodal_outputs=client,
        sampled_token_ids_materialized=True,
    )
    if publication == "worker":
        source = _Output()
        monkeypatch.setattr(source, "get_output", lambda: output)
        worker = NativeOutputWorker(1)
        try:
            result = worker.submit(source, plane).get_output()
        finally:
            worker.close()
    elif publication == "direct":
        plane.publish_output(output)
        result = output
    else:
        runner = object.__new__(OmniGPUModelRunner)
        runner._omni_data_plane = None if publication == "legacy" else plane
        result = runner._finalize_native_data_plane_output(output)

    assert result is output
    assert result.sampled_token_ids == [[21]]
    assert result.multimodal_outputs is client
    if publication != "legacy":
        plane.drain_outputs()
        plane.request_terminal({"internal"})
        assert result.inter_stage_outputs is None
        if can_send:
            [(snapshot, delivered)] = plane.record.batches[0]
            assert snapshot.is_finished()
            torch.testing.assert_close(delivered["hidden"], hidden)
    else:
        assert result.inter_stage_outputs is payloads

    # Exercise the scheduler's real serialization boundary: transported tensors
    # must not become a second bytes payload alongside the first text token.
    request = Request("internal", [10, 11], SamplingParams(max_tokens=4), pooling_params=None)
    scheduler = object.__new__(OmniSchedulerMixin)
    engine_output = scheduler._make_omni_engine_output(
        request,
        new_token_ids=result.sampled_token_ids[0],
        pooling_output=result.pooler_output[0] if result.pooler_output else None,
        multimodal_output=result.multimodal_outputs[0],
    )
    omitted = publication != "legacy" and can_send and pooler_kind == "alias"
    assert (engine_output.pooling_output_payload is None) == omitted
    if not omitted:
        assert result.pooler_output is pooler
    assert engine_output.new_token_ids == [21]
    assert engine_output.multimodal_output is client[0]


@pytest.mark.parametrize("publication", ["worker", "inline"])
@pytest.mark.parametrize("async_chunk", [False, True])
def test_native_publication_retains_queued_mixed_batch(plane, monkeypatch, publication, async_chunk):
    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

    plane._async_chunk = async_chunk
    plane._can_send = True
    plane._full_payload_replace_keys_cached = frozenset()
    entered, release = threading.Event(), threading.Event()
    gate_result: Future[bool] = Future()
    complete_outputs = plane.complete_outputs

    def delayed_complete(**kwargs):
        entered.set()
        gate_result.set_result(release.wait(timeout=5))
        return complete_outputs(**kwargs)

    monkeypatch.setattr(plane, "complete_outputs", delayed_complete)
    plane._start_output_worker(max_pending_batches=2)
    req_ids = ["first", "no-payload", "last"]
    for req_id in req_ids:
        plane.register_request(_new_request(req_id, f"external-{req_id}"))
    plane.reserve_outputs(req_ids)
    first, last = torch.arange(6).reshape(2, 3), torch.arange(9, 12).reshape(1, 3)
    payloads = [{"hidden": first}, None, {"hidden": last}]
    tokens = [[21], [22], [23]]
    output = OmniModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=tokens,
        prompt_logprobs_dict={},
        pooler_output=None if async_chunk else payloads,
        inter_stage_outputs=payloads,
        sampled_token_ids_materialized=True,
    )
    del payloads
    worker = None
    try:
        if publication == "worker":
            source = _Output()
            monkeypatch.setattr(source, "get_output", lambda: output)
            worker = NativeOutputWorker(1)
            result = worker.submit(source, plane).get_output()
        else:
            runner = object.__new__(OmniGPUModelRunner)
            runner._omni_data_plane = plane
            result = runner._finalize_native_data_plane_output(output)

        assert entered.wait(timeout=5)
        # Publication has returned before transport consumes the payload. Only
        # the model output's aliases are cleared; the queued batch owns its data.
        assert not gate_result.done(), "Consumer gate completed before publication returned"
        # The recording send_chunks fake runs inside complete_outputs, which
        # has not been called yet because it is behind the release event.
        assert not plane.record.batches
        assert result.inter_stage_outputs is None and result.pooler_output is None
        assert result.req_ids == req_ids and result.sampled_token_ids == tokens
    finally:
        release.set()
        if worker is not None:
            worker.close()

    plane.drain_outputs()
    assert gate_result.result(timeout=10), "Consumer timed out waiting for the publication check"
    plane.request_terminal(set(req_ids))
    delivered = {
        request.req_id: (request, payload)
        for batch in plane.record.batches
        for request, payload in batch
        if payload is not None
    }
    assert set(delivered) == {"first", "last"}
    for req_id, expected, token in [("first", first, 21), ("last", last, 23)]:
        request, payload = delivered[req_id]
        torch.testing.assert_close(payload["hidden"], expected)
        assert request.output_token_ids == [token]
        assert request.is_finished() == (not async_chunk)
    assert sorted(plane.record.cleaned) == sorted(req_ids)


def test_abort_before_first_chunk_cleans_receiver_state():
    plane = _bare_plane()
    plane._stage_id, plane._lock, plane._work_available = 1, threading.Lock(), threading.Event()
    for name in (
        "_pending_full_payload_send",
        "_request_ids_mapping",
        "_pending_save_counts",
        "_send_side_request_payload",
        "_code_prompt_token_ids",
        "_cached_ic",
        "_adaptive_states",
        "_get_req_chunk",
        "_pending_load_reqs",
        "_local_stage_payload_cache",
        "_local_request_metadata",
    ):
        setattr(plane, name, {})
    for name in (
        "_deferred_send_cleanup",
        "_finished_load_reqs",
        "_chunk_ready_req_ids",
        "_chunk_finished_req_ids",
        "_chunk_stream_completed",
        "_stage_recv_req_ids",
        "_full_payload_pending_broadcast_req_ids",
        "_async_chunk_updated_req_ids",
    ):
        setattr(plane, name, set())
    plane.register_receivers([OmniChunkRecvHandle(request_id="r", external_req_id="external")])
    plane._local_stage_payload_cache["r"] = {"codes": torch.ones(1)}
    assert "r" in plane._pending_load_reqs and plane._request_ids_mapping["r"] == "external"
    assert plane.abort_requests({"r"}) == 0
    assert plane.abort_requests({"r"}) == 0
    assert not plane._pending_load_reqs and not plane._request_ids_mapping and not plane._local_stage_payload_cache


def test_ar_receiver_accumulates_rows_and_replaces_chunk_metadata():
    # A V1 upstream sender stamps scalar flags on every chunk; they describe
    # the latest chunk and must not be concatenated like decode rows.
    plane = _bare_plane()
    plane._send_side_request_payload = {}

    def chunk(rows, finished):
        return {
            "embed": {"decode": torch.ones((rows, 2))},
            "meta": {"finished": torch.tensor(finished), "is_segment_finished": torch.tensor(False)},
        }

    plane._accumulate_payload("ext", chunk(1, False))
    merged = plane._accumulate_payload("ext", chunk(2, True))

    assert merged["embed"]["decode"].shape == (3, 2)
    assert merged["meta"]["finished"].item() is True
    assert merged["meta"]["is_segment_finished"].ndim == 0


@pytest.mark.parametrize("consume_each_chunk", [False, True])
def test_nemotron_ar_receive_replaces_cumulative_timeline_through_eof(plane, consume_each_chunk):
    from vllm_omni.data_entry_keys import to_dict
    from vllm_omni.model_executor.models.nemotron_voicechat.nemotron_voicechat_talker import (
        NemotronVoiceChatTalkerForConditionalGeneration,
    )
    from vllm_omni.model_executor.stage_input_processors.nemotron_voicechat import thinker2talker_async_chunk

    receiver = _bare_plane()
    receiver.init_omni_connectors(SimpleNamespace(stage_id=1, async_chunk=True, worker_type="ar"))
    connector = SharedMemoryConnector({})
    receiver._omni_connector = connector
    external_id = f"nemotron-{uuid.uuid4().hex}"
    receiver.register_receivers([OmniChunkRecvHandle(request_id="talker", external_req_id=external_id)])
    plane._custom_process_func = thinker2talker_async_chunk
    plane._omni_connector = connector
    plane.request_payload = {}
    sent = []

    def send_chunks(entries, **_kw):
        for snapshot, model_output in entries:
            payload = plane._build_custom_process_payload(
                snapshot.external_req_id, snapshot, model_output, propagate_errors=True
            )
            assert payload is not None
            chunk_id = plane._put_req_chunk[external_id]
            assert connector.put("0", "1", f"{external_id}_0_{chunk_id}", to_dict(payload))[0]
            plane._put_req_chunk[external_id] += 1
            sent.append(payload)
        return len(entries)

    plane.send_chunks = send_chunks
    request = _new_request(external_req_id=external_id)
    request.resumable = False
    plane.register_request(request)
    # Exercise the Talker's real timeline reader without loading model weights.
    talker = object.__new__(NemotronVoiceChatTalkerForConditionalGeneration)
    consumed = []
    try:
        for token in (31, 32):
            plane.reserve_outputs([request.req_id])
            _complete(plane, [None], token=token)
            assert receiver._poll_single_request("talker", publish_ready=False)
            if consume_each_chunk:
                payload = receiver.pop_local_stage_payload("talker")
                consumed.append(talker._timeline(payload).tolist())
        # Native EOF has no model output; the producer repeats the final prefix.
        plane.request_terminal({request.req_id})
        assert receiver._poll_single_request("talker", publish_ready=False)
        payload = receiver.pop_local_stage_payload("talker")
        consumed.append(talker._timeline(payload).tolist())
        assert consumed == ([[12, 31], [12, 31, 32]] if consume_each_chunk else []) + [[12, 31, 32]]
        assert talker._upstream_finished(payload)
        assert [p.ids.all for p in sent] == [[12, 31], [12, 31, 32], [12, 31, 32]]
        assert "talker" in receiver._chunk_stream_completed
        assert "talker" not in receiver._pending_load_reqs
    finally:
        receiver.shutdown_omni_connectors()


def test_terminal_without_processor_payload_still_sends_finish_marker(raw_plane, monkeypatch):
    raw_plane._async_chunk = True
    raw_plane._omni_connector = object()
    raw_plane._request_ids_mapping = {}
    raw_plane._custom_process_func = lambda transfer_manager, multimodal_output, request, is_finished=False: None
    raw_plane._custom_process_batch_func = None
    monkeypatch.setattr(raw_plane, "is_data_transfer_rank", lambda: True)
    enqueued = []

    def enqueue(request, payload, **_kw):
        enqueued.append((request.request_id, payload))
        return True, None

    monkeypatch.setattr(raw_plane, "_enqueue_chunk_payload", enqueue)
    raw_plane.register_request(_new_request())

    _complete(raw_plane, [{"codes": {"audio": torch.ones((1, 16))}}])
    assert enqueued == []  # a non-terminal None payload sends nothing
    assert raw_plane.request_terminal({"internal"}) == 1
    [(req_id, payload)] = enqueued
    assert req_id == "internal"
    assert payload["meta"]["finished"].item() is True


def test_payload_builders_see_stage_model_config(monkeypatch):
    # Producer-side builders (Qwen3-Omni's Thinker reads
    # hf_config.talker_config.accept_hidden_layer) resolve the stage config
    # through _get_model_config(), as they do on the V1 runner mixin.
    from vllm_omni.model_executor.stage_input_processors.qwen3_omni import _get_accept_hidden_layer_index

    def init_connectors(self, *, model_config):
        self._async_chunk = True
        self._custom_process_func = None

    monkeypatch.setattr(OmniRunnerDataPlane, "init_omni_connectors", init_connectors)
    monkeypatch.setattr(OmniRunnerDataPlane, "_start_output_worker", lambda self, **_kw: None)
    model_config = SimpleNamespace(hf_config=SimpleNamespace(talker_config=SimpleNamespace(accept_hidden_layer=24)))
    vllm_config = SimpleNamespace(model_config=model_config)

    plane = OmniRunnerDataPlane(vllm_config, model_config)

    assert plane._get_model_config() is model_config
    assert _get_accept_hidden_layer_index(plane) == 24


def _stage_transport_cases():
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
    from vllm_omni.config.stage_config import PipelineConfig, StageExecutionType
    from vllm_omni.model_executor.models.cosyvoice3.pipeline import COSYVOICE3_PIPELINE
    from vllm_omni.model_executor.models.qwen3_omni.pipeline import QWEN3_OMNI_PIPELINE

    seen = set()
    pipelines = {**OMNI_PIPELINES, "cosyvoice3": COSYVOICE3_PIPELINE, "qwen3_omni_moe": QWEN3_OMNI_PIPELINE}
    for model_type, pipeline in pipelines.items():
        if not isinstance(pipeline, PipelineConfig):
            continue
        if pipeline.model_type in seen:
            continue
        seen.add(pipeline.model_type)
        stages = {stage.stage_id: stage for stage in pipeline.stages}
        for consumer in pipeline.stages:
            if consumer.execution_type is StageExecutionType.DIFFUSION:
                continue
            for source in consumer.input_sources:
                producer = stages[source]
                for async_chunk, processor in (
                    (False, producer.custom_process_next_stage_input_func),
                    (True, producer.async_chunk_process_next_stage_input_func),
                ):
                    if processor:
                        yield pytest.param(
                            producer,
                            consumer,
                            async_chunk,
                            id=f"{model_type}-{source}-{consumer.stage_id}-{'chunk' if async_chunk else 'full'}",
                        )


@pytest.mark.parametrize("producer,consumer,async_chunk", list(_stage_transport_cases()))
def test_connected_stages_create_native_data_plane(monkeypatch, producer, consumer, async_chunk):
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner

    def cpu_init(self, config, device):
        self.vllm_config, self.model_config, self.device = config, config.model_config, device

    # Only native GPU allocation is substituted. Runner selection, the
    # topology's capability gate and payload-builder loading remain real.
    monkeypatch.setattr(GPUModelRunner, "__init__", cpu_init)
    for stage in (producer, consumer):
        processor = (
            stage.async_chunk_process_next_stage_input_func
            if async_chunk
            else stage.custom_process_next_stage_input_func
        )
        model_config = SimpleNamespace(
            stage_id=stage.stage_id,
            model_stage=stage.model_stage,
            async_chunk=async_chunk,
            supports_native_mrv2_data_plane=stage.supports_native_mrv2_data_plane,
            supports_resumable_speech=stage.supports_resumable_speech,
            requires_full_payload_input=stage.requires_full_payload_input,
            custom_process_next_stage_input_func=processor,
        )
        config = SimpleNamespace(
            model_config=model_config,
            parallel_config=SimpleNamespace(pipeline_parallel_size=1, prefill_context_parallel_size=1),
        )
        runner = OmniGPUModelRunner(config, torch.device("cpu"))
        plane = runner._omni_data_plane
        if not async_chunk and not stage.supports_native_mrv2_data_plane:
            assert plane is None
            continue
        assert plane is not None, f"stage {stage.stage_id} has no payload transport owner"
        try:
            assert plane._native_resumable is (async_chunk and stage.supports_resumable_speech)
            assert plane._can_send is (processor is not None)
            if stage is consumer and not async_chunk:
                assert stage.requires_full_payload_input, "consumer can run before its full payload arrives"
        finally:
            plane.close()


def test_nonreply_tp_rank_releases_terminal_without_materializing_output(plane, monkeypatch):
    from vllm.v1.executor import multiproc_executor

    from vllm_omni.worker.omni_ar_model_runner import OmniAsyncOutput

    plane._local_rank = 1
    request = _new_request()
    request.resumable = False
    plane.register_request(request)
    plane.reserve_outputs([request.req_id])

    # Native995 consumes AsyncModelRunnerOutput only on the replying TP0.
    # An uninitialized output would fail if TP1 tried to materialize it.
    deferred = object.__new__(OmniAsyncOutput)
    worker = object.__new__(multiproc_executor.WorkerProc)
    worker.worker = SimpleNamespace(sample_tokens=lambda: deferred)
    worker.rank, worker.use_async_scheduling, worker.worker_response_mq = 1, False, None
    monkeypatch.setattr(multiproc_executor, "get_watch_dog", lambda: SimpleNamespace(feed=lambda: None))
    # Upstream's RPC request tuple leads with the call id.
    worker._execute_worker_rpc((0, "sample_tokens", (), {}, 0))
    plane.request_terminal({request.req_id})

    assert not plane._native_outputs_in_flight
    assert not plane._native_terminal_pending
    assert not plane._native_requests
    assert plane.record.cleaned == [request.req_id]


@pytest.mark.parametrize("factory", ["from_base", "from_request"])
def test_native_request_preserves_streaming_flag_and_reference_audio(plane, factory):
    from vllm.v1.core.sched.output import NewRequestData

    from vllm_omni.core.sched.output import OmniNewRequestData
    from vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni import tts2code2wav_async_chunk

    base = NewRequestData(
        req_id="internal",
        prompt_token_ids=[0, 0],
        mm_features=[],
        sampling_params=SamplingParams(stop_token_ids=[6561]),
        pooling_params=None,
        block_ids=([],),
        num_computed_tokens=0,
        lora_request=None,
        # The pin made the full prefill token list a required field.
        prefill_token_ids=[0, 0],
    )
    owner = SimpleNamespace(
        **vars(base),
        request_id="internal",
        external_req_id="voice",
        resumable=True,
        _omni_segment_generation=7,
        model_intermediate_buffer={"codes": {"ref": [0.1, -0.1]}, "meta": {"ref_audio_sr": 16000}},
    )
    data = (
        OmniNewRequestData.from_base(base, owner)
        if factory == "from_base"
        else OmniNewRequestData.from_request(owner, ([],), prefill_token_ids=[0, 0])
    )
    plane.register_request(data)
    state = plane._native_requests["internal"]
    assert state.resumable is True
    assert data.segment_generation == state.segment_generation == 7
    state.accept_tokens([6561])
    snapshot = state.snapshot(include_token_history=True, sampled_token_ids=[6561])
    payload = tts2code2wav_async_chunk(
        SimpleNamespace(),
        {"codes": {"audio": torch.arange(7)}, "meta": {"native_duplex": True, "turn_end": True}},
        snapshot,
    )
    assert payload is not None and payload.meta.last_chunk is True
    assert payload.meta.ref_audio_sr == 16000
    torch.testing.assert_close(payload.codes.ref, torch.tensor([0.1, -0.1]))


def test_native_snapshot_distinguishes_fresh_samples_from_ledger_tail(plane):
    plane.register_request(_new_request())
    _complete(plane, [{"codes.audio": torch.tensor([[1]])}], token=2150)
    first = plane.record.batches[-1][0][0]
    assert first.sampled_token_ids == [2150]
    plane.complete_outputs(req_ids=["internal"], inter_stage_outputs=[{"meta.turn_end": True}], sampled_token_ids=[[]])
    next_snapshot = plane.record.batches[-1][0][0]
    assert next_snapshot.last_output_token_id == 2150
    assert next_snapshot.sampled_token_ids == []
    assert first.sampled_token_ids == [2150]


def test_release_skips_connectors_without_prefix_cleanup(plane):
    plane._omni_connector = SimpleNamespace()
    plane._request_ids_mapping = {}
    plane.register_request(_new_request())
    assert plane.release_shm_resources(["internal", "unknown"]) == 0
    assert not plane._deferred_shm_releases


@pytest.fixture
def mooncake_plane(plane, mocker, request):
    engine = mocker.patch.object(mooncake, "TransferEngine").return_value
    engine.initialize.return_value = engine.register_memory.return_value = 0
    cls = mooncake.MooncakeTransferEngineConnector
    mocker.patch.object(cls, "_init_listener")
    mocker.patch.object(cls, "_notify_listener")
    blocks = getattr(request, "param", 1)
    config = {"host": "127.0.0.1", "memory_pool_device": "cpu:0", "memory_pool_size": blocks * 4096}
    with cls(config) as connector:
        plane.__dict__.update(_omni_connector=connector, _stage_id=0, _request_ids_mapping={})
        yield plane, connector


@pytest.fixture
def pull_for_a() -> bytes:
    key = mooncake.MooncakeTransferEngineConnector._make_key("a_0_0", "0", "1")
    return msgspec.msgpack.encode(mooncake.MooncakeAgentMetadata("127.0.0.1", 1234, key, [1], [4]))


def test_release_reclaims_unread_mooncake_buffer_before_ttl(mooncake_plane):
    plane, connector = mooncake_plane
    data = torch.arange(128, dtype=torch.uint8)
    assert connector.put("0", "1", "a_0_0", data)[0]
    assert not connector.put("0", "1", "b_0_0", data)[0]
    assert plane.release_shm_resources(["a"]) == 1
    assert plane.release_shm_resources(["a", "unknown"]) == 0
    assert connector.put("0", "1", "b_0_0", data)[0]


def test_mooncake_release_before_late_pull(mooncake_plane, pull_for_a):
    plane, connector = mooncake_plane
    assert connector.put("0", "1", "a_0_0", torch.ones(1))[0]
    assert plane.release_shm_resources(["a"]) == 1
    assert connector.put("0", "1", "b_0_0", torch.ones(1))[0]
    responses: Queue[tuple[bytes, bytes]] = Queue()
    connector._handle_pull_request(responses, "", b"id", pull_for_a)
    assert responses.get_nowait()[1] == mooncake.TRANS_ERROR
    connector.engine.batch_transfer_sync_write.assert_not_called()
    assert not connector.allocator.free_blocks


def test_mooncake_release_waits_for_terminal_publication(mooncake_plane):
    plane, connector = mooncake_plane
    plane.register_request(_new_request())
    assert plane.release_shm_resources(["internal"]) == 0
    assert connector.put("0", "1", "external_0_0", torch.ones(1))[0]
    plane._cleanup_finished_entries(["internal"])
    assert not connector._local_buffers
    assert connector.allocator.free_blocks == [(0, 4096)]


def test_mooncake_release_preserves_external_owner(mooncake_plane):
    plane, connector = mooncake_plane
    offset = connector.allocator.alloc(128)
    with mooncake.ManagedBuffer(connector.allocator, offset, 128, connector.pool) as borrowed:
        assert connector.put("0", "1", "a_0_0", borrowed)[0]
        assert plane.release_shm_resources(["a"]) == 1
        assert not connector._local_buffers
        assert not connector.allocator.free_blocks
    assert connector.allocator.free_blocks == [(0, 4096)]


@pytest.mark.parametrize("mooncake_plane", [6], indirect=True)
def test_mooncake_release_matches_only_own_chunks(mooncake_plane):
    plane, connector = mooncake_plane
    for key in ("a@b_0_0", "a@b_0_12", "a@b_0_other_0_0", "a@b_1_0", "other_0_0"):
        assert connector.put("0", "1", key, torch.ones(1))[0]
    assert connector.put("1", "2", "a@b_0_0", torch.ones(1))[0]
    assert plane.release_shm_resources(["a@b"]) == 2
    assert set(connector._local_buffers) == {"a@b_0_other_0_0@0_1", "a@b_1_0@0_1", "other_0_0@0_1", "a@b_0_0@1_2"}


@pytest.mark.parametrize("mooncake_plane", [2], indirect=True)
@pytest.mark.parametrize("status", [0, -1, RuntimeError("write failed")])
def test_mooncake_release_during_pull(mooncake_plane, pull_for_a, status):
    plane, connector = mooncake_plane
    started, finish = threading.Event(), threading.Event()

    def write(*args):
        started.set()
        assert finish.wait(timeout=5)
        if isinstance(status, Exception):
            raise status
        return status

    connector.engine.batch_transfer_sync_write.side_effect = write
    assert connector.put("0", "1", "a_0_0", torch.ones(1))[0]
    assert connector.put("0", "1", "a_0_1", torch.ones(1))[0]
    responses: Queue[tuple[bytes, bytes]] = Queue()
    with ThreadPoolExecutor(max_workers=1) as executor:
        pull = executor.submit(connector._handle_pull_request, responses, "", b"id", pull_for_a)
        try:
            assert started.wait(timeout=5)
            duplicate: Queue[tuple[bytes, bytes]] = Queue()
            connector._handle_pull_request(duplicate, "", b"retry", pull_for_a)
            assert duplicate.get_nowait()[1] == mooncake.TRANS_ERROR
            assert connector.engine.batch_transfer_sync_write.call_count == 1
            connector.cleanup("a_0_0", "0", "1")
            assert plane.release_shm_resources(["a"]) == 1
            assert connector.allocator.free_blocks == [(4096, 4096)]
            assert connector.put("0", "1", "b_0_0", torch.ones(1))[0]
        finally:
            finish.set()
        pull.result(timeout=5)
    assert responses.get_nowait()[1] == (mooncake.TRANS_DONE if status == 0 else mooncake.TRANS_ERROR)
    assert plane.release_shm_resources(["a"]) == 0
    assert connector.allocator.free_blocks == ([(0, 4096)] if status == 0 else [])
    assert "b_0_0@0_1" in connector._local_buffers


@pytest.mark.parametrize("failure", [-1, RuntimeError("write failed")])
def test_mooncake_retry_after_failed_pull_releases_once(mooncake_plane, pull_for_a, mocker, failure):
    plane, connector = mooncake_plane
    free = mocker.spy(connector.allocator, "free")
    connector.engine.batch_transfer_sync_write.side_effect = [failure, 0]
    assert connector.put("0", "1", "a_0_0", torch.ones(1))[0]
    responses: Queue[tuple[bytes, bytes]] = Queue()

    connector._handle_pull_request(responses, "", b"id", pull_for_a)
    assert responses.get_nowait()[1] == mooncake.TRANS_ERROR
    assert plane.release_shm_resources(["a"]) == 0
    free.assert_not_called()

    connector._handle_pull_request(responses, "", b"retry", pull_for_a)
    assert responses.get_nowait()[1] == mooncake.TRANS_DONE
    assert plane.release_shm_resources(["a"]) == 0
    assert not connector._local_buffers
    free.assert_called_once_with(0, 4)


@pytest.mark.parametrize("cleanup_first", ["ttl", "explicit"])
def test_mooncake_cleanup_before_request_release(mooncake_plane, mocker, cleanup_first):
    plane, connector = mooncake_plane
    free = mocker.spy(connector.allocator, "free")
    assert connector.put("0", "1", "a_0_0", torch.ones(1))[0]
    assert connector._unread_chunks

    if cleanup_first == "ttl":
        clock = mocker.patch.object(mooncake, "_time_mod")
        clock.monotonic.return_value = time.monotonic() + connector.buffer_ttl_seconds + 1
        connector._cleanup_stale_buffers()
    else:
        connector.cleanup("a_0_0", "0", "1")

    assert not connector._unread_chunks
    assert not connector._local_buffers
    assert plane.release_shm_resources(["a"]) == 0
    free.assert_called_once()
    assert connector.allocator.free_blocks == [(0, 4096)]


def test_mooncake_release_and_ttl_reclaim_once(mooncake_plane):
    plane, connector = mooncake_plane
    assert connector.put("0", "1", "a_0_0", torch.ones(1))[0]
    connector.buffer_ttl_seconds = 1e-9
    with ThreadPoolExecutor(max_workers=1) as executor:
        sweep = executor.submit(connector._cleanup_stale_buffers)
        plane.release_shm_resources(["a"])
        sweep.result(timeout=5)
    assert plane.release_shm_resources(["a"]) == 0
    assert connector.allocator.free_blocks == [(0, 4096)]


@pytest.mark.parametrize("mooncake_plane", [2], indirect=True)
def test_mooncake_duplicate_put_cannot_replace_active_source(mooncake_plane, pull_for_a):
    plane, connector = mooncake_plane
    data = torch.ones(1)
    assert connector.put("0", "1", "a_0_0", data)[0]

    duplicate = []

    def write(*args):
        duplicate.append(connector.put("0", "1", "a_0_0", data)[0])
        return 0

    connector.engine.batch_transfer_sync_write.side_effect = write
    connector._handle_pull_request(Queue(), "", b"id", pull_for_a)
    assert duplicate == [False]
    assert plane.release_shm_resources(["a"]) == 0
    assert connector.allocator.free_blocks == [(0, 8192)]


def test_release_reclaims_segments_no_downstream_stage_consumed(plane):
    """A text-only request never runs the Talker, so the producer must unlink."""
    ext_id = f"release_{uuid.uuid4().hex}"
    connector = SharedMemoryConnector({"stage_id": 0})
    # The sender refuses a put to a stage with no visible peer, so keep a stage-1 receiver alive.
    downstream = SharedMemoryConnector({"stage_id": 1})
    plane.__dict__.update(_omni_connector=connector, _stage_id=0, _request_ids_mapping={})
    plane.register_request(_new_request(external_req_id=ext_id))
    sibling_key = f"{ext_id}_1_0_0"
    try:
        for key in (f"{ext_id}_0_0", sibling_key):
            assert connector.put("0", "1", key, key)[0]

        # Released while the terminal marker is still unsent: nothing yet.
        assert plane.release_shm_resources([ext_id]) == 0
        assert f"{ext_id}_0_0" in connector._pending_keys
        assert connector.put("0", "1", f"{ext_id}_0_1", "finish")[0]
        plane._cleanup_finished_entries(["internal"])

        assert not plane._deferred_shm_releases
        assert not any(k.startswith(f"{ext_id}_0_") for k in connector._pending_keys)
        assert connector.get("0", "1", f"{ext_id}_0_1") is None
        assert connector.get("0", "1", sibling_key)[0] == sibling_key

        assert connector.put("0", "1", f"{ext_id}_0_2", "late")[0]
        assert plane.release_shm_resources([ext_id, "unknown"]) == 1
    finally:
        downstream.close()
        connector.close()


@pytest.fixture
def nixl_sender_cls(monkeypatch):
    """NixlConnector with the optional NIXL dependency stubbed out."""
    import sys
    import types

    class _FakeNixlAgent:
        def __init__(self, name, config=None):
            self.name = name
            self.registered = []

        def get_reg_descs(self, regions, memory_type):
            return ("reg", tuple(regions), memory_type)

        def register_memory(self, descs, backends=None):
            self.registered.append(descs)

        def deregister_memory(self, descs):
            if descs in self.registered:
                self.registered.remove(descs)

        def get_agent_metadata(self):
            return f"agent-metadata-{self.name}".encode()

    stub = types.ModuleType("vllm.distributed.nixl_utils")
    setattr(stub, "NixlWrapper", _FakeNixlAgent)
    setattr(stub, "nixl_agent_config", None)
    monkeypatch.setitem(sys.modules, "vllm.distributed.nixl_utils", stub)

    from vllm_omni.distributed.omni_connectors.connectors.nixl_connector import NixlConnector

    return NixlConnector


def test_release_reclaims_unread_nixl_payloads_when_request_finishes(plane, nixl_sender_cls):
    from vllm_omni.distributed.omni_connectors.connectors.nixl_connector import (
        _GET_META_MSG,
        _META_NOT_FOUND,
        _XFER_DONE_MSG,
    )

    ext_id = f"release_{uuid.uuid4().hex}"
    other_id = f"release_{uuid.uuid4().hex}"
    connector = nixl_sender_cls({"stage_id": 0, "role": "sender", "host": "127.0.0.1", "zmq_port": 0})
    plane.__dict__.update(_omni_connector=connector, _stage_id=0, _request_ids_mapping={})
    plane.register_request(_new_request(external_req_id=ext_id))
    unread_key = f"{ext_id}_0_0"
    claimed_key = f"{ext_id}_0_1"
    sibling_keys = [f"{ext_id}_1_0", f"{other_id}_0_0"]
    try:
        for key in (unread_key, claimed_key, *sibling_keys):
            assert connector.put("0", "1", key, torch.ones(2))[0]
        reply = connector._handle_handshake_message(
            _GET_META_MSG + msgspec.msgpack.encode({"key": claimed_key, "claim_id": "claim-1"})
        )
        assert reply != _META_NOT_FOUND
        assert connector._pending[claimed_key].claims == {"claim-1"}
        assert len(connector._agent.registered) == 4

        assert plane.release_shm_resources([ext_id]) == 0
        assert plane._deferred_shm_releases == {ext_id}
        assert unread_key in connector._pending
        assert len(connector._agent.registered) == 4

        plane._cleanup_finished_entries(["internal"])

        assert not plane._deferred_shm_releases
        assert unread_key not in connector._pending
        assert unread_key not in connector._published
        assert claimed_key in connector._pending
        assert connector._pending[claimed_key].claims == {"claim-1"}
        for key in sibling_keys:
            assert key in connector._pending
        assert len(connector._agent.registered) == len(connector._registered_descs) == 3

        generation = connector._pending[claimed_key].generation
        connector._handle_handshake_message(
            _XFER_DONE_MSG
            + msgspec.msgpack.encode({"key": claimed_key, "generation": generation, "claim_id": "claim-1"})
        )
        assert claimed_key not in connector._pending
        assert claimed_key not in connector._published
        assert len(connector._agent.registered) == len(connector._registered_descs) == 2

        late_key = f"{ext_id}_0_2"
        assert connector.put("0", "1", late_key, torch.ones(2))[0]
        assert plane.release_shm_resources([ext_id, "unknown"]) == 1
        assert late_key not in connector._pending
        assert not plane._deferred_shm_releases
        assert len(connector._agent.registered) == len(connector._registered_descs) == 2
    finally:
        for pending in connector._pending.values():
            pending.claims.clear()
        connector.close()


def test_release_ignores_connectors_without_prefix_cleanup(plane):
    calls = []

    class _ExactCleanupConnector:
        def cleanup(self, request_id):
            calls.append(request_id)

    plane.__dict__.update(_omni_connector=_ExactCleanupConnector(), _stage_id=0, _request_ids_mapping={})
    assert plane.release_shm_resources(["req"]) == 0
    assert calls == []


@pytest.mark.parametrize("typed_payload", [False, True])
def test_native_perf_tags_survive_deferred_cohort_wire_and_shared_payload(raw_plane, typed_payload):
    """Frozen tags survive dict and native Struct builders without shared-state mutation."""
    from vllm_omni.data_entry_keys import CodesStruct, OmniPayloadStruct
    from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
    from vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni import _MiniCPMO45MetaStruct
    from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner
    from vllm_omni.worker.scheduling_metadata_adapter import DefaultSchedulingMetadataAdapter

    shared = (
        OmniPayloadStruct(
            codes=CodesStruct(audio=torch.tensor([1, 2])),
            meta=_MiniCPMO45MetaStruct(duplex_turn_id=7, duplex_epoch=3),
        )
        if typed_payload
        else {"codes": {"audio": [1, 2]}, "meta": {"duplex_turn_id": 7, "duplex_epoch": 3}}
    )
    shared_meta = shared.meta if typed_payload else shared["meta"]
    first, second = {"duplex": {"perf_chunk": [3, 7]}}, {"duplex": {"perf_chunk": [4, 2]}}
    req_ids = ["first", "second", "unmeasured"]
    for req_id in req_ids:
        raw_plane.register_request(_new_request(req_id, req_id))
    # Exercise the actual synchronous capture boundary before the async handoff.
    runner = object.__new__(OmniGPUModelRunner)
    runner._omni_data_plane = raw_plane
    runner.req_states = SimpleNamespace(req_id_to_index={rid: i for i, rid in enumerate(req_ids)})
    runner.model_state = SimpleNamespace(intermediate_buffer=SimpleNamespace(buffers=[first, second, {}]))
    output = OmniModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[21], [22], [23]],
        prompt_logprobs_dict={},
        inter_stage_outputs=[shared] * 3,
        sampled_token_ids_materialized=True,
    )
    runner._reserve_native_data_plane_outputs(output)
    # Leave the completed batch queued while a later scheduler update mutates
    # the same nested buffers. The old payload must keep its producing tags.
    from queue import Queue

    raw_plane._native_output_queue = Queue()
    raw_plane.publish_output(output)
    first["duplex"]["perf_chunk"][:] = [3, 8]
    second["duplex"]["perf_chunk"][:] = [4, 3]
    batch = raw_plane._native_output_queue.get_nowait()
    raw_plane._omni_connector = object()
    raw_plane._request_ids_mapping = {}
    raw_plane._stage_id, raw_plane._next_stage_id = 1, 2
    raw_plane._pending_save_reqs = {}
    raw_plane._pending_save_counts = defaultdict(int)
    raw_plane._save_work_available = threading.Event()
    raw_plane._lock = threading.RLock()
    raw_plane._custom_process_batch_func = None
    raw_plane._custom_process_func = None
    raw_plane.is_data_transfer_rank = lambda: True
    raw_plane._return_stage_payload = lambda *_args: False
    # Reuse one builder result to expose accidental in-place metadata stamping.
    raw_plane._build_custom_process_payload = lambda **_kwargs: shared
    entries, _ = raw_plane._build_chunk_entries(
        req_ids=batch.req_ids,
        inter_stage_outputs=batch.inter_stage_outputs,
        sampled_token_ids=batch.sampled_token_ids,
        terminal_req_ids=set(),
        perf_chunks=batch.perf_chunks,
    )
    assert raw_plane.send_chunks(entries, propagate_errors=True, wait_for_delivery=False) == 3

    serializer = OmniSerializer
    adapter = DefaultSchedulingMetadataAdapter()
    expected = {"first": (3, 7), "second": (4, 2)}
    for req_id in req_ids:
        task = raw_plane._pending_save_reqs[req_id][0]
        payload = task["data"]
        received = serializer.deserialize(serializer.serialize(payload))
        update = adapter.extract(received, model_mode="generation")
        if req_id in expected:
            assert update.duplex_perf_chunk == expected[req_id]
            assert payload is not shared and payload["meta"] is not shared_meta
        else:
            assert update is not None and update.duplex_perf_chunk is None
            assert payload is shared
        assert received["meta"]["duplex_turn_id"] == 7
        assert received["meta"]["duplex_epoch"] == 3
    if typed_payload:
        assert shared.meta.duplex_perf_chunk is None
        assert shared.meta.duplex_turn_id == 7 and shared.meta.duplex_epoch == 3
        torch.testing.assert_close(shared.codes.audio, torch.tensor([1, 2]))
    else:
        assert shared == {"codes": {"audio": [1, 2]}, "meta": {"duplex_turn_id": 7, "duplex_epoch": 3}}


@pytest.mark.parametrize("resumable", [False, True])
@pytest.mark.parametrize("num_computed_tokens", [0, 3])
@pytest.mark.parametrize("new_segment", [False, True])
def test_reregister_preserves_preemption_but_replaces_resumable_segment(
    plane, resumable, num_computed_tokens, new_segment
):
    plane._native_resumable = True
    initial = _new_request()
    initial.resumable = resumable
    initial.segment_generation = 0
    plane.register_request(initial)
    previous = plane._native_requests["internal"]
    previous.output_token_ids = [21]
    plane.reserve_outputs(["internal"])
    pending = plane._uncommitted_payloads.get("internal")
    replacement = _new_request()
    replacement.resumable = resumable
    replacement.segment_generation = int(new_segment)
    replacement.prompt_token_ids = [71, 72]
    replacement.additional_information = {"new_segment": True}
    replacement.model_intermediate_buffer = {"embed": "new"}
    replacement.num_computed_tokens = num_computed_tokens
    plane.register_request(replacement)
    current = plane._native_requests["internal"]
    if resumable and new_segment:
        assert current is not previous
        assert current.prompt_token_ids == [71, 72]
        assert current.additional_information == {"new_segment": True}
        assert current.model_intermediate_buffer == {"embed": "new"}
        assert current.num_computed_tokens == num_computed_tokens
        assert current.output_token_ids == []
    else:
        assert current is previous
        assert current.output_token_ids == [21]
    assert plane._native_outputs_in_flight["internal"] == 1
    assert plane._uncommitted_payloads.get("internal") is pending


def test_resumable_prefill_replay_after_preemption_stays_aligned(plane):
    from vllm_omni.model_executor.stage_input_processors.qwen3_omni import thinker2talker_async_chunk

    plane._native_resumable = plane.uses_dflash = True
    plane._send_side_request_payload = {}
    plane.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            im_start_token_id=151644,
            user_token_id=872,
            talker_config=SimpleNamespace(accept_hidden_layer=24),
            thinker_config=SimpleNamespace(audio_token_id=151675, image_token_id=151655, video_token_id=151656),
        )
    )
    request = _new_request()
    request.prompt_token_ids = [151644, 872, 198, 13, 151645, 198, 151644, 77091, 198]
    request.segment_generation = 0
    request.num_computed_tokens = 0
    plane.register_request(request)
    state = plane._native_requests["internal"]
    rows = torch.arange(9 * 16, dtype=torch.float32).reshape(9, 16)
    hidden = torch.arange(9 * 8, dtype=torch.float32).reshape(9, 8)

    def prefill(start, end):
        payload = {"hidden_states": {"layers": {0: rows[start:end], 24: hidden[start:end]}}, "embed": {}}
        assert thinker2talker_async_chunk(plane, payload, state.snapshot(include_token_history=True)) is None

    prefill(0, 3)
    plane.reserve_outputs(["internal"])
    queue = plane._uncommitted_payloads["internal"]
    # Same generation, but vLLM reset the computed position for recomputation.
    plane.register_request(request)
    assert plane._native_requests["internal"] is state
    assert plane._native_outputs_in_flight["internal"] == 1
    assert plane._uncommitted_payloads["internal"] is queue
    prefill(0, 4)
    prefill(4, 9)
    tokens = [1000, 1001]
    decode_rows = torch.ones(2, 16)
    chunk = thinker2talker_async_chunk(
        plane,
        {
            "hidden_states": {"layers": {0: decode_rows}},
            "meta": {"decode_span": True, "committed_token_count": 2},
            "ids": {"output": tokens},
        },
        state.snapshot(include_token_history=True),
        new_token_ids=tokens[1:],
    )
    assert chunk.ids.prompt == request.prompt_token_ids
    torch.testing.assert_close(chunk.embed.prefill[:-1], rows)
    torch.testing.assert_close(chunk.hidden_states.output, hidden)
    assert chunk.embed.prefill.shape[0] == len(chunk.ids.prompt) + 1


def test_record_permanent_send_failure_avoids_duplicate_and_falls_back_on_sink_error(raw_plane):
    raw_plane._lock = threading.RLock()
    sink_outputs: list[OmniConnectorOutput] = []
    raw_plane._omni_connector_output_sink = sink_outputs.append

    raw_plane._record_permanent_send_failure("r-sink", 2, "bad input")
    assert len(sink_outputs) == 1
    assert sink_outputs[0].permanent_send_failures == {"r-sink": (2, "bad input")}
    assert not getattr(raw_plane, "_permanent_send_failures", None)

    def broken_sink(_output: OmniConnectorOutput) -> None:
        raise RuntimeError("sink down")

    raw_plane._omni_connector_output_sink = broken_sink
    raw_plane._record_permanent_send_failure("r-fallback", 5, "retry exhausted")
    assert raw_plane._permanent_send_failures == {"r-fallback": (5, "retry exhausted")}


@pytest.mark.parametrize("preceding_rejected_request", [False, True])
def test_runner_isolates_client_error_and_preserves_meta_prompt_ids(raw_plane, preceding_rejected_request):
    from vllm_omni.data_entry_keys import CodesStruct, MetaStruct, OmniPayloadStruct, to_dict
    from vllm_omni.errors import OmniClientError

    def custom_chunk_processor(transfer_manager, multimodal_output, request, is_finished=False):
        ext_id = request.external_req_id
        state = transfer_manager.request_payload.setdefault(ext_id, {})
        if state.get("rejected"):
            return None
        if "stream" not in state:
            if request.model_intermediate_buffer.get("output_type") != "both":
                state["rejected"] = True
                raise OmniClientError("audio streaming requires output_type='both'")
            state["stream"] = {
                "audio_seed": request.model_intermediate_buffer["audio_seed"],
                "chunk_seq": 0,
            }
        stream = state["stream"]
        pending = transfer_manager.code_prompt_token_ids[ext_id]
        audio = (multimodal_output or {}).get("codes", {}).get("audio")
        if audio is not None:
            pending.extend(audio.cpu().tolist())
        finished = bool(is_finished or request.is_finished())
        if not finished and len(pending) <= 30:
            return None
        if finished:
            chunk, pending[:] = list(pending), []
        else:
            chunk, pending[:] = pending[:30], pending[30:]
        payload = OmniPayloadStruct(
            codes=CodesStruct(audio=torch.tensor(chunk, dtype=torch.long).reshape(-1, 1)),
            meta=MetaStruct(
                finished=torch.tensor(finished, dtype=torch.bool),
                stream_finished=torch.tensor(finished, dtype=torch.bool),
                next_stage_prompt_ids=[0] if chunk else [],
                chunk_seq=stream["chunk_seq"],
                audio_seed=stream["audio_seed"],
            ),
        )
        stream["chunk_seq"] += 1
        return payload

    plane = raw_plane
    plane._custom_process_func = custom_chunk_processor
    plane._omni_connector = SimpleNamespace(config={})
    plane._code_prompt_token_ids = defaultdict(list)
    plane.request_payload = {}
    plane._request_ids_mapping = {}
    plane._return_stage_payload = lambda *args: False
    payloads = []

    def enqueue(snapshot, payload, **kwargs):
        plane._put_req_chunk[snapshot.external_req_id] += 1
        payloads.append(payload)
        return True, None

    plane._enqueue_chunk_payload = enqueue
    request = _new_request()
    request.resumable = False
    request.model_intermediate_buffer = {"output_type": "both", "audio_seed": 42}
    if preceding_rejected_request:
        plane._lock = threading.RLock()
        failures: list[OmniConnectorOutput] = []
        plane._omni_connector_output_sink = failures.append
        rejected = _new_request("rejected", "rejected-external")
        rejected.resumable = False
        rejected.model_intermediate_buffer = {"output_type": "text"}
        plane.register_request(rejected)
        plane.reserve_outputs([rejected.req_id])
        _complete(plane, [{"codes.audio": torch.empty(0, dtype=torch.long)}], req=rejected.req_id)
        [failure] = failures
        assert "output_type='both'" in failure.permanent_send_failures[rejected.req_id][1]
        assert not getattr(plane, "_permanent_send_failures", None)
        plane.request_terminal({rejected.req_id})
        assert len(failures) == 1
        assert not payloads
        assert not plane._native_requests
    plane.register_request(request)
    for offset in (0, 30):
        plane.reserve_outputs([request.req_id])
        _complete(plane, [{"codes.audio": torch.arange(offset, offset + 30)}])
    assert len(payloads) == 1
    plane.request_terminal({request.req_id})
    assert [p.meta.chunk_seq for p in payloads] == [0, 1]
    assert [bool(p.meta.finished) for p in payloads] == [False, True]
    assert [p.meta.audio_seed for p in payloads] == [42, 42]
    assert torch.cat([p.codes.audio for p in payloads]).flatten().tolist() == list(range(60))
    plane._model_mode = "generation"
    updates = [plane._extract_scheduling_metadata_update(to_dict(payload)) for payload in payloads]
    assert [update.prompt_token_ids for update in updates] == [(0,), (0,)]
    assert [update.input_terminal for update in updates] == [False, True]


def test_supports_pending_generation_holds_next_chunk_until_pending_clears():
    plane = object.__new__(OmniRunnerDataPlane)
    model_config = SimpleNamespace(
        stage_id=1,
        async_chunk=True,
        worker_type="generation",
        stage_connector_config=None,
        custom_process_next_stage_input_func=None,
        supports_pending_generation=True,
    )
    plane.init_omni_connectors(model_config=model_config)
    plane._supports_pending_generation = True
    plane._stage_id = 1
    plane._model_mode = "generation"
    plane._async_chunk = True

    store: dict[str, dict[str, Any]] = {
        "ext_0_0": {"codes": {"audio": torch.tensor([1, 2], dtype=torch.long)}, "meta": {"finished": False}},
        "ext_0_1": {"codes": {"audio": torch.tensor([3, 4], dtype=torch.long)}, "meta": {"finished": True}},
    }

    class _FakeConnector:
        def get(self, from_stage, to_stage, get_key, metadata=None):
            del from_stage, to_stage, metadata
            data = store.pop(get_key, None)
            return None if data is None else (data, 1)

    plane._omni_connector = _FakeConnector()
    plane.register_chunk_recv(OmniChunkRecvHandle(request_id="req-1", external_req_id="ext"))

    # Chunk 0 arrives and is drained to the scheduler.
    assert plane._poll_single_request("req-1") is True
    assert plane.get_omni_connector_output() is not None

    # Popping chunk 0 arms the recv hold atomically; chunk 1 must stay buffered in connector.
    chunk0 = plane.pop_local_stage_payload("req-1")
    assert chunk0 is not None
    assert "req-1" in plane._pending_generation_recv_hold
    assert plane._poll_single_request("req-1") is False
    assert "ext_0_1" in store

    # While model reports req-1 as pending_generation, recv remains held.
    plane._work_available.clear()
    plane.update_pending_generation_recv_hold(["req-1"], {"req-1"})
    assert not plane._work_available.is_set()
    assert plane._poll_single_request("req-1") is False
    assert "ext_0_1" in store

    # Once pending_generation clears, hold releases and wakes recv for chunk 1.
    plane.update_pending_generation_recv_hold(["req-1"], set())
    assert plane._work_available.is_set()
    assert "req-1" not in plane._pending_generation_recv_hold
    assert plane._poll_single_request("req-1") is True
    assert "ext_0_1" not in store

    # Re-pop chunk 1 to arm hold, then verify cleanup clears it.
    assert plane.pop_local_stage_payload("req-1") is not None
    assert "req-1" in plane._pending_generation_recv_hold
    plane.cleanup_finished_request("req-1")
    assert "req-1" not in plane._pending_generation_recv_hold


def test_data_plane_exposes_scheduler_max_num_seqs():
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=24),
        speculative_config=None,
    )
    model_config = SimpleNamespace(
        stage_id=0,
        async_chunk=True,
        worker_type="ar",
        stage_connector_config=None,
        custom_process_next_stage_input_func=None,
        supports_resumable_speech=False,
        supports_pending_generation=False,
    )
    dp = OmniRunnerDataPlane(vllm_config, model_config)
    try:
        assert dp.scheduler_max_num_seqs == 24
        assert dp._supports_pending_generation is False
    finally:
        dp._stop_output_worker()


@pytest.mark.parametrize("method", ["request_terminal", "abort_requests"])
def test_resumable_terminal_clears_resumable_flag_for_personaplex_flush(raw_plane, method):
    from vllm_omni.model_executor.stage_input_processors.personaplex import talker2code2wav_async_chunk

    raw_plane._custom_process_func = talker2code2wav_async_chunk
    raw_plane._custom_process_batch_func = None
    raw_plane._omni_connector = SimpleNamespace(config={"extra": {"codec_chunk_frames": 5}})
    raw_plane._request_ids_mapping = {}
    raw_plane.request_payload = {}
    raw_plane._return_stage_payload = lambda *args: False
    emitted: list[Any] = []

    def enqueue(snapshot, payload, **kw):
        del snapshot, kw
        emitted.append(payload)
        return True, None

    raw_plane._enqueue_chunk_payload = enqueue

    req = _new_request()
    req.resumable = True
    raw_plane.register_request(req)
    for base in (0, 8):
        frame = torch.arange(base, base + 8, dtype=torch.long).reshape(1, 8)
        _complete(raw_plane, [{"codes.audio": frame}])
    assert len(emitted) == 2
    assert all(not bool(p.meta.finished) for p in emitted)

    getattr(raw_plane, method)({req.req_id})
    assert bool(emitted[-1].meta.finished) is True
    assert emitted[-1].codes is not None and emitted[-1].codes.audio.numel() == 8


def test_commit_resumable_outputs_preserves_resumable_flag_and_perf_chunk(plane):
    from vllm_omni.core.sched.output import OmniChunkCommit

    plane._native_resumable = True
    plane._code_prompt_token_ids = {}
    plane.register_request(_new_request())

    output = OmniModelRunnerOutput(
        req_ids=["internal"],
        sampled_token_ids=[[21]],
        prompt_logprobs_dict={},
        inter_stage_outputs=[{"codes.audio": torch.tensor([[21]])}],
    )
    output._duplex_perf_chunks = {"internal": (2, 7)}
    plane.reserve_outputs(["internal"])
    plane.publish_output(output)

    plane.commit_resumable_outputs([OmniChunkCommit("internal", [21], segment_finished=True, request_finished=False)])
    [(snapshot, _payload)] = plane.record.batches[-1]
    assert snapshot.resumable is True
    assert snapshot._omni_duplex_perf_chunk == (2, 7)

    # Checkpoint rollback clears buffered perf_chunks alongside uncommitted payloads.
    second = OmniModelRunnerOutput(
        req_ids=["internal"],
        sampled_token_ids=[[22]],
        prompt_logprobs_dict={},
        inter_stage_outputs=[{"codes.audio": torch.tensor([[22]])}],
    )
    second._duplex_perf_chunks = {"internal": (2, 8)}
    plane.reserve_outputs(["internal"])
    plane.publish_output(second)
    plane.reset_request_checkpoint("internal", target_tokens=2)
    assert list(plane._uncommitted_payloads["internal"]) == []
    assert list(plane._uncommitted_perf_chunks["internal"]) == []


def _real_cleanup_plane(
    *,
    stage_id: int = 0,
    async_chunk: bool = True,
    native_resumable: bool = False,
) -> OmniRunnerDataPlane:
    plane = _bare_plane()
    plane.init_omni_connectors(
        model_config=SimpleNamespace(
            stage_id=stage_id,
            async_chunk=async_chunk,
            worker_type="ar",
            stage_connector_config=None,
            custom_process_next_stage_input_func=None,
        )
    )
    plane._native_resumable = native_resumable
    plane._uncommitted_perf_chunks = {}
    return plane


def test_scalar_omni_client_error_cleans_external_state_and_allows_retry():
    from vllm_omni.errors import OmniClientError

    def processor(transfer_manager, multimodal_output, request, is_finished=False):
        del multimodal_output
        ext_id = request.external_req_id
        state = transfer_manager.request_payload.setdefault(ext_id, {"terminal_sent": False})
        if state["terminal_sent"]:
            return None
        if not (is_finished or request.is_finished()):
            return None
        state["terminal_sent"] = True
        if not request.output_token_ids:
            raise OmniClientError(f"no valid stream tokens for request {ext_id}")
        return {
            "codes": {"audio": torch.tensor([request.output_token_ids], dtype=torch.long)},
            "meta": {"finished": torch.tensor(True)},
        }

    processor._requires_full_token_history = True  # type: ignore[attr-defined]
    plane = _real_cleanup_plane()
    plane._custom_process_func = processor
    plane._custom_process_batch_func = None
    plane._omni_connector = SimpleNamespace(config={})
    failures: list[OmniConnectorOutput] = []
    plane._omni_connector_output_sink = failures.append
    emitted: list[Any] = []

    def enqueue(snapshot, payload, **kw):
        del snapshot, kw
        emitted.append(payload)
        return True, None

    plane._enqueue_chunk_payload = enqueue

    # Failing prior to first enqueue must preserve client_index and still clean external-ID state.
    empty_req = _new_request("req-empty", "ext-empty")
    empty_req.resumable = False
    empty_req.client_index = 1
    plane.register_request(empty_req)
    plane.request_terminal({"req-empty"})
    assert len(failures) == 1
    assert failures[0].permanent_send_failures["req-empty"][0] == 1
    assert "no valid stream tokens" in failures[0].permanent_send_failures["req-empty"][1]
    assert emitted == []
    assert "ext-empty" not in plane.request_payload
    assert "req-empty" not in plane._request_ids_mapping

    # A retry reusing the same external ID must not hit stale processor state.
    retry_req = _new_request("req-retry", "ext-empty")
    retry_req.resumable = False
    retry_req.client_index = 1
    plane.register_request(retry_req)
    plane.complete_outputs(req_ids=["req-retry"], inter_stage_outputs=None, sampled_token_ids=[[7]])
    plane.request_terminal({"req-retry"})
    assert len(failures) == 1
    assert len(emitted) == 1
    assert emitted[0]["codes"]["audio"].tolist() == [[7]]
    assert bool(emitted[0]["meta"]["finished"]) is True
    assert "ext-empty" not in plane.request_payload
    assert "req-retry" not in plane._request_ids_mapping


@pytest.mark.parametrize("allow_retry", [False, True])
def test_send_chunks_batch_func_raised_omni_client_error_retry_gate(allow_retry: bool):
    from vllm_omni.errors import OmniClientError

    plane = _real_cleanup_plane()
    good_calls = 0

    def batch_builder(*, transfer_manager, pooling_outputs, requests, is_finished):
        nonlocal good_calls
        del pooling_outputs, is_finished
        out = []
        for req in requests:
            if req.request_id == "good":
                good_calls += 1
                transfer_manager.code_prompt_token_ids[req.external_req_id].append([good_calls])
                out.append({"codes": {"audio": torch.tensor([good_calls])}, "meta": {"finished": False}})
            else:
                transfer_manager.request_payload[req.external_req_id] = {"stale": True}
                raise OmniClientError("bad batch item")
        return out

    if allow_retry:
        batch_builder.supports_per_item_error_retry = True  # type: ignore[attr-defined]
    plane._custom_process_batch_func = batch_builder
    plane._omni_connector = SimpleNamespace(config={})
    failures: list[OmniConnectorOutput] = []
    plane._omni_connector_output_sink = failures.append
    published: list[str] = []

    def enqueue(snapshot, payload, **kw):
        del payload, kw
        published.append(snapshot.req_id)
        return True, None

    plane._enqueue_chunk_payload = enqueue

    good_req = _new_request("good", "ext-good")
    good_req.resumable = False
    good_req.client_index = 0
    bad_req = _new_request("bad", "ext-bad")
    bad_req.resumable = False
    bad_req.client_index = 2
    plane.register_request(good_req)
    plane.register_request(bad_req)

    good_snap = plane._native_requests["good"].snapshot(include_token_history=False)
    bad_snap = plane._native_requests["bad"].snapshot(include_token_history=False)

    if not allow_retry:
        with pytest.raises(OmniClientError, match="bad batch item"):
            plane.send_chunks([(good_snap, None), (bad_snap, None)], propagate_errors=True)
        # Healthy sibling must NOT be replayed without explicit opt-in.
        assert good_calls == 1
        assert plane.code_prompt_token_ids["ext-good"] == [[1]]
        assert plane.send_chunks([(good_snap, None), (bad_snap, None)], propagate_errors=False) == 0
        assert good_calls == 2
        return

    count = plane.send_chunks([(bad_snap, None), (good_snap, None)], propagate_errors=True)
    assert count == 1
    assert published == ["good"]
    assert plane._native_requests["bad"].skip_chunk_send is True
    assert plane._native_requests["good"].skip_chunk_send is False
    assert len(failures) == 1
    assert failures[0].permanent_send_failures["bad"][0] == 2
    assert "bad batch item" in failures[0].permanent_send_failures["bad"][1]
    assert "ext-bad" in plane.request_payload
    plane.cleanup_finished_request("bad")
    assert "ext-bad" not in plane.request_payload
    assert "bad" not in plane._request_ids_mapping


def test_send_chunks_batch_func_per_item_omni_client_error_does_not_replay_stateful_sibling():
    from vllm_omni.errors import OmniClientError

    plane = _real_cleanup_plane()
    good_calls = 0

    def stateful_batch_builder(*, transfer_manager, pooling_outputs, requests, is_finished):
        nonlocal good_calls
        del pooling_outputs, is_finished
        out = []
        for req in requests:
            if req.request_id == "good":
                good_calls += 1
                transfer_manager.code_prompt_token_ids[req.external_req_id].append([good_calls])
                out.append({"codes": {"audio": torch.tensor([good_calls])}, "meta": {"finished": False}})
            else:
                transfer_manager.request_payload[req.external_req_id] = {"stale": True}
                out.append(OmniClientError("bad batch item"))
        return out

    plane._custom_process_batch_func = stateful_batch_builder
    plane._omni_connector = SimpleNamespace(config={})
    failures: list[OmniConnectorOutput] = []
    plane._omni_connector_output_sink = failures.append
    published: list[tuple[str, int]] = []

    def enqueue(snapshot, payload, **kw):
        del kw
        published.append((snapshot.req_id, int(payload["codes"]["audio"].item())))
        return True, None

    plane._enqueue_chunk_payload = enqueue

    good_req = _new_request("good", "ext-good")
    good_req.resumable = False
    good_req.client_index = 0
    bad_req = _new_request("bad", "ext-bad")
    bad_req.resumable = False
    bad_req.client_index = 3
    plane.register_request(good_req)
    plane.register_request(bad_req)

    good_snap = plane._native_requests["good"].snapshot(include_token_history=False)
    bad_snap = plane._native_requests["bad"].snapshot(include_token_history=False)
    # Place stateful "good" BEFORE "bad": good must be mutated and emitted exactly once.
    count = plane.send_chunks([(good_snap, None), (bad_snap, None)], propagate_errors=True)

    assert count == 1
    assert good_calls == 1
    assert plane.code_prompt_token_ids["ext-good"] == [[1]]
    assert published == [("good", 1)]
    assert plane._native_requests["good"].skip_chunk_send is False
    assert plane._native_requests["bad"].skip_chunk_send is True
    assert len(failures) == 1
    assert failures[0].permanent_send_failures["bad"][0] == 3
    assert "bad batch item" in failures[0].permanent_send_failures["bad"][1]
    plane.cleanup_finished_request("bad")
    assert "ext-bad" not in plane.request_payload
    assert "bad" not in plane._request_ids_mapping


def test_register_request_updates_resumable_session_final_non_resumable_segment():
    from vllm_omni.core.sched.output import OmniChunkCommit

    plane = _real_cleanup_plane(stage_id=0, async_chunk=True, native_resumable=True)
    plane._custom_process_func = lambda transfer_manager, pooling_output, request, is_finished=False: {
        "codes": {"audio": torch.tensor(request.prompt_token_ids, dtype=torch.long)},
        "meta": {"finished": bool(is_finished), "resumable": bool(request.resumable)},
    }
    plane._omni_connector = SimpleNamespace(config={})
    enqueued: list[dict] = []

    def enqueue(snapshot, payload, **kw):
        del snapshot, kw
        enqueued.append(payload)
        return True, None

    plane._enqueue_chunk_payload = enqueue

    seg0 = _new_request("req-final-seg", "ext-final-seg")
    seg0.prompt_token_ids = [10, 11]
    seg0.resumable = True
    seg0.segment_generation = 0
    plane.register_request(seg0)
    assert "req-final-seg" in plane._uncommitted_payloads

    # Final segment bumps segment_generation and turns resumable=False.
    seg1 = _new_request("req-final-seg", "ext-final-seg")
    seg1.prompt_token_ids = [20, 21, 22]
    seg1.additional_information = {"segment": 1}
    seg1.resumable = False
    seg1.segment_generation = 1
    plane.register_request(seg1)

    state = plane._native_requests["req-final-seg"]
    assert state.prompt_token_ids == [20, 21, 22]
    assert state.additional_information == {"segment": 1}
    assert state.resumable is False
    assert state.segment_generation == 1
    assert "req-final-seg" in plane._uncommitted_payloads

    # Scheduler's sticky resumable sender still commits the final segment.
    plane.reserve_outputs(["req-final-seg"])
    plane.publish_output(
        OmniModelRunnerOutput(
            req_ids=["req-final-seg"],
            sampled_token_ids=[[30]],
            prompt_logprobs_dict={},
            inter_stage_outputs=[{"codes.audio": torch.tensor([1])}],
        )
    )
    plane.commit_resumable_outputs(
        [OmniChunkCommit("req-final-seg", [30], segment_finished=False, request_finished=True)]
    )

    assert len(enqueued) == 1
    assert enqueued[0]["codes"]["audio"].tolist() == [20, 21, 22]
    assert enqueued[0]["meta"]["finished"] is True
    assert enqueued[0]["meta"]["resumable"] is False
    assert "req-final-seg" not in plane._native_requests
    assert "req-final-seg" not in plane._uncommitted_payloads


@pytest.mark.parametrize(
    ("action", "target"),
    [
        ("abort", "other"),
        ("terminal", "other"),
        ("abort", "bad"),
        ("abort", "bad_and_other"),
        ("terminal", "bad"),
    ],
)
def test_complete_outputs_omni_client_error_does_not_deadlock_with_abort_or_terminal(action, target):
    from vllm_omni.errors import OmniClientError

    plane = _real_cleanup_plane()
    plane._omni_connector = SimpleNamespace(config={})
    plane._custom_process_batch_func = None
    in_send = threading.Event()
    caller_holding_output_lock = threading.Event()
    release_error = threading.Event()
    failures: list[OmniConnectorOutput] = []
    plane._omni_connector_output_sink = failures.append
    published: list[tuple[str, bool]] = []
    queued_req_ids: list[list[str]] = []
    bad_calls = 0

    def processor(transfer_manager, pooling_output, request, is_finished=False):
        nonlocal bad_calls
        del pooling_output
        if request.request_id == "bad":
            bad_calls += 1
            if bad_calls == 1:
                transfer_manager.request_payload[request.external_req_id] = {"stale": True}
                in_send.set()
                assert release_error.wait(timeout=3)
                raise OmniClientError("invalid chunk payload")
            if getattr(request, "aborted", False):
                return {"codes": {"audio": torch.tensor([1])}, "meta": {"finished": True}}
            raise OmniClientError("duplicate rejection for failed request")
        return {"codes": {"audio": torch.tensor([1])}, "meta": {"finished": bool(is_finished)}}

    def enqueue(snapshot, payload, **kw):
        del payload, kw
        published.append((snapshot.request_id, snapshot.is_finished()))
        return True, None

    plane._custom_process_func = processor
    plane._enqueue_chunk_payload = enqueue

    orig_send_chunk_entries = plane._send_chunk_entries

    def traced_send_chunk_entries(entries, *, send_lock_held=False):
        if not send_lock_held:
            # Reached from abort_requests/request_terminal while holding
            # _native_output_lock right before acquiring _native_send_lock.
            queued_req_ids.append([req.request_id for req, _ in entries])
            caller_holding_output_lock.set()
        return orig_send_chunk_entries(entries, send_lock_held=send_lock_held)

    plane._send_chunk_entries = traced_send_chunk_entries

    bad_req = _new_request("bad", "ext-bad")
    bad_req.resumable = False
    bad_req.client_index = 1
    other_req = _new_request("other", "ext-other")
    other_req.resumable = False
    plane.register_request(bad_req)
    plane.register_request(other_req)
    # Keep "bad" unreserved in ("terminal", "bad") so request_terminal queues a
    # terminal snapshot on _native_send_lock while skip_chunk_send is still False.
    if not (action == "terminal" and target == "bad"):
        plane.reserve_outputs(["bad"])

    target_ids = {"bad", "other"} if target == "bad_and_other" else {target}
    errors: list[BaseException] = []

    def run_complete():
        try:
            plane.complete_outputs(
                req_ids=["bad"],
                inter_stage_outputs=[{"codes.audio": torch.tensor([1])}],
                sampled_token_ids=[[21]],
            )
        except BaseException as exc:
            errors.append(exc)

    def run_concurrent_action():
        try:
            if action == "abort":
                plane.abort_requests(target_ids)
            else:
                plane.request_terminal(target_ids)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=run_complete)
    t2 = threading.Thread(target=run_concurrent_action)
    t1.start()
    try:
        assert in_send.wait(timeout=3)
        t2.start()
        assert caller_holding_output_lock.wait(timeout=3)
        # Allow thread 2 to enter _native_send_lock.acquire() while still holding _native_output_lock.
        time.sleep(0.02)
        release_error.set()
    finally:
        release_error.set()
        t1.join(timeout=3)
        t2.join(timeout=3)

    assert not t1.is_alive(), "complete_outputs deadlocked with concurrent output-lock caller"
    assert not t2.is_alive(), f"{action}({target}) deadlocked with complete_outputs"
    assert errors == []
    assert bad_calls == 1
    assert len(failures) == 1
    assert failures[0].permanent_send_failures["bad"][0] == 1
    assert "invalid chunk payload" in failures[0].permanent_send_failures["bad"][1]
    assert queued_req_ids == [sorted(target_ids)]

    if "other" in target_ids:
        assert "other" not in plane._native_requests
        assert published == [("other", True)]
    else:
        assert "other" in plane._native_requests
        assert published == []

    if "bad" in target_ids:
        assert "bad" not in plane._native_requests
        assert "bad" not in plane._failed_send_req_ids()
        assert "ext-bad" not in plane.request_payload
        assert "bad" not in plane._request_ids_mapping
    else:
        assert plane._native_requests["bad"].skip_chunk_send is True


def test_get_processor_request_state_synchronizes_with_deferred_cleanup():
    plane = _real_cleanup_plane()
    plane._request_ids_mapping["internal"] = "external"
    ming3_state = plane.get_processor_request_state("_ming3_chunk_state")
    ming3_state.update({"internal": object(), "external": object(), "other": object()})
    plane.cleanup_finished_request("internal")
    assert list(plane._ming3_chunk_state) == ["other"]

    errors: list[BaseException] = []
    stop = threading.Event()

    def register_worker():
        try:
            for i in range(200):
                state = plane.get_processor_request_state(f"_dyn_state_{i}")
                state["ext-key"] = i
        except BaseException as exc:
            errors.append(exc)
        finally:
            stop.set()

    def cleanup_worker():
        try:
            while not stop.is_set():
                with plane._lock:
                    plane._clear_send_state_key("ext-key")
        except BaseException as exc:
            errors.append(exc)

    t_reg = threading.Thread(target=register_worker)
    t_clean = threading.Thread(target=cleanup_worker)
    t_clean.start()
    t_reg.start()
    t_reg.join(timeout=5)
    t_clean.join(timeout=5)

    assert not t_reg.is_alive()
    assert not t_clean.is_alive()
    assert errors == []
    with plane._lock:
        plane._clear_send_state_key("ext-key")
    for i in range(200):
        assert "ext-key" not in getattr(plane, f"_dyn_state_{i}")


def _wait_for_consumer_chunk(
    consumer: OmniRunnerDataPlane,
    req_id: str,
    *,
    timeout_s: float = 5.0,
) -> tuple[dict[str, Any], OmniConnectorOutput]:
    """Wait for the real recv thread to stage one chunk and drain its readiness output."""
    deadline = time.monotonic() + timeout_s
    last_output: OmniConnectorOutput | None = None
    while time.monotonic() < deadline:
        output = consumer.get_omni_connector_output()
        if output is not None:
            if last_output is None:
                last_output = output
            else:
                last_output.chunk_ready_req_ids.update(output.chunk_ready_req_ids)
                last_output.chunk_finished_req_ids.update(output.chunk_finished_req_ids)
                last_output.stage_recv_req_ids.update(output.stage_recv_req_ids)
                last_output.request_metadata.update(output.request_metadata)
        if last_output is not None and (
            req_id in last_output.chunk_ready_req_ids or req_id in last_output.chunk_finished_req_ids
        ):
            payload = consumer.pop_local_stage_payload(req_id)
            if payload is not None:
                return payload, last_output
        time.sleep(0.005)
    raise AssertionError(f"Timed out waiting for chunk for {req_id}; last_output={last_output!r}")


def _make_real_shm_stage_pair(
    *,
    from_stage: int,
    to_stage: int,
    custom_process_func_path: str,
    producer_extra: dict[str, Any] | None = None,
    supports_resumable_speech: bool = False,
    supports_pending_generation: bool = False,
) -> tuple[OmniRunnerDataPlane, OmniRunnerDataPlane, str]:
    scope = f"dp-e2e-{uuid.uuid4().hex}"
    vllm_config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        speculative_config=None,
    )
    consumer_cfg = SimpleNamespace(
        stage_id=to_stage,
        async_chunk=True,
        worker_type="generation",
        session_mode="turn",
        supports_resumable_speech=supports_resumable_speech,
        supports_pending_generation=supports_pending_generation,
        custom_process_next_stage_input_func=None,
        stage_connector_config={
            "name": "SharedMemoryConnector",
            "extra": {
                "stage_id": to_stage,
                "role": "receiver",
                "wakeup_scope": scope,
                "shm_threshold_bytes": 0,
                "delivery_timeout_s": 5.0,
            },
        },
    )
    producer_cfg = SimpleNamespace(
        stage_id=from_stage,
        async_chunk=True,
        worker_type="ar",
        session_mode="turn",
        supports_resumable_speech=supports_resumable_speech,
        supports_pending_generation=False,
        custom_process_next_stage_input_func=custom_process_func_path,
        stage_connector_config={
            "name": "SharedMemoryConnector",
            "extra": {
                "stage_id": from_stage,
                "role": "sender",
                "wakeup_scope": scope,
                "shm_threshold_bytes": 0,
                "delivery_timeout_s": 5.0,
                **(producer_extra or {}),
            },
        },
    )
    # Create consumer first so its visibility marker is live before the producer puts.
    consumer = OmniRunnerDataPlane(vllm_config, consumer_cfg)
    try:
        producer = OmniRunnerDataPlane(vllm_config, producer_cfg)
    except BaseException:
        consumer.close()
        raise
    return producer, consumer, scope


def _assert_shm_clean(
    producer: OmniRunnerDataPlane,
    consumer: OmniRunnerDataPlane,
    scope: str,
    ext_ids: list[str],
) -> None:
    from pathlib import Path

    from tests.helpers.shm import atomic_chunk_entries

    assert producer.release_shm_resources(ext_ids) == 0
    if isinstance(producer._omni_connector, SharedMemoryConnector):
        producer._omni_connector.reap_consumed()
        assert not producer._omni_connector._pending_keys
    if isinstance(consumer._omni_connector, SharedMemoryConnector):
        assert not consumer._omni_connector._pending_keys
    shm_root = Path("/dev/shm")
    if shm_root.is_dir() and getattr(producer._omni_connector, "_atomic_dir", None):
        assert atomic_chunk_entries(shm_root, scope) == []


def test_miso_tts_real_shm_streaming_ordered_frames_eof_and_cleanup():
    """End-to-end Miso-TTS producer -> SharedMemoryConnector -> consumer streaming and cleanup."""
    from vllm_omni.model_executor.stage_input_processors.miso_tts import _MISO_NUM_CODEBOOKS

    chunk_frames, left_context, total_frames = 10, 4, 23
    producer, consumer, scope = _make_real_shm_stage_pair(
        from_stage=0,
        to_stage=1,
        custom_process_func_path="vllm_omni.model_executor.stage_input_processors.miso_tts.talker2mimi_async_chunk",
        producer_extra={
            "codec_chunk_frames": chunk_frames,
            "codec_left_context_frames": left_context,
        },
    )
    req_id = "req-miso-e2e"
    ext_id = f"ext-miso-{uuid.uuid4().hex[:8]}"
    try:
        req = _new_request(req_id, ext_id)
        req.resumable = False
        producer.register_request(req)
        consumer.register_receivers([OmniChunkRecvHandle(request_id=req_id, external_req_id=ext_id)])
        consumer.register_request(req)

        expected = (
            torch.arange(1, total_frames + 1, dtype=torch.long)
            .reshape(-1, 1)
            .expand(-1, _MISO_NUM_CODEBOOKS)
            .contiguous()
        )
        for idx in range(total_frames):
            producer.reserve_outputs([req_id])
            producer.publish_output(
                OmniModelRunnerOutput(
                    req_ids=[req_id],
                    sampled_token_ids=[[2 if idx == total_frames - 1 else 1]],
                    prompt_logprobs_dict={},
                    inter_stage_outputs=[
                        {
                            "codes.audio": [expected[idx]],
                            "done": [idx == total_frames - 1],
                        }
                    ],
                )
            )
            if idx == 4:
                # An empty wake without a new frame must not duplicate or corrupt chunks.
                producer.reserve_outputs([req_id])
                producer.publish_output(
                    OmniModelRunnerOutput(
                        req_ids=[req_id],
                        sampled_token_ids=[[1]],
                        prompt_logprobs_dict={},
                        inter_stage_outputs=[{}],
                    )
                )
        producer.drain_outputs()
        producer.request_terminal({req_id})

        received_payloads: list[dict[str, Any]] = []
        finished_seen = False
        while not finished_seen:
            payload, out = _wait_for_consumer_chunk(consumer, req_id)
            received_payloads.append(payload)
            finished_seen = req_id in out.chunk_finished_req_ids

        assert len(received_payloads) == 3
        assert [bool(p["meta"]["finished"]) for p in received_payloads] == [False, False, True]
        assert [int(p["meta"]["left_context_size"]) for p in received_payloads] == [0, left_context, left_context]

        reconstructed: list[torch.Tensor] = []
        for payload in received_payloads:
            codes = payload["codes"]["audio"].reshape(_MISO_NUM_CODEBOOKS, -1).T
            ctx = int(payload["meta"]["left_context_size"])
            reconstructed.append(codes[ctx:])
        torch.testing.assert_close(torch.cat(reconstructed, dim=0), expected)

        assert consumer.request_terminal({req_id}) == 0
        assert req_id not in producer._native_requests
        assert ext_id not in producer._code_prompt_token_ids
        assert ext_id not in producer._put_req_chunk
        assert req_id not in producer._request_ids_mapping
        assert req_id not in consumer._native_requests
        assert req_id not in consumer._local_stage_payload_cache
        assert req_id not in consumer._pending_load_reqs
        assert req_id not in consumer._request_ids_mapping
        _assert_shm_clean(producer, consumer, scope, [ext_id])
    finally:
        producer.close()
        consumer.close()


def test_qwen3_omni_resumable_two_segment_real_shm_streaming_and_cleanup():
    """End-to-end two-segment Qwen3-Omni resumable Talker -> SharedMemoryConnector -> Code2Wav."""
    from vllm_omni.core.sched.output import OmniChunkCommit

    producer, consumer, scope = _make_real_shm_stage_pair(
        from_stage=1,
        to_stage=2,
        custom_process_func_path="vllm_omni.model_executor.stage_input_processors.qwen3_omni.talker2code2wav_async_chunk",
        producer_extra={
            "codec_chunk_frames": 2,
            "codec_left_context_frames": 2,
            "initial_codec_chunk_frames": 1,
            "codec_state_slots": 2,
        },
        supports_resumable_speech=True,
    )
    req_id = "req-qwen3-resumable-e2e"
    ext_id = f"ext-qwen3-{uuid.uuid4().hex[:8]}"
    try:
        consumer.register_receivers([OmniChunkRecvHandle(request_id=req_id, external_req_id=ext_id)])

        # Segment 1: two frames -> initial chunk (val=1) + segment-end chunk (ctx=1, new=2).
        seg1 = _new_request(req_id, ext_id)
        seg1.resumable = True
        seg1.segment_generation = 0
        producer.register_request(seg1)
        consumer.register_request(seg1)
        for token, val in ((101, 1), (102, 2)):
            producer.reserve_outputs([req_id])
            producer.publish_output(
                OmniModelRunnerOutput(
                    req_ids=[req_id],
                    sampled_token_ids=[[token]],
                    prompt_logprobs_dict={},
                    inter_stage_outputs=[{"codes.audio": torch.full((1, 4), val, dtype=torch.long)}],
                )
            )
        producer.commit_resumable_outputs(
            [
                OmniChunkCommit(req_id, [101], segment_finished=False, request_finished=False),
                OmniChunkCommit(req_id, [102], segment_finished=True, request_finished=False),
            ]
        )

        seg1_chunks: list[dict[str, Any]] = []
        for _ in range(2):
            payload, out = _wait_for_consumer_chunk(consumer, req_id)
            assert req_id not in out.chunk_finished_req_ids
            seg1_chunks.append(payload)

        assert [int(p["meta"]["chunk_seq"]) for p in seg1_chunks] == [0, 1]
        assert [bool(p["meta"]["is_segment_start"]) for p in seg1_chunks] == [True, False]
        assert [bool(p["meta"]["is_segment_finished"]) for p in seg1_chunks] == [False, True]
        assert [bool(p["meta"]["finished"]) for p in seg1_chunks] == [False, False]
        assert req_id in consumer._paused_chunk_receivers
        assert ext_id not in producer._code_prompt_token_ids
        assert ext_id not in producer._ramp_chunk_count

        # Segment 2: resume consumer receiver, publish two more frames, finish request.
        consumer.resume_chunk_receivers({req_id})
        seg2 = _new_request(req_id, ext_id)
        seg2.resumable = True
        seg2.segment_generation = 1
        producer.register_request(seg2)
        for token, val in ((103, 3), (104, 4)):
            producer.reserve_outputs([req_id])
            producer.publish_output(
                OmniModelRunnerOutput(
                    req_ids=[req_id],
                    sampled_token_ids=[[token]],
                    prompt_logprobs_dict={},
                    inter_stage_outputs=[{"codes.audio": torch.full((1, 4), val, dtype=torch.long)}],
                )
            )
        producer.commit_resumable_outputs(
            [
                OmniChunkCommit(req_id, [103], segment_finished=False, request_finished=False),
                OmniChunkCommit(req_id, [104], segment_finished=False, request_finished=True),
            ]
        )

        seg2_chunks: list[dict[str, Any]] = []
        finished_seen = False
        while not finished_seen:
            payload, out = _wait_for_consumer_chunk(consumer, req_id)
            seg2_chunks.append(payload)
            finished_seen = req_id in out.chunk_finished_req_ids

        assert [int(p["meta"]["chunk_seq"]) for p in seg2_chunks] == [2, 3]
        assert [bool(p["meta"]["is_segment_start"]) for p in seg2_chunks] == [True, False]
        assert int(seg2_chunks[0]["meta"]["left_context_size"]) == 0
        assert [bool(p["meta"]["finished"]) for p in seg2_chunks] == [False, True]

        # Reconstruct delta frame values across both segments: must match [1, 2, 3, 4].
        frame_vals: list[int] = []
        for payload in (*seg1_chunks, *seg2_chunks):
            codes = payload["codes"]["audio"].reshape(4, -1).T
            ctx = int(payload["meta"]["left_context_size"])
            for row in codes[ctx:]:
                frame_vals.append(int(row[0].item()))
        assert frame_vals == [1, 2, 3, 4]

        assert consumer.request_terminal({req_id}) == 0
        assert req_id not in producer._native_requests
        assert req_id not in producer._uncommitted_payloads
        assert ext_id not in producer._put_req_chunk
        assert not hasattr(producer, "_qwen3_tts_emitted_frames")
        assert req_id not in consumer._native_requests
        assert req_id not in consumer._chunk_receiver_handles
        assert req_id not in consumer._pending_load_reqs
        assert req_id not in consumer._paused_chunk_receivers
        assert req_id not in consumer._local_stage_payload_cache
        assert req_id not in consumer._request_ids_mapping
        _assert_shm_clean(producer, consumer, scope, [ext_id])
    finally:
        producer.close()
        consumer.close()


def test_ming3_pending_generation_real_shm_admission_and_cleanup():
    """End-to-end Ming3 Thinker -> SharedMemoryConnector -> Talker 1-slot pending admission & cleanup."""
    from tests.core.sched.test_generation_scheduler_atomic_chunk import (
        _make_request as _make_sched_request,
    )
    from tests.core.sched.test_generation_scheduler_atomic_chunk import (
        _make_scheduler as _make_base_gen_scheduler,
    )

    class _FakeTokenizer:
        is_fast = True

        def __len__(self) -> int:
            return 6

        def convert_ids_to_tokens(self, ids: list[int], **_: Any) -> list[str]:
            vocab = {
                1: "这是一段包含足够多汉字的第一句内容",
                2: "。",
                3: "第二句收尾",
                4: "另外一条请求的完整语音内容",
                5: "。",
            }
            return [vocab[token_id] for token_id in ids]

        def convert_tokens_to_string(self, tokens: list[str]) -> str:
            return "".join(tokens)

    def _make_gen_scheduler():
        sched = _make_base_gen_scheduler(budget=1024, max_num_seqs=1)
        sched._supports_pending_generation = True
        sched._generation_pending_inputs = set()
        sched.grammar_compile_error_reqs = {}
        sched.recompute_kv_load_failures = False
        sched._first_chunk_express = False
        sched._pooling_output_decoder = None
        sched._pending_data_plane_terminal_req_ids = set()
        sched._discarded_req_ids = set()
        sched._pending_request_prewarms = {}
        sched._init_omni_connector_output_inbox()
        sched.kv_cache_manager.estimate_cached_tokens = lambda request: 0

        def _free_request(request: Any, delay_free_blocks: bool = False) -> tuple[None, None]:
            del delay_free_blocks
            rid = request.request_id
            sched._generation_pending_inputs.discard(rid)
            sched.requests.pop(rid, None)
            sched.finished_req_ids.add(rid)
            sched.input_coordinator.free_finished_request(rid)
            return None, None

        sched._free_request = _free_request
        return sched

    def _make_sched_req(rid: str, ext_id: str):
        req = _make_sched_request(rid, 1)
        req.external_req_id = ext_id
        return req

    def _drain_into_scheduler(
        consumer: OmniRunnerDataPlane,
        sched: Any,
        expect_ready: set[str],
        *,
        timeout_s: float = 5.0,
    ) -> None:
        deadline = time.monotonic() + timeout_s
        seen: set[str] = set()
        while time.monotonic() < deadline:
            out = consumer.get_omni_connector_output()
            if out is not None:
                seen.update(out.chunk_ready_req_ids)
                sched.enqueue_omni_connector_output(out)
            if expect_ready.issubset(seen):
                return
            time.sleep(0.005)
        raise AssertionError(f"Timed out waiting for ready chunks {expect_ready}; saw {seen}")

    producer, consumer, scope = _make_real_shm_stage_pair(
        from_stage=0,
        to_stage=1,
        custom_process_func_path="vllm_omni.model_executor.stage_input_processors.ming3_audio.thinker2talker_async_chunk",
        supports_pending_generation=True,
    )
    producer._ming3_text_tokenizer = _FakeTokenizer()
    ext0 = f"ext-ming0-{uuid.uuid4().hex[:8]}"
    ext1 = f"ext-ming1-{uuid.uuid4().hex[:8]}"
    try:
        for rid, ext in (("r0", ext0), ("r1", ext1)):
            req = _new_request(rid, ext)
            req.resumable = False
            req.prompt_token_ids = [99]
            req.additional_information = {"max_text_length": 42, "voice_name": "test_voice"}
            producer.register_request(req)

        # Producer emits r0 sentence 1 + terminal tail (2 chunks) and r1 single terminal chunk (1 chunk).
        for tokens in ([1], [2], [3]):
            producer.reserve_outputs(["r0"])
            producer.publish_output(
                OmniModelRunnerOutput(
                    req_ids=["r0"],
                    sampled_token_ids=[tokens],
                    prompt_logprobs_dict={},
                    inter_stage_outputs=None,
                )
            )
        producer.reserve_outputs(["r1"])
        producer.publish_output(
            OmniModelRunnerOutput(
                req_ids=["r1"],
                sampled_token_ids=[[4]],
                prompt_logprobs_dict={},
                inter_stage_outputs=None,
            )
        )
        producer.drain_outputs()
        producer.request_terminal({"r0", "r1"})

        sched = _make_gen_scheduler()
        req0 = _make_sched_req("r0", ext0)
        req1 = _make_sched_req("r1", ext1)
        for req in (req0, req1):
            sched.requests[req.request_id] = req
            sched.waiting.add_request(req)
        consumer.register_receivers(
            [
                OmniChunkRecvHandle(request_id="r0", external_req_id=ext0),
                OmniChunkRecvHandle(request_id="r1", external_req_id=ext1),
            ]
        )

        # Wait until chunk 0 for both r0 and r1 arrives over real SharedMemoryConnector.
        _drain_into_scheduler(consumer, sched, {"r0", "r1"})

        # Step 1: 1-slot scheduler admits only r0; popping r0's chunk arms pending-generation recv hold.
        step1 = sched.schedule()
        assert step1.num_scheduled_tokens == {"r0": 1}
        assert [r.req_id for r in step1.scheduled_new_reqs] == ["r0"]
        consumer.register_request(step1.scheduled_new_reqs[0])
        r0_chunk0 = consumer.pop_local_stage_payload("r0")
        assert r0_chunk0 is not None
        assert r0_chunk0["additional_information"]["text"] == "这是一段包含足够多汉字的第一句内容。"
        assert bool(r0_chunk0["meta"]["finished"]) is False
        assert "r0" in consumer._pending_generation_recv_hold

        # While step 1 is in flight, r1 must NOT oversubscribe the single active slot.
        req0.num_computed_tokens = req0.num_in_flight_tokens = 1
        assert not sched.schedule().num_scheduled_tokens

        # Step 1 completes with r0 still pending: recv stays held and r0 keeps its running slot.
        consumer.update_pending_generation_recv_hold(["r0"], {"r0"})
        assert "r0" in consumer._pending_generation_recv_hold
        assert "r0" not in consumer._local_stage_payload_cache
        out1 = OmniModelRunnerOutput(
            req_ids=["r0"],
            sampled_token_ids=[[]],
            prompt_logprobs_dict={},
            pending_generation_req_ids={"r0"},
        )
        sched.update_from_output(step1, out1)

        # Step 2: r0 runs its second sub-step via scheduled_cached_reqs; r1 still waits.
        step2 = sched.schedule()
        assert step2.num_scheduled_tokens == {"r0": 1}
        assert step2.scheduled_new_reqs == []
        assert step2.scheduled_cached_reqs.req_ids == ["r0"]
        assert list(sched.waiting) == [req1]

        # Step 2 completes with pending cleared: recv hold releases and r0's slot frees for r1.
        req0.num_computed_tokens = req0.num_in_flight_tokens = 1
        consumer.update_pending_generation_recv_hold(["r0"], set())
        assert "r0" not in consumer._pending_generation_recv_hold
        out2 = OmniModelRunnerOutput(
            req_ids=["r0"],
            sampled_token_ids=[[]],
            prompt_logprobs_dict={},
            pending_generation_req_ids=set(),
        )
        sched.update_from_output(step2, out2)

        # Wait for r0's terminal chunk 1 to arrive over SHM now that the hold released.
        _drain_into_scheduler(consumer, sched, {"r0"})

        # Step 3: r0 still owns the 1-slot active window, consumes its terminal tail chunk, and finishes.
        step3 = sched.schedule()
        assert step3.num_scheduled_tokens == {"r0": 1}
        assert list(sched.waiting) == [req1]
        r0_chunk1 = consumer.pop_local_stage_payload("r0")
        assert r0_chunk1 is not None
        assert r0_chunk1["additional_information"]["text"] == "第二句收尾。"
        assert bool(r0_chunk1["meta"]["finished"]) is True
        consumer.update_pending_generation_recv_hold(["r0"], set())
        req0.num_computed_tokens = req0.num_in_flight_tokens = 1
        sched.update_from_output(
            step3,
            OmniModelRunnerOutput(
                req_ids=["r0"],
                sampled_token_ids=[[]],
                prompt_logprobs_dict={},
                pending_generation_req_ids=set(),
            ),
        )
        assert "r0" not in sched.requests
        assert consumer.request_terminal({"r0"}) == 0

        # Step 4: Once r0 completes and releases its slot/active window, r1 is admitted and finishes cleanly.
        step4 = sched.schedule()
        assert step4.num_scheduled_tokens == {"r1": 1}
        consumer.register_request(step4.scheduled_new_reqs[0])
        r1_chunk0 = consumer.pop_local_stage_payload("r1")
        assert r1_chunk0 is not None
        assert r1_chunk0["additional_information"]["text"] == "另外一条请求的完整语音内容。"
        assert bool(r1_chunk0["meta"]["finished"]) is True
        consumer.update_pending_generation_recv_hold(["r1"], set())
        req1.num_computed_tokens = req1.num_in_flight_tokens = 1
        sched.update_from_output(
            step4,
            OmniModelRunnerOutput(
                req_ids=["r1"],
                sampled_token_ids=[[]],
                prompt_logprobs_dict={},
                pending_generation_req_ids=set(),
            ),
        )
        assert "r1" not in sched.requests
        assert consumer.request_terminal({"r1"}) == 0

        assert getattr(producer, "_ming3_chunk_state", {}) == {}
        assert not producer._native_requests
        assert not consumer._native_requests
        assert not consumer._pending_generation_recv_hold
        assert not consumer._local_stage_payload_cache
        assert not consumer._pending_load_reqs
        assert not consumer._request_ids_mapping
        _assert_shm_clean(producer, consumer, scope, [ext0, ext1])
    finally:
        producer.close()
        consumer.close()


def test_prompt_transfer_skips_reused_request_and_preserves_next_output(plane):
    from vllm_omni.worker.omni_data_plane import _NativeRequestState

    state = _NativeRequestState("r", "ext", [2, 3, 4])
    plane._native_requests["r"] = state
    assert plane.prompt_transfer_candidate("r", 2) is None
    assert plane.prompt_transfer_candidate("r", 3) is state
    gate = threading.Event()

    class Ready:
        def synchronize(self) -> None:
            assert gate.wait(timeout=5)

    plane._start_output_worker(max_pending_batches=2)
    plane.enqueue_prompt_transfer([(state, {"meta": {"prefill_fragment": True}})], Ready())
    replacement = _NativeRequestState("r", "other", [2, 3, 4])
    plane._native_requests["r"] = replacement
    gate.set()
    plane.drain_outputs()
    assert not plane.record.batches
    plane.enqueue_prompt_transfer([(replacement, {"meta": {"prefill_fragment": True}})], Ready())
    plane.drain_outputs()
    assert plane.record.batches[0][0][0].external_req_id == "other"
    assert not plane._native_outputs_in_flight


@pytest.mark.parametrize("field", ["resumable", "aborted", "finished", "output_stopped", "skip_chunk_send"])
def test_prompt_transfer_skips_non_initial_requests(plane, field):
    from vllm_omni.worker.omni_data_plane import _NativeRequestState

    state = _NativeRequestState("r", "ext", [2, 3, 4])
    plane._native_requests["r"] = state
    setattr(state, field, True)
    assert plane.prompt_transfer_candidate("r", 3) is None


def test_busy_transfer_queue_falls_back_without_reserving_output(plane):
    from queue import Queue

    from vllm_omni.worker.omni_data_plane import _NativeRequestState

    state = _NativeRequestState("r", "external", [2, 3, 4])
    plane._native_requests["r"] = state
    plane._native_output_queue = Queue(maxsize=1)
    busy = object()
    plane._native_output_queue.put_nowait(busy)
    plane.enqueue_prompt_transfer([(state, {"meta": {"prefill_fragment": True}})], torch.Event(device="cpu"))
    assert plane._native_output_queue.get_nowait() is busy
    assert not plane._native_outputs_in_flight and not plane._put_req_chunk
    assert plane.prompt_transfer_candidate("r", 3) is state


@pytest.mark.parametrize("exception", ["ignore_eos", "only_token", "min_tokens", "return_payload"])
def test_prompt_transfer_respects_request_overrides(plane, exception):
    request = _new_request()
    request.resumable = False
    request.sampling_params = SamplingParams(
        ignore_eos=exception == "ignore_eos",
        max_tokens=1 if exception == "only_token" else 16,
        min_tokens=2 if exception == "min_tokens" else 0,
    )
    if exception == "return_payload":
        request.additional_information = {"omni_return_stage_payload": True}
    plane.register_request(request)
    assert plane.prompt_transfer_candidate(request.req_id, len(request.prompt_token_ids)) is None


@pytest.mark.parametrize("outcome", ["sample", "tool", "stop", "abort", "terminal"])
def test_prompt_transfer_only_wakes_a_complete_talker_input(raw_plane, monkeypatch, outcome):
    from vllm_omni.data_entry_keys import to_dict
    from vllm_omni.model_executor.stage_input_processors import qwen3_omni as q3
    from vllm_omni.worker.omni_data_plane import _PromptTransfer

    receiver = _bare_plane()
    config = SimpleNamespace(stage_id=1, async_chunk=True, worker_type="ar")
    receiver.init_omni_connectors(config, SimpleNamespace(), synchronous=True)
    receiver._omni_connector = SharedMemoryConnector({})
    req = _new_request(external_req_id=uuid.uuid4().hex)
    rid = req.req_id
    req.resumable = False
    receiver.register_receivers([OmniChunkRecvHandle(rid, req.external_req_id)])
    raw_plane._omni_connector = receiver._omni_connector
    raw_plane._request_ids_mapping = {}
    raw_plane._custom_process_func = q3.thinker2talker_async_chunk
    raw_plane._custom_process_batch_func = None
    raw_plane.request_payload = {}
    monkeypatch.setattr(raw_plane, "is_data_transfer_rank", lambda: True)

    def enqueue(request, payload, **kwargs):
        ext = request.external_req_id
        chunk = raw_plane._put_req_chunk[ext]
        raw_plane._put_req_chunk[ext] += 1
        data = to_dict(payload) if not isinstance(payload, dict) else payload
        assert receiver._omni_connector.put("0", "1", f"{ext}_0_{chunk}", data)[0]
        assert receiver._poll_single_request(rid, publish_ready=False)
        return True, None

    monkeypatch.setattr(raw_plane, "_enqueue_chunk_payload", enqueue)
    try:
        raw_plane.register_request(req)
        rows = torch.arange(6).reshape(2, 3).float()
        payload = {"embed": {"prefill": rows}, "meta": {"prefill_fragment": True}}
        state = raw_plane._native_requests[rid]
        raw_plane._publish_prompt_transfer(_PromptTransfer(torch.Event(device="cpu"), [(state, payload)]))
        first = receiver.get_omni_connector_output()
        assert not first.chunk_ready_req_ids and not first.request_metadata
        assert receiver.get_local_stage_payload(rid) is None
        assert rid in receiver._pending_load_reqs
        assert torch.equal(receiver.request_payload[req.external_req_id]["embed"]["prefill"], rows)
        token = {"sample": 42, "tool": q3.TOOL_CALL_START_TOKEN_ID, "stop": 2150}.get(outcome)
        if token is not None:
            sample = torch.full((1, 3), float(token))
            raw_plane.reserve_outputs([rid])
            _complete(raw_plane, [{"embed.sampled": sample, "embed.tts_pad": sample + 1}], token)
        if outcome == "sample":
            output = receiver.get_omni_connector_output()
            assert output.chunk_ready_req_ids == {rid} and not output.chunk_finished_req_ids
            complete = receiver.pop_local_stage_payload(rid)
            assert complete["ids"]["all"] == [10, 11, 42]
            assert complete["ids"]["prompt"] == [10, 11]
            assert torch.equal(complete["embed"]["prefill"], torch.cat((rows, sample)))
            assert torch.equal(complete["embed"]["tts_pad"], sample + 1)
            assert complete["meta"]["prefill_holds_accept_hidden"] is True
            assert "prefill_fragment" not in complete["meta"]
        else:
            assert not receiver.get_omni_connector_output().chunk_ready_req_ids
        finish = raw_plane.abort_requests if outcome == "abort" else raw_plane.request_terminal
        assert finish({rid}) == 1
        last = receiver.get_omni_connector_output()
        assert last.chunk_finished_req_ids == {rid}
        assert last.request_metadata[rid].skip_generation is (outcome != "sample")
        assert rid not in receiver._pending_load_reqs
    finally:
        receiver.shutdown_omni_connectors()

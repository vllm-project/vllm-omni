# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ming-3.0-audio-flash stage-1 async-chunk loop: the terminal-finish link.

Reproduces the connector stall observed end to end (stage 0 completes in
~2.5 s, stage 1 spins 1-token placeholder steps per chunk and then parks in
WAITING_FOR_CHUNK until the 600 s input timeout):

* the chunk payload shape produced by
  ``ming3_audio.thinker2talker_async_chunk`` — ``codes.audio=[0]`` sentinel,
  ``additional_information`` with the text fragments, ``meta`` without a
  ``finished`` flag — must yield ``SchedulingMetadataUpdate(prompt_token_ids=(0,))``
  so the generation scheduler runs one placeholder step per chunk;
* the request must finish once the terminal chunk arrives;
* the terminal chunk emitted by the native MRv2 data plane for a finished
  producer must carry ``meta.finished``. Native-plane snapshots do not set
  ``is_segment_finished``, so the old ``hasattr`` gate in
  ``_publish_chunk_cohort`` skipped ``_annotate_resumable_chunk`` for them,
  and a processor that returns a final payload instead of None (Ming-3
  flushes its last fragments) bypasses the ``None``-payload finish marker
  substitution. Without the stamp the downstream stage never learns the
  stream ended and times out.
"""

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from vllm import SamplingParams
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.request import Request, RequestStatus

from vllm_omni.core.sched.omni_generation_scheduler import OmniGenerationScheduler
from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
    _OmniConnectorPayloadTransportMixin,
)
from vllm_omni.outputs import OmniConnectorOutput
from vllm_omni.worker_v2.omni_data_plane import _NativeRequestState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _MockConnector:
    """In-memory connector mirroring OmniConnectorBase's put/get contract."""

    def __init__(self):
        self._store: dict[str, tuple[Any, int]] = {}

    def put(self, from_stage, to_stage, put_key, data):
        self._store[f"{from_stage}_{to_stage}_{put_key}"] = (data, 1)
        return True, 1, None

    def get(self, from_stage, to_stage, get_key, metadata=None):
        return self._store.pop(f"{from_stage}_{to_stage}_{get_key}", None)

    def close(self):
        pass


class _TransportHost(_OmniConnectorPayloadTransportMixin):
    """Minimal host for the payload-transport mixin."""

    pass


def _make_transport_host(stage_id: int, worker_type: str) -> _TransportHost:
    host = _TransportHost()
    host.init_omni_connectors(
        SimpleNamespace(
            stage_connector_config=None,
            async_chunk=True,
            worker_type=worker_type,
            stage_id=stage_id,
            custom_process_next_stage_input_func=None,
            scheduling_metadata_adapter=None,
        )
    )
    host._stage_id = stage_id
    host._omni_connector = _MockConnector()
    host._get_local_tp_group = lambda: None
    return host


def _ming3_chunk(finished: bool = False) -> dict:
    """The payload thinker2talker_async_chunk emits for one text fragment."""
    meta: dict[str, Any] = {"replace_runtime_additional_information": True}
    if finished:
        # The annotated terminal wire shape (MetaStruct types flags as tensors).
        meta["finished"] = torch.tensor(True, dtype=torch.bool)
    return {
        "codes": {"audio": torch.tensor([0], dtype=torch.long)},
        "additional_information": {"text": "hello world", "ming_text_fragments": ["hello world"]},
        "meta": meta,
    }


def test_ming3_chunk_publishes_placeholder_prompt_update():
    """Stage-1 receive builds prompt_token_ids=(0,) and ships it with chunk_ready."""
    host = _make_transport_host(stage_id=1, worker_type="generation")
    published: list[OmniConnectorOutput] = []
    host.set_omni_connector_output_sink(published.append)
    request = SimpleNamespace(
        request_id="req-1",
        external_req_id="ext-1",
        payload_sender_info=None,
    )
    host.register_chunk_recv(request)
    host._omni_connector.put("0", "1", "ext-1_0_0", _ming3_chunk())

    assert host._poll_single_request("req-1")

    [output] = published
    assert output.chunk_ready_req_ids == {"req-1"}
    update = output.request_metadata["req-1"]
    # codes.audio=[0] is the deliberate 1-token placeholder prompt for the
    # talker; the real content travels in additional_information.
    assert update.prompt_token_ids == (0,)
    assert not update.input_terminal
    assert host.get_local_stage_payload("req-1")["additional_information"]["ming_text_fragments"]


def test_native_terminal_chunk_carries_finish_marker():
    """A finished producer's last payload must ship meta.finished=True.

    Ming-3's processor returns a final payload (flushing the last fragments)
    instead of None, so the None-payload finish-marker substitution in
    _publish_chunk_cohort does not apply: the annotation path is the only
    supplier of the flag.
    """
    host = _make_transport_host(stage_id=0, worker_type="ar")
    state = _NativeRequestState(request_id="req-1", external_req_id="ext-1", prompt_token_ids=[])
    state.finished = True
    snapshot = state.snapshot(include_token_history=True)
    assert snapshot.is_finished()

    emitted = host._publish_chunk_cohort([(snapshot, _ming3_chunk())], wait_for_delivery=False)

    assert emitted == 1
    [task] = host._pending_save_reqs["ext-1"]
    meta = task["data"]["meta"]
    # MetaStruct types the flags as tensors; strict receivers decode with to_struct.
    assert bool(meta["finished"]) is True
    assert bool(meta["is_segment_finished"]) is False


def _make_stage1_scheduler(request: Request) -> OmniGenerationScheduler:
    scheduler = OmniGenerationScheduler.__new__(OmniGenerationScheduler)
    scheduler.max_num_scheduled_tokens = 8
    scheduler.max_num_active_reqs = 4
    scheduler.max_num_running_reqs = 4
    scheduler._pause_state = PauseState.UNPAUSED
    scheduler.running = []
    scheduler.waiting = create_request_queue(SchedulingPolicy.FCFS)
    scheduler.waiting.add_request(request)
    scheduler.kv_holding_waiting = create_request_queue(SchedulingPolicy.FCFS)
    scheduler.deferred_waiting = set()
    scheduler.requests = {request.request_id: request}
    scheduler.policy = SchedulingPolicy.FCFS
    scheduler.chunk_transfer_adapter = None
    scheduler._native_data_plane = True
    scheduler._retains_state_across_chunks = False
    scheduler._supports_pending_generation = True
    scheduler.input_coordinator = OmniSchedulingCoordinator(stage_id=1, scheduler_max_num_seqs=4, async_chunk=True)
    scheduler.log_stats = False
    scheduler.scheduler_config = SimpleNamespace(enable_chunked_prefill=True)
    scheduler.num_lookahead_tokens = 0
    scheduler.num_spec_tokens = 0
    scheduler.dynamic_sd_lookup = None
    scheduler.reset_preempted_req_ids = set()
    scheduler.kv_cache_manager = SimpleNamespace(
        new_step_starts=lambda: None,
        allocate_slots=lambda *args, **kwargs: SimpleNamespace(get_block_ids=lambda: ([1],)),
        get_num_common_prefix_blocks=lambda request_id: [0],
        take_new_block_ids=lambda: [],
        take_boundary_state_offloads=lambda: {},
    )
    scheduler.kv_cache_config = SimpleNamespace(kv_cache_groups=[object()])
    scheduler.use_v2_model_runner = True
    scheduler.needs_kv_cache_zeroing = False
    scheduler.finished_req_ids = set()
    scheduler.encoder_cache_manager = SimpleNamespace(
        get_freed_mm_hashes=lambda: [],
        get_manager_metadata=lambda: None,
    )
    scheduler.connector = None
    scheduler.aux_output_connector = None
    scheduler.ec_connector = None
    scheduler._pending_finish_reqs = []
    scheduler._pending_chunk_error_outputs = []
    scheduler._native_resumable = False
    scheduler.max_model_len = 8192
    scheduler.num_sampled_tokens_per_step = 1
    scheduler._outputs_awaiting_stage_payload = {}
    scheduler._pending_input_timeout_outputs = {}
    scheduler._generation_max_wait_s = 0.0
    scheduler._generation_min_batch_size = 1
    scheduler._first_chunk_express = False
    scheduler._last_step_express = False
    scheduler._chunk_started = set()
    scheduler._pending_data_plane_terminal_req_ids = set()
    scheduler._resume_chunk_receivers = set()
    scheduler._pending_chunk_commits = []
    scheduler._pending_request_prewarms = {}
    scheduler._finished_req_output_token_ids = {}
    scheduler._make_cached_request_data = lambda **kwargs: SimpleNamespace(
        req_ids=[],
        new_token_ids=[],
        new_block_ids=[],
        num_computed_tokens=[],
        num_output_tokens=[],
    )
    scheduler._update_after_schedule = lambda output: None
    scheduler._init_omni_connector_output_inbox()
    return scheduler


def test_stage1_runs_placeholder_steps_and_finishes_on_terminal_chunk(monkeypatch):
    """Full last link: recv -> inbox -> coordinator -> schedule -> finish.

    Mirrors the observed live loop: each fragment chunk resets the prompt to
    the [0] placeholder and is scheduled as one token; between chunks the
    request is re-parked; the terminal chunk (meta.finished) must collect the
    request into _pending_finish_reqs instead of parking it forever.
    """
    import vllm_omni.core.sched.omni_generation_scheduler as module

    monkeypatch.setattr(module, "create_request_queue", create_request_queue)

    host = _make_transport_host(stage_id=1, worker_type="generation")
    published: list[OmniConnectorOutput] = []
    host.set_omni_connector_output_sink(published.append)

    request = Request("req-1", [], SamplingParams(max_tokens=512), pooling_params=None)
    request.external_req_id = "ext-1"
    request.payload_sender_info = None
    scheduler = _make_stage1_scheduler(request)

    recv_request = SimpleNamespace(
        request_id="req-1",
        external_req_id="ext-1",
        payload_sender_info=None,
    )
    host.register_chunk_recv(recv_request)

    def deliver(chunk_id: int, payload: dict) -> None:
        host._omni_connector.put("0", "1", f"ext-1_0_{chunk_id}", payload)
        assert host._poll_single_request("req-1")
        for output in published:
            scheduler.enqueue_omni_connector_output(output)
        published.clear()

    # Two fragment chunks: each schedules exactly one placeholder token and
    # the request is re-parked between them (the live oscillation).
    deliver(0, _ming3_chunk())
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"req-1": 1}
    assert request.prompt_token_ids == [0]
    host.pop_local_stage_payload("req-1")
    request.num_computed_tokens = 1

    idle = scheduler.schedule()
    assert not idle.num_scheduled_tokens
    assert request.status == RequestStatus.WAITING_FOR_CHUNK

    deliver(1, _ming3_chunk())
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"req-1": 1}
    host.pop_local_stage_payload("req-1")
    request.num_computed_tokens = 1

    # Terminal chunk (annotated by the sender per the fix above): consumed as
    # chunk_finished, then the exhausted prompt collects the request for finish.
    deliver(2, _ming3_chunk(finished=True))
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == {"req-1": 1}
    assert request.request_id in scheduler.input_coordinator.finished_requests
    request.num_computed_tokens = 1

    scheduler.schedule()

    assert scheduler._pending_finish_reqs == [request]
    assert scheduler.input_coordinator.collect_timed_out_request_ids(600.0) == set()

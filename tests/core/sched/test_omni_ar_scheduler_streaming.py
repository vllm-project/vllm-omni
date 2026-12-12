# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Unit tests for Omni AR streaming-session async placeholder handling."""

from __future__ import annotations

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from queue import Queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import msgspec
import pytest
import torch
import zmq
from transformers import OPTConfig

# Imports must run in this order: vllm_omni applies patches to vllm.v1.request before
# Request / StreamingUpdate are bound in this module. Ruff isort would reorder them.
# isort: off
import vllm_omni  # noqa: F401 - import for side effects (patch vLLM)
import vllm.v1.engine.core as engine_core
from vllm.sampling_params import SamplingParams
from vllm.config import CacheConfig, DeviceConfig, SchedulerConfig, VllmConfig
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler as VLLMScheduler
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequestType, FinishReason
from vllm.v1.core.sched.request_queue import SchedulingPolicy, create_request_queue
from vllm.v1.request import Request, RequestStatus, StreamingUpdate
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.structured_output import StructuredOutputManager
from vllm_omni.core.sched.omni_ar_scheduler import OmniARAsyncScheduler, OmniARScheduler
from vllm_omni.core.sched.output import OmniNewRequestData
from vllm_omni.engine.serialization import deserialize_additional_information, serialize_additional_information
from vllm_omni.engine.stage_engine_core_proc import StageEngineCoreProc
from vllm_omni.engine.messages import TextInputUpdate
from vllm_omni.config.model import OmniModelConfig
from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import Qwen3TTSTalkerForConditionalGeneration as Talker
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PRECOMPUTED_TEXT_IDS_KEY,
    check_text_prompt,
    check_text_update,
    has_tts_text_conditioning,
)
from vllm_omni.worker_v2.model_states.intermediate_buffer import OmniIntermediateBuffer
from vllm_omni.model_executor.stage_input_processors.cosyvoice3 import talker2code2wav_async_chunk
from vllm_omni.distributed.omni_connectors.transfer_adapter.chunk_transfer_adapter import (
    OmniChunkTransferAdapter,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import MiniCPMO45SchedulerWindowPolicy
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_plan import prepare_stage0_window

from tests.helpers.duplex_scheduler import (
    DUPLEX_MAX_MODEL_LEN,
    append_duplex_frame,
    duplex_append,
    join_duplex_sessions,
    make_engine_duplex_scheduler,
)
from tests.helpers.omni_scheduler import bind_omits_transfer_helpers

# isort: on

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_scheduler(*, stage_id: int = 0, session_mode: str = "turn") -> OmniARScheduler:
    sched = OmniARScheduler.__new__(OmniARScheduler)
    sched._model_input_streams = {}
    sched._new_prompt_len_snapshot = {}
    sched._hold_payloadless_outputs = False
    sched.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(stage_id=stage_id, session_mode=session_mode),
    )
    sched.num_waiting_for_streaming_input = 0
    sched.collect_stats = False
    # Upstream Scheduler.__init__ resolves hash_block_size = block_size (16 by
    # default); the super()._update_request_as_session call at the pinned
    # target truncates session.block_hashes with it.
    sched.hash_block_size = 16
    # The pinned Scheduler.__init__ derives num_sampled_tokens_per_step from
    # the runner type (0 only for pooling / diffusion); an AR stage-0 session
    # samples one token per step and the session-update path reads it directly.
    sched.num_sampled_tokens_per_step = 1
    # The pinned Scheduler.__init__ wires the encoder-cache connector (None
    # unless EC is configured); the inherited add_request path reads it.
    sched.ec_connector = None
    # Upstream _update_request_as_session reads max_model_len (and appends to
    # dropped_streaming_updates on overflow) unguarded; tests that exercise
    # overflow semantics override max_model_len after _make_scheduler.
    sched.max_model_len = 512
    sched.dropped_streaming_updates = []
    sched.queued_workload_tally = None
    sched.chunk_transfer_adapter = None
    # vLLM 0.34 Scheduler state reached via the inherited upstream requeue /
    # cleanup paths; __new__ bypasses the __init__ that creates them.
    sched.connector = None
    sched.async_kv_waiting = create_request_queue(SchedulingPolicy.FCFS)
    sched.kv_holding_waiting = set()
    sched.deferred_waiting = set()
    sched._free_request_blocks = MagicMock()
    sched.encoder_cache_manager = MagicMock()
    sched._inflight_prefills = set()
    # Upstream _free_blocks discards the freed id from this set; it starts
    # empty and stays so without a KV connector.
    sched._kv_transfer_req_ids = set()
    sched._outputs_awaiting_stage_payload = {}
    return sched


def _make_request() -> Request:
    return Request(
        request_id="req-ar-streaming-test",
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=100.0,
        block_hasher=None,
    )


@pytest.mark.parametrize("request_finished", [False, True])
def test_native_talker_waiting_for_prompt_consumes_boundary_without_decode(request_finished):
    from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
    from vllm_omni.outputs import OmniConnectorOutput, SchedulingMetadataUpdate

    sched = _make_scheduler(stage_id=1)
    req = _make_request()
    req.resumable = True
    req._omni_waiting_native_prompt = True
    req.num_computed_tokens = 4
    req_id = req.request_id
    sched._native_resumable = True
    sched.requests = {req_id: req}
    sched.waiting = []
    sched.running = []
    sched._pending_data_plane_terminal_req_ids = set()
    sched._resume_chunk_receivers = set()
    sched.input_coordinator = OmniSchedulingCoordinator(stage_id=1, async_chunk=True)
    sched.finish_requests = MagicMock()
    sched._latest_omni_connector_output = OmniConnectorOutput(
        chunk_ready_req_ids={req_id},
        chunk_finished_req_ids={req_id} if request_finished else set(),
        request_metadata={
            req_id: SchedulingMetadataUpdate(input_terminal=request_finished, segment_finished=not request_finished)
        },
    )

    sched._consume_pending_connector_output("ar")

    assert req_id not in sched.input_coordinator.requests_with_ready_chunks
    assert req_id not in sched.input_coordinator.finished_requests
    if request_finished:
        sched.finish_requests.assert_called_once_with(req_id, RequestStatus.FINISHED_STOPPED)
        assert sched._pending_data_plane_terminal_req_ids == {req_id}
    else:
        sched.finish_requests.assert_not_called()
        assert sched._resume_chunk_receivers == {req_id}


def test_ordinary_native_talker_prefills_when_first_chunk_and_terminal_coalesce():
    from vllm_omni.core.sched.omni_scheduling_coordinator import OmniSchedulingCoordinator
    from vllm_omni.outputs import OmniConnectorOutput, SchedulingMetadataUpdate

    sched = _make_scheduler(stage_id=1)
    req = _make_request()
    req_id = req.request_id
    sched._native_resumable = True
    sched.requests = {req_id: req}
    sched.waiting = create_request_queue(SchedulingPolicy.FCFS)
    sched.waiting.add_request(req)
    sched.skipped_waiting = create_request_queue(SchedulingPolicy.FCFS)
    sched.running = []
    sched._pending_data_plane_terminal_req_ids = set()
    sched.input_coordinator = OmniSchedulingCoordinator(stage_id=1, async_chunk=True)
    sched.finish_requests = MagicMock()
    sched._latest_omni_connector_output = OmniConnectorOutput(
        chunk_ready_req_ids={req_id},
        chunk_finished_req_ids={req_id},
        request_metadata={req_id: SchedulingMetadataUpdate(input_terminal=True)},
    )

    sched._consume_pending_connector_output("ar")

    sched.finish_requests.assert_not_called()
    assert list(sched.waiting) == [req]
    assert sched.input_coordinator.requests_with_ready_chunks == {req_id}
    assert sched.input_coordinator.finished_requests == {req_id}


@pytest.mark.parametrize(
    ("status", "computed", "expected"),
    [
        (RequestStatus.WAITING_FOR_STREAMING_REQ, 3, []),
        (RequestStatus.WAITING, 2, []),
        (RequestStatus.RUNNING, 3, [40, 41]),
    ],
)
def test_post_step_drafts_do_not_cross_streaming_segment(status, computed, expected):
    sched = _make_scheduler()
    request = _make_request()
    request.resumable = True
    request.status = status
    request.num_computed_tokens = computed
    sched.requests = {request.request_id: request}
    sched.structured_output_manager = SimpleNamespace(trim_spec_tokens=lambda req, tokens: tokens)
    sched._talker_kstep_armed = lambda: False

    sched.update_draft_token_ids(DraftTokenIds([request.request_id], [[40, 41]]))

    assert request.spec_token_ids == expected


def _make_update(prompt_token_ids: list[int] | None = None) -> StreamingUpdate:
    return StreamingUpdate(
        mm_features=None,
        prompt_token_ids=[10, 20] if prompt_token_ids is None else prompt_token_ids,
        max_tokens=32,
        arrival_time=200.0,
        sampling_params=SamplingParams(max_tokens=16),
    )


def _make_minicpm_window_update(
    *,
    seq: int,
    mode: str,
    high: int = 15,
    low: int = 10,
    context_max_units: int = 1,
) -> StreamingUpdate:
    update = _make_update([0] * 8)
    update.model_intermediate_buffer = {
        "duplex": {
            "data_plane": True,
            "seq": seq,
            "runtime_config": {
                "duplex_scheduler_token_id": 0,
                "duplex_first_append_context_tokens": 3,
                "duplex_window_prefix_tokens": 2,
                "duplex_window_suffix_token_ids": [3],
                "duplex_window_previous_marker_token_ids": [70, 71],
                "duplex_window_special_token_ids": [99],
                "duplex_window_config": {
                    "sliding_window_mode": mode,
                    "basic_window_high_tokens": high,
                    "basic_window_low_tokens": low,
                    "context_previous_max_tokens": 4,
                    "context_max_units": context_max_units,
                },
            },
        }
    }
    return update


def _make_talker_adapter(
    *,
    max_model_len: int = 100,
    recompute_on_capacity: bool = True,
    receives_chunks: bool = False,
    segment_finished_requests: set[str] | None = None,
    requests_num_chunks_sent: dict[str, int] | None = None,
    replaced_streaming_prompt_ids: set[str] | None = None,
    requests_with_ready_chunks: set[str] | None = None,
) -> OmniChunkTransferAdapter:
    adapter = OmniChunkTransferAdapter.__new__(OmniChunkTransferAdapter)
    adapter.receives_chunks = receives_chunks
    adapter._max_model_len = max_model_len
    adapter._streaming_prompt_previous_chunks = 1
    adapter._streaming_prompt_recompute_on_capacity = recompute_on_capacity
    adapter._streaming_condition_lengths = {}
    adapter._streaming_condition_seqs = {}
    adapter.segment_finished_requests = set() if segment_finished_requests is None else segment_finished_requests
    adapter.requests_num_chunks_sent = {} if requests_num_chunks_sent is None else requests_num_chunks_sent
    if replaced_streaming_prompt_ids is not None:
        adapter.replaced_streaming_prompt_ids = replaced_streaming_prompt_ids
    if requests_with_ready_chunks is not None:
        adapter.requests_with_ready_chunks = requests_with_ready_chunks
    return adapter


def _make_talker_update(
    condition_len: int,
    *,
    reserve: int = 10,
    condition_seq: int | None,
) -> StreamingUpdate:
    update = _make_update([0] * condition_len)
    update.model_intermediate_buffer = {
        "native_duplex": True,
        "ids": {"prompt": [1]},
        "meta": {
            "next_stage_prompt_len": condition_len,
            "next_stage_generation_tokens": reserve,
        },
    }
    if condition_seq is not None:
        update.model_intermediate_buffer["meta"]["streaming_condition_seq"] = condition_seq
    return update


def _run_resumable_segment_stop(
    session: Request,
    *,
    session_finished: bool = False,
    handle_stopped=None,
    chunk_transfer_adapter=None,
    inter_stage_output=None,
):
    sched = MagicMock()
    sched.grammar_compile_error_reqs = {}
    sched._hold_payloadless_outputs = False
    sched.requests = {session.request_id: session}
    sched.perf_metrics = None
    sched.structured_output_manager.accept_tokens.return_value = True

    def stop_request(request: Request, _token_ids: list[int]):
        request.status = RequestStatus.FINISHED_STOPPED
        return [42], True

    sched._update_request_with_output.side_effect = stop_request
    # vLLM 0.26 returns (kv_xfer_params, ec_xfer_params); an unconfigured
    # MagicMock iterates empty and fails to unpack at the call site.
    sched._free_request.return_value = (None, None)
    if handle_stopped is None:
        sched._handle_stopped_request.return_value = session_finished
    else:
        sched._handle_stopped_request.side_effect = handle_stopped
    sched.chunk_transfer_adapter = chunk_transfer_adapter
    sched.running = [session]
    sched.waiting_for_transfer_free = set()
    sched.transfer_triggered_requests = set()
    sched.active_kv_transfers = set()
    sched.pending_stop_after_extraction = set()
    sched.connector = None
    sched.kv_cache_manager.take_events.return_value = None
    sched.kv_cache_manager.estimate_cached_tokens.return_value = 0
    sched.finished_req_ids_dict = {}
    sched.make_stats.return_value = None
    bind_omits_transfer_helpers(sched)

    scheduler_output = MagicMock(spec=SchedulerOutput)
    scheduler_output.num_scheduled_tokens = {session.request_id: 1}
    scheduler_output.scheduled_spec_decode_tokens = {}
    scheduler_output.num_invalid_spec_tokens = 0

    model_runner_output = MagicMock(spec=ModelRunnerOutput)
    model_runner_output.sampled_token_ids = [[42]]
    model_runner_output.logprobs = None
    model_runner_output.prompt_logprobs_dict = {}
    # The pin added this field to ModelRunnerOutput; a spec'd mock must carry
    # the real default or .get() returns a child mock instead of None.
    model_runner_output.prompt_token_id_logprobs_dict = {}
    model_runner_output.pooler_output = None
    model_runner_output.num_nans_in_logits = None
    model_runner_output.kv_connector_output = None
    model_runner_output.cudagraph_stats = None
    # req_id_to_index was dropped upstream; the pin derives it from req_ids.
    model_runner_output.req_ids = [session.request_id]
    model_runner_output.routed_experts = None
    model_runner_output.inter_stage_outputs = [inter_stage_output] if inter_stage_output is not None else None

    return OmniARScheduler.update_from_output(sched, scheduler_output, model_runner_output)


@pytest.mark.parametrize("outstanding_async_tokens", [0, 1, 2])
def test_resumable_segment_stop_reconciles_async_placeholders(
    outstanding_async_tokens: int,
) -> None:
    """A segment stop discards and rolls back only in-flight async tokens."""
    session = _make_request()
    session.status = RequestStatus.RUNNING
    session.resumable = True
    session.append_output_token_ids([7, 8])
    session.num_computed_tokens = session.num_tokens + outstanding_async_tokens
    session.num_output_placeholders = outstanding_async_tokens
    session.spec_token_ids = [-1] * outstanding_async_tokens

    _run_resumable_segment_stop(session)

    assert session.async_tokens_to_discard == outstanding_async_tokens
    assert session.num_computed_tokens == session.num_tokens
    assert session.num_output_placeholders == 0
    assert session.spec_token_ids == []
    assert session._output_token_ids == []


def test_resumable_session_terminal_is_not_marked_as_segment_boundary() -> None:
    session = _make_request()
    session.status = RequestStatus.RUNNING
    session.resumable = True

    outputs = _run_resumable_segment_stop(session, session_finished=True)

    output = outputs[session.client_index].outputs[0]
    assert output.finish_reason is not None
    assert output.is_segment_finished is False


def test_update_from_output_settles_in_flight_tokens() -> None:
    """vLLM 0.26: schedule() increments num_in_flight_tokens per scheduled
    token; update_from_output must decrement it symmetrically. If the
    decrement is dropped the counter grows monotonically and both readers
    (allocate_slots, _connector_finished) clamp
    max(0, num_computed_tokens - num_in_flight_tokens) to zero forever,
    silently freezing sliding-window block freeing.
    """
    session = _make_request()
    session.status = RequestStatus.RUNNING
    session.num_in_flight_tokens = 1  # as left by schedule() for this step

    _run_resumable_segment_stop(session)

    assert session.num_in_flight_tokens == 0


def test_resumable_segment_boundary_keeps_pre_transition_send_watermark() -> None:
    """The old segment's transfer must not observe the next segment's reset.

    A queued streaming update can replace the same mutable Request while the
    stop output is still being handled. The connector needs the confirmed
    token count from before that replacement to avoid dropping the boundary.
    """
    session = _make_request()
    session.status = RequestStatus.RUNNING
    session.resumable = True
    session.num_computed_tokens = 26
    adapter = MagicMock()
    adapter._confirmed_num_computed_tokens.return_value = 26
    inter_stage_output = {"codes": {"audio": [7]}}

    def replace_with_next_segment(request: Request) -> bool:
        request.num_computed_tokens = 0
        request._omni_segment_generation = 1
        request.status = RequestStatus.WAITING
        return False

    _run_resumable_segment_stop(
        session,
        handle_stopped=replace_with_next_segment,
        chunk_transfer_adapter=adapter,
        inter_stage_output=inter_stage_output,
    )

    adapter.save_async.assert_called_once_with(
        inter_stage_output,
        session,
        True,
        new_token_ids=[42],
        confirmed_num_computed_tokens=26,
        segment_generation=0,
    )


def test_dflash_boundary_send_keeps_the_previous_prompt():
    session = _make_request()
    session.status = RequestStatus.RUNNING
    session.resumable = True
    session.append_output_token_ids([7, 8])
    adapter = MagicMock()
    adapter.uses_dflash = True
    adapter._confirmed_num_computed_tokens.return_value = 3
    adapter._snapshot_processor_request.side_effect = OmniChunkTransferAdapter._snapshot_processor_request

    def install_next_prompt(request):
        request.prompt_token_ids.extend([8, 9])
        request._output_token_ids.clear()
        return False

    _run_resumable_segment_stop(
        session,
        handle_stopped=install_next_prompt,
        chunk_transfer_adapter=adapter,
        inter_stage_output={"meta": {"decode_span": True}},
    )

    _, snapshot, segment_finished = adapter.save_async.call_args.args
    assert segment_finished
    assert snapshot.prompt_token_ids == [1, 2, 3]
    assert list(snapshot.output_token_ids) == [7, 8]
    assert session.prompt_token_ids == [1, 2, 3, 8, 9]


@pytest.mark.parametrize(
    "processor",
    [None, talker2code2wav_async_chunk, SimpleNamespace(_requires_full_token_history=True)],
    ids=["no_opt_in", "cosyvoice3", "full_token_history"],
)
@pytest.mark.parametrize("new_token_ids", [[], [42]], ids=["no_tokens", "sampled_token"])
@pytest.mark.parametrize("omit_chunk_transfer", [False, True], ids=["downstream", "stage0_final"])
def test_running_decode_step_without_inter_stage_payload_does_not_raise(
    processor, new_token_ids, omit_chunk_transfer, mocker
) -> None:
    """A decode step that neither stops nor carries an inter-stage payload.

    ``finished`` is only assigned when the request stops, yet the async-chunk
    save condition reads it for every request, so this step used to raise
    ``UnboundLocalError: cannot access local variable 'finished'``.
    """
    session = _make_request()
    session.status = RequestStatus.RUNNING
    session.additional_information = {"omni_final_stage_id": 0} if omit_chunk_transfer else None

    sched = mocker.MagicMock()
    sched.grammar_compile_error_reqs = {}
    sched._hold_payloadless_outputs = False
    sched.requests = {session.request_id: session}
    sched.perf_metrics = None
    sched.structured_output_manager.accept_tokens.return_value = True
    sched._update_request_with_output.return_value = (new_token_ids, False)
    sched._process_kv_transfer_trigger.return_value = False
    sched.chunk_transfer_adapter = mocker.MagicMock()
    sched.chunk_transfer_adapter.custom_process_next_stage_input_func = processor
    sched.running = [session]
    sched.waiting_for_transfer_free = set()
    sched.transfer_triggered_requests = set()
    sched.active_kv_transfers = set()
    sched.pending_stop_after_extraction = set()
    sched.connector = None
    sched.kv_cache_manager.take_events.return_value = None
    sched.kv_cache_manager.estimate_cached_tokens.return_value = 0
    sched.finished_req_ids_dict = {}
    sched.make_stats.return_value = None
    bind_omits_transfer_helpers(sched)

    scheduler_output = mocker.MagicMock(spec=SchedulerOutput)
    scheduler_output.num_scheduled_tokens = {session.request_id: 1}
    scheduler_output.scheduled_spec_decode_tokens = {}
    scheduler_output.num_invalid_spec_tokens = 0

    model_runner_output = mocker.MagicMock(spec=ModelRunnerOutput)
    model_runner_output.sampled_token_ids = [new_token_ids]
    model_runner_output.logprobs = None
    model_runner_output.prompt_logprobs_dict = {}
    # The pin added this field to ModelRunnerOutput; a spec'd mock must carry
    # the real default or .get() returns a child mock instead of None.
    model_runner_output.prompt_token_id_logprobs_dict = {}
    model_runner_output.pooler_output = None
    model_runner_output.num_nans_in_logits = None
    model_runner_output.kv_connector_output = None
    model_runner_output.cudagraph_stats = None
    # req_id_to_index was dropped upstream; the pin derives it from req_ids.
    model_runner_output.req_ids = [session.request_id]
    model_runner_output.routed_experts = None
    model_runner_output.inter_stage_outputs = None

    OmniARScheduler.update_from_output(sched, scheduler_output, model_runner_output)

    if omit_chunk_transfer or processor is None or not new_token_ids:
        sched.chunk_transfer_adapter.save_async.assert_not_called()
    else:
        sched.chunk_transfer_adapter.save_async.assert_called_once_with(
            None,
            session,
            False,
            new_token_ids=[42],
            confirmed_num_computed_tokens=None,
        )


def test_queued_streaming_update_on_async_stop_fences_in_flight_once() -> None:
    """Native duplex + async: the next unit is usually already queued when the
    current one stops, so _handle_stopped_request applies the update and the
    stop site below it fences the same in-flight decode a second time. An
    accumulated residue outlives the drain and swallows the next unit's
    listen/speak, which the client sees as silence until its timeout.
    """
    session = _make_request()
    session.status = RequestStatus.RUNNING
    session.resumable = True
    session.append_output_token_ids([7])
    session.num_computed_tokens = 4
    session.num_output_placeholders = 1
    # This step's frame (settled to 0 by update_from_output) plus one extra
    # async decode still in flight.
    session.num_in_flight_tokens = 2

    sched = _make_scheduler(stage_id=0)
    sched._enqueue_waiting_request = MagicMock()

    def handle_stopped(request: Request) -> bool:
        sched._update_request_as_session(request, _make_update([10, 20]))
        return False

    _run_resumable_segment_stop(session, handle_stopped=handle_stopped)

    # Exactly the one unreported decode, so the drain reaches zero before the
    # new segment's first frame arrives.
    assert session.num_stale_output_tokens == session.num_in_flight_tokens == 1


def test_stale_async_frame_is_dropped_before_output_processing() -> None:
    session = _make_request()
    session.status = RequestStatus.RUNNING
    session.num_in_flight_tokens = 2
    session.num_computed_tokens = session.num_tokens + 1
    session.num_output_placeholders = 1
    session.async_tokens_to_discard = 1
    session.sampling_params = SimpleNamespace(num_logprobs=1)
    num_computed_tokens = session.num_computed_tokens
    num_output_placeholders = session.num_output_placeholders

    sched = MagicMock()
    sched.grammar_compile_error_reqs = {}
    sched._hold_payloadless_outputs = False
    sched.requests = {session.request_id: session}
    sched.perf_metrics = None
    sched.structured_output_manager.accept_tokens.return_value = True

    def discard_stale_output(request: Request, token_ids: list[int]) -> tuple[list[int], bool]:
        request.async_tokens_to_discard = 0
        return token_ids, False

    sched._update_request_with_output.side_effect = discard_stale_output
    sched._process_kv_transfer_trigger.return_value = False
    sched.chunk_transfer_adapter = MagicMock()
    sched.running = [session]
    sched.waiting_for_transfer_free = set()
    sched.transfer_triggered_requests = set()
    sched.active_kv_transfers = set()
    sched.pending_stop_after_extraction = set()
    sched.connector = None
    sched.kv_cache_manager.take_events.return_value = None
    sched.kv_cache_manager.estimate_cached_tokens.return_value = 0
    sched.finished_req_ids_dict = {}
    sched.make_stats.return_value = None
    bind_omits_transfer_helpers(sched)

    scheduler_output = MagicMock(spec=SchedulerOutput)
    scheduler_output.num_scheduled_tokens = {session.request_id: 1}
    scheduler_output.scheduled_spec_decode_tokens = {}
    scheduler_output.num_invalid_spec_tokens = 0

    model_runner_output = MagicMock(spec=ModelRunnerOutput)
    model_runner_output.sampled_token_ids = [[42]]
    model_runner_output.logprobs = None
    model_runner_output.prompt_logprobs_dict = {}
    # The pin added this field to ModelRunnerOutput; a spec'd mock must carry
    # the real default or .get() returns a child mock instead of None.
    model_runner_output.prompt_token_id_logprobs_dict = {}
    model_runner_output.pooler_output = None
    model_runner_output.multimodal_outputs = None
    model_runner_output.inter_stage_outputs = [{"hidden": object()}]
    model_runner_output.num_nans_in_logits = None
    model_runner_output.kv_connector_output = None
    model_runner_output.cudagraph_stats = None
    # req_id_to_index was dropped upstream; the pin derives it from req_ids.
    model_runner_output.req_ids = [session.request_id]
    model_runner_output.routed_experts = None

    OmniARScheduler.update_from_output(sched, scheduler_output, model_runner_output)

    assert session.async_tokens_to_discard == 0
    assert session.status == RequestStatus.RUNNING
    assert session.num_computed_tokens == num_computed_tokens
    assert session.num_output_placeholders == num_output_placeholders
    sched.chunk_transfer_adapter.save_async.assert_not_called()

    session.sampling_params = SamplingParams(max_tokens=8)
    next_payload = {"hidden": object()}
    sched._update_request_with_output.side_effect = None
    sched._update_request_with_output.return_value = ([43], False)
    model_runner_output.sampled_token_ids = [[43]]
    model_runner_output.inter_stage_outputs = [next_payload]

    OmniARScheduler.update_from_output(sched, scheduler_output, model_runner_output)

    sched.chunk_transfer_adapter.save_async.assert_called_once_with(
        next_payload,
        session,
        False,
        new_token_ids=[43],
        confirmed_num_computed_tokens=None,
    )


def test_legacy_stale_async_marker_bypasses_real_placeholder_accounting() -> None:
    request = _make_request()
    request.status = RequestStatus.RUNNING
    request.num_in_flight_tokens = 1
    request.num_output_placeholders = 0
    request.async_tokens_to_discard = 1
    request.num_stale_output_tokens = 0

    sched = OmniARAsyncScheduler.__new__(OmniARAsyncScheduler)
    sched._hold_payloadless_outputs = False
    sched.requests = {request.request_id: request}
    sched.perf_metrics = None
    sched.chunk_transfer_adapter = None
    sched.connector = None
    sched.ec_connector = None
    sched.waiting_for_transfer_free = set()
    sched.transfer_triggered_requests = set()
    sched.active_kv_transfers = set()
    sched.pending_stop_after_extraction = set()
    sched.finished_req_ids_dict = {}
    sched._new_prompt_len_snapshot = {}
    sched.kv_cache_manager = MagicMock()
    sched.kv_cache_manager.take_events.return_value = None
    sched._remove_stopped_requests_from_queues = MagicMock()
    sched._handle_failed_kv_load_outputs = MagicMock(return_value=[])
    sched._cleanup_kv_tracking = MagicMock()
    sched._aggregate_kv_connector_stats = MagicMock(return_value=None)
    sched._publish_kv_cache_events = MagicMock()
    sched._attach_finished_request_sets = MagicMock()
    sched._attach_scheduler_stats = MagicMock()
    sched._capture_omni_connector_output = MagicMock()

    scheduler_output = MagicMock(spec=SchedulerOutput)
    scheduler_output.num_scheduled_tokens = {request.request_id: 1}
    scheduler_output.scheduled_spec_decode_tokens = {}
    scheduler_output.num_invalid_spec_tokens = 0

    model_runner_output = MagicMock(spec=ModelRunnerOutput)
    model_runner_output.sampled_token_ids = [[42]]
    model_runner_output.logprobs = None
    model_runner_output.prompt_logprobs_dict = {}
    # The pin added this field to ModelRunnerOutput; a spec'd mock must carry
    # the real default or .get() returns a child mock instead of None.
    model_runner_output.prompt_token_id_logprobs_dict = {}
    model_runner_output.pooler_output = None
    model_runner_output.multimodal_outputs = None
    model_runner_output.inter_stage_outputs = None
    model_runner_output.num_nans_in_logits = None
    model_runner_output.kv_connector_output = None
    model_runner_output.cudagraph_stats = None
    # req_id_to_index was dropped upstream; the pin derives it from req_ids.
    model_runner_output.req_ids = [request.request_id]
    model_runner_output.routed_experts = None

    OmniARScheduler.update_from_output(sched, scheduler_output, model_runner_output)

    assert request.async_tokens_to_discard == 0
    assert request.num_output_placeholders == 0
    assert request._output_token_ids == []


def test_stage0_streaming_update_discards_outstanding_async_placeholder_token() -> None:
    sched = _make_scheduler(stage_id=0)
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session.append_output_token_ids([7, 8, 9])
    session.num_computed_tokens = 6
    session.num_output_placeholders = 1
    session.spec_token_ids = [-1]

    sched._update_request_as_session(session, _make_update([10, 20]))

    assert session.async_tokens_to_discard == 1
    assert session.num_output_placeholders == 0
    assert session.spec_token_ids == []
    # The async placeholder makes token 9 unconfirmed, so only 7 and 8 are
    # carried into the next streaming prompt before the new chunk tokens.
    assert session.prompt_token_ids == [1, 2, 3, 7, 8, 10, 20]
    assert list(session._all_token_ids) == [1, 2, 3, 7, 8, 10, 20]
    assert session._output_token_ids == []
    assert session.num_prompt_tokens == 7
    assert sched._new_prompt_len_snapshot[session.request_id] == 2


def test_stage0_streaming_update_keeps_all_computed_tokens_without_placeholder() -> None:
    sched = _make_scheduler(stage_id=0)
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session.append_output_token_ids([7, 8, 9])
    session.num_computed_tokens = 6
    session.num_output_placeholders = 0

    sched._update_request_as_session(session, _make_update([10, 20]))

    assert getattr(session, "async_tokens_to_discard", 0) == 0
    assert session.num_output_placeholders == 0
    assert session.prompt_token_ids == [1, 2, 3, 7, 8, 9, 10, 20]
    assert list(session._all_token_ids) == [1, 2, 3, 7, 8, 9, 10, 20]
    assert session._output_token_ids == []
    assert session.num_prompt_tokens == 8
    assert sched._new_prompt_len_snapshot[session.request_id] == 2


def test_stage0_plain_streaming_update_keeps_the_first_chunk_text() -> None:
    # Qwen3-TTS's stage-0 update check ignores a plain update's
    # additional_information, so a plain stage-0 extension must keep the first
    # chunk's: the re-admitted request carries it to the Talker's preprocess.
    sched = _make_scheduler(stage_id=0)
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    first_chunk_info = serialize_additional_information({"task_type": ["CustomVoice"], "text": ["Hello there."]})
    session.additional_information = first_chunk_info
    update = _make_update([10, 20])
    update.additional_information = serialize_additional_information({"task_type": ["CustomVoice"], "text": ["   "]})

    sched._update_request_as_session(session, update)

    assert session.status == RequestStatus.WAITING
    assert session.additional_information is first_chunk_info
    readmitted = OmniNewRequestData.from_request(session, block_ids=([],))
    info = deserialize_additional_information(readmitted.additional_information)
    assert info["text"] == ["Hello there."]
    assert has_tts_text_conditioning(info, allow_blank_text=False)


@pytest.mark.parametrize(
    "replace_flag",
    [{"meta": {"replace_streaming_prompt": True}}, {"meta.replace_streaming_prompt": True}],
    ids=["nested", "wire-key"],
)
@pytest.mark.parametrize("text", [["Next sentence."], [""]], ids=["text", "blank-text"])
def test_stage0_replace_flag_in_additional_information_replaces_the_prompt(replace_flag, text) -> None:
    # The scheduler reads the replace flag from additional_information too, so
    # such an update installs its own text. Qwen3-TTS's update check must then
    # accept exactly the updates whose text the Talker can still use.
    sched = _make_scheduler(stage_id=0)
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session.additional_information = serialize_additional_information(
        {"task_type": ["CustomVoice"], "text": ["Hello there."]}
    )
    update_prompt = {
        "prompt_token_ids": [10, 20],
        "additional_information": {"task_type": ["CustomVoice"], "text": text, **replace_flag},
    }
    try:
        check_text_update(update_prompt, [])
        accepted = True
    except ValueError:
        accepted = False
    update = _make_update([10, 20])
    update.additional_information = serialize_additional_information(update_prompt["additional_information"])
    update.model_intermediate_buffer = None

    sched._update_request_as_session(session, update)

    assert session.additional_information is update.additional_information
    assert list(session.prompt_token_ids) == [10, 20]
    readmitted = OmniNewRequestData.from_request(session, block_ids=([],))
    info = deserialize_additional_information(readmitted.additional_information)
    assert info["text"] == text
    assert accepted == has_tts_text_conditioning(info, allow_blank_text=False)


_QWEN3_TTS_FIRST_CHUNKS = {
    "info-text": ({"text": ["Hello."]}, None),
    "info-text-ids": ({"text": [""], PRECOMPUTED_TEXT_IDS_KEY: [[1, 2, 3]]}, None),
    "info-and-buffer-text": ({"text": ["Hello."]}, {"text": ["Hi."]}),
    # A plain update drops this buffer, so the re-admitted request has no text.
    "buffer-only-text": ({}, {"text": ["Hello."]}),
}


@pytest.mark.parametrize(("info", "buffer"), list(_QWEN3_TTS_FIRST_CHUNKS.values()), ids=list(_QWEN3_TTS_FIRST_CHUNKS))
def test_qwen3_tts_stage0_check_accepts_only_text_a_plain_update_keeps(info, buffer) -> None:
    # A text-less plain stage-0 update passes Qwen3-TTS's update check, and
    # Model Runner V2 then re-admits the request from the session's payloads.
    # The first-chunk check must accept exactly the text that survives that.
    first_chunk = {
        "prompt_token_ids": [1, 2, 3],
        "additional_information": {"global_request_id": ["r"], "task_type": ["CustomVoice"], **info},
        "model_intermediate_buffer": buffer,
    }
    update_prompt = {"prompt_token_ids": [10, 20], "additional_information": {"global_request_id": ["r"]}}
    assert check_text_update(update_prompt, []) is update_prompt
    try:
        check_text_prompt(first_chunk, [])
        accepted = True
    except ValueError:
        accepted = False

    sched = _make_scheduler(stage_id=0)
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session.additional_information = serialize_additional_information(first_chunk["additional_information"])
    session.model_intermediate_buffer = buffer
    update = _make_update([10, 20])
    update.additional_information = serialize_additional_information(update_prompt["additional_information"])
    update.model_intermediate_buffer = None
    sched._update_request_as_session(session, update)
    intermediate_buffer = OmniIntermediateBuffer(1)
    intermediate_buffer.add_request(0, OmniNewRequestData.from_request(session, block_ids=([],)))
    talker_info = intermediate_buffer.buffers[0]

    assert accepted == has_tts_text_conditioning(talker_info, talker_info.get("hidden_states"))


def test_stage0_streaming_update_keeps_full_hash_block() -> None:
    """A fully computed length that is a multiple of hash_block_size must keep that block.

    The pin deletes ``block_hashes[keep_end // hash_block_size:]`` with
    ``keep_end = num_tokens - 1``. Clamping the computed frontier to
    ``num_tokens - 1`` before that delete drops hash 0 when the length is 16.
    """
    sched = _make_scheduler(stage_id=0)
    # Request stores this list. Compare against a copy so the extension
    # inside _update_request_as_session does not rewrite the expected prefix.
    prompt = list(range(16))
    expected_prefix = list(prompt)
    session = Request(
        request_id="req-ar-hash-block",
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        arrival_time=100.0,
        block_hasher=None,
    )
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session.num_computed_tokens = 16
    session.block_hashes.append("h0")

    sched._update_request_as_session(session, _make_update([10, 20]))

    assert session.prompt_token_ids[:16] == expected_prefix
    assert list(session._all_token_ids[:16]) == expected_prefix
    assert session.prompt_token_ids[-2:] == [10, 20]
    assert list(session._all_token_ids[-2:]) == [10, 20]
    assert session.block_hashes[0] == "h0"
    assert session.num_computed_tokens >= 16


def test_stage_without_window_policy_leaves_duplex_append_to_upstream() -> None:
    sched = _make_scheduler(stage_id=0)
    session = _make_request()
    update = _make_minicpm_window_update(seq=2, mode="basic")
    sched._update_request_as_session(session, update)
    assert "stage0_window" not in update.model_intermediate_buffer["duplex"]


def test_stage0_basic_window_rebuilds_below_low_watermark() -> None:
    sched = _make_scheduler(stage_id=0)
    sched._window_policy = MiniCPMO45SchedulerWindowPolicy()
    session = _make_request()
    session.prompt_token_ids = [0] * 9
    del session._all_token_ids[:]
    session._all_token_ids.extend(session.prompt_token_ids)
    session.num_prompt_tokens = 9
    session.append_output_token_ids([40])
    session.num_computed_tokens = 10
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    update = _make_minicpm_window_update(seq=2, mode="basic")

    sched._update_request_as_session(session, update)

    assert session.prompt_token_ids == [0] * 9
    assert session.num_computed_tokens == 0
    assert update.model_intermediate_buffer["meta"]["replace_streaming_prompt"] is True
    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan == {
        "completed_token_ids": [40],
        "replace": True,
        "mode": "basic",
        "drop_units": 1,
        "dropped_tokens": 9,
        "previous_token_ids": [],
        "previous_marker_token_ids": [70, 71],
        "replacement_prompt_len": 9,
    }
    sched._free_request_blocks.assert_called_once_with(session)


def test_stage0_context_window_compacts_dropped_speech() -> None:
    sched = _make_scheduler(stage_id=0)
    sched._window_policy = MiniCPMO45SchedulerWindowPolicy()
    session = _make_request()
    session.prompt_token_ids = [0] * 9
    del session._all_token_ids[:]
    session._all_token_ids.extend(session.prompt_token_ids)
    session.num_prompt_tokens = 9
    session.append_output_token_ids([40])
    session.num_computed_tokens = 10
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ

    first = _make_minicpm_window_update(seq=2, mode="context")
    sched._update_request_as_session(session, first)
    assert session.num_prompt_tokens == 18
    assert first.model_intermediate_buffer["duplex"]["stage0_window"] == {"completed_token_ids": [40]}

    session.append_output_token_ids([50])
    session.num_computed_tokens = 19
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    second = _make_minicpm_window_update(seq=3, mode="context")
    sched._update_request_as_session(session, second)

    assert session.prompt_token_ids == [0] * 21
    plan = second.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan["completed_token_ids"] == [50]
    assert plan["drop_units"] == 1
    assert plan["previous_token_ids"] == [40]
    # The worker embeds this exact marker, not a re-tokenized one, so the
    # previous region is len(marker) + len(previous).
    assert plan["previous_marker_token_ids"] == [70, 71]
    assert plan["replacement_prompt_len"] == 21
    assert getattr(session, "_minicpmo45_window_previous_len") == 3


@pytest.mark.parametrize("mode", ["off", "basic"])
@pytest.mark.parametrize("cleared_outputs", [False, True])
@pytest.mark.parametrize("in_flight", [0, 1])
def test_stage0_window_uses_confirmed_span_and_terminator(cleared_outputs, in_flight, mode) -> None:
    sched = _make_scheduler(stage_id=0)
    sched._window_policy = MiniCPMO45SchedulerWindowPolicy()
    session = _make_request()
    session.prompt_token_ids = [0] * 9
    del session._all_token_ids[:]
    session._all_token_ids.extend(session.prompt_token_ids)
    session.num_prompt_tokens = 9
    session.append_output_token_ids([40, 99])
    session.num_computed_tokens = 10 + in_flight
    session.num_output_placeholders = in_flight
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    if cleared_outputs:
        # A stop without a queued append clears this before the next update.
        session._output_token_ids.clear()
    update = _make_minicpm_window_update(seq=2, mode=mode)

    sched._update_request_as_session(session, update)

    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan["completed_token_ids"] == [40]
    assert plan["completed_terminator_token_id"] == 99
    if mode == "off":
        assert "replace" not in plan
        assert session.prompt_token_ids[:10] == [0] * 9 + [40]
    else:
        assert plan["replacement_prompt_len"] == 9
        assert plan["dropped_tokens"] == 9


def test_stage0_window_rebuild_that_overflows_max_model_len_finishes_the_session() -> None:
    """A rebuilt window prompt is bounded by the client's window settings, not
    by the model: a unit carrying camera frames is hundreds of tokens, and a
    ``context`` window adds the ``previous`` region on top. The replacement
    branch must therefore check ``replacement_prompt_len`` against
    ``max_model_len - sample_room`` and finish the session with
    ``context_length_exceeded``, exactly like a plain extension."""
    sched = _make_live_session_scheduler(max_model_len=21)
    sched._window_policy = MiniCPMO45SchedulerWindowPolicy()
    session = _make_request()
    session.prompt_token_ids = [0] * 9
    del session._all_token_ids[:]
    session._all_token_ids.extend([0] * 9)
    session.num_prompt_tokens = 9
    session._output_token_ids[:] = [40]
    session._all_token_ids.append(40)
    session.num_computed_tokens = 10
    session.num_output_placeholders = 0
    _park_session(sched, session)
    # The parked append state above is the frame before this update: one
    # confirmed output token, fully computed.
    session._output_token_ids[:] = [40]
    del session._all_token_ids[:]
    session._all_token_ids.extend([*session.prompt_token_ids, 40])
    session.num_computed_tokens = 10
    session.num_in_flight_tokens = 0
    sched.num_sampled_tokens_per_step = 1
    # The replacement plan rebuilds 21 tokens (retained context plus the
    # append) and one step samples one more, so 21 leaves no room.
    update = _make_minicpm_window_update(seq=2, mode="basic")
    update.prompt_token_ids = [0] * 20
    original_prompt = list(session.prompt_token_ids)

    sched._update_request_as_session(session, update)

    assert update.model_intermediate_buffer["duplex"]["stage0_window"]["replacement_prompt_len"] == 21
    assert session.prompt_token_ids == original_prompt
    assert session.num_prompt_tokens == 9
    assert session.status == RequestStatus.FINISHED_ERROR
    assert session.request_id not in sched.requests
    assert sched.finished_req_ids == {session.request_id}
    sched._free_request_blocks.assert_called_once_with(session)
    client_index, reason = sched._streaming_context_overflow[session.request_id]
    assert client_index == session.client_index
    assert reason.startswith("context_length_exceeded: ")
    assert "21 tokens" in reason and "max_model_len 21" in reason

    engine_core_outputs = _run_idle_step(sched)

    (output,) = engine_core_outputs[session.client_index].outputs
    assert output.request_id == session.request_id
    assert output.finish_reason == FinishReason.ERROR
    assert output.stop_reason == reason


def test_stage0_window_rebuild_that_leaves_room_to_sample_replaces_the_prompt() -> None:
    """One slot above the plan fits: the replacement applies through the normal
    replacement path."""
    sched = _make_scheduler(stage_id=0)
    sched._window_policy = MiniCPMO45SchedulerWindowPolicy()
    sched.max_model_len = 25
    sched.num_sampled_tokens_per_step = 1
    session = _make_request()
    session.prompt_token_ids = [0] * 9
    del session._all_token_ids[:]
    session._all_token_ids.extend(session.prompt_token_ids)
    session.num_prompt_tokens = 9
    session.append_output_token_ids([40])
    session.num_computed_tokens = 10
    session.num_output_placeholders = 0
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    update = _make_minicpm_window_update(seq=2, mode="basic")
    update.prompt_token_ids = [0] * 20

    sched._update_request_as_session(session, update)

    assert update.model_intermediate_buffer["meta"]["replace_streaming_prompt"] is True
    assert update.model_intermediate_buffer["duplex"]["stage0_window"]["replacement_prompt_len"] == 21
    assert session.prompt_token_ids == [0] * 21
    assert session.num_prompt_tokens == 21
    assert session.num_computed_tokens == 0
    assert session.status == RequestStatus.WAITING
    sched._free_request_blocks.assert_called_once_with(session)
    assert not getattr(sched, "_streaming_context_overflow", {})


def test_stage0_window_open_start_zero_is_not_replaced_by_the_context_reserve() -> None:
    """A recorded ``open_start`` of 0 is a legitimate empty context prefix. The
    fallback must be an explicit ``is None`` check: treating 0 as missing
    substitutes the context reserve, counts the suffix twice, and the worker's
    rebuild-length check raises on the first replacement."""
    session = SimpleNamespace(
        num_prompt_tokens=9,
        _all_token_ids=[0] * 9 + [40],
        num_computed_tokens=10,
        num_output_placeholders=0,
        _minicpmo45_window_open_start=0,
    )
    update = _make_minicpm_window_update(seq=2, mode="basic")
    update.prompt_token_ids = [0] * 21

    assert prepare_stage0_window(session, update, segment_output_ids=[40], completed_terminator=3)

    # open_start stays 0, so the reported unit spans the whole 12-token
    # boundary instead of the 9 the context reserve would fold in.
    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan["dropped_tokens"] == 12
    assert plan["replacement_prompt_len"] == 19


def test_stage0_window_open_start_falls_back_to_the_context_reserve_when_unset() -> None:
    session = SimpleNamespace(
        num_prompt_tokens=9,
        _all_token_ids=[0] * 9 + [40],
        num_computed_tokens=10,
        num_output_placeholders=0,
    )
    update = _make_minicpm_window_update(seq=2, mode="basic")
    update.prompt_token_ids = [0] * 21

    assert prepare_stage0_window(session, update, segment_output_ids=[40], completed_terminator=3)

    # fallback open_start is preserve_len 3 from duplex_first_append_context_tokens,
    # so the unit is three tokens shorter.
    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan["dropped_tokens"] == 9
    assert plan["replacement_prompt_len"] == 22


def _joyai_sentence_payload(*, replace: bool) -> object:
    """Wire shape ``joyai_action_to_tts`` actually sends after serialize_payload."""
    from vllm_omni.data_entry_keys import serialize_payload

    info: dict[str, object] = {
        "task_type": ["CustomVoice"],
        "language": ["Auto"],
        "speaker": ["Vivian"],
        "instruct": [""],
        "text": ["此诚危急存亡之秋也。"],
    }
    if replace:
        info["meta"] = {
            "replace_streaming_prompt": True,
            "replace_runtime_additional_information": True,
            "talker_prefill_offset": 0,
            "talker_text_offset": 0,
        }
        info["embed"] = {"prefill": []}
        info["hidden_states"] = {"trailing_text": []}
    return serialize_payload(info)


def _parked_talker_after_first_sentence() -> Request:
    """Talker after sentence-1 2150: prompt zeros plus leftover codec KV."""
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session.prompt_token_ids = [0] * 40
    del session._all_token_ids[:]
    session._all_token_ids.extend(session.prompt_token_ids)
    session._output_token_ids.clear()
    session.append_output_token_ids([100, 101, 2150])
    session.num_prompt_tokens = 40
    session.num_computed_tokens = 43
    return session


def test_serialized_joyai_meta_is_a_replace_flag() -> None:
    from vllm_omni.core.sched.utils import streaming_update_replaces_prompt as _streaming_update_replaces_prompt

    payload = _joyai_sentence_payload(replace=True)
    assert _streaming_update_replaces_prompt((None, payload)) is True
    assert _streaming_update_replaces_prompt((None, _joyai_sentence_payload(replace=False))) is False
    assert _streaming_update_replaces_prompt(({"meta.replace_streaming_prompt": True}, None)) is True


def test_joyai_serialized_payload_replaces_talker_codec_instead_of_appending() -> None:
    """Sentence 2 must not keep sentence 1's 2150 in the Talker prompt.

    The production wire has no nested dict ``meta``: only a flattened
    AdditionalInformationPayload. The old isinstance(dict) check missed it.
    """
    sched = _make_scheduler(stage_id=1)
    sched.chunk_transfer_adapter = _make_talker_adapter()
    session = _parked_talker_after_first_sentence()
    update = _make_update([0] * 44)
    update.additional_information = _joyai_sentence_payload(replace=True)
    update.model_intermediate_buffer = None

    sched._update_request_as_session(session, update)

    assert list(session.prompt_token_ids) == [0] * 44
    assert list(session._all_token_ids) == [0] * 44
    assert 2150 not in session.prompt_token_ids
    assert 100 not in session._all_token_ids
    assert session.num_computed_tokens == 0
    assert session.num_prompt_tokens == 44
    sched._free_request_blocks.assert_called_once_with(session)


def test_talker_update_without_replace_flag_keeps_old_codec() -> None:
    """Control: streaming-input append is unchanged when the flag is absent."""
    sched = _make_scheduler(stage_id=1)
    sched.chunk_transfer_adapter = _make_talker_adapter()
    session = _parked_talker_after_first_sentence()
    update = _make_update([0] * 44)
    update.additional_information = _joyai_sentence_payload(replace=False)
    update.model_intermediate_buffer = None

    sched._update_request_as_session(session, update)

    assert 2150 in session.prompt_token_ids or 100 in session.prompt_token_ids or 101 in session.prompt_token_ids
    sched._free_request_blocks.assert_not_called()


def test_explicit_streaming_payload_replaces_placeholder_prompt() -> None:
    sched = _make_scheduler(stage_id=1)
    sched.chunk_transfer_adapter = _make_talker_adapter()
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    update = _make_update([10, 20])
    update.additional_information = {
        "tts_token_ids": [10, 20],
        "meta": {"replace_streaming_prompt": True},
    }
    update.model_intermediate_buffer = {
        "ids": {"tts": [41, 42, 99]},
        "meta": {"turn_eos_token_id": 99},
    }

    sched._update_request_as_session(session, update)

    assert session.prompt_token_ids == [10, 20]
    assert session.additional_information == update.additional_information
    assert session.model_intermediate_buffer == {
        "ids": {"tts": [41, 42, 99]},
        "meta": {"turn_eos_token_id": 99},
    }
    assert session.status == RequestStatus.WAITING
    sched._free_request_blocks.assert_called_once_with(session)
    sched.encoder_cache_manager.free.assert_called_once_with(session)


def test_explicit_model_intermediate_prompt_replacement_releases_cache_and_watermark() -> None:
    sched = _make_scheduler(stage_id=1)
    session = _make_request()
    sched.chunk_transfer_adapter = _make_talker_adapter(
        requests_num_chunks_sent={session.external_req_id: 59},
    )
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session.prompt_token_ids = [0] * 59
    del session._all_token_ids[:]
    session._all_token_ids.extend(session.prompt_token_ids)
    session.num_prompt_tokens = 59
    session.num_computed_tokens = 59
    session.num_in_flight_tokens = 2
    update = _make_update([0] * 10)
    update.additional_information = None
    update.model_intermediate_buffer = {
        "ids": {"tts": list(range(8))},
        "hidden_states": {"tts": [[0.0]] * 8},
        "meta": {
            "next_stage_prompt_len": 10,
            "replace_streaming_prompt": True,
        },
    }

    sched._update_request_as_session(session, update)

    assert session.prompt_token_ids == [0] * 10
    assert list(session._all_token_ids) == [0] * 10
    assert session.num_prompt_tokens == 10
    assert session.num_computed_tokens == 0
    assert session.num_stale_output_tokens == 2
    assert session.additional_information is None
    assert session.model_intermediate_buffer == update.model_intermediate_buffer
    assert session.status == RequestStatus.WAITING
    assert sched.chunk_transfer_adapter.requests_num_chunks_sent == {}
    sched._free_request_blocks.assert_called_once_with(session)
    sched.encoder_cache_manager.free.assert_called_once_with(session)


def test_talker_capacity_exact_fit_extends_from_declared_length_without_ids_prompt() -> None:
    sched = _make_scheduler(stage_id=1)
    adapter = _make_talker_adapter(max_model_len=100)
    sched.chunk_transfer_adapter = adapter
    session = _make_request()
    session.external_req_id = "external-capacity-exact-fit"
    session.prompt_token_ids = [0] * 70
    del session._all_token_ids[:]
    session._all_token_ids.extend(session.prompt_token_ids)
    session._output_token_ids.clear()
    session.append_output_token_ids([7, 8, 9, 10])
    session.num_prompt_tokens = 70
    session.num_computed_tokens = 74
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    sched.num_waiting_for_streaming_input = 1
    adapter._streaming_condition_lengths[session.request_id] = 20
    adapter._streaming_condition_seqs[session.request_id] = 0
    update = _make_talker_update(16, condition_seq=1)
    update.model_intermediate_buffer["ids"] = {"tts": [1, 2, 3]}

    sched._update_request_as_session(session, update)

    assert session.num_computed_tokens == 74
    assert session.num_prompt_tokens == 90
    assert list(session._all_token_ids[-20:]) == [7, 8, 9, 10] + [0] * 16
    assert update.model_intermediate_buffer["meta"] == {
        "next_stage_prompt_len": 16,
        "next_stage_generation_tokens": 10,
        "streaming_condition_seq": 1,
        "streaming_prompt_recompute": False,
    }
    assert adapter._streaming_condition_lengths[session.request_id] == 16
    assert adapter._streaming_condition_seqs[session.request_id] == 1
    assert session._omni_segment_generation == 1
    assert session.status == RequestStatus.WAITING
    assert sched.num_waiting_for_streaming_input == 0
    sched._free_request_blocks.assert_not_called()
    sched.encoder_cache_manager.free.assert_not_called()


def test_talker_first_update_seeds_sender_condition_tracking() -> None:
    sched = _make_scheduler(stage_id=1)
    adapter = _make_talker_adapter(max_model_len=100)
    sched.chunk_transfer_adapter = adapter
    session = _make_request()
    session.external_req_id = "external-capacity-first-update"
    session.prompt_token_ids = [0] * 20
    del session._all_token_ids[:]
    session._all_token_ids.extend(session.prompt_token_ids)
    session._output_token_ids.clear()
    session.append_output_token_ids([7, 8, 9])
    session.num_prompt_tokens = 20
    session.num_computed_tokens = 23
    session.model_intermediate_buffer = {
        "native_duplex": True,
        "meta": {
            "next_stage_prompt_len": 20,
            "next_stage_generation_tokens": 10,
            "streaming_condition_seq": 0,
        },
    }
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    sched.num_waiting_for_streaming_input = 1
    update = _make_talker_update(16, condition_seq=1)

    sched._update_request_as_session(session, update)

    assert update.model_intermediate_buffer["meta"]["streaming_condition_seq"] == 1
    assert update.model_intermediate_buffer["meta"]["streaming_prompt_recompute"] is False
    assert adapter._streaming_condition_lengths[session.request_id] == 16
    assert adapter._streaming_condition_seqs[session.request_id] == 1
    assert session.num_computed_tokens == 23
    assert session.num_prompt_tokens == 39
    sched._free_request_blocks.assert_not_called()
    sched.encoder_cache_manager.free.assert_not_called()


def test_talker_first_sliding_update_recomputes_from_seeded_condition() -> None:
    sched = _make_scheduler(stage_id=1)
    adapter = _make_talker_adapter(recompute_on_capacity=False)
    sched.chunk_transfer_adapter = adapter
    session = _make_request()
    session.external_req_id = "external-sliding-first-update"
    session.prompt_token_ids = [0] * 20
    del session._all_token_ids[:]
    session._all_token_ids.extend(session.prompt_token_ids)
    session._output_token_ids.clear()
    previous_codes = [7, 8, 9]
    session.append_output_token_ids(previous_codes)
    session.num_prompt_tokens = 20
    session.num_computed_tokens = 23
    session.model_intermediate_buffer = {
        "native_duplex": True,
        "meta": {
            "next_stage_prompt_len": 20,
            "next_stage_generation_tokens": 10,
            "streaming_condition_seq": 0,
        },
    }
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    sched.num_waiting_for_streaming_input = 1
    update = _make_talker_update(16, condition_seq=1)

    sched._update_request_as_session(session, update)

    assert session.num_computed_tokens == 0
    assert session.num_prompt_tokens == 39
    assert update.model_intermediate_buffer["ids"]["streaming_prompt_previous_codes"] == previous_codes
    assert update.model_intermediate_buffer["meta"]["streaming_prompt_recompute"] is True
    assert adapter._streaming_condition_lengths[session.request_id] == 16
    assert adapter._streaming_condition_seqs[session.request_id] == 1
    sched._free_request_blocks.assert_called_once_with(session)
    sched.encoder_cache_manager.free.assert_called_once_with(session)


@pytest.mark.parametrize(
    ("condition_seq", "error"),
    [
        (None, "missing streaming_condition_seq"),
        (0, "expected=1, received=0"),
        (2, "expected=1, received=2"),
    ],
)
def test_talker_invalid_condition_sequence_does_not_advance_tracking(mocker, condition_seq, error) -> None:
    sched = _make_scheduler(stage_id=1)
    adapter = _make_talker_adapter()
    adapter.record_receive_failure = mocker.MagicMock()
    adapter._streaming_condition_lengths["req-ar-streaming-test"] = 20
    adapter._streaming_condition_seqs["req-ar-streaming-test"] = 0
    sched.chunk_transfer_adapter = adapter
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    sched.num_waiting_for_streaming_input = 1
    update = _make_talker_update(16, condition_seq=condition_seq)

    sched._update_request_as_session(session, update)

    failure = adapter.record_receive_failure.call_args.args
    assert failure[0] == session.request_id
    assert error in failure[1]
    assert adapter._streaming_condition_lengths[session.request_id] == 20
    assert adapter._streaming_condition_seqs[session.request_id] == 0
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ


def test_talker_first_update_that_cannot_fit_window_is_request_local(mocker) -> None:
    sched = _make_scheduler(stage_id=1)
    adapter = _make_talker_adapter()
    adapter.record_receive_failure = mocker.MagicMock()
    sched.chunk_transfer_adapter = adapter
    session = _make_request()
    session.prompt_token_ids = [0] * 20
    del session._all_token_ids[:]
    session._all_token_ids.extend(session.prompt_token_ids)
    session._output_token_ids.clear()
    session.append_output_token_ids(list(range(9)))
    session.num_prompt_tokens = 20
    session.num_computed_tokens = 29
    session.model_intermediate_buffer = {
        "native_duplex": True,
        "meta": {
            "next_stage_prompt_len": 20,
            "next_stage_generation_tokens": 10,
            "streaming_condition_seq": 0,
        },
    }
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    sched.num_waiting_for_streaming_input = 1
    update = _make_talker_update(62, condition_seq=1)

    sched._update_request_as_session(session, update)

    failure = adapter.record_receive_failure.call_args.args
    assert failure[0] == session.request_id
    assert "sliding streaming prompt plus generation reserve exceeds max_model_len" in failure[1]
    assert adapter._streaming_condition_lengths == {}
    assert adapter._streaming_condition_seqs == {}
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ


def test_talker_capacity_overflow_recomputes_then_resumes_accumulation() -> None:
    sched = _make_scheduler(stage_id=1)
    adapter = _make_talker_adapter(max_model_len=100)
    sched.chunk_transfer_adapter = adapter
    session = _make_request()
    session.external_req_id = "external-capacity-rollover"
    session.prompt_token_ids = [0] * 70
    del session._all_token_ids[:]
    session._all_token_ids.extend(session.prompt_token_ids)
    session._output_token_ids.clear()
    previous_codes = [7, 8, 9, 10]
    session.append_output_token_ids(previous_codes)
    session.num_prompt_tokens = 70
    session.num_computed_tokens = 74
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    sched.num_waiting_for_streaming_input = 1
    adapter._streaming_condition_lengths[session.request_id] = 20
    adapter._streaming_condition_seqs[session.request_id] = 0
    adapter.segment_finished_requests.add(session.request_id)
    adapter.requests_num_chunks_sent[session.external_req_id] = 74
    overflow_update = _make_talker_update(17, condition_seq=1)

    sched._update_request_as_session(session, overflow_update)

    assert session.num_computed_tokens == 0
    assert session.num_prompt_tokens == 41
    assert session.prompt_token_ids == [0] * 41
    assert overflow_update.model_intermediate_buffer["ids"]["streaming_prompt_previous_codes"] == previous_codes
    assert overflow_update.model_intermediate_buffer["meta"]["streaming_condition_seq"] == 1
    assert overflow_update.model_intermediate_buffer["meta"]["streaming_prompt_recompute"] is True
    assert adapter.segment_finished_requests == set()
    assert adapter.requests_num_chunks_sent == {}
    assert session._omni_segment_generation == 1
    sched._free_request_blocks.assert_called_once_with(session)
    sched.encoder_cache_manager.free.assert_called_once_with(session)

    # Once the replacement has been recomputed, later conditions append to
    # the new full-attention prefix until capacity is approached again.
    next_codes = [21, 22, 23, 24, 25, 26]
    session.append_output_token_ids(next_codes)
    session.num_computed_tokens = 47
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    sched.num_waiting_for_streaming_input = 1
    append_update = _make_talker_update(20, condition_seq=2)

    sched._update_request_as_session(session, append_update)

    assert session.num_computed_tokens == 47
    assert session.num_prompt_tokens == 67
    assert list(session._all_token_ids[-26:]) == next_codes + [0] * 20
    assert append_update.model_intermediate_buffer["meta"]["streaming_condition_seq"] == 2
    assert append_update.model_intermediate_buffer["meta"]["streaming_prompt_recompute"] is False
    assert session._omni_segment_generation == 2
    assert sched._free_request_blocks.call_count == 1
    assert sched.encoder_cache_manager.free.call_count == 1

    # A later overflow replaces the accumulated prefix again rather than
    # reverting to recompute-on-every-condition behavior.
    second_rollover_codes = [31, 32, 33, 34, 35, 36]
    session.num_computed_tokens = session.num_prompt_tokens
    session.append_output_token_ids(second_rollover_codes)
    session.num_computed_tokens += len(second_rollover_codes)
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    sched.num_waiting_for_streaming_input = 1
    second_overflow_update = _make_talker_update(18, condition_seq=3)

    sched._update_request_as_session(session, second_overflow_update)

    assert session.num_computed_tokens == 0
    assert session.num_prompt_tokens == 44
    assert second_overflow_update.model_intermediate_buffer["ids"]["streaming_prompt_previous_codes"] == (
        second_rollover_codes
    )
    assert second_overflow_update.model_intermediate_buffer["meta"]["streaming_condition_seq"] == 3
    assert second_overflow_update.model_intermediate_buffer["meta"]["streaming_prompt_recompute"] is True
    assert session._omni_segment_generation == 3
    assert sched._free_request_blocks.call_count == 2
    assert sched.encoder_cache_manager.free.call_count == 2


def test_talker_invalid_capacity_update_is_reported_per_request(mocker) -> None:
    sched = _make_scheduler(stage_id=1)
    adapter = _make_talker_adapter(max_model_len=100)
    adapter.record_receive_failure = mocker.MagicMock()
    sched.chunk_transfer_adapter = adapter
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    sched.num_waiting_for_streaming_input = 1
    update = _make_talker_update(91, condition_seq=0)

    sched._update_request_as_session(session, update)

    adapter.record_receive_failure.assert_called_once_with(
        session.request_id,
        "fresh streaming prompt plus generation reserve exceeds max_model_len: prompt=91, reserve=10, limit=100",
    )
    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert sched.num_waiting_for_streaming_input == 1
    sched._free_request_blocks.assert_not_called()
    sched.encoder_cache_manager.free.assert_not_called()


def test_ready_async_chunk_prompt_replacement_releases_stale_kv_once() -> None:
    sched = _make_scheduler(stage_id=1)
    session = _make_request()
    session.external_req_id = "external-ar-streaming-test"
    session.num_in_flight_tokens = 2
    # _update_request_as_session() may have already fenced this frame before
    # the connector marks the explicit replacement ready.
    session.num_stale_output_tokens = 2
    session.num_output_placeholders = 2
    session.spec_token_ids = [-1, -1]
    sched.requests = {session.request_id: session}
    sched._inflight_prefills.add(session)
    sched.chunk_transfer_adapter = _make_talker_adapter(
        replaced_streaming_prompt_ids={session.request_id},
        requests_with_ready_chunks={session.request_id},
        requests_num_chunks_sent={session.external_req_id: 4090},
    )

    sched._reset_ready_async_chunk_replacements()
    sched._reset_ready_async_chunk_replacements()

    sched._free_request_blocks.assert_called_once_with(session)
    sched.encoder_cache_manager.free.assert_called_once_with(session)
    assert session not in sched._inflight_prefills
    assert session.num_stale_output_tokens == 2
    assert session.num_output_placeholders == 0
    assert session.spec_token_ids == []
    assert sched.chunk_transfer_adapter.replaced_streaming_prompt_ids == set()
    assert sched.chunk_transfer_adapter.requests_with_ready_chunks == {session.request_id}
    assert sched.chunk_transfer_adapter.requests_num_chunks_sent == {}


def test_chunk_segment_cleanup_keeps_requeued_resumable_receiver() -> None:
    """A WAITING_FOR_CHUNK stop must not delete its newly parked session."""
    session = _make_request()
    session.resumable = True
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session._omni_segment_generation = 0

    def queue(*requests):
        result = MagicMock()
        result.requests = set(requests)
        result.add_request.side_effect = result.requests.add
        result.remove_requests.side_effect = result.requests.difference_update
        return result

    sched = OmniARScheduler.__new__(OmniARScheduler)
    sched.vllm_config = SimpleNamespace(model_config=SimpleNamespace(session_mode="duplex"))
    sched.running = []
    sched.waiting = queue()
    sched.kv_holding_waiting = queue(session)
    # vLLM 0.34 Scheduler state reached via the inherited upstream requeue /
    # cleanup paths; __new__ bypasses the __init__ that creates them.
    sched.connector = None
    sched.async_kv_waiting = queue()
    sched.deferred_waiting = set()
    sched.num_waiting_for_streaming_input = 1
    sched.chunk_transfer_adapter = _make_talker_adapter(
        receives_chunks=True,
        segment_finished_requests={session.request_id},
    )

    sched._resume_downstream_chunk_receiver(session)
    sched._remove_stopped_requests_from_queues(set(), {session})

    assert session.status == RequestStatus.WAITING
    assert session in sched.waiting.requests
    assert session._omni_segment_generation == 1
    assert session not in sched.kv_holding_waiting.requests
    assert sched.num_waiting_for_streaming_input == 0
    assert session.request_id not in sched.chunk_transfer_adapter.segment_finished_requests


@pytest.mark.parametrize(
    ("receives_chunks", "session_mode"),
    [
        (False, "duplex"),
        (True, "turn"),
    ],
)
def test_chunk_segment_cleanup_keeps_explicit_update_stage_parked(
    receives_chunks: bool,
    session_mode: str,
) -> None:
    """Only duplex connector-driven receivers resume without an update."""
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session._omni_segment_generation = 0

    sched = OmniARScheduler.__new__(OmniARScheduler)
    sched.vllm_config = SimpleNamespace(model_config=SimpleNamespace(session_mode=session_mode))
    sched.num_waiting_for_streaming_input = 1
    sched.chunk_transfer_adapter = _make_talker_adapter(
        receives_chunks=receives_chunks,
        segment_finished_requests={session.request_id},
    )
    sched.kv_holding_waiting = MagicMock()
    sched.deferred_waiting = set()
    sched._enqueue_waiting_request = MagicMock()

    sched._resume_downstream_chunk_receiver(session)

    assert session.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert session._omni_segment_generation == 0
    assert sched.num_waiting_for_streaming_input == 1
    assert session.request_id not in sched.chunk_transfer_adapter.segment_finished_requests
    sched.kv_holding_waiting.remove_requests.assert_not_called()
    sched._enqueue_waiting_request.assert_not_called()


def _make_live_session_scheduler(*, max_model_len: int) -> OmniARScheduler:
    """A scheduler whose finish path is real: the queues, ``finish_requests``,
    ``_free_request`` and the finished-request bookkeeping that wakes an idle
    engine all run. Only block freeing and the encoder cache are mocked."""
    sched = _make_admission_scheduler(max_model_len=max_model_len)
    del sched._free_request  # the admission helper mocks it; run the real one
    sched._omits_kv_transfer_cache = {}
    sched.connector = None
    sched.perf_metrics = None
    sched.recompute_kv_load_failures = False
    sched.finished_req_ids = set()
    sched.finished_req_ids_dict = defaultdict(set)
    sched.transfer_triggered_requests = set()
    sched.active_kv_transfers = set()
    sched.waiting_for_transfer_free = set()
    sched.pending_stop_after_extraction = set()
    sched.requests_needing_kv_transfer = {}
    sched._kv_wait_start_ts = {}
    sched.kv_cache_manager = SimpleNamespace(take_events=lambda: None, estimate_cached_tokens=lambda _request: 0)
    return sched


def _run_idle_step(sched: OmniARScheduler):
    """One ``update_from_output`` with nothing scheduled: the step an idle
    engine runs once ``has_finished_requests()`` reports a freed session."""
    scheduler_output = SimpleNamespace(
        num_scheduled_tokens={},
        scheduled_spec_decode_tokens={},
        num_invalid_spec_tokens=0,
    )
    model_runner_output = SimpleNamespace(
        sampled_token_ids=[],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
        num_nans_in_logits=None,
        kv_connector_output=None,
        cudagraph_stats=None,
        # req_id_to_index was dropped upstream; the pin derives it from req_ids.
        req_ids=[],
        routed_experts=None,
    )
    return OmniARScheduler.update_from_output(sched, scheduler_output, model_runner_output)


def _park_session(sched: OmniARScheduler, session: Request) -> None:
    """Put a session where a 1 fps video stream leaves it between appends:
    prompt partly computed, waiting for streaming input, in admission."""
    sched.requests[session.request_id] = session
    session.append_output_token_ids([7, 8, 9])
    session.num_computed_tokens = 6
    session.num_output_placeholders = 0
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    sched.kv_holding_waiting.add_request(session)
    sched.deferred_waiting.add(session)
    sched.num_waiting_for_streaming_input = 1


def test_stage0_streaming_update_that_overflows_max_model_len_finishes_the_session() -> None:
    """A native duplex session grows its prompt on every append; once the
    extension cannot fit the model the worker crashes copying the prompt.
    The scheduler must drop the update and fail only this session, at once,
    through the real finish path: a parked session does not make the engine
    schedule, so what wakes the engine is the freed request showing up in
    ``has_finished_requests()``, and the step that follows must carry one
    explicit ERROR rather than the synthesized ABORT."""
    sched = _make_live_session_scheduler(max_model_len=8)
    session = _make_request()
    _park_session(sched, session)

    sched._update_request_as_session(session, _make_update([10, 20, 30]))

    assert session.prompt_token_ids == [1, 2, 3]
    assert session.num_prompt_tokens == 3
    assert session.status == RequestStatus.FINISHED_ERROR
    assert session.request_id not in sched.requests
    assert len(sched.waiting) == 0
    assert len(sched.kv_holding_waiting) == 0
    assert sched.num_waiting_for_streaming_input == 0
    sched._free_request_blocks.assert_called_once_with(session)
    assert sched.finished_req_ids == {session.request_id}
    assert sched.has_finished_requests()
    client_index, reason = sched._streaming_context_overflow[session.request_id]
    assert client_index == session.client_index
    assert reason.startswith("context_length_exceeded: ")
    assert "9 tokens" in reason and "max_model_len 8" in reason

    engine_core_outputs = _run_idle_step(sched)

    (output,) = engine_core_outputs[session.client_index].outputs
    assert output.request_id == session.request_id
    assert output.finish_reason == FinishReason.ERROR
    assert output.stop_reason == reason
    assert output.new_token_ids == []
    assert engine_core_outputs[session.client_index].finished_requests == {session.request_id}
    assert sched._streaming_context_overflow == {}
    # Nothing is left to report once the error went out.
    assert _run_idle_step(sched) == {}


def test_late_append_cannot_recreate_an_overflowed_session_before_abort() -> None:
    sched = _make_live_session_scheduler(max_model_len=8)
    sched.spec_decode_metrics_level = "none"
    session = _make_request()
    _park_session(sched, session)
    sched._update_request_as_session(session, _make_update([10, 20, 30]))
    _run_idle_step(sched)
    assert sched._streaming_context_overflow == {}

    # The error is already on its way to the owner, while more input is in flight.
    late = _make_request()
    late.resumable = True
    sched.add_request(late)
    assert session.request_id not in sched.requests
    assert len(sched.waiting) == 0

    # An eager abort must keep the fence, even after the request itself is gone.
    sched.finish_requests([session.request_id], RequestStatus.FINISHED_ABORTED)
    sched.add_request(late)
    assert session.request_id not in sched.requests
    # Ordered owner cleanup permits reuse without unbounded request-ID tombstones.
    sched.release_overflowed_requests([session.request_id])
    replacement = _make_request()
    sched.add_request(replacement)
    assert sched.requests[session.request_id] is replacement


@pytest.mark.parametrize("fifo_published_before_drain", [False, True])
def test_overflow_guard_survives_eager_abort_until_fifo_cleanup(mocker, fifo_published_before_drain) -> None:
    sched = _make_live_session_scheduler(max_model_len=8)
    sched.spec_decode_metrics_level = "none"
    sched._pause_state = PauseState.UNPAUSED
    session = _make_request()
    _park_session(sched, session)
    sched._update_request_as_session(session, _make_update([10, 20, 30]))
    _run_idle_step(sched)

    # Another request keeps the engine active after the overflow error is sent.
    other = _make_request()
    other.request_id = "other-live-session"
    sched.add_request(other)
    assert sched.waiting.pop_request() is other
    other.status = RequestStatus.RUNNING
    sched.running.append(other)
    engine = StageEngineCoreProc.__new__(StageEngineCoreProc)
    # EngineCore.__init__ sets this; __new__ skips it. False is the unpaused default.
    engine.reject_new_requests = False
    # Upstream EngineCoreProc defers inputs received mid-step here; the empty
    # deque is the real __init__ default.
    engine._deferred_inputs = deque()
    engine.scheduler = sched
    engine.engines_running = False
    engine.batch_queue = None
    engine.shutdown_state = engine_core.EngineShutdownState.RUNNING
    engine.input_queue = Queue()
    engine.tensor_ipc_receiver = None
    late = _make_request()
    late.resumable = True
    engine.input_queue.put_nowait((EngineCoreRequestType.ADD, (late, 0)))

    eager_published, resume_publication = Event(), Event()

    class PausedAbortQueue(Queue):
        def put_nowait(self, item):
            super().put_nowait(item)
            eager_published.set()
            assert resume_publication.wait(5), "abort publication was not resumed"

    engine.aborts_queue = PausedAbortQueue()
    # Run the real socket decoder and its two queue publications. Only socket
    # I/O and the startup handshake are mocked; stop after the one ABORT message.
    socket = mocker.MagicMock(spec=zmq.Socket)
    socket.__enter__.return_value = socket
    socket.recv_multipart.return_value = [
        zmq.Frame(EngineCoreRequestType.ABORT.value),
        zmq.Frame(msgspec.msgpack.encode([session.request_id])),
    ]
    mocker.patch.object(engine_core, "make_zmq_socket", return_value=socket)
    poller = mocker.patch.object(engine_core.zmq, "Poller").return_value
    poller.poll.side_effect = [[(socket, zmq.POLLIN)], StopIteration]
    mocker.patch.object(engine, "_make_ready_response", return_value=None)

    def publish_abort():
        with pytest.raises(StopIteration):
            engine.process_input_sockets(["unused"], None, b"test", Event())

    with ThreadPoolExecutor(max_workers=1) as executor:
        publication = executor.submit(publish_abort)
        try:
            assert eager_published.wait(5), "eager abort was not published"
            assert engine.has_work()
            # This is the eager-abort drain performed after a model step.
            engine._process_aborts_queue()
            if fifo_published_before_drain:
                resume_publication.set()
                publication.result(timeout=5)

            engine._process_input_queue()
            assert sched.requests[other.request_id] is other
            assert sched.running == [other]
            assert session.request_id not in sched.requests
            assert len(sched.waiting) == 0
            assert (session.request_id in sched._overflowed_streaming_requests) is not fifo_published_before_drain
        finally:
            resume_publication.set()
            publication.result(timeout=5)

    # The FIFO abort eventually releases the marker; deliberate ID reuse works.
    engine._process_input_queue()
    assert session.request_id not in sched._overflowed_streaming_requests
    replacement = _make_request()
    engine.input_queue.put_nowait((EngineCoreRequestType.ADD, (replacement, 0)))
    engine._process_input_queue()
    assert sched.requests[session.request_id] is replacement


def test_stage0_streaming_update_that_fills_max_model_len_exactly_finishes_the_session() -> None:
    """An exactly full prompt leaves no room for the token every duplex step
    samples: upstream's running budget drops to -1, which ``schedule()`` does
    not catch, so the exact fill is an overflow too."""
    sched = _make_scheduler(stage_id=0)
    sched.max_model_len = 8
    sched.finish_requests = MagicMock()
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session.append_output_token_ids([7, 8, 9])
    session.num_computed_tokens = 6
    session.num_output_placeholders = 0

    sched._update_request_as_session(session, _make_update([10, 20]))

    assert session.prompt_token_ids == [1, 2, 3]
    assert session.num_prompt_tokens == 3
    sched.finish_requests.assert_called_once_with((session.request_id,), RequestStatus.FINISHED_ERROR)
    _, reason = sched._streaming_context_overflow[session.request_id]
    assert "8 tokens" in reason and "max_model_len 8" in reason


def test_stage0_streaming_update_that_leaves_room_to_sample_is_applied() -> None:
    sched = _make_scheduler(stage_id=0)
    sched.max_model_len = 9
    sched.finish_requests = MagicMock()
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session.append_output_token_ids([7, 8, 9])
    session.num_computed_tokens = 6
    session.num_output_placeholders = 0

    sched._update_request_as_session(session, _make_update([10, 20]))

    assert session.prompt_token_ids == [1, 2, 3, 7, 8, 9, 10, 20]
    assert session.num_prompt_tokens == 8
    assert session.status == RequestStatus.WAITING
    sched.finish_requests.assert_not_called()
    assert not getattr(sched, "_streaming_context_overflow", {})


def test_stage0_streaming_update_keeps_room_for_every_token_sampled_per_step() -> None:
    """With speculative decoding a step samples more than one token, and the
    prompt must leave room for all of them."""
    sched = _make_scheduler(stage_id=0)
    sched.max_model_len = 9
    sched.num_sampled_tokens_per_step = 2
    sched.finish_requests = MagicMock()
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session.append_output_token_ids([7, 8, 9])
    session.num_computed_tokens = 6
    session.num_output_placeholders = 0

    sched._update_request_as_session(session, _make_update([10, 20]))

    assert session.prompt_token_ids == [1, 2, 3]
    sched.finish_requests.assert_called_once_with((session.request_id,), RequestStatus.FINISHED_ERROR)
    assert "8 tokens" in sched._streaming_context_overflow[session.request_id][1]


def test_stage0_streaming_update_overflow_counts_an_uncomputed_prompt() -> None:
    """A preempted session keeps its prompt even though num_computed_tokens
    fell behind it; the projection must use the longer of the two."""
    sched = _make_scheduler(stage_id=0)
    sched.max_model_len = 4
    sched.finish_requests = MagicMock()
    session = _make_request()
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    session.num_computed_tokens = 0

    sched._update_request_as_session(session, _make_update([10, 20]))

    assert session.prompt_token_ids == [1, 2, 3]
    sched.finish_requests.assert_called_once()
    assert "5 tokens" in sched._streaming_context_overflow[session.request_id][1]


def _make_admission_scheduler(*, max_model_len: int) -> OmniARScheduler:
    """A scheduler with real admission queues, so nothing about the terminal
    handling below is mocked away except block freeing."""
    sched = _make_scheduler(stage_id=0)
    sched.max_model_len = max_model_len
    sched.policy = SchedulingPolicy.FCFS
    sched.waiting = create_request_queue(sched.policy)
    sched.kv_holding_waiting = create_request_queue(sched.policy)
    sched.deferred_waiting = set()
    sched.running = []
    sched.requests = {}
    sched._free_request = MagicMock()  # needs a KV manager; not what this covers
    return sched


def _make_queued_stop(session: Request, update: StreamingUpdate) -> None:
    """Put the request in the state upstream hands to _handle_stopped_request:
    an append that arrived during generation is queued, and the stop status is
    still on the request."""
    from collections import deque

    session.resumable = True
    session.streaming_queue = deque([update])
    session.status = RequestStatus.FINISHED_STOPPED


def test_queued_streaming_update_that_overflows_does_not_return_to_admission() -> None:
    sched = _make_admission_scheduler(max_model_len=4)
    session = _make_request()
    sched.requests[session.request_id] = session
    session.num_computed_tokens = 3
    _make_queued_stop(session, _make_update([10, 20]))

    finished = sched._handle_stopped_request(session)

    assert finished is True
    assert len(sched.waiting) == 0
    assert len(sched.kv_holding_waiting) == 0
    assert session.status == RequestStatus.FINISHED_ERROR
    assert session.resumable is False
    assert "context_length_exceeded: " in sched._streaming_context_overflow[session.request_id][1]
    # update_from_output frees every request reported as finished; freeing here
    # as well deleted it from self.requests twice (KeyError in _free_blocks).
    sched._free_request.assert_not_called()


def test_queued_overflow_discards_later_queued_append() -> None:
    """Upstream's stop loop tries the next queued update whenever one is not
    applied. An Omni overflow is terminal, so the append queued behind it must
    be discarded without changing the finished session."""
    sched = _make_admission_scheduler(max_model_len=5)
    session = _make_request()
    sched.requests[session.request_id] = session
    session.num_computed_tokens = 3
    later_append = _make_update([30])  # fits on its own: 3 + 1 + 1 sampled <= 5
    _make_queued_stop(session, _make_update([10, 20]))
    session.streaming_queue.append(later_append)

    finished = sched._handle_stopped_request(session)

    assert finished is True
    assert not session.streaming_queue
    assert session.prompt_token_ids == [1, 2, 3]
    assert list(session._all_token_ids) == [1, 2, 3]
    assert session.status == RequestStatus.FINISHED_ERROR
    assert session.resumable is False
    assert len(sched.waiting) == 0
    assert len(sched.kv_holding_waiting) == 0
    assert "context_length_exceeded: " in sched._streaming_context_overflow[session.request_id][1]
    assert sched.dropped_streaming_updates == []
    sched._free_request.assert_not_called()


def test_upstream_rejected_append_preserves_live_turn_and_reply_generation(monkeypatch) -> None:
    sched = _make_admission_scheduler(max_model_len=5)
    monkeypatch.setattr(sched, "_streaming_update_overflows", lambda *args, **kwargs: False)
    sched.collect_stats = True
    session = _make_request()
    session.num_computed_tokens = 3
    session.model_intermediate_buffer = {"turn": "live"}
    rejected = _make_update([10, 20, 30])
    rejected.model_intermediate_buffer = {"turn": "rejected"}

    assert sched._update_request_as_session(session, rejected) is False
    assert list(session._all_token_ids) == [1, 2, 3]
    assert session.num_computed_tokens == 3
    assert session.model_intermediate_buffer == {"turn": "live"}

    assert sched._update_request_as_session(session, _make_update([40])) is True
    outputs: dict[int, list[EngineCoreOutput]] = {}
    sched._emit_dropped_streaming_update_outputs(outputs)
    (reply,) = outputs[session.client_index]
    assert reply.finish_reason == FinishReason.LENGTH
    assert reply.new_token_ids == []
    assert reply.segment_generation + 1 == session._omni_segment_generation
    assert not reply.events
    assert session.take_events()
    assert not sched.dropped_streaming_updates


def test_queued_overflow_releases_carry_snapshot(tmp_path: Path) -> None:
    sched = make_engine_duplex_scheduler(tmp_path, max_model_len=64, sliding_window=64)
    policy = MiniCPMO45SchedulerWindowPolicy()
    sched._window_policy = policy
    request_id = "duplex-s.cw.e.1.r.stage0"

    sched.add_request(duplex_append(request_id, 40))
    running_step = sched.schedule()
    assert running_step.num_scheduled_tokens == {request_id: 40}
    request = sched.requests[request_id]

    # A later append arrives while the first step is in flight. The stop path
    # applies this append, snapshots the window, and rejects the 80-token prompt.
    sched.add_request(duplex_append(request_id, 40))
    assert len(request.streaming_queue) == 1
    outputs = sched.update_from_output(
        running_step,
        ModelRunnerOutput(
            req_ids=[request_id],
            sampled_token_ids=[[3]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    assert request_id not in sched.requests
    [terminal] = [
        out
        for batch in outputs.values()
        for out in batch.outputs
        if out.request_id == request_id and out.finish_reason == FinishReason.ERROR
    ]
    assert str(terminal.stop_reason).startswith("context_length_exceeded:")

    cleanup_step = sched.schedule()

    assert cleanup_step.finished_req_ids == {request_id}
    assert policy.carry is not None and not policy.carry.snapshot_ids


def test_queued_streaming_update_that_fits_still_resumes_the_session() -> None:
    sched = _make_admission_scheduler(max_model_len=64)
    session = _make_request()
    sched.requests[session.request_id] = session
    session.num_computed_tokens = 3
    _make_queued_stop(session, _make_update([10, 20]))

    finished = sched._handle_stopped_request(session)

    assert finished is False
    assert list(sched.kv_holding_waiting) == [session]
    assert session not in sched.deferred_waiting
    assert session.status == RequestStatus.WAITING
    assert not getattr(sched, "_streaming_context_overflow", {})
    sched._free_request.assert_not_called()


@pytest.fixture
def route_scheduler_factory(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path / "cache"))
    OPTConfig(
        architectures=["OPTForCausalLM"],
        hidden_size=16,
        ffn_dim=32,
        num_attention_heads=1,
        num_hidden_layers=1,
        max_position_embeddings=128,
        vocab_size=256,
    ).save_pretrained(tmp_path)

    def create(*, num_blocks=40, async_scheduling=False):
        config = VllmConfig(
            model_config=OmniModelConfig(
                model=str(tmp_path), skip_tokenizer_init=True, dtype="float32", max_model_len=64
            ),
            scheduler_config=SchedulerConfig(
                max_num_seqs=2,
                max_num_batched_tokens=8,
                max_model_len=64,
                async_scheduling=async_scheduling,
                watermark=0.0,
                is_encoder_decoder=False,
            ),
            cache_config=CacheConfig(block_size=4, enable_prefix_caching=False),
            device_config=DeviceConfig(device="cpu"),
        )
        config.cache_config.num_gpu_blocks = num_blocks
        config.model_config.use_v2_model_runner = True
        config.model_config.final_output = True
        config.model_config.engine_output_type = "audio"
        config.model_config.model_arch = "Qwen3TTSTalkerForConditionalGeneration"
        config.model_config.hf_config.talker_config = SimpleNamespace(text_vocab_size=256)
        # The native Scheduler reads the release group shape (manager config,
        # prefix_replay_tokens), so the group carries its manager explicitly.
        layer = FullAttentionManager.layer_config(
            AttentionSpec(block_size=4, num_kv_heads=1, head_size=16, dtype=torch.float32)
        )
        cache = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroup(
                    dict.fromkeys(["layer"], layer.spec),
                    layer.manager_config,
                    layer.spec.block_size,
                    layer.spec.dcp_sharded,
                )
            ],
        )
        scheduler_class = OmniARAsyncScheduler if async_scheduling else OmniARScheduler
        scheduler = scheduler_class(config, cache, StructuredOutputManager(config), block_size=4)
        scheduler.use_v2_model_runner = True
        return scheduler

    return create


def _route_request(request_id, *, max_tokens, resumable=False, prompt_token_ids=None, stop_token_ids=None):
    return Request(
        request_id,
        [1, 2, 3] if prompt_token_ids is None else prompt_token_ids,
        SamplingParams(max_tokens=max_tokens, ignore_eos=True, stop_token_ids=stop_token_ids),
        None,
        resumable=resumable,
    )


def _admit_route_request(scheduler, request):
    """Model the engine's prevalidated stream handoff before scheduler admission."""
    stream = Talker.create_input_stream(request, scheduler.vllm_config)
    scheduler.add_request(request)
    scheduler.register_input_stream(request.request_id, stream)
    return request


def _route_model_output(scheduler, scheduled):
    request_ids = list(scheduled.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=request_ids,
        sampled_token_ids=[
            [17] if not scheduler.requests[request_id].is_prefill_chunk else [] for request_id in request_ids
        ],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _complete_route_step(scheduler, scheduled):
    return scheduler.update_from_output(scheduled, _route_model_output(scheduler, scheduled))


def _route_text_updates(scheduled):
    updates = {}
    for data in scheduled.scheduled_new_reqs:
        payload = data.model_intermediate_buffer or {}
        if "input_stream_update" in payload:
            updates[data.req_id] = payload["input_stream_update"]
    for request_id, payload in getattr(scheduled.scheduled_cached_reqs, "additional_information", {}).items():
        if payload and "input_stream_update" in payload:
            updates[request_id] = payload["input_stream_update"]
    return updates


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_text_input_wait_reserves_capacity_without_blocking_another_request(route_scheduler_factory, async_scheduling):
    scheduler = route_scheduler_factory(async_scheduling=async_scheduling)
    first = _route_request("a", max_tokens=4)
    second = _route_request("b", max_tokens=4)
    third = _route_request("c", max_tokens=4)
    first.additional_information = {"input_stream": {"token_ids": [31]}}
    _admit_route_request(scheduler, first)
    scheduler.add_request(second)
    _complete_route_step(scheduler, scheduler.schedule())
    scheduler.add_request(third)
    next_step = scheduler.schedule()
    assert next_step.num_scheduled_tokens == {"b": 1}
    assert next_step.scheduled_new_reqs == []
    assert first in scheduler.running
    assert third.status == RequestStatus.WAITING
    _complete_route_step(scheduler, next_step)
    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    after_cancel = scheduler.schedule()
    assert "c" in after_cancel.num_scheduled_tokens
    assert after_cancel.finished_req_ids == {"a"}
    _complete_route_step(scheduler, after_cancel)


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_text_input_wait_restores_queues_and_limits_after_upstream_failure(
    route_scheduler_factory, monkeypatch, async_scheduling
):
    scheduler = route_scheduler_factory(async_scheduling=async_scheduling)
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.monotonic", lambda: 100.0)
    first = _route_request("waiting", max_tokens=8)
    first.additional_information = {"input_stream": {"token_ids": [31]}}
    second = _route_request("running", max_tokens=12)
    third = _route_request("queued", max_tokens=8)
    _admit_route_request(scheduler, first)
    scheduler.add_request(second)
    _complete_route_step(scheduler, scheduler.schedule())
    _complete_route_step(scheduler, scheduler.schedule())
    scheduler.add_request(third)
    original_running = list(scheduler.running)
    original_waiting = list(scheduler.waiting)
    original_holding = list(scheduler.kv_holding_waiting)
    original_running_limit = scheduler.max_num_running_reqs
    original_active_limit = scheduler.max_num_active_reqs
    original_blocks = scheduler.kv_cache_manager.get_blocks(first.request_id).get_block_ids()

    def fail_schedule(current, throttle_prefills=False):
        assert current.running == [second]
        assert list(current.waiting) == original_waiting
        assert current.max_num_running_reqs == original_running_limit - 1
        assert current.max_num_active_reqs == original_active_limit - 1
        raise RuntimeError("upstream scheduling failed")

    with monkeypatch.context() as patcher:
        patcher.setattr(VLLMScheduler, "schedule", fail_schedule)
        with pytest.raises(RuntimeError, match="upstream scheduling failed"):
            scheduler.schedule()

    assert scheduler.running == original_running
    assert list(scheduler.waiting) == original_waiting
    assert list(scheduler.kv_holding_waiting) == original_holding
    assert scheduler.max_num_running_reqs == original_running_limit
    assert scheduler.max_num_active_reqs == original_active_limit
    assert first.status == RequestStatus.RUNNING
    assert scheduler.kv_cache_manager.get_blocks(first.request_id).get_block_ids() == original_blocks
    scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)
    assert scheduler.requests == {} and scheduler._model_input_streams == {}
    assert not scheduler.kv_cache_manager.get_blocks(first.request_id).get_block_ids()[0]


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_text_input_updates_continue_without_readmission(route_scheduler_factory, async_scheduling):
    scheduler = route_scheduler_factory(async_scheduling=async_scheduling)
    current = _route_request("native", max_tokens=8)
    current.additional_information = {"input_stream": {"token_ids": [31]}}
    _admit_route_request(scheduler, current)
    first = scheduler.schedule()
    assert _route_text_updates(first) == {"native": {"token_ids": [31], "final": False}}
    assert _route_text_updates(ForkingPickler.loads(ForkingPickler.dumps(first))) == _route_text_updates(first)
    _complete_route_step(scheduler, first)
    blocks = scheduler.kv_cache_manager.get_blocks("native").get_block_ids()
    for _ in range(3):
        waiting = scheduler.schedule()
        assert not waiting.num_scheduled_tokens and _route_text_updates(waiting) == {}
        assert current.status == RequestStatus.RUNNING
        assert scheduler.kv_cache_manager.get_blocks("native").get_block_ids() == blocks
        _complete_route_step(scheduler, waiting)
    params = current.sampling_params
    scheduler.append_text(TextInputUpdate(request_id="native", token_ids=[32]))
    continued = scheduler.schedule()
    assert continued.scheduled_new_reqs == []
    assert _route_text_updates(continued) == {"native": {"token_ids": [32], "final": False}}
    assert _route_text_updates(ForkingPickler.loads(ForkingPickler.dumps(continued))) == _route_text_updates(continued)
    _complete_route_step(scheduler, continued)
    assert len(current.output_token_ids) == 2
    scheduler.append_text(TextInputUpdate(request_id="native", token_ids=[], final=True))
    drain = scheduler.schedule()
    assert drain.scheduled_new_reqs == []
    assert _route_text_updates(drain) == {"native": {"token_ids": [], "final": True}}
    _complete_route_step(scheduler, drain)
    assert current.num_prompt_tokens == 3 and current.sampling_params is params
    scheduler.finish_requests("native", RequestStatus.FINISHED_ABORTED)
    assert scheduler._model_input_streams == {}
    with pytest.raises(ValueError, match="No active"):
        scheduler.append_text(TextInputUpdate(request_id="native", token_ids=[33]))


def test_text_input_can_finish_on_the_first_drain_step(route_scheduler_factory):
    scheduler = route_scheduler_factory()
    request = _route_request("request", max_tokens=8, stop_token_ids=[5])
    request.additional_information = {"input_stream": {"token_ids": [31]}}
    _admit_route_request(scheduler, request)
    _complete_route_step(scheduler, scheduler.schedule())
    scheduler.append_text(TextInputUpdate(request_id="request", token_ids=[], final=True))
    drain = scheduler.schedule()
    assert _route_text_updates(drain) == {"request": {"token_ids": [], "final": True}}
    output = _route_model_output(scheduler, drain)
    output.sampled_token_ids = [[5]]
    outputs = scheduler.update_from_output(drain, output)
    assert request.status == RequestStatus.FINISHED_STOPPED
    assert scheduler._model_input_streams == {} and scheduler.requests == {}
    assert [result.finish_reason for batch in outputs.values() for result in batch.outputs] == [FinishReason.STOP]


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_text_input_preemption_resends_latest_input(route_scheduler_factory, async_scheduling):
    scheduler = route_scheduler_factory(num_blocks=5, async_scheduling=async_scheduling)
    first = _route_request("a", max_tokens=6)
    second = _route_request("b", max_tokens=12)
    first.additional_information = {"input_stream": {"token_ids": [31]}}
    second.additional_information = {"input_stream": {"token_ids": list(range(10))}}
    _admit_route_request(scheduler, first)
    _admit_route_request(scheduler, second)
    for _ in range(8):
        _complete_route_step(scheduler, scheduler.schedule())
    scheduler.append_text(TextInputUpdate(request_id="a", token_ids=[32, 33, 34, 35], final=True))
    preempted = []
    replay_updates = []
    for _ in range(24):
        scheduled = scheduler.schedule()
        preempted.extend(scheduled.preempted_req_ids)
        if scheduled.preempted_req_ids:
            assert second.status == RequestStatus.PREEMPTED
            scheduler.append_text(TextInputUpdate(request_id="b", token_ids=[42], final=True))
        if any(data.req_id == "b" for data in scheduled.scheduled_new_reqs):
            replay_updates.append(_route_text_updates(scheduled)["b"])
        _complete_route_step(scheduler, scheduled)
        if not scheduler.has_requests():
            break
    assert preempted == ["b"] and second.num_preemptions == 1
    assert replay_updates == [{"token_ids": [*range(10), 42], "final": True}]
    assert first.is_finished() and second.is_finished()
    assert scheduler._model_input_streams == {}


def test_text_input_with_a_lead_waits_for_its_prompt_rows_then_one_row_per_frame(route_scheduler_factory):
    scheduler = route_scheduler_factory()
    request = _route_request("request", max_tokens=8)
    request.additional_information = {"input_stream": {"token_ids": [31]}, "text_lead": [1]}
    _admit_route_request(scheduler, request)
    # A lead of 1 puts ids 0 and 1 in the prompt: no prefill and no KV blocks before both arrive.
    held = scheduler.schedule()
    assert held.num_scheduled_tokens == {} and request.status == RequestStatus.WAITING
    assert not scheduler.kv_cache_manager.get_blocks("request").get_block_ids()[0]
    _complete_route_step(scheduler, held)
    scheduler.append_text(TextInputUpdate(request_id="request", token_ids=[32, 33]))
    prefill = scheduler.schedule()
    assert prefill.num_scheduled_tokens == {"request": 3}
    assert _route_text_updates(prefill) == {"request": {"token_ids": [31, 32, 33], "final": False}}
    _complete_route_step(scheduler, prefill)
    # Frame 1 reads id 2, which has arrived; frame 2 reads id 3, which has not.
    _complete_route_step(scheduler, scheduler.schedule())
    held = scheduler.schedule()
    assert held.num_scheduled_tokens == {} and request.num_output_tokens == 2
    _complete_route_step(scheduler, held)
    scheduler.append_text(TextInputUpdate(request_id="request", token_ids=[], final=True))
    drain = scheduler.schedule()
    assert drain.num_scheduled_tokens == {"request": 1}
    _complete_route_step(scheduler, drain)
    scheduler.finish_requests("request", RequestStatus.FINISHED_ABORTED)
    assert scheduler._model_input_streams == {}


def test_text_input_final_update_too_short_for_its_lead_is_refused(route_scheduler_factory):
    scheduler = route_scheduler_factory()
    request = _route_request("request", max_tokens=8)
    request.additional_information = {"input_stream": {"token_ids": [31]}, "text_lead": [4]}
    _admit_route_request(scheduler, request)
    # Four lead rows hold at least 3 ids and the END.
    with pytest.raises(ValueError, match="at least 3"):
        scheduler.append_text(TextInputUpdate(request_id="request", token_ids=[32], final=True))
    assert scheduler._model_input_streams["request"].token_ids == [31]
    held = scheduler.schedule()
    assert held.num_scheduled_tokens == {}
    _complete_route_step(scheduler, held)
    scheduler.append_text(TextInputUpdate(request_id="request", token_ids=[32, 33], final=True))
    prefill = scheduler.schedule()
    assert prefill.num_scheduled_tokens == {"request": 3}
    assert _route_text_updates(prefill) == {"request": {"token_ids": [31, 32, 33], "final": True}}
    _complete_route_step(scheduler, prefill)
    scheduler.finish_requests("request", RequestStatus.FINISHED_ABORTED)


def test_text_input_replay_after_preemption_waits_for_the_row_its_lead_reads(route_scheduler_factory):
    scheduler = route_scheduler_factory()
    request = _route_request("request", max_tokens=12)
    request.additional_information = {"input_stream": {"token_ids": list(range(31, 37))}, "text_lead": [2]}
    _admit_route_request(scheduler, request)
    # Six ids with a lead of 2: frame f reads id 2 + f, so frames 0-3 run and frame 4 waits.
    for _ in range(5):
        _complete_route_step(scheduler, scheduler.schedule())
    assert request.num_output_tokens == 4 and request.status == RequestStatus.RUNNING
    scheduler.running.remove(request)
    scheduler._preempt_request(request, 0.0)
    # The replay samples frame 4, which reads id 6. A lead-0 rule (4 < 6 ids) would replay now.
    held = scheduler.schedule()
    assert held.num_scheduled_tokens == {} and request.status == RequestStatus.PREEMPTED
    _complete_route_step(scheduler, held)
    scheduler.append_text(TextInputUpdate(request_id="request", token_ids=[37]))
    replay = scheduler.schedule()
    assert [data.req_id for data in replay.scheduled_new_reqs] == ["request"]
    assert replay.num_scheduled_tokens == {"request": 3 + 4}
    assert _route_text_updates(replay) == {"request": {"token_ids": list(range(31, 38)), "final": False}}
    _complete_route_step(scheduler, replay)
    assert request.num_output_tokens == 5
    # Frame 5 reads id 7, which has not arrived.
    held = scheduler.schedule()
    assert held.num_scheduled_tokens == {}
    _complete_route_step(scheduler, held)
    scheduler.append_text(TextInputUpdate(request_id="request", token_ids=[], final=True))
    assert scheduler.schedule().num_scheduled_tokens == {"request": 1}
    scheduler.finish_requests("request", RequestStatus.FINISHED_ABORTED)
    assert scheduler._model_input_streams == {}


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_text_input_timeout_releases_kv_and_seat_with_one_error(route_scheduler_factory, monkeypatch, async_scheduling):
    scheduler = route_scheduler_factory(async_scheduling=async_scheduling)
    clock = [100.0]
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.monotonic", lambda: clock[0])
    waiting = _route_request("waiting", max_tokens=8)
    waiting.additional_information = {"input_stream": {"token_ids": [31], "timeout_s": 1e9}}
    other = _route_request("other", max_tokens=12)
    newcomer = _route_request("newcomer", max_tokens=8)
    _admit_route_request(scheduler, waiting)
    scheduler.add_request(other)
    _complete_route_step(scheduler, scheduler.schedule())
    scheduler.add_request(newcomer)
    held = scheduler.schedule()
    assert held.num_scheduled_tokens == {"other": 1}
    assert scheduler.kv_cache_manager.get_blocks("waiting").get_block_ids()[0]
    _complete_route_step(scheduler, held)
    clock[0] += 9
    before_timeout = scheduler.schedule()
    assert waiting.status == RequestStatus.RUNNING and not before_timeout.finished_req_ids
    _complete_route_step(scheduler, before_timeout)
    clock[0] += 1
    released = scheduler.schedule()
    assert released.finished_req_ids == {"waiting"}
    assert "newcomer" in released.num_scheduled_tokens
    assert waiting.status == RequestStatus.FINISHED_ERROR
    assert not scheduler.kv_cache_manager.get_blocks("waiting").get_block_ids()[0]
    assert scheduler._model_input_streams == {}
    outputs = _complete_route_step(scheduler, released)
    errors = [output for batch in outputs.values() for output in batch.outputs if output.request_id == "waiting"]
    assert len(errors) == 1 and errors[0].finish_reason == FinishReason.ERROR
    assert errors[0].stop_reason == "Timed out waiting for text input after 10s"
    following = _complete_route_step(scheduler, scheduler.schedule())
    assert all(output.request_id != "waiting" for batch in following.values() for output in batch.outputs)
    with pytest.raises(ValueError, match="No active"):
        scheduler.append_text(TextInputUpdate(request_id="waiting", token_ids=[32]))


def test_new_text_and_eof_clear_only_the_actual_input_wait(route_scheduler_factory, monkeypatch):
    scheduler = route_scheduler_factory()
    clock = [100.0]
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.monotonic", lambda: clock[0])
    request = _route_request("request", max_tokens=8)
    request.additional_information = {"input_stream": {"token_ids": [31]}}
    _admit_route_request(scheduler, request)
    _complete_route_step(scheduler, scheduler.schedule())
    _complete_route_step(scheduler, scheduler.schedule())
    assert scheduler._model_input_streams["request"].wait_started_at == 100.0
    clock[0] += 9
    scheduler.append_text(TextInputUpdate(request_id="request", token_ids=[32]))
    _complete_route_step(scheduler, scheduler.schedule())
    assert scheduler._model_input_streams["request"].wait_started_at is None
    clock[0] += 9
    _complete_route_step(scheduler, scheduler.schedule())
    assert request.status == RequestStatus.RUNNING
    scheduler.append_text(TextInputUpdate(request_id="request", token_ids=[], final=True))
    clock[0] += 11
    drained = scheduler.schedule()
    assert drained.num_scheduled_tokens == {"request": 1} and not drained.finished_req_ids
    _complete_route_step(scheduler, drained)
    scheduler.finish_requests("request", RequestStatus.FINISHED_ABORTED)


def test_last_text_wait_timeout_emits_error_without_any_model_step(route_scheduler_factory, monkeypatch):
    scheduler = route_scheduler_factory()
    clock = [100.0]
    monkeypatch.setattr("vllm_omni.core.sched.omni_ar_scheduler.time.monotonic", lambda: clock[0])
    request = _route_request("request", max_tokens=8)
    request.additional_information = {"input_stream": {"token_ids": [31]}}
    _admit_route_request(scheduler, request)
    _complete_route_step(scheduler, scheduler.schedule())
    _complete_route_step(scheduler, scheduler.schedule())
    clock[0] += 10
    expired = scheduler.schedule()
    assert expired.total_num_scheduled_tokens == 0 and expired.finished_req_ids == {"request"}
    outputs = _complete_route_step(scheduler, expired)
    errors = [output for batch in outputs.values() for output in batch.outputs]
    assert len(errors) == 1 and errors[0].finish_reason == FinishReason.ERROR
    assert scheduler.requests == {} and not scheduler.has_requests()


def test_async_text_gate_counts_authorized_steps_before_outputs_arrive(route_scheduler_factory):
    scheduler = route_scheduler_factory(async_scheduling=True)
    request = _route_request("request", max_tokens=8)
    request.additional_information = {"input_stream": {"token_ids": [31, 32]}}
    _admit_route_request(scheduler, request)
    prefill = scheduler.schedule()
    prefill_output = _route_model_output(scheduler, prefill)
    decode = scheduler.schedule()
    decode_output = _route_model_output(scheduler, decode)
    assert decode.num_scheduled_tokens == {"request": 1}
    assert request.num_output_tokens == 0 and request.num_output_placeholders == 2
    assert _route_text_updates(prefill) == {"request": {"token_ids": [31, 32], "final": False}}
    scheduler.update_from_output(prefill, prefill_output)
    held = scheduler.schedule()
    assert held.num_scheduled_tokens == {} and _route_text_updates(held) == {}
    assert request.num_output_tokens == 1 and request.num_output_placeholders == 1
    scheduler.update_from_output(decode, decode_output)
    _complete_route_step(scheduler, held)
    scheduler.append_text(TextInputUpdate(request_id="request", token_ids=[33]))
    continued = scheduler.schedule()
    assert continued.scheduled_new_reqs == [] and continued.num_scheduled_tokens == {"request": 1}
    assert _route_text_updates(continued) == {"request": {"token_ids": [33], "final": False}}
    _complete_route_step(scheduler, continued)
    assert request.num_output_tokens == 3 and request.num_output_placeholders == 0
    scheduler.finish_requests("request", RequestStatus.FINISHED_ABORTED)


def test_async_text_gate_handles_split_prefill_and_updates_while_output_is_pending(route_scheduler_factory):
    scheduler = route_scheduler_factory(async_scheduling=True)
    request = _route_request("request", max_tokens=8, prompt_token_ids=[0] * 12)
    request.additional_information = {"input_stream": {"token_ids": [31]}}
    _admit_route_request(scheduler, request)
    partial = scheduler.schedule()
    partial_output = _route_model_output(scheduler, partial)
    assert partial.num_scheduled_tokens == {"request": 8}
    assert partial_output.sampled_token_ids == [[]] and request.num_output_placeholders == 0
    final_prefill = scheduler.schedule()
    final_output = _route_model_output(scheduler, final_prefill)
    assert final_prefill.num_scheduled_tokens == {"request": 4}
    assert request.num_output_placeholders == 1
    scheduler.update_from_output(partial, partial_output)
    scheduler.append_text(TextInputUpdate(request_id="request", token_ids=[32], final=True))
    decode = scheduler.schedule()
    decode_output = _route_model_output(scheduler, decode)
    assert decode.num_scheduled_tokens == {"request": 1}
    assert _route_text_updates(decode) == {"request": {"token_ids": [32], "final": True}}
    assert _route_text_updates(partial) == {"request": {"token_ids": [31], "final": False}}
    scheduler.update_from_output(final_prefill, final_output)
    scheduler.update_from_output(decode, decode_output)
    assert request.num_output_tokens == 2 and request.num_output_placeholders == 0
    scheduler.finish_requests("request", RequestStatus.FINISHED_ABORTED)


def test_async_real_preemption_drains_inflight_output_before_readmission(route_scheduler_factory):
    scheduler = route_scheduler_factory(num_blocks=5, async_scheduling=True)
    first = _route_request("a", max_tokens=6)
    second = _route_request("b", max_tokens=12)
    first.additional_information = {"input_stream": {"token_ids": [31]}}
    second.additional_information = {"input_stream": {"token_ids": list(range(10))}}
    _admit_route_request(scheduler, first)
    _admit_route_request(scheduler, second)
    for _ in range(7):
        _complete_route_step(scheduler, scheduler.schedule())
    pending = scheduler.schedule()
    pending_output = _route_model_output(scheduler, pending)
    assert pending.num_scheduled_tokens == {"b": 1} and second.num_output_placeholders == 1
    scheduler.append_text(TextInputUpdate(request_id="a", token_ids=[32, 33, 34, 35], final=True))
    for _ in range(8):
        scheduled = scheduler.schedule()
        output = _route_model_output(scheduler, scheduled)
        if scheduled.preempted_req_ids:
            assert scheduled.preempted_req_ids == {"b"}
            assert second.status == RequestStatus.PREEMPTED and second.num_stale_output_tokens == 1
            scheduler.append_text(TextInputUpdate(request_id="b", token_ids=[42], final=True))
            scheduler.update_from_output(pending, pending_output)
            assert second.num_stale_output_tokens == second.num_output_placeholders == 0
            scheduler.update_from_output(scheduled, output)
            break
        scheduler.update_from_output(pending, pending_output)
        pending, pending_output = scheduled, output
    else:
        pytest.fail("KV pressure did not preempt the in-flight request")
    replay_updates = []
    for _ in range(24):
        scheduled = scheduler.schedule()
        if any(data.req_id == "b" for data in scheduled.scheduled_new_reqs):
            replay_updates.append(_route_text_updates(scheduled)["b"])
        _complete_route_step(scheduler, scheduled)
        if not scheduler.has_requests():
            break
    assert replay_updates == [{"token_ids": [*range(10), 42], "final": True}]
    assert first.is_finished() and second.is_finished() and second.num_preemptions == 1
    assert first.num_in_flight_tokens == second.num_in_flight_tokens == 0
    assert scheduler._model_input_streams == {}


def test_async_cancel_with_inflight_output_does_not_resurrect_input(route_scheduler_factory):
    scheduler = route_scheduler_factory(async_scheduling=True)
    request = _route_request("request", max_tokens=8)
    request.additional_information = {"input_stream": {"token_ids": [31]}}
    _admit_route_request(scheduler, request)
    pending = scheduler.schedule()
    pending_output = _route_model_output(scheduler, pending)
    scheduler.finish_requests("request", RequestStatus.FINISHED_ABORTED)
    scheduler.update_from_output(pending, pending_output)
    assert scheduler._model_input_streams == {} and scheduler.requests == {}
    with pytest.raises(ValueError, match="No active"):
        scheduler.append_text(TextInputUpdate(request_id="request", token_ids=[32]))


def test_queued_stop_with_a_recorded_overflow_still_leaves_admission() -> None:
    """The overflow may already be on record when the stop is handled (an
    earlier update of the same session). Upstream still re-enqueues the
    request, so the override must take it back out either way instead of
    leaving a FINISHED_ERROR request for admission to trip over."""
    sched = _make_admission_scheduler(max_model_len=64)
    session = _make_request()
    sched.requests[session.request_id] = session
    session.num_computed_tokens = 3
    sched._streaming_context_overflow = {session.request_id: (session.client_index, "context_length_exceeded: earlier")}
    _make_queued_stop(session, _make_update([10, 20]))  # this update itself fits

    finished = sched._handle_stopped_request(session)

    assert finished is True
    assert len(sched.waiting) == 0
    assert len(sched.kv_holding_waiting) == 0
    assert session.status == RequestStatus.FINISHED_ERROR
    assert session.resumable is False
    sched._free_request.assert_not_called()


def test_parked_stop_with_a_recorded_overflow_keeps_the_streaming_counter_balanced() -> None:
    """Same as above with nothing queued: upstream parks the request as
    waiting for streaming input and counts it; the dequeue must uncount it."""
    from collections import deque

    sched = _make_admission_scheduler(max_model_len=64)
    session = _make_request()
    sched.requests[session.request_id] = session
    session.num_computed_tokens = 3
    sched._streaming_context_overflow = {session.request_id: (session.client_index, "context_length_exceeded: earlier")}
    session.resumable = True
    session.streaming_queue = deque()
    session.status = RequestStatus.FINISHED_STOPPED

    finished = sched._handle_stopped_request(session)

    assert finished is True
    assert len(sched.kv_holding_waiting) == 0
    assert sched.num_waiting_for_streaming_input == 0
    assert session.status == RequestStatus.FINISHED_ERROR
    sched._free_request.assert_not_called()


def test_context_overflow_emits_an_error_output_with_the_reason() -> None:
    sched = _make_scheduler(stage_id=0)
    sched._streaming_context_overflow = {"req-a": (2, "context_length_exceeded: too long")}
    outputs: dict[int, list] = {}

    sched._emit_streaming_context_overflow_outputs(outputs)

    (output,) = outputs[2]
    assert output.request_id == "req-a"
    assert output.finish_reason == FinishReason.ERROR
    assert output.stop_reason == "context_length_exceeded: too long"
    assert output.new_token_ids == []
    assert output.is_segment_finished is False
    assert sched._streaming_context_overflow == {}

    sched._emit_streaming_context_overflow_outputs(outputs)
    assert len(outputs[2]) == 1


def test_duplex_session_samples_its_last_frame_at_max_model_len_then_fails_cleanly(tmp_path) -> None:
    """A PersonaPlex-shaped session (one placeholder per 80 ms frame, one
    greedy token per frame) through the real scheduler and KV manager: the last
    frame it may run is the one whose sample lands exactly on max_model_len;
    the next append fails only that session, with an explicit error, and a
    concurrent session keeps running on the same engine."""
    sched = make_engine_duplex_scheduler(tmp_path)
    # "long" joins ten frames short of the context; "short" is a later caller.
    join_duplex_sessions(sched, {"long": DUPLEX_MAX_MODEL_LEN - 10, "short": 100})

    last_sample = None
    for _ in range(20):
        sampled_at, outputs = append_duplex_frame(sched)
        if "long" in sampled_at:
            last_sample = sampled_at["long"]
        if "long" not in sched.requests:
            break
    else:
        pytest.fail("the long session never reached max_model_len")

    # Prompt 2999 samples position 3000: the last one the worker can book.
    assert last_sample == DUPLEX_MAX_MODEL_LEN - 1
    error = outputs["long"]
    assert error.finish_reason == FinishReason.ERROR
    assert error.stop_reason.startswith(OmniARScheduler.STREAMING_CONTEXT_OVERFLOW_STOP_REASON)
    assert f"grow to {DUPLEX_MAX_MODEL_LEN} tokens" in error.stop_reason
    assert f"max_model_len {DUPLEX_MAX_MODEL_LEN}" in error.stop_reason

    # The other session was in the same step and keeps running afterwards.
    assert "short" in sampled_at
    for _ in range(3):
        sampled_at, _ = append_duplex_frame(sched)
        assert set(sampled_at) == {"short"}


def test_duplex_session_without_the_sample_reserve_crashes_on_the_exact_fill(tmp_path, monkeypatch) -> None:
    """Root cause of ``Sampled token IDs exceed the max model length. Total
    number of tokens: 3001 > max_model_len: 3000`` on builds before the
    streaming overflow guard: nothing stopped the append whose prompt fills
    max_model_len exactly, and the token that frame samples is position 3001.
    The guard therefore has to reserve the sampled token, not only the prompt
    (the test above)."""
    monkeypatch.setattr(OmniARScheduler, "_streaming_update_overflows", lambda *_args, **_kwargs: False)
    sched = make_engine_duplex_scheduler(tmp_path)
    join_duplex_sessions(sched, {"long": DUPLEX_MAX_MODEL_LEN - 10})

    for _ in range(9):
        append_duplex_frame(sched)
    assert sched.requests["long"].num_prompt_tokens == DUPLEX_MAX_MODEL_LEN - 1

    with pytest.raises(AssertionError, match=r"Total number of tokens: 3001 > max_model_len: 3000"):
        append_duplex_frame(sched)
    assert sched.requests["long"].num_prompt_tokens == DUPLEX_MAX_MODEL_LEN


@pytest.mark.parametrize("native", [True, False])
def test_async_chunk_reserves_parked_slots_during_ar_admission(monkeypatch, native) -> None:
    sched = _make_scheduler(stage_id=1)
    parked = SimpleNamespace(request_id="parked")
    sched.requests = {"parked": parked}
    sched.waiting = []
    sched.running = []
    sched._native_data_plane = native
    sched.max_num_active_reqs = 8
    sched.max_num_running_reqs = 8
    sched.input_coordinator = (
        SimpleNamespace(_async_chunk=True, _waiting_for_chunk_running=[parked], restore_queues=lambda _w, _r: None)
        if native
        else None
    )
    sched.chunk_transfer_adapter = (
        None
        if native
        else SimpleNamespace(
            waiting_for_chunk_running_requests=[parked],
            _held_non_active=[],
            process_pending_chunks=lambda *_a, **_kw: None,
            collect_failed_send_request_ids=lambda: {},
            restore_queues=lambda *_a, **_kw: None,
            postprocess_scheduler_output=lambda *_a, **_kw: None,
        )
    )
    sched._consume_pending_connector_output = lambda model_mode: None
    sched._process_pending_input_timeouts = lambda: None
    sched._should_defer_waiting_admission = lambda: False
    sched.get_finished_requests_needing_kv_transfer = lambda: {}
    sched._wrap_omni_scheduler_output = lambda output, **_kwargs: output
    observed_limits: list[int] = []

    def fake_schedule(self, _throttle_prefills=False):
        observed_limits.append(self.max_num_active_reqs)
        return SimpleNamespace(scheduled_new_reqs=[])

    monkeypatch.setattr(VLLMScheduler, "schedule", fake_schedule)

    sched.schedule()

    assert observed_limits == [7]
    assert sched.max_num_active_reqs == 8


@pytest.mark.parametrize(
    ("attention_type", "prompt_len", "recompute"),
    [("full_attention", 70, True), ("full_attention", 20, False), ("sliding_recompute", 20, True)],
)
def test_mrv2_talker_reuses_confirmed_prompt_window(attention_type, prompt_len, recompute) -> None:
    sched = _make_scheduler(stage_id=1, session_mode="duplex")
    sched._native_data_plane = True
    sched.vllm_config.model_config.custom_process_next_stage_input_func = (
        "vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni.tts2code2wav_async_chunk"
    )
    sched.max_model_len = 100
    sched.vllm_config.model_config.hf_config_name = "tts_config"
    sched.vllm_config.model_config.max_model_len = 100
    sched.vllm_config.model_config.hf_config = SimpleNamespace(
        model_type="minicpmtts",
        max_position_embeddings=100,
        attention_type=attention_type,
    )
    sched.finish_requests = MagicMock()
    session = _make_request()
    session.external_req_id = "native-talker"
    session.prompt_token_ids = [0] * prompt_len
    del session._all_token_ids[:]
    session._all_token_ids.extend(session.prompt_token_ids)
    session.append_output_token_ids([7, 8, 9, 6561])
    session.num_prompt_tokens = prompt_len
    session.num_computed_tokens = prompt_len + 3  # EOS was sampled, not fed back into the model.
    session.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    sched.num_waiting_for_streaming_input = 1
    session.model_intermediate_buffer = {
        "native_duplex": True,
        "meta": {
            "next_stage_prompt_len": 20,
            "streaming_condition_seq": 0,
        },
    }
    update = _make_talker_update(20, reserve=10, condition_seq=1)
    sched._update_request_as_session(session, update)
    assert session.num_computed_tokens == (0 if recompute else prompt_len + 3)
    assert session.num_prompt_tokens == 43
    assert update.model_intermediate_buffer["ids"]["streaming_prompt_previous_codes"] == [7, 8, 9]
    assert update.model_intermediate_buffer["meta"]["streaming_prompt_recompute"] is recompute
    sched.finish_requests.assert_not_called()
    if recompute:
        sched._free_request_blocks.assert_called_once_with(session)
    else:
        sched._free_request_blocks.assert_not_called()


def test_stage0_uniform_window_retains_stride_th_evicted_unit() -> None:
    """The uniform window keeps every stride-th evicted unit inside the budget.

    With five 9-token units, stride 2 and a retained budget of 40 tokens, a
    trim must mark the 2nd and 4th evicted units as retained, drop the others
    by position, and land the session on the same low watermark accounting.
    """
    session = SimpleNamespace(
        num_prompt_tokens=48,
        _all_token_ids=[0] * 48 + [40],
        num_computed_tokens=49,
        num_output_placeholders=0,
        _minicpmo45_window_open_start=42,
        _minicpmo45_window_units=[{"length": 9, "generated_token_ids": [41 + i]} for i in range(5)],
    )

    update = _make_minicpm_window_update(seq=2, mode="uniform", high=30, low=30)
    config = update.model_intermediate_buffer["duplex"]["runtime_config"]["duplex_window_config"]
    config["uniform_retain_stride"] = 2
    config["uniform_retain_max_tokens"] = 40

    assert prepare_stage0_window(session, update, segment_output_ids=[40])

    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan["replace"] is True
    assert plan["mode"] == "uniform"
    # Evictions run 1..5: the 2nd and 4th (positions 1 and 3) are retained,
    # the odd ones drop. The retained slots plus the new unit land exactly on
    # the low watermark, so the backstop never fires.
    assert plan["dropped_positions"] == [0, 2, 4]
    assert plan["dropped_tokens"] == 27
    assert plan["replacement_prompt_len"] == 30
    units = list(session._minicpmo45_window_units)
    retained = [u for u in units if u.get("retained") is True]
    assert [u["generated_token_ids"] for u in retained] == [[42], [44]]
    # The open start advances past every surviving unit (2 retained + the
    # newly appended one).
    assert session._minicpmo45_window_open_start == 3 + 9 * 3


def test_stage0_uniform_window_retained_budget_bounds_the_marks() -> None:
    """A retained budget smaller than one unit retains nothing."""
    session = SimpleNamespace(
        num_prompt_tokens=48,
        _all_token_ids=[0] * 48 + [40],
        num_computed_tokens=49,
        num_output_placeholders=0,
        _minicpmo45_window_open_start=42,
        _minicpmo45_window_units=[{"length": 9, "generated_token_ids": [41 + i]} for i in range(5)],
    )

    update = _make_minicpm_window_update(seq=2, mode="uniform", high=30, low=30)
    config = update.model_intermediate_buffer["duplex"]["runtime_config"]["duplex_window_config"]
    config["uniform_retain_stride"] = 2
    config["uniform_retain_max_tokens"] = 5

    assert prepare_stage0_window(session, update, segment_output_ids=[40])

    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan["replace"] is True
    # No unit fits the 5-token retained budget, so the trim behaves like a
    # plain prefix drop and retains nothing.
    assert plan["dropped_positions"] == [0, 1, 2]
    assert all(not u.get("retained") for u in session._minicpmo45_window_units)
    assert len(session._minicpmo45_window_units) == 3


def test_stage0_uniform_window_displaces_oldest_retained_across_second_trim() -> None:
    """A full retained budget slides forward instead of pinning the first units.

    The first trim fills the retained budget exactly (two 9-token units into
    an 18-token budget). A second trim that reaches another stride-th eviction
    must displace the oldest retained unit for the new one: the displaced
    unit's position joins the drop set after the in-flight prefix drop, so
    the plan names a non-monotonic position set the worker deletes exactly.
    """
    session = SimpleNamespace(
        num_prompt_tokens=48,
        _all_token_ids=[0] * 48 + [40],
        num_computed_tokens=49,
        num_output_placeholders=0,
        _minicpmo45_window_open_start=42,
        _minicpmo45_window_units=[{"length": 9, "generated_token_ids": [41 + i]} for i in range(5)],
    )

    first = _make_minicpm_window_update(seq=2, mode="uniform", high=30, low=30)
    config = first.model_intermediate_buffer["duplex"]["runtime_config"]["duplex_window_config"]
    config["uniform_retain_stride"] = 2
    # Exactly two 9-token retained units: the budget leaves this trim full.
    config["uniform_retain_max_tokens"] = 18

    assert prepare_stage0_window(session, first, segment_output_ids=[40])

    first_plan = first.model_intermediate_buffer["duplex"]["stage0_window"]
    assert first_plan["dropped_positions"] == [0, 2, 4]
    retained_after_first = [u for u in session._minicpmo45_window_units if u.get("retained") is True]
    assert [u["generated_token_ids"] for u in retained_after_first] == [[42], [44]]

    # The worker applied the replacement prompt (30 tokens) and three more
    # units completed since: the second trim starts from a full budget.
    session.num_prompt_tokens = 30
    session._all_token_ids = [0] * 30 + [50, 51, 52, 53, 54, 55, 56]
    session._minicpmo45_window_units.extend({"length": 9, "generated_token_ids": [60 + i]} for i in range(3))

    second = _make_minicpm_window_update(seq=3, mode="uniform", high=36, low=27)
    config = second.model_intermediate_buffer["duplex"]["runtime_config"]["duplex_window_config"]
    config["uniform_retain_stride"] = 2
    config["uniform_retain_max_tokens"] = 18

    assert prepare_stage0_window(session, second, segment_output_ids=[50, 51, 52, 53, 54, 55, 56])

    plan = second.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan["replace"] is True
    assert plan["mode"] == "uniform"
    # The stride hit at the 4th unit finds the budget full (18 of 18): the
    # oldest retained unit is displaced so the set slides forward. Its
    # position lands after the in-flight prefix drop, so the drop set is not
    # monotonically increasing — the worker deletes exactly these positions.
    assert plan["dropped_positions"] == [2, 0]
    assert plan["dropped_tokens"] == 18
    assert plan["replacement_prompt_len"] == 27
    retained_after_second = [u for u in session._minicpmo45_window_units if u.get("retained") is True]
    # The oldest retained unit [42] gave up its slot to the newer [60];
    # [44] keeps its budget and never re-competes.
    assert [u["generated_token_ids"] for u in retained_after_second] == [[44], [60]]
    assert session._minicpmo45_window_open_start == 3 + 9 * 5


def test_stage0_uniform_window_displacement_evicts_just_enough_for_unequal_units() -> None:
    """Displacement plans the replacement before mutating the retained set.

    The retained budget is full of two 9-token units when a stride-selected
    17-token unit arrives: one eviction cannot fit it (26 of an 18-token
    budget), so the trim evicts both 9s and admits the 17 — instead of the
    old behavior of evicting one retained unit for nothing and then dropping
    the new unit too. The drop set is non-monotonic and the replacement
    length agrees with the surviving units.
    """
    session = SimpleNamespace(
        num_prompt_tokens=48,
        _all_token_ids=[0] * 48 + [40],
        num_computed_tokens=49,
        num_output_placeholders=0,
        _minicpmo45_window_open_start=42,
        _minicpmo45_window_units=[{"length": 9, "generated_token_ids": [41 + i]} for i in range(5)],
    )

    first = _make_minicpm_window_update(seq=2, mode="uniform", high=30, low=30)
    config = first.model_intermediate_buffer["duplex"]["runtime_config"]["duplex_window_config"]
    config["uniform_retain_stride"] = 2
    # Exactly two 9-token retained units: the budget leaves this trim full.
    config["uniform_retain_max_tokens"] = 18

    assert prepare_stage0_window(session, first, segment_output_ids=[40])

    retained_after_first = [u for u in session._minicpmo45_window_units if u.get("retained") is True]
    assert [u["generated_token_ids"] for u in retained_after_first] == [[42], [44]]

    # The worker applied the replacement prompt; three more units completed
    # since, with the 17-token one unequal to the retained 9s.
    session.num_prompt_tokens = 30
    session._all_token_ids = [0] * 30 + [50, 51, 52, 53, 54, 55, 56]
    session._minicpmo45_window_units = [
        {"length": 9, "generated_token_ids": [42], "retained": True},
        {"length": 9, "generated_token_ids": [44], "retained": True},
        {"length": 9, "generated_token_ids": [60]},
        {"length": 17, "generated_token_ids": [62]},
        {"length": 9, "generated_token_ids": [64]},
    ]

    second = _make_minicpm_window_update(seq=3, mode="uniform", high=60, low=36)
    second.prompt_token_ids = [0] * 28
    config = second.model_intermediate_buffer["duplex"]["runtime_config"]["duplex_window_config"]
    config["uniform_retain_stride"] = 2
    config["uniform_retain_max_tokens"] = 18

    assert prepare_stage0_window(session, second, segment_output_ids=[50, 51, 52, 53, 54, 55, 56])

    plan = second.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan["replace"] is True
    # Evictions 1..4: the fresh 9 drops, the stride-selected 17 finds the
    # budget full (18 of 18) and evicts both retained 9s to admit itself,
    # then the trailing fresh 9 drops. The displaced positions land after
    # the in-flight drop, so the set is non-monotonic.
    assert plan["dropped_positions"] == [2, 0, 1, 4]
    assert plan["dropped_tokens"] == 36
    # The 17-token unit is admitted — never evicting for a unit that is
    # then dropped anyway.
    retained_after_second = [u for u in session._minicpmo45_window_units if u.get("retained") is True]
    assert [u["generated_token_ids"] for u in retained_after_second] == [[62]]
    # Scheduler/worker length agreement: the replacement prompt is exactly
    # the preserve span plus the surviving units.
    assert plan["replacement_prompt_len"] == 3 + sum(int(u["length"]) for u in session._minicpmo45_window_units)
    assert plan["replacement_prompt_len"] == 29
    assert session._minicpmo45_window_open_start == 3 + 17 + 9


def test_stage0_uniform_displacement_is_all_or_nothing() -> None:
    """A mixed-size displacement only evicts when the admission follows.

    A pre-retained 9-token unit against an 18-token budget with a
    17-token unit arriving under a full budget: freeing the 9 alone cannot
    fit 17, so the displacement must not run — the pre-retained unit
    stays and the 17-token unit drops like a normal eviction, never one
    old unit evicted for nothing and the new one dropped too.
    """
    session = SimpleNamespace(
        num_prompt_tokens=75,
        _all_token_ids=[0] * 75 + [40],
        num_computed_tokens=76,
        num_output_placeholders=0,
        _minicpmo45_window_open_start=75 - 9 - 17 - 9 - 20 - 20,
        # 5 units: [9 (pre-retained), 17, 9, 20, 20].
        _minicpmo45_window_units=[
            {"length": 9, "generated_token_ids": [41], "retained": True},
            {"length": 17, "generated_token_ids": [42]},
            {"length": 9, "generated_token_ids": [43]},
            {"length": 20, "generated_token_ids": [44]},
            {"length": 20, "generated_token_ids": [45]},
        ],
    )

    update = _make_minicpm_window_update(seq=2, mode="uniform", high=70, low=70)
    config = update.model_intermediate_buffer["duplex"]["runtime_config"]["duplex_window_config"]
    config["uniform_retain_stride"] = 2
    config["uniform_retain_max_tokens"] = 18

    assert prepare_stage0_window(session, update, segment_output_ids=[40])

    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan["replace"] is True
    # The pre-retained unit survives (position 0 is NOT in dropped_positions).
    assert 0 not in plan["dropped_positions"]
    units = list(session._minicpmo45_window_units)
    # Some unit carries the retained mark.
    assert any(u.get("retained") is True for u in units)
    # The 17-token unit (position 1) IS dropped: the budget held a 9-token
    # retained unit and 9 + 17 = 26 > 18, so displacement cannot free enough.
    assert 1 in plan["dropped_positions"]


def test_stage0_uniform_window_backstop_unmarks_oldest_retained_units() -> None:
    """The retained-budget backstop unmarks the oldest retained units.

    Two pre-retained units keep their slots through the main loop, so once
    every unretained unit that must drop has dropped, the landing still sits
    above the low watermark. The backstop must then unmark retained units
    from the oldest, appending their positions to the plan, until the
    replacement fits — the retained set slides forward over time.
    """
    session = SimpleNamespace(
        num_prompt_tokens=48,
        _all_token_ids=[0] * 48 + [40],
        num_computed_tokens=49,
        num_output_placeholders=0,
        _minicpmo45_window_open_start=42,
        # 5 units: positions 0 and 1 pre-retained, 2-4 unmarked.
        _minicpmo45_window_units=[
            {"length": 9, "generated_token_ids": [41 + i], **({"retained": True} if i < 2 else {})} for i in range(5)
        ],
    )

    update = _make_minicpm_window_update(seq=2, mode="uniform", high=30, low=30)
    config = update.model_intermediate_buffer["duplex"]["runtime_config"]["duplex_window_config"]
    config["uniform_retain_stride"] = 2
    config["uniform_retain_max_tokens"] = 40

    assert prepare_stage0_window(session, update, segment_output_ids=[40])

    plan = update.model_intermediate_buffer["duplex"]["stage0_window"]
    assert plan["replace"] is True
    # The main loop drops the odd evictions (positions 2 and 4) and marks the
    # stride-th ones (3, and the new unit at 5); with the two pre-retained
    # units the landing sits at 57 - 18 = 39, still above low 30. The backstop
    # unmarks the oldest retained unit (position 0) to land exactly on 30.
    assert plan["dropped_positions"] == [2, 4, 0]
    assert plan["replacement_prompt_len"] == 30
    units = list(session._minicpmo45_window_units)
    retained = [u for u in units if u.get("retained") is True]
    assert [u["generated_token_ids"] for u in retained] == [[42], [44], [40]]

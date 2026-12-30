# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
from vllm.v1.request import RequestStatus

from tests.core.sched.conftest import make_engine_core_request
from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.core.sched.omni_scheduler_mixin import OmniSchedulerMixin
from vllm_omni.engine.async_engine_utils import apply_omni_final_stage_metadata
from vllm_omni.engine.serialization import deserialize_additional_information

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _omit_flags(*, force_kv_transfer: bool) -> tuple[bool, bool, dict]:
    tagged = apply_omni_final_stage_metadata(
        make_engine_core_request(),
        final_stage_id=0,
        force_kv_transfer=force_kv_transfer,
    )
    scheduler = OmniARScheduler.__new__(OmniARScheduler)
    scheduler._omits_kv_transfer_cache = {}
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0))
    request = SimpleNamespace(
        request_id="req",
        additional_information=tagged.additional_information,
    )
    omits_kv = scheduler._request_omits_kv_transfer_to_next_stage(request)
    omits_chunk, _ = scheduler._omni_final_stage_flags(request)
    metadata = deserialize_additional_information(tagged.additional_information)
    return omits_kv, omits_chunk, metadata


def test_stage_zero_request_omits_kv_transfer():
    omits_kv, omits_chunk, metadata = _omit_flags(force_kv_transfer=False)

    assert omits_kv
    assert omits_chunk
    assert "omni_force_kv_transfer" not in metadata


def test_cfg_companion_forces_kv_transfer_without_downstream_payload():
    omits_kv, omits_chunk, metadata = _omit_flags(force_kv_transfer=True)

    assert not omits_kv
    assert omits_chunk
    assert metadata["omni_final_stage_id"] == 0
    assert metadata["omni_force_kv_transfer"] is True


class _ChunkRequest(SimpleNamespace):
    # Scheduler sets require hashable requests; the request ID stays fixed.
    def __hash__(self) -> int:  # type: ignore[override]
        return hash(self.request_id)

    def __eq__(self, other):
        return isinstance(other, _ChunkRequest) and other.request_id == self.request_id


def _make_chunk_request(final_stage_id: int, *, force_kv_transfer: bool = False):
    tagged = apply_omni_final_stage_metadata(
        make_engine_core_request(request_id="req-shm-leak"),
        final_stage_id=final_stage_id,
        force_kv_transfer=force_kv_transfer,
    )
    request = _ChunkRequest(
        request_id="req-shm-leak",
        additional_information=tagged.additional_information,
        num_in_flight_tokens=1,
        num_stale_output_tokens=0,
        sampling_params=SimpleNamespace(num_logprobs=None),
        has_encoder_inputs=False,
        pooling_params=None,
        status=RequestStatus.RUNNING,
        resumable=False,
        num_output_placeholders=0,
        spec_token_ids=[],
        _output_token_ids=[],
        num_computed_tokens=1,
        stop_reason=None,
        num_nans_in_logits=None,
        client_index=0,
        trace_headers=None,
    )
    request.is_finished = lambda: False
    request.get_finished_reason = lambda: None
    request.take_prefill_stats = lambda: None
    request.take_events = lambda: None
    return request


def test_streaming_session_update_invalidates_omits_kv_transfer_cache():
    scheduler = OmniARScheduler.__new__(OmniARScheduler)
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0))
    scheduler._omits_kv_transfer_cache = {}
    scheduler.deferred_waiting = set()
    scheduler.kv_holding_waiting = []
    scheduler.collect_stats = False
    tagged = apply_omni_final_stage_metadata(make_engine_core_request(), final_stage_id=0)

    class Session(SimpleNamespace):
        __hash__ = object.__hash__  # type: ignore[assignment]

    session = Session(
        request_id="req",
        additional_information=tagged.additional_information,
        status=RequestStatus.WAITING,
    )
    assert scheduler._omni_final_stage_flags(session)[0]
    assert "req" in scheduler._omits_kv_transfer_cache
    update = SimpleNamespace(
        additional_information={"omni_final_stage_id": 1},
        model_intermediate_buffer=None,
        arrival_time=0.0,
        sampling_params=None,
    )

    OmniSchedulerMixin._finish_streaming_session_update(scheduler, session, update)

    assert scheduler._omits_kv_transfer_cache == {}
    assert session.additional_information == {"omni_final_stage_id": 1}
    assert not scheduler._request_omits_kv_transfer_to_next_stage(session)


def test_omits_cache_misses_when_payload_object_is_replaced():
    scheduler = OmniARScheduler.__new__(OmniARScheduler)
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(stage_id=0))
    scheduler._omits_kv_transfer_cache = {}
    tagged = apply_omni_final_stage_metadata(make_engine_core_request(), final_stage_id=0)
    request = SimpleNamespace(
        request_id="req",
        additional_information=tagged.additional_information,
    )
    assert scheduler._omni_final_stage_flags(request)[0]
    request.additional_information = {"omni_final_stage_id": 1}

    assert not scheduler._omni_final_stage_flags(request)[0]


class _HashableNamespace(SimpleNamespace):
    """Identity-hashable request stub matching vLLM Request semantics."""

    __hash__ = object.__hash__
    __eq__ = object.__eq__


def _make_free_request_scheduler(status: RequestStatus):
    scheduler = OmniARScheduler.__new__(OmniARScheduler)
    request = _HashableNamespace(
        request_id="req",
        client_index=0,
        status=status,
        num_computed_tokens=10,
        num_output_placeholders=0,
        additional_information=None,
        is_finished=lambda: True,
    )
    scheduler._omits_kv_transfer_cache = {}
    scheduler.encoder_cache_manager = SimpleNamespace(free=lambda _request: None)
    scheduler.finished_req_ids = set()
    scheduler.finished_req_ids_dict = None
    scheduler._new_prompt_len_snapshot = {}
    scheduler._connector_finished = lambda _request: (False, None)
    scheduler._should_transfer_kv_for_request = lambda _request_id: True
    scheduler.requests_needing_kv_transfer = {}
    scheduler.waiting_for_transfer_free = set()
    scheduler.active_kv_transfers = set()
    scheduler.pending_stop_after_extraction = set()
    scheduler.transfer_triggered_requests = set()
    scheduler.input_coordinator = None
    scheduler._kv_wait_start_ts = {}
    freed: list[str] = []
    scheduler._free_blocks = lambda req: freed.append(req.request_id)
    return scheduler, request, freed


def test_decode_to_dit_transfer_keeps_prefill_and_decode_blocks():
    """The DiT export must include blocks allocated for the imported prefix."""
    scheduler = OmniARScheduler.__new__(OmniARScheduler)
    scheduler.requests_needing_kv_transfer = {}
    scheduler._should_transfer_kv_for_request = lambda _request_id: True
    scheduler.kv_cache_manager = SimpleNamespace(
        # Blocks 10 and 11 represent the imported Prefill prefix; block 12
        # contains locally generated Decode tokens. Block 13 is unused tail.
        get_block_ids=lambda _request_id: ([10, 11, 12, 13],),
    )
    scheduler.cache_config = SimpleNamespace(block_size=4)

    scheduler._mark_request_for_kv_transfer("req", seq_len=10)

    assert scheduler.requests_needing_kv_transfer["req"] == {
        "seq_len": 10,
        "block_ids": [10, 11, 12],
    }


@pytest.mark.parametrize(
    ("current_stage_id", "final_stage_id", "expected"),
    [
        (0, 0, False),
        (0, 1, True),
        (1, 1, False),
        (1, 2, True),
    ],
)
def test_downstream_kv_transfer_is_relative_to_current_stage(
    current_stage_id: int,
    final_stage_id: int,
    expected: bool,
):
    scheduler = OmniARScheduler.__new__(OmniARScheduler)
    scheduler.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            stage_id=current_stage_id,
            omni_kv_config={"need_send_cache": True},
        )
    )
    scheduler._omits_kv_transfer_cache = {}
    scheduler.requests = {
        "req": SimpleNamespace(
            request_id="req",
            additional_information={"omni_final_stage_id": final_stage_id},
        )
    }

    assert scheduler._should_transfer_kv_for_request("req") is expected


@pytest.mark.parametrize(
    "status",
    [
        RequestStatus.FINISHED_ABORTED,
        RequestStatus.FINISHED_ERROR,
        RequestStatus.FINISHED_IGNORED,
    ],
)
def test_failed_request_does_not_start_downstream_kv_transfer(status: RequestStatus):
    scheduler, request, freed = _make_free_request_scheduler(status)
    scheduler.requests_needing_kv_transfer["req"] = {
        "seq_len": 10,
        "block_ids": [10],
    }
    scheduler.pending_stop_after_extraction.add("req")
    scheduler.transfer_triggered_requests.add("req")

    result = OmniARScheduler._free_request(scheduler, request)

    assert result == (None, None)
    assert scheduler.requests_needing_kv_transfer == {}
    assert "req" not in scheduler.pending_stop_after_extraction
    assert "req" not in scheduler.transfer_triggered_requests
    assert freed == ["req"]


def test_successful_request_still_starts_downstream_kv_transfer():
    scheduler, request, freed = _make_free_request_scheduler(RequestStatus.FINISHED_STOPPED)

    def mark_for_transfer(request_id: str, seq_len: int):
        scheduler.requests_needing_kv_transfer[request_id] = {
            "seq_len": seq_len,
            "block_ids": [10],
        }

    scheduler._mark_request_for_kv_transfer = mark_for_transfer

    result = OmniARScheduler._free_request(scheduler, request)

    assert result == (
        {
            "past_key_values": [10],
            "kv_metadata": {"seq_len": 10, "block_ids": [10]},
        },
        None,
    )
    assert "req" in scheduler.waiting_for_transfer_free
    assert freed == []


def test_aborted_request_keeps_blocks_until_active_transfer_is_acknowledged():
    scheduler, request, freed = _make_free_request_scheduler(RequestStatus.FINISHED_ABORTED)
    scheduler.active_kv_transfers.add("req")
    scheduler.transfer_triggered_requests.add("req")

    result = OmniARScheduler._free_request(scheduler, request)

    assert result == (None, None)
    assert "req" in scheduler.active_kv_transfers
    assert "req" in scheduler.waiting_for_transfer_free
    assert "req" in scheduler.transfer_triggered_requests
    assert freed == []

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
    scheduler._omits_kv_transfer_cache = {}
    tagged = apply_omni_final_stage_metadata(make_engine_core_request(), final_stage_id=0)
    request = SimpleNamespace(
        request_id="req",
        additional_information=tagged.additional_information,
    )
    assert scheduler._omni_final_stage_flags(request)[0]
    request.additional_information = {"omni_final_stage_id": 1}

    assert not scheduler._omni_final_stage_flags(request)[0]

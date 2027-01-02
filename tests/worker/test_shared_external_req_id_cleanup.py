# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for shared external_req_id cleanup across sibling n > 1 requests."""

import threading
import uuid
from collections import defaultdict, deque
from types import SimpleNamespace

import pytest

from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _make_real_cleanup_plane(connector=None, *, stage_id: int = 0) -> OmniRunnerDataPlane:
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
        _uncommitted_payloads={},
        _uncommitted_perf_chunks={},
        _paused_chunk_receivers=set(),
        _chunk_receiver_handles={},
        _pending_streaming_prefills={},
        _deferred_shm_releases=set(),
        _pending_full_payload_send={},
        _full_payload_token_ends={},
        _pending_save_reqs={},
        _pending_save_counts=defaultdict(int),
        _deferred_send_cleanup=set(),
        _request_ids_mapping={},
        _omni_connector_initialized=True,
        _put_req_chunk=defaultdict(int),
        _get_req_chunk=defaultdict(int),
        _send_side_request_payload={},
        _code_prompt_token_ids=defaultdict(list),
        _cached_ic={},
        _ramp_chunk_count=defaultdict(int),
        _adaptive_states={},
        _processor_request_state_attrs=set(),
        _active_recv_claim_keys={},
        _recv_claim_abandons=deque(),
        _pending_load_reqs={},
        _finished_load_reqs=set(),
        _chunk_ready_req_ids=set(),
        _chunk_finished_req_ids=set(),
        _chunk_stream_completed=set(),
        _pending_generation_recv_hold=set(),
        _stage_recv_req_ids=set(),
        _full_payload_pending_broadcast_req_ids=set(),
        _async_chunk_updated_req_ids=set(),
        _local_stage_payload_cache={},
        _local_request_metadata={},
        _lock=threading.Lock(),
        _omni_connector=connector,
        _stage_id=stage_id,
        _next_stage_id=stage_id + 1,
        _save_work_available=threading.Event(),
        _work_available=threading.Event(),
    )
    return plane


def _make_req(req_id: str, external_req_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        req_id=req_id,
        external_req_id=external_req_id,
        prompt_token_ids=[1, 2],
        num_computed_tokens=0,
        resumable=False,
        additional_information=SimpleNamespace(entries={}),
        sampling_params=None,
    )


def test_data_plane_preserves_shared_ext_id_even_if_sibling_not_yet_mapped() -> None:
    ext_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    req_a, req_b = f"0_{ext_id}", f"1_{ext_id}"
    plane = _make_real_cleanup_plane()
    unlinked: list[str] = []
    plane._unlink_unconsumed = lambda target: unlinked.append(target) or 1

    plane.register_request(_make_req(req_a, ext_id))
    plane.register_request(_make_req(req_b, ext_id))

    # Only sibling A has sent a chunk (so only req_a is in _request_ids_mapping).
    plane._request_ids_mapping[req_a] = ext_id
    plane._put_req_chunk[ext_id] = 1
    plane._pending_streaming_prefills[ext_id] = {"prefill": True}
    plane._deferred_shm_releases.add(ext_id)
    plane._send_side_request_payload[ext_id] = {"buf": 1}
    plane._cached_ic[ext_id] = 3

    # Sibling A finishes while sibling B is still registered in _native_requests.
    plane._cleanup_finished_entries([req_a])

    assert req_a not in plane._request_ids_mapping
    assert plane._put_req_chunk[ext_id] == 1
    assert ext_id in plane._pending_streaming_prefills
    assert ext_id in plane._deferred_shm_releases
    assert ext_id in plane._send_side_request_payload
    assert ext_id in plane._cached_ic
    assert unlinked == []

    # Sibling B finishes without ever entering _request_ids_mapping:
    # all shared ext_id state is now reclaimed exactly once.
    plane._cleanup_finished_entries([req_b])

    assert ext_id not in plane._put_req_chunk
    assert ext_id not in plane._pending_streaming_prefills
    assert ext_id not in plane._deferred_shm_releases
    assert ext_id not in plane._send_side_request_payload
    assert ext_id not in plane._cached_ic
    assert unlinked == [ext_id]


def test_atomic_shm_siblings_do_not_collide_on_chunk_zero() -> None:
    ext_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    req_a, req_b = f"0_{ext_id}", f"1_{ext_id}"
    connector = SharedMemoryConnector({"atomic_chunk_shm": True})
    plane = _make_real_cleanup_plane(connector=connector, stage_id=0)
    try:
        plane.register_request(_make_req(req_a, ext_id))
        plane.register_request(_make_req(req_b, ext_id))

        # Sibling A enqueues chunk 0 and publishes it with atomic hard-link.
        ok_a, _ = plane._enqueue_chunk_payload(SimpleNamespace(request_id=req_a, external_req_id=ext_id), {"s": "a"})
        assert ok_a
        task_a = plane._pending_save_reqs[ext_id].popleft()
        plane._pending_save_counts[ext_id] = 0
        assert task_a["put_key"] == f"{ext_id}_0_0"
        assert connector.put("0", "1", task_a["put_key"], {"s": "a"})[0]

        # Sibling A finishes while B is still live: chunk 0 stays unconsumed in /dev/shm.
        plane._cleanup_finished_entries([req_a])
        assert plane._put_req_chunk[ext_id] == 1

        # Sibling B enqueues its first chunk: must get chunk_id=1, NOT collide on chunk 0.
        ok_b, _ = plane._enqueue_chunk_payload(SimpleNamespace(request_id=req_b, external_req_id=ext_id), {"s": "b"})
        assert ok_b
        task_b = plane._pending_save_reqs[ext_id].popleft()
        plane._pending_save_counts[ext_id] = 0
        assert task_b["put_key"] == f"{ext_id}_0_1"
        assert connector.put("0", "1", task_b["put_key"], {"s": "b"})[0]

        # Last sibling finishes -> cleanup clears counter and deferred shm release works.
        plane._deferred_shm_releases.add(ext_id)
        plane._cleanup_finished_entries([req_b])
        assert ext_id not in plane._put_req_chunk
        assert not any(k.startswith(f"{ext_id}_0_") for k in connector._pending_keys)
    finally:
        connector.cleanup_prefix(f"{ext_id}_0_")
        connector.close()


def test_direct_cleanup_excludes_self_in_native_requests() -> None:
    ext_id = f"chatcmpl-{uuid.uuid4().hex[:8]}"
    plane = _make_real_cleanup_plane()
    plane.register_request(_make_req("bad", ext_id))
    plane._request_ids_mapping["bad"] = ext_id
    plane._put_req_chunk[ext_id] = 2
    plane._send_side_request_payload[ext_id] = {"stale": True}

    # No sibling shares ext_id, so cleanup must still drop it even while "bad"
    # remains in _native_requests.
    plane.cleanup_finished_request("bad")
    assert ext_id not in plane._put_req_chunk
    assert ext_id not in plane._send_side_request_payload

    # With another live sibling registered, cleanup must preserve ext_id.
    plane.register_request(_make_req("good", ext_id))
    plane._request_ids_mapping["bad"] = ext_id
    plane._put_req_chunk[ext_id] = 3
    plane.cleanup_finished_request("bad")
    assert plane._put_req_chunk[ext_id] == 3


def test_direct_cleanup_handles_plane_without_native_requests() -> None:
    plane = _make_real_cleanup_plane()
    del plane._native_requests
    plane._request_ids_mapping["r1"] = "ext-1"
    plane._put_req_chunk["ext-1"] = 1

    plane.cleanup_finished_request("r1")
    assert "ext-1" not in plane._put_req_chunk


def test_cleanup_concurrent_with_register_receivers_no_dict_mutation_error() -> None:
    plane = _make_real_cleanup_plane(stage_id=1)
    plane._async_chunk = True
    plane._native_resumable = False
    plane._recv_wait_since = lambda: {}
    for i in range(512):
        plane._request_ids_mapping[f"live-{i}"] = f"ext-live-{i}"

    errors: list[BaseException] = []
    stop = threading.Event()

    def register_loop() -> None:
        idx = 0
        try:
            while not stop.is_set():
                handle = SimpleNamespace(
                    request_id=f"reg-{idx}",
                    external_req_id=f"ext-reg-{idx}",
                    payload_sender_info=None,
                )
                plane.register_receivers([handle])
                idx += 1
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    def cleanup_loop() -> None:
        try:
            for i in range(512):
                req_id = f"clean-{i}"
                ext_id = f"ext-clean-{i}"
                plane._request_ids_mapping[req_id] = ext_id
                plane._put_req_chunk[ext_id] = 1
                plane.cleanup_finished_request(req_id)
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    t_reg = threading.Thread(target=register_loop, daemon=True)
    t_clean = threading.Thread(target=cleanup_loop, daemon=True)
    t_reg.start()
    t_clean.start()
    t_clean.join(timeout=15.0)
    stop.set()
    t_reg.join(timeout=5.0)

    assert not t_clean.is_alive()
    assert errors == []

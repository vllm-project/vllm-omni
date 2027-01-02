# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Tests for O(1) descriptor forwarding, fail-closed checks, and abort-driven lease reclaim."""

from __future__ import annotations

import asyncio
import gc
import struct
import time
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_omni.distributed.omni_connectors.connectors.rust_shm_connector import RustShmConnector
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import (
    KVCacheTransferData,
    OmniKVCacheConfig,
    OmniKVTransferManager,
)
from vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport import (
    _OmniConnectorPayloadTransportMixin,
)
from vllm_omni.distributed.omni_connectors.utils.kv_utils import build_rank_aware_send_keys
from vllm_omni.engine.messages import AbortRequestMessage
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

try:
    import _vllm_omni_native

    _HAS_NATIVE = True
except ImportError:
    _vllm_omni_native = None
    _HAS_NATIVE = False

skip_without_native = pytest.mark.skipif(not _HAS_NATIVE, reason="_vllm_omni_native extension not built")


def _make_pair(tag: str, num_slots: int = 2, pay: int = 16 * 1024) -> tuple[str, RustShmConnector, RustShmConnector]:
    shm = f"/omni_p4_{tag}_{uuid.uuid4().hex[:12]}"
    w = RustShmConnector({"role": "writer", "shm_name": shm, "num_slots": num_slots, "slot_payload_bytes": pay})
    r = RustShmConnector({"role": "reader", "shm_name": shm, "reader_id": 0})
    return shm, w, r


class _NoKeyScanPoolProxy:
    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def claim_by_key(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("key scan must not run")

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@skip_without_native
def test_descriptor_only_fast_path_single_and_fanout() -> None:
    shm, writer, reader0 = _make_pair("desc_fast", num_slots=4, pay=64 * 1024)
    reader1 = RustShmConnector({"role": "reader", "shm_name": shm, "reader_id": 1})
    try:
        reader0._pool = _NoKeyScanPoolProxy(reader0._pool)
        reader1._pool = _NoKeyScanPoolProxy(reader1._pool)
        t1 = torch.arange(128, dtype=torch.float32)
        ok, size, meta = writer.put("0", "1", "req_n1", {"x": t1}, expected_readers=1)
        assert ok and meta is not None and meta["pool_name"] == shm and meta["reader_mask"] == 1
        assert len(meta["descriptor"]) == 64
        got = reader0.get("0", "1", "req_n1", {"descriptor": meta["descriptor"]})
        assert got is not None and got[1] == size and torch.equal(got[0]["x"], t1)
        assert reader0.get_stats()["descriptor_hits"] == 1 and reader0.get_stats()["key_scan_hits"] == 0

        t2 = {"k": torch.full((64,), 3.5, dtype=torch.bfloat16), "v": torch.arange(64, dtype=torch.int64)}
        ok2, size2, meta2 = writer.put("0", "1", "req_n2", t2, expected_readers=2)
        assert ok2 and meta2 is not None and meta2["reader_mask"] == 0b11
        d2 = {"descriptor": meta2["descriptor"]}
        got0, got1 = reader0.get("0", "1", "req_n2", d2), reader1.get("0", "1", "req_n2", d2)
        assert got0 is not None and got1 is not None and got0[1] == size2 and got1[1] == size2
        assert torch.equal(got0[0]["k"], t2["k"]) and torch.equal(got1[0]["v"], t2["v"])
        assert reader0.get_stats()["descriptor_hits"] == 2 and reader0.get_stats()["key_scan_hits"] == 0
        assert reader1.get_stats()["descriptor_hits"] == 1 and reader1.get_stats()["key_scan_hits"] == 0
    finally:
        reader0.close()
        reader1.close()
        writer.close()


@skip_without_native
def test_descriptor_fail_closed_security_and_integrity() -> None:
    shm, writer, reader0 = _make_pair("fail_closed")
    reader1 = RustShmConnector({"role": "reader", "shm_name": shm, "reader_id": 1})
    try:
        reader0._pool = _NoKeyScanPoolProxy(reader0._pool)
        reader1._pool = _NoKeyScanPoolProxy(reader1._pool)
        payload = torch.arange(32, dtype=torch.float32)
        ok, _, meta = writer.put("0", "1", "req_real", payload, expected_readers=1)
        assert ok and meta is not None
        raw_desc = bytes(meta["descriptor"])

        assert reader0.get("0", "1", "req_wrong", {"descriptor": raw_desc}) is None
        assert writer.stats()["claimed_slots"] == 0 and writer.stats()["pending_slots"] == 1
        assert reader1.get("0", "1", "req_real", {"descriptor": raw_desc}) is None

        bad_magic, bad_pool = bytearray(raw_desc), bytearray(raw_desc)
        bad_magic[0] ^= 0xFF
        bad_pool[8] ^= 0xFF
        for bad in (bytes(bad_magic), bytes(bad_pool), raw_desc[:16], "not_bytes"):
            assert reader0.get("0", "1", "req_real", {"descriptor": bad}) is None
        assert writer.stats()["claimed_slots"] == 0 and writer.stats()["pending_slots"] == 1

        got = reader0.get("0", "1", "req_real", {"descriptor": raw_desc})
        assert got is not None and torch.equal(got[0], payload)
        assert reader0.get("0", "1", "req_real", {"descriptor": raw_desc}) is None
        del got
        gc.collect()

        ok_old, _, meta_old = writer.put("0", "1", "req_stale", torch.ones(8, dtype=torch.float32))
        assert ok_old and meta_old is not None
        old_desc = bytes(meta_old["descriptor"])
        slot_idx, gen = struct.unpack_from("<I", old_desc, 32)[0], struct.unpack_from("<Q", old_desc, 24)[0]
        assert writer.cancel_slot(slot_idx, gen, 0xFF) is True and writer.stats()["free_slots"] == 2

        ok_new, _, meta_new = writer.put("0", "1", "req_stale", torch.full((8,), 9.0, dtype=torch.float32))
        assert ok_new and meta_new is not None
        assert reader0.get("0", "1", "req_stale", {"descriptor": old_desc}) is None
        got_new = reader0.get("0", "1", "req_stale", {"descriptor": meta_new["descriptor"]})
        assert got_new is not None and float(got_new[0][0].item()) == 9.0 and reader0.get_stats()["key_scan_hits"] == 0
        with pytest.raises(ValueError, match="reader_id"):
            reader0.get_lease("0", "1", "req_stale", {"descriptor": meta_new["descriptor"]}, reader_id=9)
    finally:
        reader0.close()
        reader1.close()
        writer.close()


@skip_without_native
def test_transport_metadata_propagation_payload_and_kv() -> None:
    desc_bytes = b"OMTR" + bytes(60)
    spec = _OmniConnectorPayloadTransportMixin._stage_payload_recv_spec(
        "req_1", "0", "1", sender_info={"connector_metadata": {"descriptor": desc_bytes, "pool_name": "/omni_p4_x"}}
    )
    assert spec[3] is not None and spec[3]["descriptor"] == desc_bytes

    _, writer, reader = _make_pair("kv_desc", pay=64 * 1024)
    try:
        reader._pool = _NoKeyScanPoolProxy(reader._pool)
        kv = KVCacheTransferData(
            "kv_req",
            {
                "key_cache": [torch.full((4, 2, 8), 2.0, dtype=torch.float32)],
                "value_cache": [torch.full((4, 2, 8), 3.0, dtype=torch.float32)],
            },
            [0],
            {"num_layers": 1, "seq_len": 4, "dtype": "float32"},
        )
        mgr = OmniKVTransferManager(
            OmniKVCacheConfig(None, from_stage="0", to_stage="1", stage_id=1, need_recv_cache=True, recv_timeout=5.0)
        )
        mgr._connector = reader
        for idx, s_info in enumerate(
            (
                {"connector_metadata": None},
                {0: {"connector_metadata": None}},
                {0: {"host": "127.0.0.1", "zmq_port": 50051, "connector_metadata": None}},
            )
        ):
            req_name = f"kv_req_{idx}"
            put_key = build_rank_aware_send_keys(req_name, "0", "1", mgr._tp_topo)[0]
            ok, _, cur_meta = writer.put("0", "1", put_key, {"layer_blocks": kv.layer_blocks, "metadata": kv.metadata})
            assert ok and cur_meta is not None
            patched = (
                {"connector_metadata": cur_meta}
                if "connector_metadata" in s_info
                else {0: {**s_info[0], "connector_metadata": cur_meta}}
            )
            data, size = mgr.receive_kv_cache_for_request(req_name, sender_info=patched)
            assert data is not None and size > 0
            assert torch.equal(data["layer_blocks"]["key_cache"][0], kv.layer_blocks["key_cache"][0])
        assert reader.get_stats()["descriptor_hits"] == 3 and reader.get_stats()["key_scan_hits"] == 0
    finally:
        reader.close()
        writer.close()


@skip_without_native
def test_pool_starvation_under_abort_claimed_protection_and_late_tombstone() -> None:
    shm, writer, reader = _make_pair("starve")
    tracker = _vllm_omni_native.RustLeaseTracker(16)
    try:
        t0, t1 = torch.full((64,), 1.5, dtype=torch.float32), torch.full((64,), 2.5, dtype=torch.float32)
        (_, _, m0), (_, _, m1) = writer.put("0", "1", "ab0", t0), writer.put("0", "1", "ab1", t1)
        assert m0 is not None and m1 is not None
        assert tracker.register_descriptor("req_0", shm, m0["descriptor"], m0["reader_mask"])["tracked"] is True
        assert tracker.register_descriptor("req_1", shm, m1["descriptor"], m1["reader_mask"])["tracked"] is True
        with pytest.raises(MemoryError):
            writer.put("0", "1", "healthy_blocked", t0)

        t_start = time.perf_counter()
        rep0, rep1 = tracker.abort_request("req_0"), tracker.abort_request("req_1")
        assert (time.perf_counter() - t_start) * 1000.0 < 5.0
        assert rep0["cancelled_slots"] == 1 and rep1["cancelled_slots"] == 1 and writer.stats()["free_slots"] == 2

        (_, _, m_h0), (_, _, m_h1) = writer.put("0", "1", "h0", t0), writer.put("0", "1", "h1", t1)
        assert m_h0 is not None and m_h1 is not None
        tracker.register_descriptor("req_c", shm, m_h0["descriptor"], 1)
        tracker.register_descriptor("req_p", shm, m_h1["descriptor"], 1)

        lease_res = reader.get_lease("0", "1", "h0", m_h0)
        assert lease_res is not None
        view0, _, lease0 = lease_res
        del lease_res
        rep_c, rep_p = tracker.abort_request("req_c"), tracker.abort_request("req_p")
        assert rep_c["cancelled_slots"] == 0 and rep_c["already_claimed_or_stale"] == 1
        assert rep_p["cancelled_slots"] == 1
        assert writer.stats()["claimed_slots"] == 1 and writer.stats()["free_slots"] == 1 and torch.equal(view0, t0)
        del view0
        lease0.release()
        gc.collect()
        assert writer.stats()["free_slots"] == 2

        tracker.abort_request("req_late")
        _, _, m_late = writer.put("0", "1", "late_k", t0)
        assert m_late is not None
        assert tracker.register_descriptor("req_late", shm, m_late["descriptor"], 1) == {
            "tracked": False,
            "cancelled_late_arrival": True,
            "cancelled": True,
        }
        assert writer.stats()["free_slots"] == 2
    finally:
        tracker.close()
        reader.close()
        writer.close()


class _BlockingAbortStagePool:
    def __init__(self, stage_id: int, abort_gate: asyncio.Event | None = None) -> None:
        self.stage_id, self.num_replicas, self.live_num_replicas = stage_id, 1, 1
        self.stage_type = "diffusion" if stage_id == 1 else "llm"
        self.final_output, self.collect_stage_metrics = stage_id == 1, True
        self.stage_vllm_config = self.output_processor = None
        self.stage_client = SimpleNamespace(final_output_type="image")
        self.per_sample_kv = False
        self.submitted: list[tuple[str, Any]] = []
        self.abort_started, self._abort_gate = asyncio.Event(), abort_gate

    def available_replica_ids(self) -> list[int]:
        return [0]

    live_replica_ids = available_replica_ids

    def get_bound_client(self, req_id: str) -> Any:
        return None

    get_payload_sender_info = get_bound_client

    def get_bound_replica_id(self, req_id: str) -> int:
        return 0

    def _noop(self, *args: Any, **kwargs: Any) -> None:
        return None

    bind_request_to_replica = release_bindings = schedule_release_request_resources = shutdown_replica = _noop

    async def submit_initial(self, req_id: str, req_state: Any, request: Any, **kwargs: Any) -> int:
        self.submitted.append((req_id, request))
        return 0

    submit_update = submit_initial

    async def abort_requests(self, request_ids: list[str]) -> list[Any]:
        self.abort_started.set()
        if self._abort_gate is not None:
            await self._abort_gate.wait()
        return []


def _make_stage_output(key: str, size: int, meta: dict[str, Any]) -> Any:
    h = {"key": key, "from_stage": "0", "to_stage": "1", "size_bytes": size, "metadata": meta, "payload_keys": ["cond"]}
    return SimpleNamespace(custom_output={"_stage_payload_transfer": h})


def _make_req_state(req_id: str) -> OrchestratorRequestState:
    return OrchestratorRequestState(
        req_id, {"prompt": req_id}, [SimpleNamespace(), SimpleNamespace()], 1, {1}, request_timestamp=0.0
    )


@skip_without_native
@pytest.mark.asyncio
async def test_real_orchestrator_wiring_reclaims_before_slow_abort_rpc() -> None:
    _, writer, reader = _make_pair("orch")
    abort_gate = asyncio.Event()
    pool0, pool1 = _BlockingAbortStagePool(0), _BlockingAbortStagePool(1, abort_gate=abort_gate)
    base_meta = dict(is_comprehension=False, requires_multimodal_data=False, engine_input_source=None)
    meta0 = SimpleNamespace(
        stage_id=0,
        stage_type="llm",
        final_output=False,
        final_output_type="text",
        custom_process_input_func=None,
        **base_meta,
    )
    meta1 = SimpleNamespace(
        stage_id=1,
        stage_type="diffusion",
        final_output=True,
        final_output_type="image",
        is_comprehension=False,
        requires_multimodal_data=False,
        engine_input_source=[0],
        custom_process_input_func=lambda s, p, _: {
            "prompt": p,
            "_stage_payload_transfer": s[0].custom_output["_stage_payload_transfer"],
        },
    )
    orch = Orchestrator(
        asyncio.Queue(), asyncio.Queue(), asyncio.Queue(), [pool0, pool1], stage_metadata=[meta0, meta1]
    )
    try:
        tensor = torch.full((64,), 4.0, dtype=torch.float32)
        for req_id in ("req_0", "req_1"):
            ok, size, meta = writer.put("0", "1", f"{req_id}_0_0", {"cond": tensor})
            assert ok and meta is not None
            st = _make_req_state(req_id)
            orch.request_states[req_id] = st
            await orch._forward_to_next_stage_unguarded(req_id, 0, _make_stage_output(f"{req_id}_0_0", size, meta), st)

        assert len(pool1.submitted) == 2 and orch._rust_lease_tracker.stats()["active_leases"] == 2
        with pytest.raises(MemoryError):
            writer.put("0", "1", "healthy_blocked", {"cond": tensor})

        abort_task = asyncio.create_task(orch._handle_abort(AbortRequestMessage(request_ids=["req_0", "req_1"])))
        await pool1.abort_started.wait()
        assert not abort_task.done() and writer.stats()["free_slots"] == 2

        ok_h, size_h, meta_h = writer.put("0", "1", "req_healthy_0_0", {"cond": tensor})
        assert ok_h and meta_h is not None
        abort_gate.set()
        await abort_task

        ok_l, size_l, meta_l = writer.put("0", "1", "req_0_late", {"cond": tensor})
        assert ok_l and meta_l is not None
        await orch._forward_to_next_stage_unguarded(
            "req_0", 0, _make_stage_output("req_0_late", size_l, meta_l), _make_req_state("req_0")
        )
        assert len(pool1.submitted) == 2 and writer.stats()["free_slots"] == 1

        st_h = _make_req_state("req_healthy")
        orch.request_states["req_healthy"] = st_h
        await orch._forward_to_next_stage_unguarded(
            "req_healthy", 0, _make_stage_output("req_healthy_0_0", size_h, meta_h), st_h
        )
        await orch._cleanup_request_ids(["req_healthy"], abort=False)
        assert orch._rust_lease_tracker.stats()["active_requests"] == 0
        got_h = reader.get("0", "1", "req_healthy_0_0", meta_h)
        assert got_h is not None and torch.equal(got_h[0]["cond"], tensor)

        orch._begin_rust_lease_request("req_0")
        ok_re, size_re, meta_re = writer.put("0", "1", "req_0_readmit", {"cond": tensor})
        assert ok_re and meta_re is not None
        st_re = _make_req_state("req_0")
        orch.request_states["req_0"] = st_re
        await orch._forward_to_next_stage_unguarded(
            "req_0", 0, _make_stage_output("req_0_readmit", size_re, meta_re), st_re
        )
        assert len(pool1.submitted) == 4
        got_re = reader.get("0", "1", "req_0_readmit", meta_re)
        assert got_re is not None and torch.equal(got_re[0]["cond"], tensor)
        del got_h, got_re
        gc.collect()
        await orch._cleanup_request_ids(["req_0"], abort=False)

        attr_obj = SimpleNamespace(kv_sender_info={0: {"connector_metadata": meta_re}})
        assert len(Orchestrator._extract_rust_transfer_descriptors(attr_obj)) == 1
        custom_suffix = {"custom_stage_transfer": {"metadata": meta_re}}
        assert len(Orchestrator._extract_rust_transfer_descriptors(custom_suffix)) == 1
        for bad_mask in (None, "bad"):
            bad_obj = {"metadata": {**meta_re, "reader_mask": bad_mask}}
            assert Orchestrator._extract_rust_transfer_descriptors(bad_obj) == []

        orch._cfg_tracker.register_companion("cfg_parent", "neg", "cfg_comp_0")
        orch._cfg_tracker.register_companion("cfg_parent", "pos", "cfg_comp_1")
        st_p, st_c0 = _make_req_state("cfg_parent"), _make_req_state("cfg_comp_0")
        orch.request_states["cfg_parent"], orch.request_states["cfg_comp_0"] = st_p, st_c0
        ok_c, sz_c, meta_c = writer.put("0", "1", "cfg_c0", {"cond": tensor})
        ok_p, sz_p, meta_p = writer.put("0", "1", "cfg_p0", {"cond": tensor})
        assert ok_c and ok_p and meta_c is not None and meta_p is not None and writer.stats()["free_slots"] == 0
        c_out = SimpleNamespace(
            request_id="cfg_comp_0",
            finished=True,
            custom_output=_make_stage_output("cfg_c0", sz_c, meta_c).custom_output,
        )
        p_out = SimpleNamespace(
            request_id="cfg_parent",
            finished=True,
            custom_output=_make_stage_output("cfg_p0", sz_p, meta_p).custom_output,
        )
        await orch._route_output(0, 0, c_out, st_c0, None)
        await orch._route_output(0, 0, p_out, st_p, None)
        assert writer.stats()["free_slots"] == 0
        await orch._handle_abort(AbortRequestMessage(request_ids=["cfg_parent"]))
        assert writer.stats()["free_slots"] == 2

        orch._shutdown_stages()
        assert orch._rust_lease_tracker is None and not orch._aborted_lease_req_ids and not writer.is_closed()
    finally:
        reader.close()
        writer.close()

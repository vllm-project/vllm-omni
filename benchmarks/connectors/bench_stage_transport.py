# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Multi-process Stage-to-Stage transport benchmark: SharedMemoryConnector vs RustShmConnector."""

from __future__ import annotations

import argparse
import ctypes
import datetime
import gc
import json
import logging
import multiprocessing as mp
import os
import platform
import resource
import socket
import statistics
import struct
import subprocess
import threading
import time
import uuid
from typing import Any

import torch


def _walk_tensors(obj: Any) -> list[torch.Tensor]:
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, dict):
        out: list[torch.Tensor] = []
        for v in obj.values():
            out.extend(_walk_tensors(v))
        return out
    if isinstance(obj, (list, tuple)):
        out = []
        for v in obj:
            out.extend(_walk_tensors(v))
        return out
    return []


def _touch_payload(obj: Any, full_read: bool) -> float:
    return sum(
        float(t.sum(dtype=torch.float32).item()) if full_read else float(t.reshape(-1)[0].item())
        for t in _walk_tensors(obj)
        if t.numel() > 0
    )


def _exact_leaf_checksums(obj: Any) -> list[float]:
    return [float(t.sum(dtype=torch.float32).item()) for t in _walk_tensors(obj)]


def _make_payload(nbytes: int, device: torch.device | None = None) -> dict[str, torch.Tensor]:
    elems, dt = max(1, nbytes // 4), torch.bfloat16
    return {"k": torch.ones(elems, dtype=dt, device=device), "v": torch.full((elems,), 2.0, dtype=dt, device=device)}


def _make_omni_payload(nbytes: int) -> dict[str, Any]:
    embed_bytes = max(1024, (nbytes * 7) // 8)
    code_bytes = max(256, nbytes - embed_bytes)
    embed_elems = max(1, embed_bytes // 2)
    code_elems = max(1, code_bytes // 8)
    return {
        "embed": {
            "decode": torch.full((embed_elems,), 1.5, dtype=torch.bfloat16),
            "decode_token_start": 0,
            "decode_token_end": 64,
        },
        "codes": {"audio": torch.arange(code_elems, dtype=torch.int64) % 1024},
        "meta": {"finished": False, "is_segment_finished": False, "seq_len": 64},
    }


def _make_kv_payload(nbytes: int, num_layers: int, device: torch.device | None = None) -> tuple[Any, int]:
    from vllm_omni.distributed.omni_connectors.kv_transfer_manager import KVCacheTransferData

    active_layers = [i for i in range(num_layers) if i % 8 != 7]
    per_tensor_bytes = max(1024, nbytes // (2 * len(active_layers)))
    elems = max(1, per_tensor_bytes // 2)
    key_cache: list[torch.Tensor | None] = []
    value_cache: list[torch.Tensor | None] = []
    total = 0
    for i in range(num_layers):
        if i % 8 == 7:
            key_cache.append(None)
            value_cache.append(None)
        else:
            k = torch.full((elems,), float((i % 7) + 1), dtype=torch.bfloat16, device=device)
            v = torch.full((elems,), float((i % 5) + 0.5), dtype=torch.bfloat16, device=device)
            key_cache.append(k)
            value_cache.append(v)
            total += k.numel() * k.element_size() + v.numel() * v.element_size()
    kv_data = KVCacheTransferData(
        request_id="bench_kv",
        layer_blocks={"key_cache": key_cache, "value_cache": value_cache},
        block_ids=[0, 1, 2, 3],
        metadata={"num_layers": num_layers, "seq_len": 64, "dtype": "bfloat16"},
    )
    return kv_data, total


def _conn_health(obj: Any) -> dict[str, Any]:
    inner = getattr(obj, "connector", obj)
    return inner.health() if inner is not None and hasattr(inner, "health") else {}


def _to_device_recursive(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device).contiguous() if obj.device != device else obj
    if isinstance(obj, dict):
        return {k: _to_device_recursive(v, device) for k, v in obj.items()}
    return [_to_device_recursive(v, device) for v in obj] if isinstance(obj, list) else obj


def _pin_cpu(cpu_id: int | None) -> None:
    if cpu_id is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu_id})
        torch.set_num_threads(1)


def _rusage() -> tuple[float, int, int]:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime, ru.ru_minflt, ru.ru_majflt


def _worker_main(reader_id: int, cpu_id: int | None, cmd_q: mp.Queue, ack_q: mp.Queue) -> None:
    _pin_cpu(cpu_id)
    logging.getLogger("vllm_omni").setLevel(logging.WARNING)
    from vllm_omni.distributed.omni_connectors.connectors.rust_shm_connector import RustShmConnector
    from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
    from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVCacheConfig, OmniKVTransferManager
    from vllm_omni.platforms import current_omni_platform

    ack_q.put(("booted", reader_id))
    conn: Any = None
    kv_mgr: Any = None
    mode, is_py, full_read = "raw", True, False
    gpu_dev: torch.device | None = None
    cpu0, min0, maj0 = _rusage()
    while (msg := cmd_q.get()) is not None:
        op = msg[0]
        if op == "open":
            _, mode, backend, cfg, full_read = msg
            is_py = backend.startswith("py_shm")
            gpu_dev = None
            if mode in ("gpu_tensor", "gpu_kv", "gpu_kv_sg"):
                dev_idx = int(cfg.get("gpu_device", 1))
                current_omni_platform.set_device(dev_idx)
                gpu_dev = torch.device("cuda", dev_idx)
            t0 = time.perf_counter()
            if mode in ("kv_transfer", "gpu_kv", "gpu_kv_sg"):
                kv_mgr = OmniKVTransferManager(
                    OmniKVCacheConfig(
                        connector_config=cfg,
                        from_stage="0",
                        to_stage="1",
                        stage_id=1,
                        need_recv_cache=True,
                        recv_timeout=30.0,
                    )
                )
                _ = kv_mgr.connector
            else:
                conn = SharedMemoryConnector(cfg) if is_py else RustShmConnector(cfg)
            ack_q.put(("opened", reader_id, (time.perf_counter() - t0) * 1000.0))
        elif op == "reset_stats":
            gc.collect()
            cpu0, min0, maj0 = _rusage()
            ack_q.put(("reset_ok", reader_id))
        elif op == "recv":
            _, key, meta, verify_exact = msg
            if mode in ("kv_transfer", "gpu_kv", "gpu_kv_sg"):
                obj, _ = kv_mgr.receive_kv_cache_for_request(key, target_device=gpu_dev)
                assert obj is not None
                gpu_dev is not None and current_omni_platform.synchronize()
                chk: Any = (
                    _exact_leaf_checksums(obj) if verify_exact else (0.0 if gpu_dev else _touch_payload(obj, full_read))
                )
                del obj
                ack_q.put(("ack", reader_id, chk))
            else:
                while True:
                    gen = conn.get_wakeup_generation()
                    t_get0 = time.perf_counter()
                    got = conn.get("0", "1", key, meta) if is_py else conn.get_lease("0", "1", key, meta)
                    get_us = (time.perf_counter() - t_get0) * 1e6
                    if got is not None:
                        obj, lease = (got[0], None) if is_py else (got[0], got[2])
                        del got
                        if gpu_dev is not None:
                            obj = _to_device_recursive(obj, gpu_dev)
                            current_omni_platform.synchronize()
                        chk = (
                            _exact_leaf_checksums(obj)
                            if verify_exact
                            else (0.0 if gpu_dev else _touch_payload(obj, full_read))
                        )
                        del obj
                        if lease is not None:
                            lease.release()
                        ack_q.put(("ack", reader_id, chk, get_us))
                        break
                    if gen is not None:
                        conn.wait_for_change(gen, timeout=0.005 if is_py else 0.05)
                    else:
                        time.sleep(0.0005)
        elif op == "close":
            cpu1, min1, maj1 = _rusage()
            health = _conn_health(kv_mgr if kv_mgr is not None else conn)
            if kv_mgr is not None:
                kv_mgr.close()
                kv_mgr = None
            if conn is not None:
                conn.close()
                conn = None
            gc.collect()
            ack_q.put(("closed", reader_id, cpu1 - cpu0, min1 - min0, maj1 - maj0, health))


def _run_case(
    mode: str,
    backend: str,
    nbytes: int,
    fanout: int,
    warmup: int,
    iters: int,
    full_read: bool,
    kv_layers: int,
    cmd_qs: list[mp.Queue],
    ack_q: mp.Queue,
) -> dict[str, Any]:
    from vllm_omni.distributed.omni_connectors.connectors.rust_shm_connector import RustShmConnector
    from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
    from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVCacheConfig, OmniKVTransferManager
    from vllm_omni.platforms import current_omni_platform

    is_gpu_mode = mode in ("gpu_tensor", "gpu_kv", "gpu_kv_sg")
    src_dev = torch.device("cuda", 0) if is_gpu_mode else None
    if is_gpu_mode:
        current_omni_platform.set_device(0)

    kv_data: Any = None
    if mode in ("kv_transfer", "gpu_kv", "gpu_kv_sg"):
        kv_data, actual_bytes = _make_kv_payload(nbytes, kv_layers, device=src_dev)
        expected_chk = 0.0 if is_gpu_mode else _touch_payload(kv_data.layer_blocks, full_read)
        expected_leaves = _exact_leaf_checksums(kv_data.layer_blocks)
        payload: Any = kv_data
    elif mode == "omni_payload":
        payload = _make_omni_payload(nbytes)
        actual_bytes = sum(t.numel() * t.element_size() for t in _walk_tensors(payload))
        expected_chk = _touch_payload(payload, full_read)
        expected_leaves = _exact_leaf_checksums(payload)
    else:
        payload = _make_payload(nbytes, device=src_dev)
        actual_bytes = sum(t.numel() * t.element_size() for t in payload.values())
        expected_chk = 0.0 if is_gpu_mode else _touch_payload(payload, full_read)
        expected_leaves = _exact_leaf_checksums(payload)

    sender: Any = None
    kv_sender: Any = None
    scope = f"bench_{uuid.uuid4().hex[:12]}"
    slots = 2 if nbytes >= 128 * 1024 * 1024 else (4 if nbytes >= 4 * 1024 * 1024 else 16)
    is_gpu_ipc = backend in ("rust_gpu_ipc", "rust_gpu_ipc_c5", "rust_gpu_ipc_sg")
    kv_sg_opt: dict[str, Any] = {}
    if backend in ("rust_shm_c4", "rust_gpu_ipc_c5"):
        kv_sg_opt = {"kv_sg": False}
    elif backend in ("rust_shm_sg", "rust_gpu_ipc_sg"):
        kv_sg_opt = {"kv_sg": True}
    ipc_extra = (
        dict(gpu_ipc=True, gpu_ipc_strict=True, gpu_slot_bytes=actual_bytes + 65536, gpu_ipc_handshake_timeout_s=5.0)
        if is_gpu_ipc
        else {}
    )
    gpu_r = {"gpu_device": 1} if is_gpu_mode else {}
    t0 = time.perf_counter()
    if mode in ("kv_transfer", "gpu_kv", "gpu_kv_sg"):
        if backend.startswith("py_shm"):
            atomic = backend == "py_shm_atomic"
            scfg = {"type": "SharedMemoryConnector", "wakeup_scope": scope, "atomic_chunk_shm": atomic}
            rcfg: dict[str, Any] = {**scfg, **gpu_r}
        else:
            scfg = {
                "type": "RustShmConnector",
                "wakeup_scope": scope,
                "num_slots": slots,
                "slot_payload_bytes": 256 * 1024 if is_gpu_ipc else actual_bytes + 64 * 1024,
                "slot_meta_bytes": 16 * 1024,
                "prefault": True,
                **kv_sg_opt,
                **ipc_extra,
                **({"gpu_device": 0} if is_gpu_ipc else {}),
            }
            rcfg = {**scfg, "copy_on_read": backend == "rust_shm_copy", **gpu_r}
        cmd_qs[0].put(("open", mode, backend, rcfg, full_read))
        reader_init_ms = [ack_q.get(timeout=30)[2]]
        t0 = time.perf_counter()
        kv_sender = OmniKVTransferManager(
            OmniKVCacheConfig(connector_config=scfg, from_stage="0", to_stage="1", stage_id=0, need_send_cache=True)
        )
        _ = kv_sender.connector
        sender_init_ms = (time.perf_counter() - t0) * 1000.0
    else:
        if backend.startswith("py_shm"):
            atomic = backend == "py_shm_atomic"
            rcfg = {"stage_id": 1, "wakeup_scope": scope, "atomic_chunk_shm": atomic, **gpu_r}
            for i in range(fanout):
                cmd_qs[i].put(("open", mode, backend, {**rcfg, "reader_id": i}, full_read))
            reader_init_ms = [ack_q.get(timeout=30)[2] for _ in range(fanout)]
            t0 = time.perf_counter()
            sender = SharedMemoryConnector({"stage_id": 0, "wakeup_scope": scope, "atomic_chunk_shm": atomic})
            sender_init_ms = (time.perf_counter() - t0) * 1000.0
        elif mode == "omni_payload":
            shm_name = f"/omni_bench_{uuid.uuid4().hex[:12]}"
            rcfg = {
                "role": "receiver",
                "stage_id": 1,
                "wakeup_scope": scope,
                "shm_name": shm_name,
                "prefault": True,
                "copy_on_read": backend == "rust_shm_copy",
            }
            for i in range(fanout):
                cmd_qs[i].put(("open", mode, backend, {**rcfg, "reader_id": i}, full_read))
            reader_init_ms = [ack_q.get(timeout=30)[2] for _ in range(fanout)]
            t0 = time.perf_counter()
            sender = RustShmConnector(
                {
                    "role": "sender",
                    "stage_id": 0,
                    "wakeup_scope": scope,
                    "shm_name": shm_name,
                    "num_slots": slots,
                    "slot_payload_bytes": actual_bytes + 64 * 1024,
                    "slot_meta_bytes": 16 * 1024,
                    "prefault": True,
                }
            )
            sender_init_ms = (time.perf_counter() - t0) * 1000.0
        else:
            shm_name = f"/omni_bench_{uuid.uuid4().hex[:12]}"
            t0 = time.perf_counter()
            sender = RustShmConnector(
                {
                    "role": "writer",
                    "shm_name": shm_name,
                    "num_slots": slots,
                    "slot_payload_bytes": 256 * 1024 if is_gpu_ipc else actual_bytes + 64 * 1024,
                    "slot_meta_bytes": 16 * 1024,
                    "prefault": True,
                    **ipc_extra,
                    **({"gpu_device": 0} if is_gpu_ipc else {}),
                }
            )
            sender_init_ms = (time.perf_counter() - t0) * 1000.0
            rcfg = {
                "role": "reader",
                "shm_name": shm_name,
                "prefault": True,
                "copy_on_read": backend == "rust_shm_copy",
                **({"gpu_ipc": True} if is_gpu_ipc else {}),
                **gpu_r,
            }
            for i in range(fanout):
                cmd_qs[i].put(("open", mode, backend, {**rcfg, "reader_id": i}, full_read))
            reader_init_ms = [ack_q.get(timeout=30)[2] for _ in range(fanout)]

    def _round(step: int, *, verify_exact: bool = False) -> float:
        ts = time.perf_counter()
        if mode in ("kv_transfer", "gpu_kv", "gpu_kv_sg"):
            req_id = f"kv_{step}"
            cmd_qs[0].put(("recv", req_id, None, verify_exact))
            kv_sender._transfer_kv_cache(kv_data, req_id)
        elif backend.startswith("py_shm"):
            send_obj = {k: v.detach().cpu().contiguous() for k, v in payload.items()} if is_gpu_mode else payload
            for i in range(fanout):
                key = f"b_{step}_{i}"
                ok, _, meta = sender.put("0", "1", key, send_obj)
                assert ok
                cmd_qs[i].put(("recv", key, None if mode == "omni_payload" else meta, verify_exact))
        else:
            to_cpu = is_gpu_mode and not is_gpu_ipc
            send_obj = {k: v.detach().cpu().contiguous() for k, v in payload.items()} if to_cpu else payload
            key = f"r_{step}"
            ok, _, meta = sender.put("0", "1", key, send_obj, expected_readers=fanout)
            assert ok
            for i in range(fanout):
                cmd_qs[i].put(("recv", key, None if mode == "omni_payload" else meta, verify_exact))
        for _ in range(fanout):
            ack = ack_q.get(timeout=60)
            tag, _, chk = ack[0], ack[1], ack[2]
            assert tag == "ack"
            if verify_exact:
                assert len(chk) == len(expected_leaves)
                for got_v, exp_v in zip(chk, expected_leaves, strict=True):
                    assert abs(got_v - exp_v) <= max(1e-3, 1e-4 * abs(exp_v))
            elif not is_gpu_mode:
                assert abs(chk - expected_chk) <= max(1e-3, 1e-4 * abs(expected_chk))
        return (time.perf_counter() - ts) * 1000.0

    try:
        _round(-1000, verify_exact=True)
        for w in range(warmup):
            _round(-w - 1)
        for i in range(fanout):
            cmd_qs[i].put(("reset_stats",))
        for _ in range(fanout):
            assert ack_q.get(timeout=10)[0] == "reset_ok"
        gc.collect()
        sc0, smn0, smj0 = _rusage()
        sender_peak_vram_delta_bytes = 0
        if src_dev is not None:
            current_omni_platform.synchronize()
            torch.accelerator.reset_peak_memory_stats(src_dev)
            vram_before = int(torch.accelerator.memory_allocated(src_dev))
        lats: list[float] = []
        tw0 = time.perf_counter()
        for step in range(iters):
            lats.append(_round(step))
        wall_s = time.perf_counter() - tw0
        if src_dev is not None:
            current_omni_platform.synchronize()
            sender_peak_vram_delta_bytes = max(0, int(torch.accelerator.max_memory_allocated(src_dev)) - vram_before)
        sc1, smn1, smj1 = _rusage()
        sender_health = _conn_health(kv_sender if kv_sender is not None else sender)
        for i in range(fanout):
            cmd_qs[i].put(("close",))
        rcpu, rmin, rmaj = 0.0, 0, 0
        r_healths: list[dict[str, Any]] = []
        for _ in range(fanout):
            tag, _, rc, rmn, rmj, rh = ack_q.get(timeout=20)
            assert tag == "closed"
            rcpu, rmin, rmaj = rcpu + rc, rmin + rmn, rmaj + rmj
            r_healths.append(rh)
        if is_gpu_ipc:
            assert sender_health.get("gpu_ipc_puts", 0) >= iters and sender_health.get("l2_fallback_puts", 0) == 0
            assert all(rh.get("gpu_ipc_gets", 0) >= iters for rh in r_healths)
        if backend in ("rust_shm_sg", "rust_gpu_ipc_sg"):
            assert sender_health.get("kv_sg_puts", 0) >= iters
            assert all(rh.get("kv_sg_gets", 0) >= iters for rh in r_healths)
        if backend in ("rust_shm_c4", "rust_gpu_ipc_c5"):
            assert sender_health.get("kv_sg_puts", 0) == 0
            assert all(rh.get("kv_sg_gets", 0) == 0 for rh in r_healths)
    finally:
        if kv_sender is not None:
            kv_sender.close()
        if sender is not None:
            sender.close()
        gc.collect()

    to_gpu_tensor_vram_delta_mib = None
    if mode == "gpu_kv_sg" and src_dev is not None and kv_data is not None:
        current_omni_platform.synchronize()
        torch.accelerator.reset_peak_memory_stats(src_dev)
        ref_before = int(torch.accelerator.memory_allocated(src_dev))
        ref_blob = kv_data.to_gpu_tensor()
        current_omni_platform.synchronize()
        to_gpu_tensor_vram_delta_mib = round(
            max(0, int(torch.accelerator.max_memory_allocated(src_dev)) - ref_before) / (1024**2), 3
        )
        del ref_blob

    lats.sort()
    p50 = statistics.median(lats)
    p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))]
    p99 = lats[min(len(lats) - 1, int(0.99 * len(lats)))]
    bw = (actual_bytes * fanout * iters) / (1024**3) / max(wall_s, 1e-9)
    res_row: dict[str, Any] = {
        "mode": mode,
        "backend": backend,
        "kv_layers": kv_layers,
        "bytes": actual_bytes,
        "fanout": fanout,
        "full_read": full_read,
        "iters": iters,
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "p99_ms": round(p99, 4),
        "useful_gib_s": round(bw, 3),
        "sender_cpu_ms": round((sc1 - sc0) * 1000.0, 2),
        "readers_cpu_ms": round(rcpu * 1000.0, 2),
        "sender_minflt": smn1 - smn0,
        "readers_minflt": rmin,
        "majflt": (smj1 - smj0) + rmaj,
        "errors": 0,
        "sender_init_ms": round(sender_init_ms, 2),
        "reader_init_max_ms": round(max(reader_init_ms), 2),
    }
    if src_dev is not None:
        res_row["sender_peak_vram_delta_mib"] = round(sender_peak_vram_delta_bytes / (1024**2), 3)
        res_row["kv_sg_puts"] = sender_health.get("kv_sg_puts", 0)
        res_row["kv_sg_gets"] = sum(rh.get("kv_sg_gets", 0) for rh in r_healths)
        res_row["gpu_ipc_puts"] = sender_health.get("gpu_ipc_puts", 0)
        res_row["l2_fallback_puts"] = sender_health.get("l2_fallback_puts", 0)
    if to_gpu_tensor_vram_delta_mib is not None:
        res_row["to_gpu_tensor_vram_delta_mib"] = to_gpu_tensor_vram_delta_mib
    return res_row


def _open_rust_pair(shm: str, num_slots: int, pay_bytes: int, cmd_q: mp.Queue, ack_q: mp.Queue) -> Any:
    from vllm_omni.distributed.omni_connectors.connectors.rust_shm_connector import RustShmConnector

    sender = RustShmConnector(
        {
            "role": "writer",
            "shm_name": shm,
            "num_slots": num_slots,
            "slot_payload_bytes": pay_bytes + 64 * 1024,
            "slot_meta_bytes": 16 * 1024,
            "prefault": True,
        }
    )
    cmd_q.put(("open", "raw", "rust_shm_zc", {"role": "reader", "shm_name": shm, "reader_id": 0}, False))
    assert ack_q.get(timeout=30)[0] == "opened"
    return sender


def _run_descriptor_vs_keyscan(
    slot_counts: list[int], nbytes: int, warmup: int, iters: int, cmd_q: mp.Queue, ack_q: mp.Queue
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    payload = _make_payload(nbytes)
    actual_bytes = sum(t.numel() * t.element_size() for t in payload.values())
    bg_payload = torch.zeros(64, dtype=torch.float32)
    for num_slots in slot_counts:
        bg_count = max(0, num_slots - 2)
        for path in ("key_scan", "descriptor"):
            sender = _open_rust_pair(f"/omni_bdesc_{uuid.uuid4().hex[:12]}", num_slots, actual_bytes, cmd_q, ack_q)
            try:
                for b in range(bg_count):
                    assert sender.put("0", "1", f"bg_slot_{b:04d}", bg_payload)[0]
                for w in range(warmup):
                    ok, _, meta = sender.put("0", "1", f"w_{w}", payload)
                    assert ok
                    cmd_q.put(("recv", f"w_{w}", meta if path == "descriptor" else None, False))
                    assert ack_q.get(timeout=30)[0] == "ack"
                lats_us, get_lats_us = [], []
                for step in range(iters):
                    k = f"k_{step}"
                    ok, _, meta = sender.put("0", "1", k, payload)
                    assert ok
                    t0 = time.perf_counter()
                    cmd_q.put(("recv", k, meta if path == "descriptor" else None, False))
                    ack = ack_q.get(timeout=30)
                    assert ack[0] == "ack"
                    lats_us.append((time.perf_counter() - t0) * 1e6)
                    get_lats_us.append(float(ack[3]))
                claim_us: list[float] = []
                from vllm_omni.distributed.omni_connectors.connectors.rust_shm_connector import RustShmConnector

                probe = RustShmConnector({"role": "reader", "shm_name": sender.shm_name, "reader_id": 0})
                try:
                    for step in range(warmup):
                        k = f"cw_{step}"
                        kb = k.encode("utf-8")
                        ok, _, meta = sender.put("0", "1", k, bg_payload)
                        assert ok and meta is not None
                        lease = (
                            probe._pool.claim_by_descriptor(bytes(meta["descriptor"]), 0, kb)
                            if path == "descriptor"
                            else (res := probe._pool.claim_by_key(kb, 0)) and res[0]
                        )
                        assert lease is not None
                        lease.release()
                    for step in range(iters):
                        k = f"c_{step}"
                        kb = k.encode("utf-8")
                        ok, _, meta = sender.put("0", "1", k, bg_payload)
                        assert ok and meta is not None
                        desc_b = bytes(meta["descriptor"])
                        t0 = time.perf_counter()
                        if path == "descriptor":
                            lease = probe._pool.claim_by_descriptor(desc_b, 0, kb)
                        else:
                            res = probe._pool.claim_by_key(kb, 0)
                            lease = res[0] if res is not None else None
                        claim_us.append((time.perf_counter() - t0) * 1e6)
                        assert lease is not None
                        lease.release()
                finally:
                    probe.close()
                cmd_q.put(("close",))
                rh = ack_q.get(timeout=20)[5]
                if path == "descriptor":
                    assert rh.get("descriptor_hits", 0) >= iters and rh.get("key_scan_hits", 0) == 0
                else:
                    assert rh.get("key_scan_hits", 0) >= iters and rh.get("descriptor_hits", 0) == 0
                lats_us.sort()
                get_lats_us.sort()
                claim_us.sort()
                rows.append(
                    {
                        "mode": "descriptor_vs_keyscan",
                        "num_slots": num_slots,
                        "occupied_bg_slots": bg_count,
                        "path": path,
                        "bytes": actual_bytes,
                        "iters": iters,
                        "claim_p50_us": round(statistics.median(claim_us), 3),
                        "claim_p99_us": round(claim_us[min(len(claim_us) - 1, int(0.99 * len(claim_us)))], 3),
                        "get_p50_us": round(statistics.median(get_lats_us), 2),
                        "get_p99_us": round(get_lats_us[min(len(get_lats_us) - 1, int(0.99 * len(get_lats_us)))], 2),
                        "e2e_p50_us": round(statistics.median(lats_us), 2),
                        "e2e_p95_us": round(lats_us[min(len(lats_us) - 1, int(0.95 * len(lats_us)))], 2),
                        "e2e_p99_us": round(lats_us[min(len(lats_us) - 1, int(0.99 * len(lats_us)))], 2),
                        "descriptor_hits": rh.get("descriptor_hits", 0),
                        "key_scan_hits": rh.get("key_scan_hits", 0),
                    }
                )
            finally:
                sender.close()
                gc.collect()
    return rows


def _run_abort_reclaim(
    num_slots: int, nbytes: int, total_reqs: int, abort_pct: int, cmd_q: mp.Queue, ack_q: mp.Queue
) -> list[dict[str, Any]]:
    import threading

    import _vllm_omni_native

    payload = _make_payload(nbytes)
    actual_bytes = sum(t.numel() * t.element_size() for t in payload.values())
    cleanup_delay_ms = 15.0
    rows: list[dict[str, Any]] = []
    for mode_name, use_reclaim in (("rpc_delayed_cleanup", False), ("rust_lease_reclaim", True)):
        shm = f"/omni_babort_{uuid.uuid4().hex[:12]}"
        sender = _open_rust_pair(shm, num_slots, actual_bytes, cmd_q, ack_q)
        tracker = _vllm_omni_native.RustLeaseTracker(4096) if use_reclaim else None
        aborted = healthy = succeeded = failed = reclaimed = retries = 0
        wait_ms_total = 0.0
        healthy_lats_ms, reclaim_us = [], []
        clean_lock, timers = threading.Lock(), []
        pool_open = [True]

        def _put_with_retry(key: str) -> tuple[bool, int, dict[str, Any] | None] | None:
            nonlocal retries, wait_ms_total
            t_w0 = time.perf_counter()
            deadline = t_w0 + 0.05
            retried = False
            while True:
                try:
                    with clean_lock:
                        res = sender.put("0", "1", key, payload)
                    if retried:
                        wait_ms_total += (time.perf_counter() - t_w0) * 1000.0
                    return res
                except MemoryError:
                    retried = True
                    retries += 1
                    if time.perf_counter() >= deadline:
                        wait_ms_total += (time.perf_counter() - t_w0) * 1000.0
                        return None
                    time.sleep(0.0002)

        def _schedule_delayed_cleanup(key: str, t_abort: float) -> None:
            def _do() -> None:
                nonlocal reclaimed
                with clean_lock:
                    if not pool_open[0]:
                        return
                    if sender.cleanup(key):
                        reclaimed += 1
                        reclaim_us.append((time.perf_counter() - t_abort) * 1e6)

            tmr = threading.Timer(cleanup_delay_ms / 1000.0, _do)
            timers.append(tmr)
            tmr.start()

        try:
            for i in range(total_reqs):
                req_id = f"req_{i}"
                is_abort = ((i + 1) * abort_pct) // 100 > (i * abort_pct) // 100
                if is_abort:
                    aborted += 1
                    res = _put_with_retry(req_id)
                    if res is None:
                        continue
                    ok, _, meta = res
                    assert ok and meta is not None
                    t0 = time.perf_counter()
                    if tracker is not None:
                        tracker.register_descriptor(req_id, shm, meta["descriptor"], meta["reader_mask"])
                        reclaimed += int(tracker.abort_request(req_id)["cancelled_slots"])
                        reclaim_us.append((time.perf_counter() - t0) * 1e6)
                    else:
                        _schedule_delayed_cleanup(req_id, t0)
                else:
                    healthy += 1
                    t0 = time.perf_counter()
                    res = _put_with_retry(req_id)
                    if res is None:
                        failed += 1
                        continue
                    ok, _, meta = res
                    assert ok and meta is not None
                    if tracker is not None:
                        tracker.register_descriptor(req_id, shm, meta["descriptor"], meta["reader_mask"])
                    cmd_q.put(("recv", req_id, meta, False))
                    assert ack_q.get(timeout=30)[0] == "ack"
                    if tracker is not None:
                        tracker.complete_request(req_id)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    healthy_lats_ms.append(dt_ms)
                    succeeded += 1
            for tmr in timers:
                tmr.join(timeout=1.0)
            cmd_q.put(("close",))
            ack_q.get(timeout=20)
        finally:
            with clean_lock:
                pool_open[0] = False
            for tmr in timers:
                tmr.cancel()
            if tracker is not None:
                tracker.close()
            sender.close()
            gc.collect()
        healthy_lats_ms.sort()
        reclaim_us.sort()
        p99_h = (
            healthy_lats_ms[min(len(healthy_lats_ms) - 1, int(0.99 * len(healthy_lats_ms)))]
            if healthy_lats_ms
            else None
        )
        p99_r = reclaim_us[min(len(reclaim_us) - 1, int(0.99 * len(reclaim_us)))] if reclaim_us else None
        rows.append(
            {
                "mode": "abort_reclaim",
                "variant": mode_name,
                "cleanup_delay_ms": 0.0 if use_reclaim else cleanup_delay_ms,
                "num_slots": num_slots,
                "bytes": actual_bytes,
                "total_requests": total_reqs,
                "aborted_requests": aborted,
                "healthy_requests": healthy,
                "healthy_succeeded": succeeded,
                "healthy_failed_pool_full": failed,
                "pool_full_retries": retries,
                "pool_full_wait_ms": round(wait_ms_total, 2),
                "reclaimed_slots": reclaimed,
                "healthy_p50_ms": round(statistics.median(healthy_lats_ms), 4) if healthy_lats_ms else None,
                "healthy_p99_ms": round(p99_h, 4) if p99_h is not None else None,
                "reclaim_p50_us": round(statistics.median(reclaim_us), 2) if reclaim_us else None,
                "reclaim_p99_us": round(p99_r, 2) if p99_r is not None else None,
            }
        )
    return rows


class _BenchTcpEngine:
    """Self-contained loopback TCP TransferEngine for L3 benchmarks."""

    def __init__(self) -> None:
        self._stop, self._srv, self._port = threading.Event(), None, 0

    def initialize(self, host: str, metadata_server: str, protocol: str, device_name: str) -> int:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, 0))
        srv.listen(32)
        srv.settimeout(0.2)
        self._srv, self._port = srv, int(srv.getsockname()[1])
        threading.Thread(target=self._accept_loop, daemon=True).start()
        return 0

    def get_rpc_port(self) -> int:
        return self._port

    def register_memory(self, addr: int, size: int) -> int:
        return 0

    def unregister_memory(self, addr: int) -> int:
        return 0

    def _handle(self, conn: socket.socket) -> None:
        try:
            hdr = conn.recv(16, socket.MSG_WAITALL)
            if len(hdr) != 16:
                return
            dst, length = struct.unpack("!QQ", hdr)
            pos = 0
            while pos < length:
                chunk = conn.recv(min(262144, length - pos))
                if not chunk:
                    return
                ctypes.memmove(dst + pos, chunk, len(chunk))
                pos += len(chunk)
            conn.sendall(b"\x00")
        except Exception:
            pass
        finally:
            conn.close()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def batch_transfer_sync_write(self, remote: str, srcs: list[int], dsts: list[int], lens: list[int]) -> int:
        host, port_s = remote.rsplit(":", 1)
        for src, dst, length in zip(srcs, dsts, lens, strict=True):
            with socket.create_connection((host, int(port_s)), timeout=30.0) as sock:
                sock.sendall(struct.pack("!QQ", dst, length))
                for pos in range(0, length, 262144):
                    sock.sendall(ctypes.string_at(src + pos, min(262144, length - pos)))
                if sock.recv(1) != b"\x00":
                    return -1
        return 0


def _l3_tcp_worker(reader_id: int, cfg: dict[str, Any], cmd_q: mp.Queue, ack_q: mp.Queue) -> None:
    logging.getLogger("vllm_omni").setLevel(logging.WARNING)
    from vllm_omni.distributed.omni_connectors.connectors import mooncake_transfer_engine_connector as mc_mod

    mc_mod.TransferEngine = _BenchTcpEngine
    conn = mc_mod.MooncakeTransferEngineConnector(cfg)
    try:
        ack_q.put(("ready", reader_id, conn.health()["register_count"]))
        while (msg := cmd_q.get()) is not None:
            _, key, meta, verify = msg
            res = conn.get("0", "1", key, meta)
            assert res is not None
            buf, sz = res
            chk = float(buf.tensor.sum(dtype=torch.int64).item()) if verify else float(buf.tensor[0].item())
            buf.release()
            ack_q.put(("ack", reader_id, chk, sz))
    finally:
        conn.close()


def _run_l3_control_plane(sizes: list[int], fanouts: list[int], abort_pct: int) -> dict[str, Any]:
    import _vllm_omni_native

    from vllm_omni.distributed.omni_connectors.connectors import mooncake_transfer_engine_connector as mc_mod
    from vllm_omni.distributed.omni_connectors.utils.memory_pool import BufferAllocator

    def _p99(xs: list[float]) -> float:
        return round(xs[min(len(xs) - 1, int(0.99 * len(xs)))], 3)

    def _open_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def _cfg(role: str, use_l3: bool, pool_sz: int, slot_b: int, **kw: Any) -> dict[str, Any]:
        c: dict[str, Any] = {
            "role": role,
            "host": "127.0.0.1",
            "protocol": "tcp",
            "memory_pool_device": "cpu:0",
            "memory_pool_size": pool_sz,
            "extra": {"rust_l3_control_plane": use_l3, "rust_l3_num_slots": 4, "rust_l3_slot_bytes": slot_b, **kw},
        }
        if role == "sender":
            c["zmq_port"] = _open_port()
        return c

    rows: list[dict[str, Any]] = []
    num_slots, slot_bytes, ctrl_warmup, ctrl_iters = 16, 64 * 1024, 500, 4000
    for fanout in fanouts:
        mask = (1 << fanout) - 1
        for variant in ("py_buffer_allocator", "rust_remote_slab"):
            lock, entries, req_idx = threading.Lock(), {}, {}
            alloc = BufferAllocator(num_slots * slot_bytes, 4096) if variant == "py_buffer_allocator" else None
            slab = _vllm_omni_native.RustRemoteSlab(0x1000_0000, slot_bytes, num_slots) if alloc is None else None
            op_us, ab_us, t_wall0 = [], [], 0.0
            for step in range(-ctrl_warmup, ctrl_iters):
                is_ab = ((step + 1) * abort_pct) // 100 > (step * abort_pct) // 100
                key, req_id = f"k_{step}", f"r_{step}"
                if step == 0:
                    t_wall0 = time.perf_counter()
                t0 = time.perf_counter()
                if alloc is not None:
                    offs = [(alloc.alloc(4096), 4096) for _ in range(fanout)]
                    with lock:
                        entries[key], req_idx[req_id] = offs, [key]
                    ta0 = time.perf_counter()
                    with lock:
                        req_idx.pop(req_id, None)
                        items = entries.pop(key)
                    for o, sz in items:
                        alloc.free(o, sz)
                    ta1 = time.perf_counter()
                else:
                    assert slab is not None
                    slot, gen, _, _ = slab.reserve_slot()
                    slab.commit_slot(slot, gen, 4096, mask, 0, 1, 0, b"127.0.0.1:50051", b"", 0)
                    with lock:
                        entries[key], req_idx[req_id] = (slot, gen, mask), [(key, slot, gen, mask)]
                    if is_ab:
                        ta0 = time.perf_counter()
                        with lock:
                            leases = req_idx.pop(req_id, [])
                            entries.pop(key, None)
                        for _, s, g, m in leases:
                            slab.cancel_slot(s, g, m)
                        ta1 = time.perf_counter()
                    else:
                        for r in range(fanout):
                            assert slab.begin_pull(slot, gen, r) is not None
                            slab.ack_pull(slot, gen, r)
                        with lock:
                            entries.pop(key, None)
                            req_idx.pop(req_id, None)
                        ta0 = ta1 = 0.0
                if step >= 0:
                    op_us.append((time.perf_counter() - t0) * 1e6)
                    if is_ab:
                        ab_us.append((ta1 - ta0) * 1e6)
            wall_s = time.perf_counter() - t_wall0
            op_us.sort()
            ab_us.sort()
            rows.append(
                {
                    "mode": "l3_control_plane",
                    "part": "control_plane",
                    "variant": variant,
                    "fanout": fanout,
                    "abort_pct": abort_pct,
                    "iters": ctrl_iters,
                    "allocs_per_put": fanout if alloc is not None else 1,
                    "ops_per_s": round(ctrl_iters / max(wall_s, 1e-9), 1),
                    "op_p50_us": round(statistics.median(op_us), 3),
                    "op_p99_us": _p99(op_us),
                    "abort_reclaim_p50_us": round(statistics.median(ab_us), 3),
                    "abort_reclaim_p99_us": _p99(ab_us),
                }
            )

    orig_engine = mc_mod.TransferEngine
    mc_mod.TransferEngine = _BenchTcpEngine
    ctx = mp.get_context("spawn")
    try:
        for nb in sizes:
            iters, warmup = (40, 6) if nb <= 1024 * 1024 else (12, 6)
            payload = torch.full((nb,), 7, dtype=torch.uint8)
            exp_sum = float(payload.sum(dtype=torch.int64).item())
            e2e_slot = max(4096, ((nb + 4095) // 4096) * 4096)
            for fanout in fanouts:
                pool_sz = e2e_slot * max(8, fanout + 2)
                for use_l3 in (False, True):
                    variant = "rust_l3_mooncake_tcp" if use_l3 else "legacy_mooncake_tcp"
                    sender = mc_mod.MooncakeTransferEngineConnector(
                        _cfg("sender", use_l3, pool_sz, e2e_slot, expected_readers=fanout)
                    )
                    cmd_qs, ack_q = [ctx.Queue() for _ in range(fanout)], ctx.Queue()
                    procs = [
                        ctx.Process(
                            target=_l3_tcp_worker,
                            args=(r, _cfg("receiver", use_l3, pool_sz, e2e_slot, reader_id=r), cmd_qs[r], ack_q),
                        )
                        for r in range(fanout)
                    ]
                    for p in procs:
                        p.start()
                    try:
                        for _ in range(fanout):
                            tag, _, reg_c = ack_q.get(timeout=30)
                            assert tag == "ready" and reg_c == 1

                        def _step(idx: int, verify: bool) -> float:
                            t0 = time.perf_counter()
                            if use_l3:
                                ok, _, meta = sender.put("0", "1", f"s_{idx}", payload, expected_readers=fanout)
                                assert ok and meta is not None
                                for r in range(fanout):
                                    cmd_qs[r].put(("get", f"s_{idx}", meta, verify))
                            else:
                                for r in range(fanout):
                                    ok, _, meta = sender.put("0", "1", f"s_{idx}_{r}", payload)
                                    assert ok and meta is not None
                                    cmd_qs[r].put(("get", f"s_{idx}_{r}", meta, verify))
                            for _ in range(fanout):
                                tag, _, chk, sz = ack_q.get(timeout=60)
                                assert tag == "ack" and sz == nb and (not verify or chk == exp_sum)
                            return (time.perf_counter() - t0) * 1000.0

                        _step(-100, True)
                        for w in range(warmup):
                            _step(-w - 1, False)
                        tw0 = time.perf_counter()
                        lats = [_step(step, False) for step in range(iters)]
                        wall_s = time.perf_counter() - tw0
                        lats.sort()
                        rows.append(
                            {
                                "mode": "l3_control_plane",
                                "part": "tcp_e2e",
                                "variant": variant,
                                "bytes": nb,
                                "fanout": fanout,
                                "iters": iters,
                                "warmup": warmup,
                                "puts_per_iter": 1 if use_l3 else fanout,
                                "tx_bytes_copied_per_iter": nb if use_l3 else nb * fanout,
                                "register_count": sender.health()["register_count"],
                                "p50_ms": round(statistics.median(lats), 4),
                                "p99_ms": round(lats[min(len(lats) - 1, int(0.99 * len(lats)))], 4),
                                "useful_gib_s": round((nb * fanout * iters) / (1024**3) / max(wall_s, 1e-9), 3),
                                "checksums_verified": True,
                            }
                        )
                    finally:
                        for q in cmd_qs:
                            q.put(None)
                        for p in procs:
                            p.join(timeout=10)
                        sender.close()
    finally:
        mc_mod.TransferEngine = orig_engine
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        git_sha = "unknown"
    return {
        "metadata": {
            "git_sha": git_sha,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cpu_count": os.cpu_count(),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        "results": rows,
    }


def _gpu_kv_sg_isolated_sender(
    backend: str,
    nbytes: int,
    kv_layers: int,
    warmup: int,
    iters: int,
    full_read: bool,
    cpus: list[int] | None,
    res_q: mp.Queue,
) -> None:
    _pin_cpu(cpus[0] if cpus else None)
    logging.getLogger("vllm_omni").setLevel(logging.WARNING)
    ctx = mp.get_context("spawn")
    cmd_q, ack_q = ctx.Queue(), ctx.Queue()
    recv_proc = ctx.Process(
        target=_worker_main,
        args=(0, cpus[1] if cpus and len(cpus) > 1 else None, cmd_q, ack_q),
    )
    recv_proc.start()
    try:
        assert ack_q.get(timeout=45)[0] == "booted"
        row = _run_case("gpu_kv_sg", backend, nbytes, 1, warmup, iters, full_read, kv_layers, [cmd_q], ack_q)
        row["subprocess_isolated"] = True
        res_q.put(row)
    finally:
        cmd_q.put(None)
        recv_proc.join(timeout=15)
        assert recv_proc.exitcode == 0


def _run_gpu_kv_sg_isolated(
    sg_backends: list[str],
    cases: list[tuple[int, int]],
    full_read: bool,
    cpus: list[int] | None,
    *,
    git_sha_override: str = "",
    cli_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from vllm_omni.platforms import current_omni_platform

    ctx = mp.get_context("spawn")
    rows: list[dict[str, Any]] = []
    for nb, layers in cases:
        for bk in sg_backends:
            res_q = ctx.Queue()
            proc = ctx.Process(
                target=_gpu_kv_sg_isolated_sender,
                args=(bk, nb, layers, 3, 12, full_read, cpus, res_q),
            )
            proc.start()
            row = res_q.get(timeout=180)
            proc.join(timeout=30)
            assert proc.exitcode == 0
            rows.append(row)
            print(
                f"gpu_kv_sg {bk:15s} L={layers:2d} size={row['bytes'] // (1024**2):3d}MiB "
                f"p50={row['p50_ms']:8.4f}ms p99={row['p99_ms']:8.4f}ms bw={row['useful_gib_s']:7.3f}GiB/s "
                f"vram_delta={row.get('sender_peak_vram_delta_mib', 0.0):6.3f}MiB "
                f"ref_to_gpu={row.get('to_gpu_tensor_vram_delta_mib', 0.0):7.3f}MiB "
                f"minflt={row['sender_minflt'] + row['readers_minflt']:7d}",
                flush=True,
            )
    if git_sha_override:
        git_sha = git_sha_override
    else:
        try:
            git_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:
            git_sha = "unknown"
    return {
        "metadata": {
            "git_sha": git_sha,
            "gpu_name": current_omni_platform.get_device_name(0),
            "gpu_count": current_omni_platform.get_device_count(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "subprocess_isolated": True,
            "cli_args": cli_args or {},
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cpu_count": os.cpu_count(),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        "results": rows,
    }


def main() -> None:
    logging.getLogger("vllm_omni").setLevel(logging.WARNING)
    p = argparse.ArgumentParser(description="Benchmark Omni stage-to-stage SHM connectors.")
    p.add_argument(
        "--mode",
        choices=[
            "raw",
            "omni_payload",
            "kv_transfer",
            "gpu_tensor",
            "gpu_kv",
            "gpu_kv_sg",
            "descriptor_vs_keyscan",
            "abort_reclaim",
            "l3_control_plane",
        ],
        default="raw",
    )
    p.add_argument("--backends", default="py_shm,py_shm_atomic,rust_shm_zc,rust_shm_copy")
    p.add_argument("--sizes", default="16K,256K,4M,16M,128M,512M")
    p.add_argument("--fanouts", default="1,4")
    p.add_argument("--slot-counts", default="16,64,256")
    p.add_argument("--abort-pct", type=int, default=40)
    p.add_argument("--abort-requests", type=int, default=100)
    p.add_argument("--kv-layers", type=int, default=32)
    p.add_argument("--full-read", action="store_true")
    p.add_argument("--cpus", default="")
    p.add_argument("--git-sha", default="")
    p.add_argument("--json-out", default="")
    args = p.parse_args()

    def _sz(s: str) -> int:
        s = s.strip().upper()
        return int(s[:-1]) * (1024 if s.endswith("K") else 1024**2) if s[-1] in "KM" else int(s)

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    sizes = [_sz(s) for s in args.sizes.split(",") if s.strip()]
    f_list = [int(f) for f in args.fanouts.split(",") if f.strip()]
    fanouts = (
        [1]
        if args.mode in ("kv_transfer", "gpu_kv", "gpu_kv_sg", "gpu_tensor", "descriptor_vs_keyscan", "abort_reclaim")
        else f_list
    )
    cpus = [int(c) for c in args.cpus.split(",") if c.strip()] or None

    _pin_cpu(cpus[0] if cpus else None)
    if args.mode == "l3_control_plane":
        payload_out = _run_l3_control_plane(sizes, fanouts, args.abort_pct)
        for r in payload_out["results"]:
            print(json.dumps(r), flush=True)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(payload_out, f, indent=2)
        return

    if args.mode == "gpu_kv_sg":
        sg_backends = (
            backends
            if args.backends != "py_shm,py_shm_atomic,rust_shm_zc,rust_shm_copy"
            else ["py_shm", "rust_shm_c4", "rust_shm_sg", "rust_gpu_ipc_c5", "rust_gpu_ipc_sg"]
        )
        payload_out = _run_gpu_kv_sg_isolated(
            sg_backends,
            [(128 * 1024 * 1024, 32), (256 * 1024 * 1024, 64)],
            args.full_read,
            cpus,
            git_sha_override=args.git_sha,
            cli_args=vars(args),
        )
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(payload_out, f, indent=2)
        return

    ctx = mp.get_context("spawn")
    cmd_qs = [ctx.Queue() for _ in range(max(fanouts))]
    ack_q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_worker_main, args=(i, cpus[i + 1] if cpus and len(cpus) > i + 1 else None, cmd_qs[i], ack_q)
        )
        for i in range(max(fanouts))
    ]
    for proc in procs:
        proc.start()
    for _ in range(len(procs)):
        assert ack_q.get(timeout=45)[0] == "booted"

    rows: list[dict[str, Any]] = []
    try:
        if args.mode == "descriptor_vs_keyscan":
            slot_counts = [int(s) for s in args.slot_counts.split(",") if s.strip()]
            rows = _run_descriptor_vs_keyscan(slot_counts, sizes[0], 20, 300, cmd_qs[0], ack_q)
            for r in rows:
                print(
                    f"slots={r['num_slots']:4d} bg={r['occupied_bg_slots']:4d} path={r['path']:10s} "
                    f"claim_p50={r['claim_p50_us']:6.3f}us claim_p99={r['claim_p99_us']:6.3f}us "
                    f"e2e_p50={r['e2e_p50_us']:8.2f}us desc_hits={r['descriptor_hits']} scan_hits={r['key_scan_hits']}",
                    flush=True,
                )
        elif args.mode == "abort_reclaim":
            rows = _run_abort_reclaim(4, sizes[0], args.abort_requests, args.abort_pct, cmd_qs[0], ack_q)
            for r in rows:
                print(
                    f"variant={r['variant']:20s} healthy={r['healthy_succeeded']}/{r['healthy_requests']} "
                    f"failed={r['healthy_failed_pool_full']} retries={r['pool_full_retries']} "
                    f"reclaimed={r['reclaimed_slots']} p50={r['healthy_p50_ms']}ms p99={r['healthy_p99_ms']}ms "
                    f"reclaim_p50={r['reclaim_p50_us']}us",
                    flush=True,
                )
        else:
            for nb in sizes:
                base_it = 200 if nb <= 256 * 1024 else (40 if nb <= 16 * 1024 * 1024 else 8)
                warmup = 10 if nb <= 16 * 1024 * 1024 else 2
                for n in fanouts:
                    it = 4 if (nb >= 512 * 1024 * 1024 and n > 1) else base_it
                    for bk in backends:
                        r = _run_case(args.mode, bk, nb, n, warmup, it, args.full_read, args.kv_layers, cmd_qs, ack_q)
                        rows.append(r)
                        print(
                            f"{r['mode']:12s} {r['backend']:14s} size={nb // 1024:7d}KiB N={n} "
                            f"p50={r['p50_ms']:8.4f}ms p99={r['p99_ms']:8.4f}ms bw={r['useful_gib_s']:7.3f}GiB/s "
                            f"cpu={r['sender_cpu_ms'] + r['readers_cpu_ms']:7.1f}ms "
                            f"minflt={r['sender_minflt'] + r['readers_minflt']:7d}",
                            flush=True,
                        )
    finally:
        for q in cmd_qs:
            q.put(None)
        for proc in procs:
            proc.join(timeout=15)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()

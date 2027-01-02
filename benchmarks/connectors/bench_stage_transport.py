# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Multi-process Stage-to-Stage transport benchmark: SharedMemoryConnector vs RustShmConnector."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import multiprocessing as mp
import os
import resource
import statistics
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
            if mode in ("gpu_tensor", "gpu_kv"):
                dev_idx = int(cfg.get("gpu_device", 1))
                current_omni_platform.set_device(dev_idx)
                gpu_dev = torch.device("cuda", dev_idx)
            t0 = time.perf_counter()
            if mode in ("kv_transfer", "gpu_kv"):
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
            if mode in ("kv_transfer", "gpu_kv"):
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
                    got = conn.get("0", "1", key, meta) if is_py else conn.get_lease("0", "1", key, meta)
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
                        ack_q.put(("ack", reader_id, chk))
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

    is_gpu_mode = mode in ("gpu_tensor", "gpu_kv")
    src_dev = torch.device("cuda", 0) if is_gpu_mode else None
    if is_gpu_mode:
        current_omni_platform.set_device(0)

    kv_data: Any = None
    if mode in ("kv_transfer", "gpu_kv"):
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
    is_gpu_ipc = backend == "rust_gpu_ipc"
    ipc_extra = (
        dict(gpu_ipc=True, gpu_ipc_strict=True, gpu_slot_bytes=actual_bytes + 65536, gpu_ipc_handshake_timeout_s=5.0)
        if is_gpu_ipc
        else {}
    )
    gpu_r = {"gpu_device": 1} if is_gpu_mode else {}
    t0 = time.perf_counter()
    if mode in ("kv_transfer", "gpu_kv"):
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
        if mode in ("kv_transfer", "gpu_kv"):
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
            tag, _, chk = ack_q.get(timeout=60)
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
        lats: list[float] = []
        tw0 = time.perf_counter()
        for step in range(iters):
            lats.append(_round(step))
        wall_s = time.perf_counter() - tw0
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
    finally:
        if kv_sender is not None:
            kv_sender.close()
        if sender is not None:
            sender.close()
        gc.collect()

    lats.sort()
    p50 = statistics.median(lats)
    p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))]
    p99 = lats[min(len(lats) - 1, int(0.99 * len(lats)))]
    bw = (actual_bytes * fanout * iters) / (1024**3) / max(wall_s, 1e-9)
    return {
        "mode": mode,
        "backend": backend,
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


def main() -> None:
    logging.getLogger("vllm_omni").setLevel(logging.WARNING)
    p = argparse.ArgumentParser(description="Benchmark Omni stage-to-stage SHM connectors.")
    p.add_argument("--mode", choices=["raw", "omni_payload", "kv_transfer", "gpu_tensor", "gpu_kv"], default="raw")
    p.add_argument("--backends", default="py_shm,py_shm_atomic,rust_shm_zc,rust_shm_copy")
    p.add_argument("--sizes", default="16K,256K,4M,16M,128M,512M")
    p.add_argument("--fanouts", default="1,4")
    p.add_argument("--kv-layers", type=int, default=32)
    p.add_argument("--full-read", action="store_true")
    p.add_argument("--cpus", default="")
    p.add_argument("--json-out", default="")
    args = p.parse_args()

    def _sz(s: str) -> int:
        s = s.strip().upper()
        return int(s[:-1]) * (1024 if s.endswith("K") else 1024**2) if s[-1] in "KM" else int(s)

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    sizes = [_sz(s) for s in args.sizes.split(",") if s.strip()]
    f_list = [int(f) for f in args.fanouts.split(",") if f.strip()]
    fanouts = [1] if args.mode in ("kv_transfer", "gpu_kv", "gpu_tensor") else f_list
    cpus = [int(c) for c in args.cpus.split(",") if c.strip()] or None

    _pin_cpu(cpus[0] if cpus else None)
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
        for nb in sizes:
            base_it = 200 if nb <= 256 * 1024 else (40 if nb <= 16 * 1024 * 1024 else 8)
            warmup = 10 if nb <= 16 * 1024 * 1024 else 2
            for n in fanouts:
                it = 4 if (nb >= 512 * 1024 * 1024 and n > 1) else base_it
                for bk in backends:
                    r = _run_case(args.mode, bk, nb, n, warmup, it, args.full_read, args.kv_layers, cmd_qs, ack_q)
                    rows.append(r)
                    print(
                        f"{r['mode']:12s} {r['backend']:14s} size={nb // 1024:7d}KiB N={n} p50={r['p50_ms']:8.4f}ms "
                        f"p99={r['p99_ms']:8.4f}ms bw={r['useful_gib_s']:7.3f}GiB/s "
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

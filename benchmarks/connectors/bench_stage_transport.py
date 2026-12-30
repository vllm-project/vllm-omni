# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Multi-process Stage-to-Stage transport benchmark: SharedMemoryConnector vs RustShmConnector."""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import resource
import statistics
import time
import uuid
from typing import Any

import torch


def _touch_payload(obj: Any, full_read: bool) -> float:
    tensors = obj.values() if isinstance(obj, dict) else (obj,)
    return sum(
        float(t.sum(dtype=torch.float32).item()) if full_read else float(t.reshape(-1)[0].item()) for t in tensors
    )


def _make_payload(nbytes: int) -> dict[str, torch.Tensor]:
    elems = max(1, nbytes // 4)
    return {"k": torch.ones(elems, dtype=torch.bfloat16), "v": torch.full((elems,), 2.0, dtype=torch.bfloat16)}


def _pin_cpu(cpu_id: int | None) -> None:
    if cpu_id is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu_id})


def _rusage() -> tuple[float, int, int]:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime, ru.ru_minflt, ru.ru_majflt


def _worker_main(reader_id: int, cpu_id: int | None, cmd_q: mp.Queue, ack_q: mp.Queue) -> None:
    _pin_cpu(cpu_id)
    from vllm_omni.distributed.omni_connectors.connectors.rust_shm_connector import RustShmConnector
    from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector

    ack_q.put(("booted", reader_id))
    conn: Any = None
    is_py, full_read = True, False
    cpu0, min0, maj0 = _rusage()
    while (msg := cmd_q.get()) is not None:
        op = msg[0]
        if op == "open":
            _, backend, cfg, full_read = msg
            is_py = backend.startswith("py_shm")
            t0 = time.perf_counter()
            conn = SharedMemoryConnector(cfg) if is_py else RustShmConnector(cfg)
            ack_q.put(("opened", reader_id, (time.perf_counter() - t0) * 1000.0))
        elif op == "reset_stats":
            gc.collect()
            cpu0, min0, maj0 = _rusage()
            ack_q.put(("reset_ok", reader_id))
        elif op == "recv":
            _, key, meta = msg
            while True:
                gen = conn.get_wakeup_generation()
                got = conn.get("0", "1", key, meta) if is_py else conn.get_lease("0", "1", key, meta)
                if got is not None:
                    if is_py:
                        obj, _ = got
                        del got
                        chk = _touch_payload(obj, full_read)
                        del obj
                    else:
                        obj, _, lease = got
                        del got
                        chk = _touch_payload(obj, full_read)
                        del obj
                        lease.release()
                    ack_q.put(("ack", reader_id, chk))
                    break
                if gen is not None:
                    conn.wait_for_change(gen, timeout=0.005 if is_py else 0.05)
                else:
                    time.sleep(0.0005)
        elif op == "close":
            cpu1, min1, maj1 = _rusage()
            if conn is not None:
                conn.close()
                conn = None
            gc.collect()
            ack_q.put(("closed", reader_id, cpu1 - cpu0, min1 - min0, maj1 - maj0))


def _run_case(
    backend: str,
    nbytes: int,
    fanout: int,
    warmup: int,
    iters: int,
    full_read: bool,
    cmd_qs: list[mp.Queue],
    ack_q: mp.Queue,
) -> dict[str, Any]:
    from vllm_omni.distributed.omni_connectors.connectors.rust_shm_connector import RustShmConnector
    from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector

    payload = _make_payload(nbytes)
    expected_chk = _touch_payload(payload, full_read)
    actual_bytes = sum(t.numel() * t.element_size() for t in payload.values())
    t0 = time.perf_counter()
    if backend.startswith("py_shm"):
        scope, atomic = f"bench_{uuid.uuid4().hex[:12]}", backend == "py_shm_atomic"
        sender: Any = SharedMemoryConnector({"stage_id": 0, "wakeup_scope": scope, "atomic_chunk_shm": atomic})
        rcfg = {"stage_id": 1, "wakeup_scope": scope, "atomic_chunk_shm": atomic}
    else:
        shm_name = f"/omni_bench_{uuid.uuid4().hex[:12]}"
        slots = 2 if nbytes >= 128 * 1024 * 1024 else (4 if nbytes >= 4 * 1024 * 1024 else 16)
        sender = RustShmConnector(
            {
                "role": "writer",
                "shm_name": shm_name,
                "num_slots": slots,
                "slot_payload_bytes": actual_bytes + 4096,
                "slot_meta_bytes": 4096,
                "prefault": True,
            }
        )
        rcfg = {"role": "reader", "shm_name": shm_name, "prefault": True, "copy_on_read": backend == "rust_shm_copy"}
    sender_init_ms = (time.perf_counter() - t0) * 1000.0
    for i in range(fanout):
        cmd_qs[i].put(("open", backend, {**rcfg, "reader_id": i}, full_read))
    reader_init_ms = [ack_q.get(timeout=30)[2] for _ in range(fanout)]

    def _round(step: int) -> float:
        ts = time.perf_counter()
        if backend.startswith("py_shm"):
            for i in range(fanout):
                key = f"b_{step}_{i}"
                ok, _, meta = sender.put("0", "1", key, payload)
                assert ok
                cmd_qs[i].put(("recv", key, meta))
        else:
            key = f"r_{step}"
            ok, _, meta = sender.put("0", "1", key, payload, expected_readers=fanout)
            assert ok
            for i in range(fanout):
                cmd_qs[i].put(("recv", key, meta))
        for _ in range(fanout):
            tag, _, chk = ack_q.get(timeout=60)
            assert tag == "ack" and abs(chk - expected_chk) <= max(1e-3, 1e-4 * abs(expected_chk))
        return (time.perf_counter() - ts) * 1000.0

    try:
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
        for i in range(fanout):
            cmd_qs[i].put(("close",))
        rcpu, rmin, rmaj = 0.0, 0, 0
        for _ in range(fanout):
            tag, _, rc, rmn, rmj = ack_q.get(timeout=20)
            assert tag == "closed"
            rcpu, rmin, rmaj = rcpu + rc, rmin + rmn, rmaj + rmj
    finally:
        sender.close()
        gc.collect()

    lats.sort()
    p50 = statistics.median(lats)
    p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))]
    p99 = lats[min(len(lats) - 1, int(0.99 * len(lats)))]
    bw = (actual_bytes * fanout * iters) / (1024**3) / max(wall_s, 1e-9)
    return {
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
    p = argparse.ArgumentParser(description="Benchmark Omni stage-to-stage SHM connectors.")
    p.add_argument("--backends", default="py_shm,py_shm_atomic,rust_shm_zc,rust_shm_copy")
    p.add_argument("--sizes", default="16K,256K,4M,16M,128M,512M")
    p.add_argument("--fanouts", default="1,4")
    p.add_argument("--full-read", action="store_true")
    p.add_argument("--cpus", default="")
    p.add_argument("--json-out", default="")
    args = p.parse_args()

    def _sz(s: str) -> int:
        s = s.strip().upper()
        return int(s[:-1]) * (1024 if s.endswith("K") else 1024**2) if s[-1] in "KM" else int(s)

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    sizes = [_sz(s) for s in args.sizes.split(",") if s.strip()]
    fanouts = [int(f) for f in args.fanouts.split(",") if f.strip()]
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
                    r = _run_case(bk, nb, n, warmup, it, args.full_read, cmd_qs, ack_q)
                    rows.append(r)
                    print(
                        f"{r['backend']:14s} size={nb // 1024:7d}KiB N={n} p50={r['p50_ms']:8.4f}ms "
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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Same-process CPU connector round trip. See shm_roundtrip.md."""

import argparse
import csv
import gc
import hashlib
import importlib
import json
import logging
import math
import os
import platform
import statistics
import subprocess
import time
import uuid
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import vllm

import vllm_omni
from vllm_omni.distributed.omni_connectors.connectors.shm_connector import SharedMemoryConnector
from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVCacheConfig, OmniKVTransferManager
from vllm_omni.worker.omni_data_plane import OmniRunnerDataPlane

BLOCKS = [5, 0, 3, 5, 1]
METRICS = ("send_ns", "receive_ns", "total_ns")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def fixture(workload):
    shape = {"stream": (64, 2048), "full": (256, 2048), "kv": (4, 2, 8, 16, 4, 64)}[workload]
    data = torch.arange(math.prod(shape), dtype=torch.int32).remainder_(251).to(torch.bfloat16).reshape(shape)
    if workload == "kv":
        expected = torch.cat([data[:, :, page] for page in BLOCKS], dim=2)[:, :, :70]
        return list(data.unbind()), expected
    return data, data.clone()


def endpoints(stack, layout, workload, backend, native):
    scope = uuid.uuid4().hex
    atomic = layout == "atomic"
    extra = dict(wakeup_scope=scope, atomic_chunk_shm=atomic)
    if native is not None:
        extra["shm_backend"] = backend

    def open_stage(stage):
        owner = None
        if workload == "kv":
            cfg = OmniKVCacheConfig(
                connector_config={"type": "SharedMemoryConnector", **extra},
                from_stage="0",
                to_stage="1",
                stage_id=stage,
                need_send_cache=stage == 0,
                need_recv_cache=stage == 1,
                recv_timeout=0,
            )
            owner = OmniKVTransferManager(cfg)
            stack.callback(owner.close)
            topo = owner.tp_topology
            require((topo.source_tp_size, topo.target_tp_size, topo.local_rank) == (1, 1, 0), "expected TP1")
            transport = owner.connector
        else:
            spec = {"name": "SharedMemoryConnector", "extra": extra}
            config = SimpleNamespace(stage_id=stage, stage_connector_config=spec)
            transport = OmniRunnerDataPlane._create_connector(config)
            if transport is not None:
                stack.callback(transport.close)
        if not isinstance(transport, SharedMemoryConnector):
            raise RuntimeError("expected a shared-memory connector")
        expected = native if backend == "rust" else None
        require(bool(transport._atomic_dir) == atomic, "unexpected SHM layout")
        require(getattr(transport, "_rust", None) is expected, "unexpected SHM backend")
        payload = expected if workload != "kv" else None
        require(getattr(transport, "worker_payload_codec", None) is payload, "unexpected worker codec")
        return owner or transport, transport

    tx, sender = open_stage(0)
    rx, receiver = open_stage(1)
    return tx, rx, sender, receiver


def check_tensor(actual, expected):
    require(actual.shape == expected.shape and actual.dtype == expected.dtype, "tensor shape or dtype mismatch")
    require(torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), "tensor bytes differ")


class _Accumulator(OmniRunnerDataPlane):
    """Provide only the AR merge state, without starting background workers."""

    def __init__(self, receiver):
        self._omni_connector = receiver
        self._send_side_request_payload = {}


def roundtrip(workload, peers, inputs, clock):
    tx, rx, sender, receiver = peers
    source, expected = inputs
    rid = uuid.uuid4().hex
    state = _Accumulator(rx)
    for step in range(1, 5 if workload == "stream" else 2):
        if workload == "kv":
            key = f"omni_0_to_1_kv_cache_{rid}"
            finished = {rid: {"block_ids": BLOCKS, "seq_len": 70}}
            start = clock()
            done = tx.handle_finished_requests_kv_transfer(finished, source, 16, "bfloat16")
            mid = clock()
            result, size = rx.receive_kv_cache_for_request(rid)
            end = clock()
            require(done == [rid] and result and result["request_id"] == rid, "missing KV or wrong request")
            require(result["block_ids"] == BLOCKS and result["metadata"]["seq_len"] == 70, "wrong KV metadata")
            for side, name in enumerate(("key_cache", "value_cache")):
                for data, ref in zip(result["layer_blocks"][name], expected[:, side], strict=True):
                    check_tensor(data, ref)
        else:
            stream = workload == "stream"
            key = f"{rid}_0_{step - 1}"
            low, high = (step - 1) * 16, step * 16
            meta = {"rid": rid, "step": step, "finished": not stream or step == 4}
            embed = (
                {"decode": source[low:high], "decode_token_start": low, "decode_token_end": high}
                if stream
                else {"prefill": source}
            )
            item = {"embed": embed, "meta": dict(meta)}
            start = clock()
            sent = tx.put("0", "1", key, item)
            mid = clock()
            data, size = rx.get("0", "1", key)
            result = state._accumulate_payload(rid, data) if stream else data
            end = clock()
            require(sent[0] and sent[1] == size and result["meta"] == meta, "bad payload identity or size")
            output = result["embed"]
            if stream:
                require((output["decode_token_start"], output["decode_token_end"]) == (0, high), "bad span")
                check_tensor(output["decode"], expected[:high])
            else:
                check_tensor(output["prefill"], expected)
            del sent, data, result, output

        require(size > 0 and not sender._shm_exists(key), "unconsumed SHM data")
        if not sender._atomic_dir:
            require(not os.path.lexists(sender._lock_file(key)), "unreleased lock file")
        yield step, size, mid - start, end - mid, end - start


def verify_counts(peers, count, size):
    _, _, sender, receiver = peers
    sender.reap_consumed()
    require(not sender._pending_keys, "sender retained pending entries")
    for endpoint, metric in ((sender, "puts"), (receiver, "gets")):
        health = endpoint.health()
        require(health["status"] == "healthy" and health[metric] == count, "wrong SHM success count")
    require(sender.health()["bytes_transferred"] == size, "wrong SHM byte count")


def probe(layout, workload, backend, inputs, native):
    names = ["locked_write", "locked_read"] if layout == "locked" else ["publish_atomic", "consume_atomic"]
    names += ["kv_pack", "kv_unpack"] if workload == "kv" else ["encode_tensor", "decode_tensor", "merge_payload"]
    with ExitStack() as stack:

        def count(obj, name):
            return stack.enter_context(patch.object(obj, name, wraps=getattr(obj, name)))

        calls = {name: count(native, name) for name in names} if native else {}
        peers = endpoints(stack, layout, workload, backend, native)
        put = count(peers[2], "put")
        get = count(peers[3], "get")
        rows = list(roundtrip(workload, peers, inputs, lambda: 0))
        verify_counts(peers, len(rows), sum(r[1] for r in rows))
        require(put.call_count == get.call_count == len(rows), "probe required a retry")
        if workload == "kv":
            require(isinstance(put.call_args.kwargs["data"], bytes), "expected compact KV bytes")
        for name, counter in calls.items():
            active = backend == "rust" and (name != "merge_payload" or workload == "stream")
            require(counter.call_count == (len(rows) if active else 0), f"unexpected {name} count")
        return {"put": put.call_count, "get": get.call_count, **{k: v.call_count for k, v in calls.items()}}


def run_case(args, layout, workload, native, proofs, rows):
    inputs = fixture(workload)
    for backend in args.backend:
        counts = probe(layout, workload, backend, inputs, native)
        proofs[f"{layout}/{workload}/{backend}"] = counts
    with ExitStack() as stack:
        peers = {b: endpoints(stack, layout, workload, b, native) for b in args.backend}
        packets, sizes = defaultdict[str, int](int), defaultdict[str, int](int)
        for warm, count in ((True, args.warmup), (False, args.repeats)):
            for i in range(count):
                order = args.backend if i % 2 == 0 else args.backend[::-1]
                for place, b in enumerate(order, 1):
                    for step, size, send, receive, total in roundtrip(workload, peers[b], inputs, time.perf_counter_ns):
                        packets[b] += 1
                        sizes[b] += size
                        if not warm:
                            rows.append((layout, workload, b, step, i + 1, place, size, send, receive, total))
        for backend in args.backend:
            verify_counts(peers[backend], packets[backend], sizes[backend])


def write_results(out, rows, info):
    keys = ["layout", "workload", "backend", "step"]
    out.mkdir(parents=True)
    with (out / "raw.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([*keys, "repeat", "order", "wire_bytes", *METRICS])
        writer.writerows(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[:4]].append(row[-3:])
    with (out / "summary.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([*keys, "metric", "n", "p50", "p99", "min", "max"])
        for key, values in grouped.items():
            n = len(values)
            for field, samples in zip(METRICS, zip(*values, strict=True), strict=True):
                p99 = sorted(samples)[(99 * n - 1) // 100] if n >= 100 else ""
                writer.writerow([*key, field, n, statistics.median(samples), p99, min(samples), max(samples)])
    (out / "run.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cpu_model(cpu):
    for block in Path("/proc/cpuinfo").read_text().split("\n\n"):
        fields = dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
        info = {key.strip(): value.strip() for key, value in fields.items()}
        if info.get("processor") == str(cpu) and "model name" in info:
            return info["model name"]
    return platform.processor() or platform.machine()


def environment(args, native):
    root = Path(vllm_omni.__file__).resolve().parents[1]

    def git(*params):
        return subprocess.check_output(["git", "--no-optional-locks", "-C", str(root), *params], text=True).strip()

    require(
        (root / ".git").exists() and Path(git("rev-parse", "--show-toplevel")).resolve() == root,
        "import the runtime from a Git checkout",
    )
    cpus = sorted(os.sched_getaffinity(0))
    require(len(cpus) == 1 and args.cpu in (None, cpus[0]), "pin the process to the requested single CPU")
    info = {
        "revision": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=normal", "--", "vllm_omni", "rust")),
        "driver_sha256": digest(__file__),
        "extension_sha256": digest(native.__file__) if native else None,
        "abi": native.ABI_VERSION if native else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "machine": platform.machine(),
        "kernel": platform.release(),
        "cpu_model": cpu_model(cpus[0]),
        "cpus": cpus,
        "gc_enabled": gc.isenabled(),
        "threads": torch.get_num_threads(),
        "interop": torch.get_num_interop_threads(),
        "wakeup": os.environ.get("VLLM_OMNI_SHM_WAKEUP", "1"),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "order": args.backend,
        "probes": {},
    }
    require(not info["dirty"], "use a clean runtime checkout")
    require(info["threads"] == info["interop"] == 1, "expected single-threaded Torch")
    require(info["wakeup"] == "1" and info["gc_enabled"], "enable SHM wakeups and Python GC")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option, choices in (
        ("backend", ("python", "rust")),
        ("layout", ("locked", "atomic")),
        ("workload", ("stream", "full", "kv")),
    ):
        parser.add_argument(f"--{option}", nargs="+", choices=choices, default=choices)
    parser.add_argument("--cpu", type=int, help="expected CPU after taskset pinning")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for group in (args.backend, args.layout, args.workload):
        require(len(group) == len(set(group)), "duplicate selection")
    require(args.warmup > 0 and args.repeats > 0 and not args.out.exists(), "use positive counts and a fresh directory")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    logging.disable(logging.INFO)
    native = importlib.import_module("_omni_connector") if "rust" in args.backend else None
    info = environment(args, native)
    rows: list[tuple] = []
    for layout in args.layout:
        for workload in args.workload:
            run_case(args, layout, workload, native, info["probes"], rows)
    write_results(args.out, rows, info)
    print(f"Verified {len(rows)} transfers. See {args.out / 'summary.tsv'}.")


if __name__ == "__main__":
    main()

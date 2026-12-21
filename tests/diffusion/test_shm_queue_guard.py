# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for aggregate /dev/shm MessageQueue budgeting."""

from __future__ import annotations

import ast
import concurrent.futures
import inspect
import logging
import shutil
from collections import namedtuple
from pathlib import Path
from typing import Any

import pytest

_Usage = namedtuple("_Usage", ["total", "used", "free"])
_MIB = 1024 * 1024
_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXECUTOR_FILE = _REPO_ROOT / "vllm_omni/diffusion/executor/multiproc_executor.py"

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _load_budget_planner() -> tuple[Any, dict[str, Any]]:
    source = _EXECUTOR_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_EXECUTOR_FILE))
    constants = {
        "_MIB",
        "_KIB_512",
        "_DEFAULT_RING_CHUNK_BYTES",
        "_DEFAULT_RING_CHUNKS",
        "_DEFAULT_RING_TOTAL_BYTES",
        "_MIN_SHM_HEADROOM_BYTES",
        "_MAX_SHM_HEADROOM_BYTES",
        "_MIN_BROADCAST_CHUNK_BYTES",
        "_MIN_BROADCAST_CHUNKS",
        "_MIN_RESULT_CHUNK_BYTES",
        "_MIN_RESULT_CHUNKS",
    }
    funcs = {"_fit_ring_params", "plan_shm_queue_budgets"}
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in funcs)
        or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in node.targets))
    ]
    ns: dict[str, Any] = {"shutil": shutil, "logger": logging.getLogger("test_shm_queue_guard")}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(_EXECUTOR_FILE), "exec"), ns)
    return ns["plan_shm_queue_budgets"], ns


@pytest.mark.parametrize("num_workers", [1, 2, 4, 8])
def test_plentiful_shm_returns_defaults(num_workers: int) -> None:
    plan, ns = _load_budget_planner()
    free = (1 + num_workers) * ns["_DEFAULT_RING_TOTAL_BYTES"] + ns["_MAX_SHM_HEADROOM_BYTES"]
    assert plan(num_workers, free_bytes=free) == ({}, {})


@pytest.mark.parametrize(
    ("num_workers", "free_mib"),
    [(1, 32), (2, 64), (2, 256), (4, 128), (8, 64), (8, 256)],
)
def test_constrained_shm_fits_aggregate_with_headroom(num_workers: int, free_mib: int) -> None:
    plan, ns = _load_budget_planner()
    free_bytes = free_mib * _MIB
    b_kwargs, r_kwargs = plan(num_workers, free_bytes=free_bytes)

    b_total = b_kwargs["max_chunk_bytes"] * b_kwargs["max_chunks"]
    r_total = r_kwargs["max_chunk_bytes"] * r_kwargs["max_chunks"]
    assert b_total >= ns["_MIN_BROADCAST_CHUNK_BYTES"] * ns["_MIN_BROADCAST_CHUNKS"]
    assert r_total >= ns["_MIN_RESULT_CHUNK_BYTES"] * ns["_MIN_RESULT_CHUNKS"]
    assert b_total + num_workers * r_total + ns["_MIN_SHM_HEADROOM_BYTES"] <= free_bytes


@pytest.mark.parametrize(("num_workers", "free_mib"), [(1, 8), (4, 12), (8, 12)])
def test_insufficient_shm_raises_clear_error(num_workers: int, free_mib: int) -> None:
    plan, _ = _load_budget_planner()
    with pytest.raises(RuntimeError, match="Insufficient /dev/shm"):
        plan(num_workers, free_bytes=free_mib * _MIB)


def test_missing_shm_falls_back_to_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    plan, _ = _load_budget_planner()

    def _raise_oserror(_path: str) -> None:
        raise OSError("No such file or directory")

    monkeypatch.setattr(shutil, "disk_usage", _raise_oserror)
    assert plan(2) == ({}, {})


def test_reads_disk_usage_when_free_bytes_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    plan, ns = _load_budget_planner()
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: _Usage(256 * _MIB, 192 * _MIB, 64 * _MIB))
    b_kwargs, r_kwargs = plan(8)
    b_total = b_kwargs["max_chunk_bytes"] * b_kwargs["max_chunks"]
    r_total = r_kwargs["max_chunk_bytes"] * r_kwargs["max_chunks"]
    assert b_total + 8 * r_total + ns["_MIN_SHM_HEADROOM_BYTES"] <= 64 * _MIB


def _call_with_timeout(fn: Any, *args: Any, timeout: float = 10.0) -> Any:
    params = inspect.signature(fn).parameters
    if "timeout" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, timeout=timeout)
    return fn(*args)


def test_real_message_queue_roundtrip_above_chunk_size() -> None:
    shm_mod = pytest.importorskip("vllm.distributed.device_communicators.shm_broadcast")
    message_queue_cls = shm_mod.MessageQueue

    plan, _ = _load_budget_planner()
    b_kwargs, r_kwargs = plan(2, free_bytes=64 * _MIB)

    broadcast_writer = message_queue_cls(n_reader=2, n_local_reader=2, local_reader_ranks=[0, 1], **b_kwargs)
    b_handle = broadcast_writer.export_handle()
    reader0 = message_queue_cls.create_from_handle(b_handle, 0)
    reader1 = message_queue_cls.create_from_handle(b_handle, 1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        ready = [pool.submit(q.wait_until_ready) for q in (broadcast_writer, reader0, reader1)]
        for fut in ready:
            fut.result(timeout=10.0)

    small_payload = {"kind": "small", "data": b"ok"}
    large_payload = {"kind": "large", "data": b"x" * (b_kwargs["max_chunk_bytes"] + 4096)}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for payload in (small_payload, large_payload):
            r0_fut = pool.submit(_call_with_timeout, reader0.dequeue, timeout=10.0)
            r1_fut = pool.submit(_call_with_timeout, reader1.dequeue, timeout=10.0)
            w_fut = pool.submit(_call_with_timeout, broadcast_writer.enqueue, payload, timeout=10.0)
            w_fut.result(timeout=10.0)
            assert r0_fut.result(timeout=10.0) == payload
            assert r1_fut.result(timeout=10.0) == payload

    result_writer0 = message_queue_cls(n_reader=1, n_local_reader=1, local_reader_ranks=[0], **r_kwargs)
    result_writer1 = message_queue_cls(n_reader=1, n_local_reader=1, local_reader_ranks=[0], **r_kwargs)
    result_reader0 = message_queue_cls.create_from_handle(result_writer0.export_handle(), 0)
    result_reader1 = message_queue_cls.create_from_handle(result_writer1.export_handle(), 0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        ready = [
            pool.submit(q.wait_until_ready) for q in (result_writer0, result_reader0, result_writer1, result_reader1)
        ]
        for fut in ready:
            fut.result(timeout=10.0)

    large_reply = {"rank": 0, "data": b"y" * (r_kwargs["max_chunk_bytes"] + 4096)}
    small_reply = {"rank": 1, "data": b"z"}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        rr0_fut = pool.submit(_call_with_timeout, result_reader0.dequeue, timeout=10.0)
        rr1_fut = pool.submit(_call_with_timeout, result_reader1.dequeue, timeout=10.0)
        rw0_fut = pool.submit(_call_with_timeout, result_writer0.enqueue, large_reply, timeout=10.0)
        rw1_fut = pool.submit(_call_with_timeout, result_writer1.enqueue, small_reply, timeout=10.0)
        rw0_fut.result(timeout=10.0)
        rw1_fut.result(timeout=10.0)
        assert rr0_fut.result(timeout=10.0) == large_reply
        assert rr1_fut.result(timeout=10.0) == small_reply

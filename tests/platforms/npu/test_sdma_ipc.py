# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import ctypes
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from vllm_omni.platforms.npu.sdma_ipc import (
    IPC_MEM_ALIGN_BYTES,
    AclSdmaIpcRuntime,
    CrossDieSdmaIpcGroup,
    DoubleBufferedSdmaWeightRing,
    align_up_2m,
    allocate_2m_aligned_tensor,
    validate_2m_ipc_buffer,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeEvent:
    def __init__(self) -> None:
        self.recorded = 0
        self.waited = 0

    def record(self, stream: Any = None) -> None:
        del stream
        self.recorded += 1


class _FakeStream:
    _next_id = 100

    def __init__(self, device: Any = None) -> None:
        _FakeStream._next_id += 1
        self.npu_stream = _FakeStream._next_id
        self.device = device
        self.sync_calls = 0

    def wait_event(self, event: _FakeEvent) -> None:
        event.waited += 1

    def synchronize(self) -> None:
        self.sync_calls += 1


class _FakeNPUGraph:
    def __init__(self, ns: _FakeNpuNs) -> None:
        self._ns = ns
        self.ops: list[tuple[Any, tuple[Any, ...], dict[str, Any]]] = []
        self.replays = 0

    def capture_begin(self) -> None:
        self.ops.clear()
        self._ns._tl.graph = self

    def capture_end(self) -> None:
        self._ns._tl.graph = None

    def replay(self) -> None:
        self.replays += 1
        for fn, args, kwargs in self.ops:
            fn(*args, **kwargs)


class _FakeNpuNs:
    def __init__(self) -> None:
        self._tl = threading.local()
        self.Event = _FakeEvent
        self.Stream = _FakeStream

    def current_stream(self, device: Any = None) -> _FakeStream:
        s = getattr(self._tl, "cur_stream", None)
        if s is None:
            s = _FakeStream(device)
            self._tl.cur_stream = s
        return s

    @contextmanager
    def stream(self, s: _FakeStream):
        prev = self.current_stream()
        self._tl.cur_stream = s
        try:
            yield
        finally:
            self._tl.cur_stream = prev

    def NPUGraph(self) -> _FakeNPUGraph:
        return _FakeNPUGraph(self)

    def active_graph(self) -> _FakeNPUGraph | None:
        return getattr(self._tl, "graph", None)


class _FakeAscendClState:
    def __init__(
        self,
        *,
        npu_ns: _FakeNpuNs | None = None,
        fail_export: tuple[int, int] | None = None,
        fail_import: tuple[int, int] | None = None,
        raise_export: tuple[int, int] | None = None,
        raise_import: tuple[int, int] | None = None,
        fail_memcpy_rc: int = 0,
    ) -> None:
        self.lock = threading.Lock()
        self.npu_ns = npu_ns
        self.fail_export = fail_export
        self.fail_import = fail_import
        self.raise_export = raise_export
        self.raise_import = raise_import
        self.fail_memcpy_rc = fail_memcpy_rc
        self.active_keys: dict[bytes, tuple[int, int, int]] = {}
        self.peer_access_calls: list[tuple[int, int]] = []
        self.export_counts = {0: 0, 1: 0}
        self.import_counts = {0: 0, 1: 0}
        self.async_copy_calls = 0
        self.sync_copy_calls = 0
        self._seq = 0

    def make_lib(self, rank: int) -> Any:
        state = self

        def aclrt_device_enable_peer_access(peer_dev: Any, flags: Any) -> int:
            del flags
            with state.lock:
                state.peer_access_calls.append((rank, int(peer_dev.value)))
            return 0

        def aclrt_ipc_mem_get_export_key(ptr: Any, nbytes: Any, buf: Any, key_len: Any, flags: Any) -> int:
            assert int(key_len.value) == AclSdmaIpcRuntime.IPC_KEY_LEN
            assert int(flags.value) == AclSdmaIpcRuntime.ACL_RT_IPC_MEM_EXPORT_FLAG_DISABLE_PID_VALIDATION
            with state.lock:
                idx = state.export_counts[rank]
                state.export_counts[rank] += 1
                if state.raise_export == (rank, idx):
                    raise RuntimeError(f"injected export exception rank={rank} idx={idx}")
                if state.fail_export == (rank, idx):
                    return 107001
                state._seq += 1
                key = f"ascend_ipc_r{rank}_{state._seq}".encode("ascii")
                state.active_keys[key] = (int(ptr.value), int(nbytes.value), 1)
                buf.value = key
            return 0

        def aclrt_ipc_mem_import_by_key(out_ptr_ref: Any, key: bytes, flags: Any) -> int:
            assert int(flags.value) == AclSdmaIpcRuntime.ACL_RT_IPC_MEM_IMPORT_FLAG_ENABLE_PEER_ACCESS
            with state.lock:
                idx = state.import_counts[rank]
                state.import_counts[rank] += 1
                if state.raise_import == (rank, idx):
                    raise RuntimeError(f"injected import exception rank={rank} idx={idx}")
                if state.fail_import == (rank, idx):
                    return 107002
                entry = state.active_keys.get(key)
                if entry is None:
                    return -1
                ptr, nbytes, refcnt = entry
                state.active_keys[key] = (ptr, nbytes, refcnt + 1)
                out_ptr_ref._obj.value = ptr
            return 0

        def aclrt_ipc_mem_close(key: bytes) -> int:
            with state.lock:
                entry = state.active_keys.get(key)
                if entry is not None:
                    ptr, nbytes, refcnt = entry
                    if refcnt <= 1:
                        del state.active_keys[key]
                    else:
                        state.active_keys[key] = (ptr, nbytes, refcnt - 1)
            return 0

        def aclrt_memcpy_async(dst: Any, dst_max: Any, src: Any, count: Any, kind: Any, stream: Any) -> int:
            del stream
            assert int(kind.value) == AclSdmaIpcRuntime.ACL_MEMCPY_DEVICE_TO_DEVICE
            assert int(dst_max.value) == int(count.value)
            if state.fail_memcpy_rc != 0:
                return state.fail_memcpy_rc
            d_ptr, s_ptr, n = int(dst.value), int(src.value), int(count.value)

            def _copy() -> None:
                with state.lock:
                    state.async_copy_calls += 1
                ctypes.memmove(d_ptr, s_ptr, n)

            graph = state.npu_ns.active_graph() if state.npu_ns is not None else None
            if graph is not None:
                graph.ops.append((_copy, (), {}))
            else:
                _copy()
            return 0

        def aclrt_memcpy(dst: Any, dst_max: Any, src: Any, count: Any, kind: Any) -> int:
            assert int(kind.value) == AclSdmaIpcRuntime.ACL_MEMCPY_DEVICE_TO_DEVICE
            assert int(dst_max.value) == int(count.value)
            if state.fail_memcpy_rc != 0:
                return state.fail_memcpy_rc
            with state.lock:
                state.sync_copy_calls += 1
            ctypes.memmove(int(dst.value), int(src.value), int(count.value))
            return 0

        return SimpleNamespace(
            aclrtDeviceEnablePeerAccess=aclrt_device_enable_peer_access,
            aclrtIpcMemGetExportKey=aclrt_ipc_mem_get_export_key,
            aclrtIpcMemImportByKey=aclrt_ipc_mem_import_by_key,
            aclrtIpcMemClose=aclrt_ipc_mem_close,
            aclrtMemcpyAsync=aclrt_memcpy_async,
            aclrtMemcpy=aclrt_memcpy,
        )


class _FakeTwoRankDist:
    def __init__(self, npu_ns: _FakeNpuNs | None = None, barrier_timeout: float = 5.0) -> None:
        self.barrier = threading.Barrier(2, timeout=barrier_timeout)
        self.lock = threading.Lock()
        self.npu_ns = npu_ns
        self.ag_objs: list[Any] = [None, None]
        self.ar_vals: list[float] = [0.0, 0.0]
        self.a2a_slots: dict[int, torch.Tensor] = {}
        self.allgather_calls = 0
        self.alltoall_calls = 0

    def allgather_fn(self, rank: int):
        def _fn(out_list: list[Any], obj: Any, group: Any) -> None:
            del group
            self.ag_objs[rank] = obj
            self.barrier.wait()
            if rank == 0:
                with self.lock:
                    self.allgather_calls += 1
            out_list[0] = self.ag_objs[0]
            out_list[1] = self.ag_objs[1]
            self.barrier.wait()

        return _fn

    def allreduce_min_fn(self, rank: int):
        def _fn(val: float, device: torch.device, group: Any) -> float:
            del device, group
            self.ar_vals[rank] = float(val)
            self.barrier.wait()
            res = min(self.ar_vals[0], self.ar_vals[1])
            self.barrier.wait()
            return res

        return _fn

    def alltoall_fn(self, send_buf: torch.Tensor, recv_buf: torch.Tensor, group: Any, rank: int) -> None:
        del group

        def _swap() -> None:
            self.a2a_slots[rank] = send_buf.clone()
            self.barrier.wait()
            recv_buf.copy_(self.a2a_slots[1 - rank])
            with self.lock:
                self.alltoall_calls += 1
            self.barrier.wait()

        graph = self.npu_ns.active_graph() if self.npu_ns is not None else None
        if graph is not None:
            graph.ops.append((_swap, (), {}))
        else:
            _swap()


def _run_two_ranks(fn, *, timeout: float = 5.0) -> dict[int, Any]:
    results: dict[int, Any] = {}
    errors: list[BaseException] = []

    def _worker(rank: int) -> None:
        try:
            results[rank] = fn(rank)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout)
    if any(t.is_alive() for t in threads):
        raise TimeoutError("Two-rank collective deadlocked")
    if errors:
        raise errors[0]
    return results


def test_align_up_2m_and_allocate_2m_aligned_tensor():
    assert align_up_2m(0) == 0
    assert align_up_2m(1) == IPC_MEM_ALIGN_BYTES
    assert align_up_2m(IPC_MEM_ALIGN_BYTES) == IPC_MEM_ALIGN_BYTES
    assert align_up_2m(IPC_MEM_ALIGN_BYTES + 1) == 2 * IPC_MEM_ALIGN_BYTES
    with pytest.raises(ValueError):
        align_up_2m(-1)

    with torch.inference_mode():
        view, backing, export_bytes = allocate_2m_aligned_tensor(1024, dtype=torch.bfloat16, device="cpu")

    assert view.shape == (1024,)
    assert view.dtype == torch.bfloat16
    assert int(view.data_ptr()) % IPC_MEM_ALIGN_BYTES == 0
    assert export_bytes == IPC_MEM_ALIGN_BYTES
    assert validate_2m_ipc_buffer(view) == IPC_MEM_ALIGN_BYTES
    view.fill_(3.0)
    assert float(view[0].item()) == 3.0
    assert backing.untyped_storage().nbytes() >= view.storage_offset() * 2 + export_bytes

    with pytest.raises(ValueError, match="2 MiB aligned"):
        validate_2m_ipc_buffer(view[1:])
    with pytest.raises(ValueError, match="contiguous"):
        validate_2m_ipc_buffer(view[::2])
    with pytest.raises(ValueError, match="non-empty"):
        validate_2m_ipc_buffer(torch.empty((0,), dtype=torch.bfloat16))


def test_runtime_missing_library_and_missing_symbols():
    def _missing_loader(name: str) -> Any:
        raise OSError(f"{name}: cannot open shared object file")

    rt_missing = AclSdmaIpcRuntime(lib_loader=_missing_loader)
    assert rt_missing.is_available() is False
    assert rt_missing.enable_peer_access(1) == -1
    assert rt_missing.ipc_export_key(0x200000, IPC_MEM_ALIGN_BYTES) == (-1, b"")
    assert rt_missing.ipc_import_by_key(b"k") == (-1, 0)
    assert rt_missing.ipc_close(b"k") == 0
    with pytest.raises(RuntimeError):
        rt_missing.memcpy_d2d_async(1, 2, 16, 0)
    with pytest.raises(RuntimeError):
        rt_missing.memcpy_d2d_sync(1, 2, 16)

    partial_lib = SimpleNamespace(
        aclrtDeviceEnablePeerAccess=lambda *a: 0,
        aclrtIpcMemGetExportKey=lambda *a: 0,
        aclrtIpcMemClose=lambda *a: 0,
        aclrtMemcpyAsync=lambda *a: 0,
        aclrtMemcpy=lambda *a: 0,
    )
    rt_partial = AclSdmaIpcRuntime(lib_loader=lambda _n: partial_lib)
    assert rt_partial.is_available() is False


def test_runtime_memcpy_d2d_sync_and_error_propagation():
    state = _FakeAscendClState()
    rt = AclSdmaIpcRuntime(lib_loader=lambda _n: state.make_lib(0))
    assert rt.is_available() is True

    src = torch.arange(64, dtype=torch.int32)
    dst = torch.zeros_like(src)
    rt.memcpy_d2d_sync(int(dst.data_ptr()), int(src.data_ptr()), src.numel() * 4)
    assert torch.equal(dst, src)
    assert state.sync_copy_calls == 1

    state_err = _FakeAscendClState(fail_memcpy_rc=507011)
    rt_err = AclSdmaIpcRuntime(lib_loader=lambda _n: state_err.make_lib(0))
    with pytest.raises(RuntimeError, match="rc=507011"):
        rt_err.memcpy_d2d_sync(int(dst.data_ptr()), int(src.data_ptr()), 16)


def test_cross_die_ipc_group_happy_path_eager_and_graph_capture():
    npu_ns = _FakeNpuNs()
    cl_state = _FakeAscendClState(npu_ns=npu_ns)
    fake_dist = _FakeTwoRankDist(npu_ns=npu_ns)

    allocs = {
        r: [allocate_2m_aligned_tensor(256, dtype=torch.bfloat16, device="cpu") for _ in range(3)] for r in (0, 1)
    }
    for r in (0, 1):
        for bi, (buf, _raw, _eb) in enumerate(allocs[r]):
            buf.fill_(float(r * 100 + bi + 1))

    def _worker(rank: int):
        rt = AclSdmaIpcRuntime(lib_loader=lambda _n: cl_state.make_lib(rank))
        local_bufs = [b for b, _raw, _eb in allocs[rank]]
        group = CrossDieSdmaIpcGroup(
            runtime=rt,
            rank=rank,
            world_size=2,
            allgather_object_fn=fake_dist.allgather_fn(rank),
            allreduce_min_fn=fake_dist.allreduce_min_fn(rank),
        )
        assert group.setup(local_bufs, device=torch.device("cpu"), local_device_id=rank) is True
        assert group.is_ready is True
        assert group.num_buffers == 3

        comp_s = _FakeStream()
        comm_s = _FakeStream()
        dst = torch.zeros_like(local_bufs[0])

        group.pull_async(
            1,
            int(dst.data_ptr()),
            dst.numel() * 2,
            comm_s.npu_stream,
            capturing=False,
            compute_stream=comp_s,
            comm_stream=comm_s,
        )
        assert torch.equal(dst, allocs[1 - rank][1][0])
        assert comp_s.sync_calls == 1 and comm_s.sync_calls == 1

        graph = npu_ns.NPUGraph()
        graph.capture_begin()
        group.pull_async(
            2,
            int(dst.data_ptr()),
            dst.numel() * 2,
            comm_s.npu_stream,
            capturing=True,
            compute_stream=comp_s,
            comm_stream=comm_s,
        )
        graph.capture_end()
        assert comp_s.sync_calls == 1 and comm_s.sync_calls == 1

        dst.zero_()
        graph.replay()
        assert torch.equal(dst, allocs[1 - rank][2][0])
        assert comp_s.sync_calls == 1 and comm_s.sync_calls == 1

        with pytest.raises(IndexError):
            group.pull_async(3, int(dst.data_ptr()), 16, comm_s.npu_stream)
        with pytest.raises(ValueError):
            group.pull_async(0, int(dst.data_ptr()), dst.numel() * 2 + 2, comm_s.npu_stream)

        fake_dist.barrier.wait()
        group.close()
        group.close()
        assert group.is_ready is False

    _run_two_ranks(_worker)
    assert fake_dist.allgather_calls == 1
    assert sorted(cl_state.peer_access_calls) == [(0, 1), (1, 0)]
    assert len(cl_state.active_keys) == 0


@pytest.mark.parametrize("fail_stage", ["export", "import"])
def test_cross_die_ipc_group_single_rank_failure_consensus_rollback(fail_stage: str):
    cl_state = _FakeAscendClState(
        fail_export=(1, 1) if fail_stage == "export" else None,
        fail_import=(1, 1) if fail_stage == "import" else None,
    )
    fake_dist = _FakeTwoRankDist()
    allocs = {
        r: [allocate_2m_aligned_tensor(128, dtype=torch.bfloat16, device="cpu") for _ in range(3)] for r in (0, 1)
    }

    def _worker(rank: int) -> bool:
        rt = AclSdmaIpcRuntime(lib_loader=lambda _n: cl_state.make_lib(rank))
        group = CrossDieSdmaIpcGroup(
            runtime=rt,
            rank=rank,
            world_size=2,
            allgather_object_fn=fake_dist.allgather_fn(rank),
            allreduce_min_fn=fake_dist.allreduce_min_fn(rank),
        )
        ok = group.setup([b for b, _raw, _eb in allocs[rank]], device=torch.device("cpu"))
        assert group.is_ready is False
        return ok

    results = _run_two_ranks(_worker)
    assert results == {0: False, 1: False}
    assert len(cl_state.active_keys) == 0


@pytest.mark.parametrize("asymmetric_case", ["empty_buffers", "unaligned_buffer", "missing_lib", "count_mismatch"])
def test_cross_die_ipc_group_asymmetric_local_failure_no_deadlock(asymmetric_case: str):
    cl_state = _FakeAscendClState()
    fake_dist = _FakeTwoRankDist(barrier_timeout=3.0)
    allocs = {
        r: [allocate_2m_aligned_tensor(128, dtype=torch.bfloat16, device="cpu") for _ in range(3)] for r in (0, 1)
    }

    def _worker(rank: int) -> bool:
        if rank == 0 and asymmetric_case == "missing_lib":
            rt = AclSdmaIpcRuntime(lib_loader=lambda _n: (_ for _ in ()).throw(OSError("missing libascendcl.so")))
        else:
            rt = AclSdmaIpcRuntime(lib_loader=lambda _n: cl_state.make_lib(rank))

        if rank == 0 and asymmetric_case == "empty_buffers":
            bufs: list[torch.Tensor] = []
            dev: torch.device | None = None
        elif rank == 0 and asymmetric_case == "unaligned_buffer":
            bufs = [allocs[0][0][0][1:]] + [b for b, _raw, _eb in allocs[0][1:]]
            dev = torch.device("cpu")
        elif rank == 0 and asymmetric_case == "count_mismatch":
            bufs = [b for b, _raw, _eb in allocs[0][:2]]
            dev = torch.device("cpu")
        else:
            bufs = [b for b, _raw, _eb in allocs[rank]]
            dev = torch.device("cpu")

        group = CrossDieSdmaIpcGroup(
            runtime=rt,
            rank=rank,
            world_size=2,
            allgather_object_fn=fake_dist.allgather_fn(rank),
            allreduce_min_fn=fake_dist.allreduce_min_fn(rank),
        )
        ok = group.setup(bufs, device=dev)
        assert group.is_ready is False
        return ok

    results = _run_two_ranks(_worker, timeout=5.0)
    assert results == {0: False, 1: False}
    assert fake_dist.allgather_calls == 1
    assert len(cl_state.active_keys) == 0


@pytest.mark.parametrize("exc_case", ["export_raises_after_first_slot", "import_raises_after_first_slot"])
def test_cross_die_ipc_group_exception_after_first_slot_no_deadlock(exc_case: str):
    cl_state = _FakeAscendClState(
        raise_export=(0, 1) if exc_case == "export_raises_after_first_slot" else None,
        raise_import=(0, 1) if exc_case == "import_raises_after_first_slot" else None,
    )
    fake_dist = _FakeTwoRankDist(barrier_timeout=3.0)
    allocs = {
        r: [allocate_2m_aligned_tensor(128, dtype=torch.bfloat16, device="cpu") for _ in range(3)] for r in (0, 1)
    }

    def _worker(rank: int) -> bool:
        rt = AclSdmaIpcRuntime(lib_loader=lambda _n: cl_state.make_lib(rank))
        group = CrossDieSdmaIpcGroup(
            runtime=rt,
            rank=rank,
            world_size=2,
            allgather_object_fn=fake_dist.allgather_fn(rank),
            allreduce_min_fn=fake_dist.allreduce_min_fn(rank),
        )
        ok = group.setup([b for b, _raw, _eb in allocs[rank]], device=torch.device("cpu"))
        assert group.is_ready is False
        return ok

    results = _run_two_ranks(_worker, timeout=5.0)
    assert results == {0: False, 1: False}
    assert fake_dist.allgather_calls == 1
    assert len(cl_state.active_keys) == 0


@pytest.mark.parametrize("mode", ["sdma", "disabled", "lib_missing"])
def test_double_buffered_weight_ring_sdma_and_fallback_lifecycle(mode: str):
    npu_ns = _FakeNpuNs()
    cl_state = _FakeAscendClState(npu_ns=npu_ns)
    fake_dist = _FakeTwoRankDist(npu_ns=npu_ns)
    num_layers = 4

    allocs = {
        r: [allocate_2m_aligned_tensor(256, dtype=torch.bfloat16, device="cpu") for _ in range(num_layers)]
        for r in (0, 1)
    }
    for r in (0, 1):
        for li, (buf, _raw, _eb) in enumerate(allocs[r]):
            buf.fill_(float(r * 10 + li + 1))

    def _worker(rank: int):
        if mode == "lib_missing":
            rt = AclSdmaIpcRuntime(lib_loader=lambda _n: (_ for _ in ()).throw(OSError("missing libascendcl.so")))
        else:
            rt = AclSdmaIpcRuntime(lib_loader=lambda _n: cl_state.make_lib(rank))

        local_packs = [b for b, _raw, _eb in allocs[rank]]
        with DoubleBufferedSdmaWeightRing(
            local_packs,
            rank=rank,
            world_size=2,
            enable_sdma=(mode != "disabled"),
            runtime=rt,
            npu_ns=npu_ns,
            alltoall_exchange_fn=fake_dist.alltoall_fn,
            allgather_object_fn=fake_dist.allgather_fn(rank),
            allreduce_min_fn=fake_dist.allreduce_min_fn(rank),
        ) as ring:
            expected_backend = "sdma" if mode == "sdma" else "all_to_all_single"
            assert ring.backend == expected_backend
            assert ring.uses_sdma is (mode == "sdma")
            comp_s = npu_ns.current_stream()

            eager_outputs: list[torch.Tensor] = []
            ring.prefetch(0, compute_stream=comp_s, capturing=False)
            for li in range(num_layers):
                if li + 1 < num_layers:
                    ring.prefetch(li + 1, compute_stream=comp_s, capturing=False)
                peer_w = ring.wait_ready(li, compute_stream=comp_s)
                eager_outputs.append(peer_w.clone())
                ring.mark_slot_free(li, compute_stream=comp_s)

            for li in range(num_layers):
                assert torch.equal(eager_outputs[li], allocs[1 - rank][li][0])

            for li in range(num_layers):
                assert ring._ev_comm_start[li].recorded == 1 and ring._ev_comm_start[li].waited == 1
                assert ring._ev_comm_ready[li].recorded == 1 and ring._ev_comm_ready[li].waited == 1
                if li + 2 < num_layers:
                    assert ring._ev_slot_free[li].recorded == 1 and ring._ev_slot_free[li].waited == 1
                else:
                    assert ring._ev_slot_free[li].recorded == 0 and ring._ev_slot_free[li].waited == 0

            captured_outputs = [torch.zeros_like(local_packs[0]) for _ in range(num_layers)]
            graph = npu_ns.NPUGraph()
            graph.capture_begin()
            ring.prefetch(0, compute_stream=comp_s, capturing=True)
            for li in range(num_layers):
                if li + 1 < num_layers:
                    ring.prefetch(li + 1, compute_stream=comp_s, capturing=True)
                peer_w = ring.wait_ready(li, compute_stream=comp_s)
                graph.ops.append((lambda dst, src: dst.copy_(src), (captured_outputs[li], peer_w), {}))
                ring.mark_slot_free(li, compute_stream=comp_s)
            graph.capture_end()

            ring.peer_slot(0).zero_()
            ring.peer_slot(1).zero_()
            graph.replay()
            for li in range(num_layers):
                assert torch.equal(captured_outputs[li], allocs[1 - rank][li][0])

            fake_dist.barrier.wait()
            ring.close()
            ring.close()

    _run_two_ranks(_worker)
    assert len(cl_state.active_keys) == 0
    if mode == "sdma":
        assert cl_state.async_copy_calls == 2 * 2 * num_layers
        assert fake_dist.alltoall_calls == 0
    else:
        assert cl_state.async_copy_calls == 0
        assert fake_dist.alltoall_calls == 2 * 2 * num_layers


def test_npu_package_lazy_exports():
    import vllm_omni.platforms.npu as npu_pkg

    assert npu_pkg.AclSdmaIpcRuntime is AclSdmaIpcRuntime
    assert npu_pkg.CrossDieSdmaIpcGroup is CrossDieSdmaIpcGroup
    assert npu_pkg.DoubleBufferedSdmaWeightRing is DoubleBufferedSdmaWeightRing

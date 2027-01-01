# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contract tests for NPU symmetric-memory Ulysses subgroup lifecycle."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch

from vllm_omni.diffusion.distributed import comm as dist_comm
from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.diffusion.distributed import ulysses_symmetric_memory_npu as npu_symm
from vllm_omni.diffusion.distributed.errors import DistributedExecutionError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    "ranks, expected",
    [
        ((0, 1, 2, 3), (0, 1, 4)),
        ((4, 5, 6, 7), (4, 1, 4)),
        ((0, 2, 4, 6), (0, 2, 4)),
        ((1, 3, 5, 7), (1, 2, 4)),
        ((0, 4), (0, 4, 2)),
        ((), None),
        ((0,), None),
        ((0, 1, 3, 5), None),
        ((3, 2, 1, 0), None),
        ((0, 0, 1, 1), None),
        ((-1, 0), None),
    ],
)
def test_strided_team_spec(ranks, expected):
    assert npu_symm._strided_team_spec(ranks) == expected


@dataclass(frozen=True, slots=True)
class _FakeNpuDevice:
    type: str = "npu"
    index: int = 5


class _FakeLibrary:
    def __init__(
        self,
        *,
        split_rc: int = 0,
        barrier_rc: int = 0,
        barrier_rcs: list[int] | None = None,
        with_split: bool = True,
        with_barrier: bool = True,
    ) -> None:
        self.calls: list[tuple[object, ...]] = []
        self._next_team = 1
        self._split_rc = split_rc
        self._barrier_rc = barrier_rc
        self._barrier_rcs = list(barrier_rcs) if barrier_rcs is not None else None
        if with_split:
            self.aclshmem_team_split_strided = self._split_strided
        if with_barrier:
            self.aclshmemx_barrier_on_stream = self._barrier_team

    def aclshmemx_barrier_all_on_stream(self, stream) -> None:
        self.calls.append(("barrier_all", stream.value))

    def _split_strided(self, parent, start, stride, size, team_out_ptr) -> int:
        self.calls.append(("split_strided", parent, start, stride, size))
        if self._split_rc == 0:
            team_out_ptr._obj.value = self._next_team
            self._next_team += 1
        return self._split_rc

    def _barrier_team(self, team: int, stream) -> int:
        self.calls.append(("barrier_team", team, stream.value))
        if self._barrier_rcs:
            return self._barrier_rcs.pop(0)
        return self._barrier_rc


@dataclass(slots=True)
class _FakeProcessGroup:
    group_name: str
    ranks: list[int]


@dataclass(slots=True)
class _FakeCoordinator:
    world_size: int


@dataclass(slots=True)
class _FakeHandle:
    buffer_ptrs: list[int]


@dataclass(slots=True)
class _FakeStream:
    npu_stream: int


class _FakeNpuC:
    def __init__(self, device_index: int = 5, stream_key: int = 777) -> None:
        self.device_index = device_index
        self.stream_key = stream_key
        self.capturing = False

    def _npu_isCurrentStreamCapturing(self) -> bool:
        return self.capturing

    def _npu_getDevice(self) -> int:
        return self.device_index

    def _npu_getCurrentStream(self, _idx: int) -> int:
        return self.stream_key


@dataclass(slots=True)
class _FakeTorchNpu:
    _C: _FakeNpuC


class _FakeNpuNamespace:
    def __init__(self, stream: _FakeStream) -> None:
        self.stream = stream
        self.sync_calls: list[_FakeNpuDevice] = []
        self.sync_error: Exception | None = None

    def current_stream(self, _dev: _FakeNpuDevice) -> _FakeStream:
        return self.stream

    def synchronize(self, dev: _FakeNpuDevice) -> None:
        self.sync_calls.append(dev)
        if self.sync_error is not None:
            raise self.sync_error


class _FakeTorchFacade:
    def __init__(self, npu_namespace: _FakeNpuNamespace) -> None:
        self.npu = npu_namespace
        self.uint8 = torch.uint8
        self.int64 = torch.int64
        self.bfloat16 = torch.bfloat16
        self.float16 = torch.float16
        self.float32 = torch.float32

    def device(self, device_type: str, index: int = 0) -> _FakeNpuDevice | torch.device:
        if device_type == "npu":
            return _FakeNpuDevice(type="npu", index=index)
        return torch.device(device_type, index)

    def tensor(self, data, *args, device=None, **kwargs) -> torch.Tensor:
        return torch.tensor(data, *args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(torch, name)


@dataclass(slots=True)
class _FakeDistGroup:
    WORLD: _FakeProcessGroup


@dataclass(slots=True)
class _FakeNpuTensor:
    device: _FakeNpuDevice
    shape: tuple[int, int, int, int] = (1, 16, 8, 64)
    dtype: torch.dtype = torch.bfloat16
    requires_grad: bool = False
    _numel: int | None = None
    _element_size: int = 2

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        if self._numel is not None:
            return self._numel
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def element_size(self) -> int:
        return self._element_size

    def stride(self) -> tuple[int, ...]:
        s3 = 1
        s2 = self.shape[3]
        s1 = self.shape[2] * s2
        s0 = self.shape[1] * s1
        return (s0, s1, s2, s3)

    def new_empty(self, shape: tuple[int, ...]) -> _FakeNpuTensor:
        return _FakeNpuTensor(
            device=self.device,
            shape=(shape[0], shape[1], shape[2], shape[3]),
            dtype=self.dtype,
            _element_size=self._element_size,
        )


@dataclass(slots=True)
class _FakeNpuEnv:
    lib: _FakeLibrary
    npu_c: _FakeNpuC
    npu_ns: _FakeNpuNamespace
    device: _FakeNpuDevice
    make_group: Callable[[str, list[int]], _FakeProcessGroup]
    world_group: _FakeProcessGroup
    alloc_calls: list[int]
    rendezvous_calls: list[str]
    all_reduce_calls: list[tuple[int, object, object]]
    set_peer_capacity: Callable[[int], None]
    set_lib: Callable[[_FakeLibrary], None]
    set_backend: Callable[[str], None]


@pytest.fixture
def fake_npu_env(monkeypatch):
    """Install portable fake torch_npu, dist, symm_mem and libshmem bindings on CPU."""
    world_ranks = list(range(8))
    world_group = _FakeProcessGroup(group_name="world", ranks=world_ranks)
    groups: dict[str, _FakeProcessGroup] = {"world": world_group}
    global_rank = 5
    lib = _FakeLibrary()
    npu_c = _FakeNpuC(device_index=5, stream_key=777)
    device = _FakeNpuDevice(type="npu", index=5)
    alloc_calls: list[int] = []
    rendezvous_calls: list[str] = []
    all_reduce_calls: list[tuple[int, object, object]] = []
    peer_capacity = [0]
    backend_name = ["NPUSHMEM"]

    def make_group(name: str, ranks: list[int]) -> _FakeProcessGroup:
        group = _FakeProcessGroup(group_name=name, ranks=list(ranks))
        groups[name] = group
        return group

    fake_stream = _FakeStream(npu_stream=0xBEEF)
    fake_npu_ns = _FakeNpuNamespace(stream=fake_stream)
    fake_torch = _FakeTorchFacade(fake_npu_ns)
    monkeypatch.setitem(sys.modules, "torch_npu", _FakeTorchNpu(_C=npu_c))
    monkeypatch.setattr(npu_symm, "torch", fake_torch)
    monkeypatch.setattr(npu_symm, "ensure_a2a_permute_available", lambda: None)
    monkeypatch.setattr(npu_symm, "_runtime_library", lambda: lib)
    monkeypatch.setattr(parallel_state, "_PP", None)
    monkeypatch.setattr(parallel_state, "_DP", None)

    monkeypatch.setattr(npu_symm.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(npu_symm.dist, "group", _FakeDistGroup(WORLD=world_group))
    monkeypatch.setattr(
        npu_symm.dist,
        "get_world_size",
        lambda group=None: len((world_group if group is None else group).ranks),
    )
    monkeypatch.setattr(
        npu_symm.dist,
        "get_rank",
        lambda group=None: (world_group if group is None else group).ranks.index(global_rank),
    )
    monkeypatch.setattr(
        npu_symm.dist,
        "get_process_group_ranks",
        lambda group: list(group.ranks),
    )

    def fake_all_reduce(tensor: torch.Tensor, op=None, group=None):
        all_reduce_calls.append((int(tensor.item()), op, group))
        if (group is None or group is world_group) and peer_capacity[0] > int(tensor.item()):
            tensor.fill_(peer_capacity[0])

    monkeypatch.setattr(npu_symm.dist, "all_reduce", fake_all_reduce)
    monkeypatch.setattr(npu_symm, "_resolve_process_group", lambda name: groups[name])

    def fake_empty(size: int, dtype, device):
        alloc_calls.append(size)
        return torch.empty(1, dtype=dtype)

    def fake_rendezvous(allocation, group_name: str) -> _FakeHandle:
        rendezvous_calls.append(group_name)
        n = len(groups[group_name].ranks)
        return _FakeHandle(buffer_ptrs=[0x10000 + i * 0x1000 for i in range(n)])

    monkeypatch.setattr(npu_symm.symm_mem, "get_backend", lambda _dev: backend_name[0])
    monkeypatch.setattr(npu_symm.symm_mem, "empty", fake_empty)
    monkeypatch.setattr(npu_symm.symm_mem, "rendezvous", fake_rendezvous)

    npu_symm._WORKSPACES.clear()
    npu_symm._FAILED_INIT_KEY = None
    npu_symm._RETAINED_WORKSPACES.clear()
    npu_symm._TEAMS.clear()
    try:
        yield _FakeNpuEnv(
            lib=lib,
            npu_c=npu_c,
            npu_ns=fake_npu_ns,
            device=device,
            make_group=make_group,
            world_group=world_group,
            alloc_calls=alloc_calls,
            rendezvous_calls=rendezvous_calls,
            all_reduce_calls=all_reduce_calls,
            set_peer_capacity=lambda cap: peer_capacity.__setitem__(0, cap),
            set_lib=lambda new_lib: monkeypatch.setattr(npu_symm, "_runtime_library", lambda: new_lib),
            set_backend=lambda name: backend_name.__setitem__(0, name),
        )
    finally:
        npu_symm._WORKSPACES.clear()
        npu_symm._FAILED_INIT_KEY = None
        npu_symm._RETAINED_WORKSPACES.clear()
        npu_symm._TEAMS.clear()


def test_world_workspace_keeps_barrier_all_without_team_split(fake_npu_env):
    ws = npu_symm.NPUUlyssesSymmetricMemory(4096)
    assert ws.world == 8
    assert ws.rank == 5
    assert ws.group_ranks == tuple(range(8))
    assert ws._team == npu_symm._ACLSHMEM_TEAM_WORLD
    assert ws._barrier_team is None

    ws._fence()
    ws.close()
    assert fake_npu_env.all_reduce_calls == []
    assert fake_npu_env.lib.calls == [
        ("barrier_all", 0xBEEF),
        ("barrier_all", 0xBEEF),
    ]
    assert fake_npu_env.rendezvous_calls == ["world"]


def test_world_workspace_works_on_world_only_runtime_without_team_symbols(fake_npu_env):
    world_only_lib = _FakeLibrary(with_split=False, with_barrier=False)
    fake_npu_env.set_lib(world_only_lib)
    ws = npu_symm.NPUUlyssesSymmetricMemory(4096)
    ws._fence()
    ws.close()
    assert world_only_lib.calls == [("barrier_all", 0xBEEF), ("barrier_all", 0xBEEF)]


@pytest.mark.parametrize(
    "ranks, expected_rank, expected_spec",
    [
        ([4, 5, 6, 7], 1, (4, 1, 4)),
        ([1, 3, 5, 7], 2, (1, 2, 4)),
        ([3, 5], 1, (3, 2, 2)),
    ],
)
def test_subgroup_workspace_splits_caches_and_reuses_team(fake_npu_env, ranks, expected_rank, expected_spec):
    pg = fake_npu_env.make_group("sub", ranks)
    ws = npu_symm.NPUUlyssesSymmetricMemory(4096, group=pg)
    assert ws.world == len(ranks)
    assert ws.rank == expected_rank
    assert ws.group_ranks == tuple(ranks)
    assert ws._team == 1
    assert ws._barrier_team is not None

    ws._fence()
    ws.close()

    ws2 = npu_symm.NPUUlyssesSymmetricMemory(8192, group=pg)
    assert ws2._team == 1
    ws2.close()

    assert fake_npu_env.lib.calls == [
        ("split_strided", 0, *expected_spec),
        ("barrier_team", 1, 0xBEEF),
        ("barrier_team", 1, 0xBEEF),
        ("barrier_team", 1, 0xBEEF),
    ]
    assert fake_npu_env.rendezvous_calls == ["sub", "sub"]


def test_distinct_subgroups_allocate_distinct_cached_teams(fake_npu_env):
    pg_contig = fake_npu_env.make_group("contig", [4, 5, 6, 7])
    pg_strided = fake_npu_env.make_group("strided", [1, 3, 5, 7])

    ws_contig = npu_symm.NPUUlyssesSymmetricMemory(4096, group=pg_contig)
    ws_contig.close()
    ws_strided = npu_symm.NPUUlyssesSymmetricMemory(4096, group=pg_strided)
    ws_strided.close()

    assert ws_contig._team == 1
    assert ws_strided._team == 2
    assert fake_npu_env.lib.calls == [
        ("split_strided", 0, 4, 1, 4),
        ("barrier_team", 1, 0xBEEF),
        ("split_strided", 0, 1, 2, 4),
        ("barrier_team", 2, 0xBEEF),
    ]


def test_direct_subgroup_constructor_synchronizes_capacity_with_single_world_all_reduce(fake_npu_env):
    pg = fake_npu_env.make_group("cfg1", [4, 5, 6, 7])
    fake_npu_env.set_peer_capacity(128 << 20)

    ws = npu_symm.NPUUlyssesSymmetricMemory(64 << 20, group=pg)
    assert ws.capacity_bytes == 128 << 20
    assert fake_npu_env.alloc_calls == [128 << 20]
    assert len(fake_npu_env.all_reduce_calls) == 1
    cap, op, group = fake_npu_env.all_reduce_calls[0]
    assert cap == 64 << 20
    assert op == npu_symm.dist.ReduceOp.MAX
    assert group is None or group is fake_npu_env.world_group
    ws.close()


@pytest.mark.parametrize(
    "attr, match",
    [
        ("_PP", "pipeline_parallel_size = 1"),
        ("_DP", "data_parallel_size = 1"),
    ],
)
def test_runtime_rejects_pipeline_and_data_parallel_before_allocation(fake_npu_env, monkeypatch, attr, match):
    monkeypatch.setattr(parallel_state, attr, _FakeCoordinator(world_size=2))
    pg = fake_npu_env.make_group("sub", [4, 5, 6, 7])
    with pytest.raises(ValueError, match=match):
        npu_symm.NPUUlyssesSymmetricMemory(4096, group=pg)
    assert fake_npu_env.alloc_calls == []


@pytest.mark.parametrize(
    "with_split, with_barrier",
    [
        (False, True),
        (True, False),
        (False, False),
    ],
)
def test_subgroup_rejected_when_each_team_symbol_missing(fake_npu_env, with_split, with_barrier):
    fake_npu_env.set_lib(_FakeLibrary(with_split=with_split, with_barrier=with_barrier))
    pg = fake_npu_env.make_group("sub", [4, 5, 6, 7])
    fake_tensor = _FakeNpuTensor(device=fake_npu_env.device, _numel=1024, _element_size=2)
    with pytest.raises(RuntimeError, match="aclshmem_team_split_strided"):
        npu_symm.NPUUlyssesSymmetricMemory(4096, group=pg)
    with pytest.raises(RuntimeError, match="aclshmem_team_split_strided"):
        npu_symm._get_workspace((fake_tensor,), "sub", 4)
    assert fake_npu_env.all_reduce_calls == []
    assert fake_npu_env.alloc_calls == []


def _assert_failed_init_blocks_retries(
    fake_npu_env: _FakeNpuEnv,
    *,
    match: str,
    groups: tuple[_FakeProcessGroup, ...],
) -> None:
    all_reduce_before = len(fake_npu_env.all_reduce_calls)
    alloc_before = list(fake_npu_env.alloc_calls)
    rendezvous_before = list(fake_npu_env.rendezvous_calls)
    lib_calls_before = list(fake_npu_env.lib.calls)
    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    for pg in groups:
        with pytest.raises(DistributedExecutionError, match=match):
            npu_symm.NPUUlyssesSymmetricMemory(4096, group=pg)
        with pytest.raises(DistributedExecutionError, match=match):
            npu_symm._get_workspace((small_tensor,), pg.group_name, len(pg.ranks))
    with pytest.raises(DistributedExecutionError, match=match):
        npu_symm.NPUUlyssesSymmetricMemory(4096)
    with pytest.raises(DistributedExecutionError, match=match):
        npu_symm.clear_ulysses_symmetric_memory_workspace()
    assert len(fake_npu_env.all_reduce_calls) == all_reduce_before
    assert fake_npu_env.alloc_calls == alloc_before
    assert fake_npu_env.rendezvous_calls == rendezvous_before
    assert fake_npu_env.lib.calls == lib_calls_before


@pytest.mark.parametrize("entry_point", ["direct", "cached"])
def test_team_split_failure_after_rendezvous_is_fatal_and_blocks_retries(fake_npu_env, entry_point):
    pg1 = fake_npu_env.make_group("cfg1", [4, 5, 6, 7])
    pg2 = fake_npu_env.make_group("cfg2", [1, 3, 5, 7])
    fake_npu_env.set_lib(_FakeLibrary(split_rc=7))
    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))

    with pytest.raises(DistributedExecutionError, match="aclshmem_team_split_strided failed") as split_exc:
        if entry_point == "direct":
            npu_symm.NPUUlyssesSymmetricMemory(4096, group=pg1)
        else:
            npu_symm._get_workspace((small_tensor,), "cfg1", 4)
    assert not isinstance(split_exc.value, Exception)
    assert isinstance(split_exc.value.__cause__, RuntimeError)
    assert (fake_npu_env.device, "cfg1") not in npu_symm._WORKSPACES
    assert npu_symm._FAILED_INIT_KEY == (fake_npu_env.device, "cfg1")
    assert len(npu_symm._RETAINED_WORKSPACES) == 1
    assert npu_symm._RETAINED_WORKSPACES[0].allocation is not None
    assert npu_symm._RETAINED_WORKSPACES[0].handle is not None
    assert len(fake_npu_env.all_reduce_calls) == 1
    expected_alloc = 4096 if entry_point == "direct" else (64 << 20)
    assert fake_npu_env.alloc_calls == [expected_alloc]
    assert fake_npu_env.rendezvous_calls == ["cfg1"]

    fake_npu_env.set_lib(fake_npu_env.lib)
    _assert_failed_init_blocks_retries(fake_npu_env, match="cfg1", groups=(pg1, pg2))


def test_direct_all_reduce_failure_is_fatal_and_blocks_retries(fake_npu_env, monkeypatch):
    pg = fake_npu_env.make_group("sub", [4, 5, 6, 7])
    calls = 0

    def failing_all_reduce(_tensor, op=None, group=None):
        nonlocal calls
        calls += 1
        raise RuntimeError("world all_reduce failed")

    monkeypatch.setattr(npu_symm.dist, "all_reduce", failing_all_reduce)
    with pytest.raises(DistributedExecutionError, match="world all_reduce failed") as exc_info:
        npu_symm.NPUUlyssesSymmetricMemory(4096, group=pg)
    assert not isinstance(exc_info.value, Exception)
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert npu_symm._FAILED_INIT_KEY == (fake_npu_env.device, "sub")
    assert calls == 1
    assert fake_npu_env.alloc_calls == []

    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    with pytest.raises(DistributedExecutionError, match="sub"):
        npu_symm.NPUUlyssesSymmetricMemory(4096, group=pg)
    with pytest.raises(DistributedExecutionError, match="sub"):
        npu_symm._get_workspace((small_tensor,), "sub", 4)
    assert calls == 1
    assert fake_npu_env.alloc_calls == []


def test_capacity_tensor_base_exception_is_fatal_and_blocks_retries(fake_npu_env, monkeypatch):
    class _SentinelBaseError(BaseException):
        pass

    pg = fake_npu_env.make_group("sub", [4, 5, 6, 7])
    sentinel = _SentinelBaseError("capacity tensor interrupted")
    real_tensor = npu_symm.torch.tensor
    tensor_calls = 0

    def failing_tensor(data, *args, device=None, **kwargs):
        nonlocal tensor_calls
        tensor_calls += 1
        raise sentinel

    monkeypatch.setattr(npu_symm.torch, "tensor", failing_tensor)
    with pytest.raises(DistributedExecutionError, match="capacity tensor interrupted") as exc_info:
        npu_symm.NPUUlyssesSymmetricMemory(4096, group=pg)
    assert not isinstance(exc_info.value, Exception)
    assert exc_info.value.__cause__ is sentinel
    assert tensor_calls == 1
    assert npu_symm._FAILED_INIT_KEY == (fake_npu_env.device, "sub")
    assert len(npu_symm._RETAINED_WORKSPACES) == 1
    assert npu_symm._RETAINED_WORKSPACES[0]._unusable is True
    assert npu_symm._RETAINED_WORKSPACES[0].allocation is None
    assert fake_npu_env.all_reduce_calls == []
    assert fake_npu_env.alloc_calls == []
    assert fake_npu_env.rendezvous_calls == []
    assert fake_npu_env.lib.calls == []

    monkeypatch.setattr(npu_symm.torch, "tensor", real_tensor)
    _assert_failed_init_blocks_retries(fake_npu_env, match="sub", groups=(pg,))


@pytest.mark.parametrize("failure_point", ["current_stream", "npu_stream"])
def test_cold_cached_stream_setup_failure_is_fatal_and_blocks_retries(fake_npu_env, monkeypatch, failure_point):
    pg1 = fake_npu_env.make_group("cfg1", [4, 5, 6, 7])
    pg2 = fake_npu_env.make_group("cfg2", [1, 3, 5, 7])
    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    stream_err = RuntimeError(f"{failure_point} failed")
    real_current_stream = fake_npu_env.npu_ns.current_stream

    class _FailingStream:
        @property
        def npu_stream(self) -> int:
            raise stream_err

    if failure_point == "current_stream":

        def failing_current_stream(_dev):
            raise stream_err

        monkeypatch.setattr(fake_npu_env.npu_ns, "current_stream", failing_current_stream)
    else:
        monkeypatch.setattr(fake_npu_env.npu_ns, "current_stream", lambda _dev: _FailingStream())

    with pytest.raises(DistributedExecutionError, match=f"{failure_point} failed") as exc_info:
        npu_symm._get_workspace((small_tensor,), "cfg1", 4)
    assert not isinstance(exc_info.value, Exception)
    assert exc_info.value.__cause__ is stream_err
    assert (fake_npu_env.device, "cfg1") not in npu_symm._WORKSPACES
    assert npu_symm._FAILED_INIT_KEY == (fake_npu_env.device, "cfg1")
    assert len(npu_symm._RETAINED_WORKSPACES) == 1
    assert npu_symm._RETAINED_WORKSPACES[0]._unusable is True
    assert npu_symm._RETAINED_WORKSPACES[0].allocation is None
    assert fake_npu_env.all_reduce_calls == []
    assert fake_npu_env.alloc_calls == []
    assert fake_npu_env.rendezvous_calls == []
    assert fake_npu_env.lib.calls == []

    monkeypatch.setattr(fake_npu_env.npu_ns, "current_stream", real_current_stream)
    _assert_failed_init_blocks_retries(fake_npu_env, match="cfg1", groups=(pg1, pg2))


def test_warm_world_cache_hit_blocked_after_failed_subgroup_init_before_clear(fake_npu_env, monkeypatch):
    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    ws_cached = npu_symm._get_workspace((small_tensor,), "world", 8)
    assert ws_cached._unusable is False
    pg_sub = fake_npu_env.make_group("sub", [4, 5, 6, 7])
    cap_err = RuntimeError("subgroup capacity tensor failed")
    real_tensor = npu_symm.torch.tensor

    all_reduce_before = list(fake_npu_env.all_reduce_calls)
    alloc_before = list(fake_npu_env.alloc_calls)
    rendezvous_before = list(fake_npu_env.rendezvous_calls)
    lib_calls_before = list(fake_npu_env.lib.calls)
    sync_before = len(fake_npu_env.npu_ns.sync_calls)

    monkeypatch.setattr(npu_symm.torch, "tensor", lambda *_a, **_k: (_ for _ in ()).throw(cap_err))
    with pytest.raises(DistributedExecutionError, match="subgroup capacity tensor failed") as init_exc:
        npu_symm.NPUUlyssesSymmetricMemory(4096, group=pg_sub)
    assert init_exc.value.__cause__ is cap_err
    assert npu_symm._FAILED_INIT_KEY == (fake_npu_env.device, "sub")
    assert ws_cached._unusable is False

    monkeypatch.setattr(npu_symm.torch, "tensor", real_tensor)
    with pytest.raises(DistributedExecutionError, match="sub"):
        npu_symm._get_workspace((small_tensor,), "world", 8)
    assert fake_npu_env.all_reduce_calls == all_reduce_before
    assert fake_npu_env.alloc_calls == alloc_before
    assert fake_npu_env.rendezvous_calls == rendezvous_before
    assert fake_npu_env.lib.calls == lib_calls_before
    assert len(fake_npu_env.npu_ns.sync_calls) == sync_before


def test_failed_subgroup_init_blocks_existing_live_handle_cleanup_and_reuse(fake_npu_env, monkeypatch):
    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    ws_world = npu_symm.NPUUlyssesSymmetricMemory(4096)
    ws_other = npu_symm.NPUUlyssesSymmetricMemory(4096)
    ws_cached = npu_symm._get_workspace((small_tensor,), "world", 8)
    pg_sub = fake_npu_env.make_group("sub", [4, 5, 6, 7])
    cap_err = RuntimeError("subgroup capacity tensor failed")
    real_tensor = npu_symm.torch.tensor

    lib_calls_before = list(fake_npu_env.lib.calls)
    sync_before = len(fake_npu_env.npu_ns.sync_calls)
    alloc_before = list(fake_npu_env.alloc_calls)
    all_reduce_before = list(fake_npu_env.all_reduce_calls)
    rendezvous_before = list(fake_npu_env.rendezvous_calls)

    def failing_tensor(data, *args, device=None, **kwargs):
        raise cap_err

    monkeypatch.setattr(npu_symm.torch, "tensor", failing_tensor)
    with pytest.raises(DistributedExecutionError, match="subgroup capacity tensor failed") as exc_info:
        try:
            npu_symm.NPUUlyssesSymmetricMemory(4096, group=pg_sub)
        finally:
            ws_world.close()
            npu_symm.clear_ulysses_symmetric_memory_workspace()

    assert not isinstance(exc_info.value, Exception)
    assert exc_info.value.__cause__ is cap_err
    assert npu_symm._FAILED_INIT_KEY == (fake_npu_env.device, "sub")
    assert ws_world._unusable is True
    assert ws_world._closed is False
    assert ws_world.allocation is not None
    assert ws_world.handle is not None
    assert ws_world in npu_symm._RETAINED_WORKSPACES
    assert ws_cached._unusable is True
    assert ws_cached._closed is False
    assert ws_cached.allocation is not None
    assert ws_cached in npu_symm._RETAINED_WORKSPACES
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "world")] is ws_cached
    assert fake_npu_env.lib.calls == lib_calls_before
    assert len(fake_npu_env.npu_ns.sync_calls) == sync_before
    assert fake_npu_env.alloc_calls == alloc_before
    assert fake_npu_env.all_reduce_calls == all_reduce_before
    assert fake_npu_env.rendezvous_calls == rendezvous_before

    monkeypatch.setattr(npu_symm.torch, "tensor", real_tensor)
    with pytest.raises(DistributedExecutionError, match="sub"):
        ws_world.close()
    with pytest.raises(DistributedExecutionError, match="sub"):
        ws_world(small_tensor)
    with pytest.raises(DistributedExecutionError, match="sub"):
        ws_world.qkv(small_tensor, small_tensor, small_tensor)
    with pytest.raises(DistributedExecutionError, match="sub"):
        ws_world._check_stream()
    with pytest.raises(DistributedExecutionError, match="sub"):
        ws_other(small_tensor)
    assert ws_other._unusable is True
    assert ws_other._closed is False
    assert ws_other.allocation is not None
    assert ws_other in npu_symm._RETAINED_WORKSPACES
    with pytest.raises(DistributedExecutionError, match="sub"):
        ws_other.close()
    with pytest.raises(DistributedExecutionError, match="sub"):
        npu_symm.clear_ulysses_symmetric_memory_workspace()
    assert fake_npu_env.lib.calls == lib_calls_before
    assert len(fake_npu_env.npu_ns.sync_calls) == sync_before
    assert fake_npu_env.alloc_calls == alloc_before
    assert fake_npu_env.all_reduce_calls == all_reduce_before
    assert fake_npu_env.rendezvous_calls == rendezvous_before


def test_non_init_exchange_fatal_error_preserves_identity_and_skips_cleanup_barriers(fake_npu_env, monkeypatch):
    fake_npu_env.make_group("cfg1", [4, 5, 6, 7])
    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    ws_world = npu_symm.NPUUlyssesSymmetricMemory(32768)
    ws_other = npu_symm.NPUUlyssesSymmetricMemory(32768)
    ws_cached = npu_symm._get_workspace((small_tensor,), "cfg1", 4)

    orig_cause = RuntimeError("non-init exchange failed")
    original = DistributedExecutionError("pre-created exchange failure")
    original.__cause__ = orig_cause

    def raising_plan(self, tensors, outputs, reverse, interleaved):
        raise original

    monkeypatch.setattr(npu_symm.NPUUlyssesSymmetricMemory, "_make_plan", raising_plan)
    lib_calls_before = list(fake_npu_env.lib.calls)
    sync_before = len(fake_npu_env.npu_ns.sync_calls)
    alloc_before = list(fake_npu_env.alloc_calls)
    all_reduce_before = list(fake_npu_env.all_reduce_calls)

    with pytest.raises(DistributedExecutionError) as exc_info:
        try:
            ws_world(small_tensor)
        finally:
            ws_world.close()
            ws_other.close()
            npu_symm.clear_ulysses_symmetric_memory_workspace()

    assert exc_info.value is original
    assert exc_info.value.__cause__ is orig_cause
    assert npu_symm._FAILED_INIT_KEY is None
    for ws in (ws_world, ws_other, ws_cached):
        assert ws._unusable is True
        assert ws._closed is False
        assert ws.allocation is not None
        assert ws in npu_symm._RETAINED_WORKSPACES
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "cfg1")] is ws_cached
    assert fake_npu_env.lib.calls == lib_calls_before
    assert len(fake_npu_env.npu_ns.sync_calls) == sync_before
    assert fake_npu_env.alloc_calls == alloc_before
    assert fake_npu_env.all_reduce_calls == all_reduce_before


def test_team_barrier_error_propagates(fake_npu_env):
    pg = fake_npu_env.make_group("sub", [4, 5, 6, 7])
    fake_npu_env.set_lib(_FakeLibrary(barrier_rc=9))
    ws = npu_symm.NPUUlyssesSymmetricMemory(4096, group=pg)
    with pytest.raises(RuntimeError, match="aclshmemx_barrier_on_stream failed"):
        ws._fence()


def test_direct_local_preflight_errors_remain_recoverable(fake_npu_env):
    bad_pg = fake_npu_env.make_group("bad", [0, 1, 5, 7])
    good_pg = fake_npu_env.make_group("sub", [4, 5, 6, 7])

    with pytest.raises(ValueError, match="capacity_bytes must be positive"):
        npu_symm.NPUUlyssesSymmetricMemory(0, group=good_pg)
    with pytest.raises(ValueError, match="constant-stride"):
        npu_symm.NPUUlyssesSymmetricMemory(4096, group=bad_pg)
    fake_npu_env.npu_c.capturing = True
    with pytest.raises(RuntimeError, match="graph capture is unsupported"):
        npu_symm.NPUUlyssesSymmetricMemory(4096, group=good_pg)
    fake_npu_env.npu_c.capturing = False

    assert npu_symm._FAILED_INIT_KEY is None
    assert fake_npu_env.all_reduce_calls == []
    assert fake_npu_env.alloc_calls == []

    ws = npu_symm.NPUUlyssesSymmetricMemory(4096, group=good_pg)
    assert ws.capacity_bytes == 4096
    assert len(fake_npu_env.all_reduce_calls) == 1
    assert fake_npu_env.alloc_calls == [4096]
    ws.close()

    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    cached = npu_symm._get_workspace((small_tensor,), "sub", 4)
    assert cached.capacity_bytes == 64 << 20
    npu_symm.clear_ulysses_symmetric_memory_workspace()


def test_workspace_cache_isolates_multiple_subgroups_and_replaces_reused_name(fake_npu_env):
    fake_npu_env.make_group("contig", [4, 5, 6, 7])
    fake_npu_env.make_group("strided", [1, 3, 5, 7])
    fake_npu_tensor = _FakeNpuTensor(device=fake_npu_env.device, _numel=1024, _element_size=2)

    ws_c = npu_symm._get_workspace((fake_npu_tensor,), "contig", 4)
    ws_s = npu_symm._get_workspace((fake_npu_tensor,), "strided", 4)
    assert ws_c is not ws_s
    assert len(npu_symm._WORKSPACES) == 2
    assert npu_symm._get_workspace((fake_npu_tensor,), "contig", 4) is ws_c

    fake_npu_env.make_group("contig", [3, 5])
    ws_c2 = npu_symm._get_workspace((fake_npu_tensor,), "contig", 2)
    assert ws_c2 is not ws_c
    assert ws_c._closed is True
    assert ws_c2.group_ranks == (3, 5)

    npu_symm.clear_ulysses_symmetric_memory_workspace()
    assert len(npu_symm._WORKSPACES) == 0
    assert ws_s._closed is True
    assert ws_c2._closed is True


def test_subgroup_initial_capacity_uses_world_all_reduce_and_preflights_once(fake_npu_env, monkeypatch):
    fake_npu_env.make_group("cfg1", [4, 5, 6, 7])
    fake_npu_env.set_peer_capacity(128 << 20)
    preflight_count = 0
    real_preflight = npu_symm._preflight_workspace

    def counting_preflight(group):
        nonlocal preflight_count
        preflight_count += 1
        return real_preflight(group)

    monkeypatch.setattr(npu_symm, "_preflight_workspace", counting_preflight)
    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, _numel=1024, _element_size=2)

    ws_init = npu_symm._get_workspace((small_tensor,), "cfg1", 4)
    assert preflight_count == 1
    assert ws_init.capacity_bytes == 128 << 20
    assert fake_npu_env.alloc_calls == [128 << 20]
    assert len(fake_npu_env.all_reduce_calls) == 1
    cap, op, group = fake_npu_env.all_reduce_calls[0]
    assert cap == 64 << 20
    assert op == npu_symm.dist.ReduceOp.MAX
    assert group is None or group is fake_npu_env.world_group


def test_subgroup_post_init_overflow_uses_local_hccl_without_world_collective(fake_npu_env, monkeypatch):
    pg = fake_npu_env.make_group("cfg1", [4, 5, 6, 7])
    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64), _numel=1024, _element_size=2)
    ws_init = npu_symm._get_workspace((small_tensor,), "cfg1", 4)
    fake_npu_env.all_reduce_calls.clear()
    fake_npu_env.alloc_calls.clear()

    fallback_calls: list[tuple[object, int, int, object]] = []

    def fake_all_to_all_4d(tensor, scatter_idx=2, gather_idx=1, group=None, **_kwargs):
        fallback_calls.append((tensor, scatter_idx, gather_idx, group))
        return tensor

    monkeypatch.setattr(dist_comm, "all_to_all_4D", fake_all_to_all_4d)
    large_q = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 4096, 24, 128))
    large_k = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 4096, 24, 128))
    large_v = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 4096, 24, 128))

    out_q, out_k, out_v = npu_symm.ulysses_qkv_fwd_group(large_q, large_k, large_v, "cfg1", 4)
    assert (out_q, out_k, out_v) == (large_q, large_k, large_v)
    assert fake_npu_env.all_reduce_calls == []
    assert fake_npu_env.alloc_calls == []
    assert ws_init._closed is False
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "cfg1")] is ws_init
    assert len(fallback_calls) == 3
    assert fallback_calls[0][0] is large_q and fallback_calls[0][1:] == (2, 1, pg)
    assert fallback_calls[1][0] is large_k and fallback_calls[1][1:] == (2, 1, pg)
    assert fallback_calls[2][0] is large_v and fallback_calls[2][1:] == (2, 1, pg)

    fallback_calls.clear()
    large_o = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 36864, 8, 128))
    assert npu_symm.ulysses_o_rev(large_o, "cfg1", 4) is large_o
    assert fallback_calls == [(large_o, 1, 2, pg)]
    assert fake_npu_env.all_reduce_calls == []
    assert fake_npu_env.alloc_calls == []


def test_subgroup_overflow_enforces_shared_dtype_and_batch_seq_without_hccl(fake_npu_env, monkeypatch):
    fake_npu_env.make_group("cfg1", [4, 5, 6, 7])
    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    npu_symm._get_workspace((small_tensor,), "cfg1", 4)

    hccl_calls: list[object] = []

    def fake_all_to_all_4d(tensor, **_kwargs):
        hccl_calls.append(tensor)
        return tensor

    monkeypatch.setattr(dist_comm, "all_to_all_4D", fake_all_to_all_4d)

    large_q = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 4096, 24, 128), dtype=torch.bfloat16)
    large_k_fp16 = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 4096, 24, 128), dtype=torch.float16)
    large_v = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 4096, 24, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Q/K/V must share dtype"):
        npu_symm.ulysses_qkv_fwd_group(large_q, large_k_fp16, large_v, "cfg1", 4)
    assert hccl_calls == []

    large_k_short = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 4095, 24, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="Q/K/V must share batch/sequence dimensions"):
        npu_symm.ulysses_qkv_fwd_group(large_q, large_k_short, large_v, "cfg1", 4)
    assert hccl_calls == []


def test_subgroup_overflow_mid_sequence_hccl_failure_is_fatal_and_blocks_retry(fake_npu_env, monkeypatch):
    fake_npu_env.make_group("cfg1", [4, 5, 6, 7])
    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    ws = npu_symm._get_workspace((small_tensor,), "cfg1", 4)

    attempted: list[object] = []

    def fail_on_second_call(tensor, **_kwargs):
        attempted.append(tensor)
        if len(attempted) == 2:
            raise RuntimeError("K output allocation failed")
        return tensor

    monkeypatch.setattr(dist_comm, "all_to_all_4D", fail_on_second_call)
    large_q = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 4096, 24, 128))
    large_k = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 4096, 24, 128))
    large_v = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 4096, 24, 128))

    with pytest.raises(DistributedExecutionError, match="K output allocation failed") as fatal_exc:
        npu_symm.ulysses_qkv_fwd_group(large_q, large_k, large_v, "cfg1", 4)
    assert not isinstance(fatal_exc.value, Exception)
    assert isinstance(fatal_exc.value.__cause__, RuntimeError)
    assert len(attempted) == 2
    assert attempted[0] is large_q
    assert attempted[1] is large_k
    assert ws._unusable is True
    assert ws._closed is False
    assert ws.allocation is not None
    assert ws in npu_symm._RETAINED_WORKSPACES
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "cfg1")] is ws

    with pytest.raises(DistributedExecutionError, match="retaining storage"):
        npu_symm.ulysses_qkv_fwd_group(large_q, large_k, large_v, "cfg1", 4)
    with pytest.raises(DistributedExecutionError, match="retaining storage"):
        npu_symm.ulysses_qkv_fwd_group(small_tensor, small_tensor, small_tensor, "cfg1", 4)
    with pytest.raises(DistributedExecutionError, match="retaining storage"):
        npu_symm.clear_ulysses_symmetric_memory_workspace()
    assert len(attempted) == 2


def test_cold_device_mismatch_rejected_before_collective_or_cache_and_retry_succeeds(fake_npu_env):
    fake_npu_env.make_group("sub", [4, 5, 6, 7])
    fake_npu_env.npu_c.device_index = 4
    tensor_on_5 = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))

    with pytest.raises(ValueError, match="current NPU device"):
        npu_symm._get_workspace((tensor_on_5,), "sub", 4)
    assert fake_npu_env.all_reduce_calls == []
    assert fake_npu_env.alloc_calls == []
    assert npu_symm._WORKSPACES == {}

    fake_npu_env.npu_c.device_index = 5
    ws = npu_symm._get_workspace((tensor_on_5,), "sub", 4)
    assert ws.device == fake_npu_env.device
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "sub")] is ws


def test_world_workspace_still_grows_dynamically(fake_npu_env):
    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, _numel=1024, _element_size=2)
    ws_init = npu_symm._get_workspace((small_tensor,), "world", 8)
    assert ws_init.capacity_bytes == 64 << 20

    large_tensor = _FakeNpuTensor(device=fake_npu_env.device, _numel=70 << 20, _element_size=2)
    ws_grown = npu_symm._get_workspace((large_tensor,), "world", 8)
    assert ws_grown is not ws_init
    assert ws_init._closed is True
    assert ws_grown.capacity_bytes == 192 << 20
    assert fake_npu_env.all_reduce_calls == []
    assert fake_npu_env.alloc_calls == [64 << 20, 192 << 20]


def test_clear_and_growth_retain_storage_and_prevent_reuse_on_drain_failure(fake_npu_env):
    fake_npu_env.make_group("contig", [4, 5, 6, 7])
    fake_npu_env.make_group("strided", [1, 3, 5, 7])
    small_tensor = _FakeNpuTensor(device=fake_npu_env.device, _numel=1024, _element_size=2)
    ws_c = npu_symm._get_workspace((small_tensor,), "contig", 4)
    ws_s = npu_symm._get_workspace((small_tensor,), "strided", 4)

    fake_npu_env.npu_c.stream_key = 999
    with pytest.raises(RuntimeError, match="single NPU stream"):
        npu_symm.clear_ulysses_symmetric_memory_workspace()
    assert len(npu_symm._WORKSPACES) == 2
    assert ws_c._closed is False
    assert ws_s._closed is False

    fake_npu_env.npu_c.stream_key = 777
    npu_symm.clear_ulysses_symmetric_memory_workspace()
    assert len(npu_symm._WORKSPACES) == 0
    assert ws_c._closed is True
    assert ws_s._closed is True

    ws_world = npu_symm._get_workspace((small_tensor,), "world", 8)
    fake_npu_env.npu_c.stream_key = 999
    large_tensor = _FakeNpuTensor(device=fake_npu_env.device, _numel=70 << 20, _element_size=2)
    with pytest.raises(RuntimeError, match="single NPU stream"):
        npu_symm._get_workspace((large_tensor,), "world", 8)
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "world")] is ws_world
    assert ws_world._closed is False

    fake_npu_env.npu_c.stream_key = 777
    npu_symm.clear_ulysses_symmetric_memory_workspace()
    assert ws_world._closed is True

    failing_lib = _FakeLibrary(barrier_rc=0)
    fake_npu_env.set_lib(failing_lib)
    ws_fail = npu_symm._get_workspace((small_tensor,), "contig", 4)
    ws_fail._fence()
    failing_lib._barrier_rc = 9
    sync_before_barrier_fail = len(fake_npu_env.npu_ns.sync_calls)
    with pytest.raises(DistributedExecutionError, match="aclshmemx_barrier_on_stream failed") as barrier_exc:
        npu_symm.clear_ulysses_symmetric_memory_workspace()
    assert not isinstance(barrier_exc.value, Exception)
    assert isinstance(barrier_exc.value.__cause__, RuntimeError)
    assert ws_fail._closed is False
    assert ws_fail._unusable is True
    assert ws_fail.allocation is not None
    assert ws_fail.handle is not None
    assert ws_fail.peer_ptrs is not None
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "contig")] is ws_fail
    assert ws_fail in npu_symm._RETAINED_WORKSPACES
    assert len(fake_npu_env.npu_ns.sync_calls) == sync_before_barrier_fail
    with pytest.raises(DistributedExecutionError, match="retaining storage"):
        ws_fail._check_stream()
    with pytest.raises(DistributedExecutionError, match="retaining storage"):
        npu_symm.ulysses_qkv_fwd_group(small_tensor, small_tensor, small_tensor, "contig", 4)
    barrier_calls = [call for call in failing_lib.calls if call[0] == "barrier_team"]
    with pytest.raises(DistributedExecutionError, match="retaining storage"):
        npu_symm.clear_ulysses_symmetric_memory_workspace()
    assert [call for call in failing_lib.calls if call[0] == "barrier_team"] == barrier_calls
    assert ws_fail.allocation is not None
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "contig")] is ws_fail

    npu_symm._WORKSPACES.clear()
    sync_lib = _FakeLibrary(barrier_rc=0)
    fake_npu_env.set_lib(sync_lib)
    ws_sync = npu_symm._get_workspace((small_tensor,), "strided", 4)
    ws_sync._fence()
    fake_npu_env.npu_ns.sync_error = RuntimeError("npu sync failed")
    with pytest.raises(DistributedExecutionError, match="npu sync failed") as sync_exc:
        npu_symm.clear_ulysses_symmetric_memory_workspace()
    assert not isinstance(sync_exc.value, Exception)
    assert isinstance(sync_exc.value.__cause__, RuntimeError)
    assert ws_sync._closed is False
    assert ws_sync._unusable is True
    assert ws_sync.allocation is not None
    assert ws_sync.handle is not None
    assert ws_sync.peer_ptrs is not None
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "strided")] is ws_sync
    assert ws_sync in npu_symm._RETAINED_WORKSPACES
    sync_barriers = [call for call in sync_lib.calls if call[0] == "barrier_team"]
    sync_count = len(fake_npu_env.npu_ns.sync_calls)
    fake_npu_env.npu_ns.sync_error = None
    with pytest.raises(DistributedExecutionError, match="retaining storage"):
        ws_sync._check_stream()
    with pytest.raises(DistributedExecutionError, match="retaining storage"):
        npu_symm.clear_ulysses_symmetric_memory_workspace()
    assert [call for call in sync_lib.calls if call[0] == "barrier_team"] == sync_barriers
    assert len(fake_npu_env.npu_ns.sync_calls) == sync_count
    assert ws_sync.allocation is not None
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "strided")] is ws_sync


def test_exchange_reuse_barrier_failure_is_fatal_and_prevents_reuse_or_replay(fake_npu_env, monkeypatch):
    fake_npu_env.make_group("cfg1", [4, 5, 6, 7])
    exchange_lib = _FakeLibrary(barrier_rcs=[0, 9])
    fake_npu_env.set_lib(exchange_lib)
    q = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    k = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    v = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    ws = npu_symm._get_workspace((q, k, v), "cfg1", 4)

    bad_k = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64), dtype=torch.float16)
    with pytest.raises(ValueError, match="Q/K/V must share dtype") as local_exc:
        npu_symm.ulysses_qkv_fwd_group(q, bad_k, v, "cfg1", 4)
    assert isinstance(local_exc.value, Exception)
    assert ws._unusable is False

    copy_calls: list[object] = []
    launch_calls: list[tuple[object, ...]] = []

    class _FakeStaging:
        def copy_(self, source) -> None:
            copy_calls.append(source)

    def fake_launch(*args, **_kwargs) -> None:
        launch_calls.append(args)

    def fake_make_plan(self, tensors, outputs, reverse, interleaved):
        return npu_symm._ExchangePlan(
            dtype=tensors[0].dtype,
            shapes=tuple(tuple(t.shape) for t in tensors),
            output_shapes=tuple(tuple(o.shape) for o in outputs),
            staging_packed=None,
            staging=tuple(_FakeStaging() for _ in tensors),
            launch=fake_launch,
            constants=(),
        )

    monkeypatch.setattr(npu_symm.NPUUlyssesSymmetricMemory, "_make_plan", fake_make_plan)

    with pytest.raises(DistributedExecutionError, match="aclshmemx_barrier_on_stream failed") as fatal_exc:
        npu_symm.ulysses_qkv_fwd_group(q, k, v, "cfg1", 4)
    assert not isinstance(fatal_exc.value, Exception)
    assert isinstance(fatal_exc.value.__cause__, RuntimeError)
    assert len(copy_calls) == 3
    assert len(launch_calls) == 1
    barriers_after_failure = [call for call in exchange_lib.calls if call[0] == "barrier_team"]
    assert len(barriers_after_failure) == 2
    assert ws._unusable is True
    assert ws._closed is False
    assert ws.allocation is not None
    assert ws.handle is not None
    assert ws.peer_ptrs is not None
    assert ws in npu_symm._RETAINED_WORKSPACES
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "cfg1")] is ws

    with pytest.raises(DistributedExecutionError, match="retaining storage"):
        npu_symm.ulysses_qkv_fwd_group(q, k, v, "cfg1", 4)
    assert len(copy_calls) == 3
    assert len(launch_calls) == 1
    assert [call for call in exchange_lib.calls if call[0] == "barrier_team"] == barriers_after_failure

    sync_before = len(fake_npu_env.npu_ns.sync_calls)
    with pytest.raises(DistributedExecutionError, match="retaining storage"):
        npu_symm.clear_ulysses_symmetric_memory_workspace()
    assert [call for call in exchange_lib.calls if call[0] == "barrier_team"] == barriers_after_failure
    assert len(fake_npu_env.npu_ns.sync_calls) == sync_before
    assert ws.allocation is not None
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "cfg1")] is ws


def test_exchange_pre_fence_staging_failure_is_fatal_and_blocks_retry(fake_npu_env, monkeypatch):
    fake_npu_env.make_group("cfg1", [4, 5, 6, 7])
    fake_npu_env.make_group("cfg2", [1, 3, 5, 7])
    exchange_lib = _FakeLibrary()
    fake_npu_env.set_lib(exchange_lib)
    q = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    k = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    v = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 16, 8, 64))
    ws = npu_symm._get_workspace((q, k, v), "cfg1", 4)

    zero_q = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 0, 8, 64))
    zero_out = npu_symm.ulysses_qkv_fwd_group(zero_q, zero_q, zero_q, "cfg1", 4)
    assert all(out.shape == (1, 0, 2, 64) for out in zero_out)
    assert ws._unusable is False

    copy_calls: list[object] = []
    launch_calls: list[tuple[object, ...]] = []

    class _FailingStaging:
        def copy_(self, source) -> None:
            copy_calls.append(source)
            if len(copy_calls) == 2:
                raise RuntimeError("staging copy failed on K")

    def fake_launch(*args, **_kwargs) -> None:
        launch_calls.append(args)

    def fake_make_plan(self, tensors, outputs, reverse, interleaved):
        return npu_symm._ExchangePlan(
            dtype=tensors[0].dtype,
            shapes=tuple(tuple(t.shape) for t in tensors),
            output_shapes=tuple(tuple(o.shape) for o in outputs),
            staging_packed=None,
            staging=tuple(_FailingStaging() for _ in tensors),
            launch=fake_launch,
            constants=(),
        )

    monkeypatch.setattr(npu_symm.NPUUlyssesSymmetricMemory, "_make_plan", fake_make_plan)

    with pytest.raises(DistributedExecutionError, match="staging copy failed on K") as fatal_exc:
        npu_symm.ulysses_qkv_fwd_group(q, k, v, "cfg1", 4)
    assert not isinstance(fatal_exc.value, Exception)
    assert isinstance(fatal_exc.value.__cause__, RuntimeError)
    assert len(copy_calls) == 2
    assert copy_calls[0] is q
    assert copy_calls[1] is k
    assert launch_calls == []
    assert [call for call in exchange_lib.calls if call[0] == "barrier_team"] == []
    assert ws._unusable is True
    assert ws._closed is False
    assert ws.allocation is not None
    assert ws in npu_symm._RETAINED_WORKSPACES
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "cfg1")] is ws

    all_reduce_before = len(fake_npu_env.all_reduce_calls)
    alloc_before = len(fake_npu_env.alloc_calls)
    with pytest.raises(DistributedExecutionError, match="retaining storage"):
        npu_symm.ulysses_qkv_fwd_group(q, k, v, "cfg1", 4)
    with pytest.raises(DistributedExecutionError, match="retaining storage"):
        npu_symm._get_workspace((q, k, v), "cfg2", 4)
    with pytest.raises(DistributedExecutionError, match="retaining storage"):
        npu_symm.clear_ulysses_symmetric_memory_workspace()
    assert len(copy_calls) == 2
    assert launch_calls == []
    assert len(fake_npu_env.all_reduce_calls) == all_reduce_before
    assert len(fake_npu_env.alloc_calls) == alloc_before
    assert [call for call in exchange_lib.calls if call[0] == "barrier_team"] == []


def test_equal_shape_qkv_uses_interleaved_staging_independent_of_local_strides(fake_npu_env, monkeypatch):
    fake_npu_env.make_group("cfg1", [4, 5, 6, 7])
    q = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 2, 8, 64))
    k = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 2, 8, 64))
    v = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 2, 8, 64))
    gqa_k = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 2, 4, 64))
    gqa_v = _FakeNpuTensor(device=fake_npu_env.device, shape=(1, 2, 4, 64))
    npu_symm._get_workspace((q, k, v), "cfg1", 4)

    plan_flags: list[bool] = []
    packed_copies = 0
    view_copies = 0

    class _CountingBuffer:
        def __init__(self, *, is_packed: bool) -> None:
            self._is_packed = is_packed

        def copy_(self, _source) -> None:
            nonlocal packed_copies, view_copies
            if self._is_packed:
                packed_copies += 1
            else:
                view_copies += 1

    def fake_make_plan(self, tensors, outputs, reverse, interleaved):
        plan_flags.append(interleaved)
        return npu_symm._ExchangePlan(
            dtype=tensors[0].dtype,
            shapes=tuple(tuple(t.shape) for t in tensors),
            output_shapes=tuple(tuple(o.shape) for o in outputs),
            staging_packed=_CountingBuffer(is_packed=True) if interleaved else None,
            staging=tuple(_CountingBuffer(is_packed=False) for _ in tensors),
            launch=lambda *_a, **_k: None,
            constants=(),
        )

    monkeypatch.setattr(npu_symm.NPUUlyssesSymmetricMemory, "_make_plan", fake_make_plan)

    npu_symm.ulysses_qkv_fwd_group(q, k, v, "cfg1", 4)
    assert plan_flags == [True]
    assert packed_copies == 0 and view_copies == 3

    real_packed_input = npu_symm.NPUUlyssesSymmetricMemory._packed_input
    monkeypatch.setattr(npu_symm.NPUUlyssesSymmetricMemory, "_packed_input", staticmethod(lambda _t: object()))
    npu_symm.ulysses_qkv_fwd_group(q, k, v, "cfg1", 4)
    assert plan_flags == [True]
    assert packed_copies == 1 and view_copies == 3

    npu_symm.ulysses_qkv_fwd_group(q, gqa_k, gqa_v, "cfg1", 4)
    assert plan_flags == [True, False]
    assert packed_copies == 1 and view_copies == 6

    raw_qkv = torch.arange(1 * 2 * 3 * 8 * 64, dtype=torch.bfloat16).view(1, 2, 3, 8, 64)
    packed_views = raw_qkv.unbind(2)
    contig_views = tuple(t.contiguous() for t in packed_views)
    required = sum(t.numel() * t.element_size() for t in packed_views)

    buf_packed = torch.empty(required, dtype=torch.uint8)
    packed_target = buf_packed.view(torch.bfloat16).view(1, 2, 3, 8, 64)
    packed_src = real_packed_input(packed_views)
    assert packed_src is not None
    packed_target.copy_(packed_src)

    buf_contig = torch.empty(required, dtype=torch.uint8)
    contig_targets = buf_contig.view(torch.bfloat16).view(1, 2, 3, 8, 64).unbind(2)
    for target, source in zip(contig_targets, contig_views):
        target.copy_(source)

    assert torch.equal(buf_packed, buf_contig)


@pytest.mark.parametrize(
    "attr, match",
    [
        ("_PP", "pipeline_parallel_size = 1"),
        ("_DP", "data_parallel_size = 1"),
    ],
)
def test_get_workspace_rejects_pp_and_dp_before_world_all_reduce(fake_npu_env, monkeypatch, attr, match):
    fake_npu_env.make_group("sub", [4, 5, 6, 7])
    fake_npu_tensor = _FakeNpuTensor(device=fake_npu_env.device, _numel=1024, _element_size=2)
    monkeypatch.setattr(parallel_state, attr, _FakeCoordinator(world_size=2))

    with pytest.raises(ValueError, match=match):
        npu_symm._get_workspace((fake_npu_tensor,), "sub", 4)
    assert fake_npu_env.all_reduce_calls == []
    assert fake_npu_env.alloc_calls == []


def test_get_workspace_rejects_capture_and_non_npushmem_before_world_all_reduce(fake_npu_env):
    fake_npu_env.make_group("sub", [4, 5, 6, 7])
    fake_npu_tensor = _FakeNpuTensor(device=fake_npu_env.device, _numel=1024, _element_size=2)

    fake_npu_env.npu_c.capturing = True
    with pytest.raises(RuntimeError, match="graph capture is unsupported"):
        npu_symm._get_workspace((fake_npu_tensor,), "sub", 4)
    assert fake_npu_env.all_reduce_calls == []
    assert fake_npu_env.alloc_calls == []
    fake_npu_env.npu_c.capturing = False

    fake_npu_env.set_backend("NCCL")
    with pytest.raises(RuntimeError, match="NPUSHMEM"):
        npu_symm._get_workspace((fake_npu_tensor,), "sub", 4)
    assert fake_npu_env.all_reduce_calls == []
    assert fake_npu_env.alloc_calls == []


def test_get_workspace_rejects_irregular_subgroup_before_collective_or_eviction(fake_npu_env):
    fake_npu_env.make_group("sub", [4, 5, 6, 7])
    fake_npu_tensor = _FakeNpuTensor(device=fake_npu_env.device, _numel=1024, _element_size=2)
    existing = npu_symm._get_workspace((fake_npu_tensor,), "sub", 4)
    fake_npu_env.all_reduce_calls.clear()
    fake_npu_env.alloc_calls.clear()

    fake_npu_env.make_group("sub", [0, 1, 5, 7])
    with pytest.raises(ValueError, match="constant-stride"):
        npu_symm._get_workspace((fake_npu_tensor,), "sub", 4)
    assert fake_npu_env.all_reduce_calls == []
    assert fake_npu_env.alloc_calls == []
    assert existing._closed is False
    assert npu_symm._WORKSPACES[(fake_npu_env.device, "sub")] is existing

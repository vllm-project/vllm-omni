# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import contextlib
import inspect
import os
from multiprocessing.process import BaseProcess

import pytest
from vllm.config import ParallelConfig, VllmConfig
from vllm.utils import numa_utils
from vllm.v1.engine.core import EngineCoreProc
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.executor.uniproc_executor import UniProcExecutor

from vllm_omni.engine import stage_engine_core_proc_manager as module

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class CustomUniProcExecutor(UniProcExecutor):
    """An executor extension that retains in-process worker execution."""


@pytest.fixture
def spawn_boundary(mocker, monkeypatch):
    """Keep NUMA argument selection real; intercept only process execution."""
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    monkeypatch.delenv(numa_utils._NUMACTL_ARGS_ENV, raising=False)
    monkeypatch.delenv(numa_utils._NUMACTL_PYTHON_EXECUTABLE_ENV, raising=False)
    mocker.patch.object(numa_utils, "_get_numactl_executable", return_value=("/bin/true", "test executable"))
    mocker.patch.object(numa_utils, "_resolve_numactl_args", side_effect=lambda args: args)
    observed = []

    def make_process(**kwargs):
        process = mocker.Mock(spec=BaseProcess)
        process.exitcode = None
        process.start.side_effect = lambda: observed.append(
            {
                "stage": kwargs["kwargs"]["omni_stage_id"],
                "rank": kwargs["kwargs"]["local_dp_rank"],
                "binding": os.environ.get(numa_utils._NUMACTL_ARGS_ENV),
            }
        )
        return process

    context = mocker.Mock()
    context.Process.side_effect = make_process
    mocker.patch.object(module, "get_mp_context", return_value=context)
    return observed


def start_manager(executor_class, *, stage_id, cpus, numa_bind=True, dp_size=1, tp_size=1, log_stats=False):
    # No model is constructed: the manager consumes only these config fields.
    config = VllmConfig.__new__(VllmConfig)
    config.parallel_config = ParallelConfig(
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=1,
        distributed_executor_backend="mp" if executor_class is MultiprocExecutor else "uni",
        data_parallel_size=dp_size,
        numa_bind=numa_bind,
        numa_bind_nodes=[0] * max(dp_size, 2) if numa_bind else None,
        numa_bind_cpus=cpus if numa_bind else None,
    )
    config.shutdown_timeout = 5.0
    manager = module.StageEngineCoreProcManager(
        local_engine_count=dp_size,
        start_index=0,
        local_start_index=0,
        vllm_config=config,
        local_client=True,
        handshake_address="ipc:///unused-test-handshake",
        executor_class=executor_class,
        log_stats=log_stats,
        omni_stage_id=stage_id,
    )
    # Fake processes need no finalizer; all patches are fixture-scoped.
    manager._finalizer.detach()
    return manager


@pytest.mark.parametrize("log_stats", [False, True])
def test_child_kwargs_match_the_upstream_engine_core_constructor(spawn_boundary, log_stats):
    manager = start_manager(UniProcExecutor, stage_id=0, cpus=None, numa_bind=False, log_stats=log_stats)
    child_kwargs = dict(module.get_mp_context.return_value.Process.call_args.kwargs["kwargs"])
    assert child_kwargs["collect_stats"] is log_stats
    assert "log_stats" not in child_kwargs

    # run_stage_core consumes these itself and forwards the rest, plus
    # engine_index, to EngineCoreProc.__init__.
    for consumed in ("dp_rank", "local_dp_rank"):
        child_kwargs.pop(consumed)
    engine_kwargs = {key: value for key, value in child_kwargs.items() if not key.startswith("omni_")}
    inspect.signature(EngineCoreProc.__init__).bind(object(), engine_index=0, **engine_kwargs)

    # State the bypassed upstream __init__ would have set.
    assert manager._coord_store is None
    assert manager._request_shutdown_timeout == 5.0


@pytest.mark.parametrize("executor_class", [UniProcExecutor, CustomUniProcExecutor])
@pytest.mark.parametrize("stage_id,cpus", [(0, ["2,3"]), (1, ["4-5"])])
def test_in_process_stage_honors_its_worker_cpu_list(spawn_boundary, executor_class, stage_id, cpus):
    start_manager(executor_class, stage_id=stage_id, cpus=cpus)
    assert spawn_boundary == [{"stage": stage_id, "rank": 0, "binding": f"--physcpubind={cpus[0]} --membind=0"}]


@pytest.mark.parametrize("tp_size", [1, 2])
def test_multiprocess_stage_keeps_enginecore_on_the_numa_node(spawn_boundary, tp_size):
    start_manager(MultiprocExecutor, stage_id=0, cpus=["2", "4"], tp_size=tp_size)
    assert spawn_boundary == [{"stage": 0, "rank": 0, "binding": "--cpunodebind=0 --membind=0"}]


def test_in_process_dp_replicas_use_their_local_rank_cpu_lists(spawn_boundary):
    start_manager(UniProcExecutor, stage_id=0, cpus=["2", "4"], dp_size=2)
    assert spawn_boundary == [
        {"stage": 0, "rank": 0, "binding": "--physcpubind=2 --membind=0"},
        {"stage": 0, "rank": 1, "binding": "--physcpubind=4 --membind=0"},
    ]


def test_disabled_numa_binding_leaves_spawn_unbound(spawn_boundary):
    start_manager(UniProcExecutor, stage_id=0, cpus=None, numa_bind=False)
    assert spawn_boundary == [{"stage": 0, "rank": 0, "binding": None}]


def test_in_process_binding_restores_the_parent_environment(spawn_boundary, monkeypatch):
    monkeypatch.setenv(numa_utils._NUMACTL_ARGS_ENV, "--cpunodebind=1")
    monkeypatch.setenv(numa_utils._NUMACTL_PYTHON_EXECUTABLE_ENV, "/parent/python")
    start_manager(UniProcExecutor, stage_id=0, cpus=["2"])
    assert spawn_boundary[0]["binding"] == "--physcpubind=2 --membind=0"
    assert os.environ[numa_utils._NUMACTL_ARGS_ENV] == "--cpunodebind=1"
    assert os.environ[numa_utils._NUMACTL_PYTHON_EXECUTABLE_ENV] == "/parent/python"


def test_startup_timing_identity_is_passed_to_children_without_frontend_env_mutation(mocker, monkeypatch):
    monkeypatch.setenv("VLLM_STARTUP_TIMING_DIR", "/parent/timing")
    captured = []

    def make_process(**kwargs):
        captured.append(kwargs)
        process = mocker.Mock(spec=BaseProcess)
        process.exitcode = None
        process.start.return_value = None
        return process

    context = mocker.Mock()
    context.get_start_method.return_value = "spawn"
    context.Process.side_effect = make_process
    mocker.patch.object(module, "get_mp_context", return_value=context)
    mocker.patch.object(numa_utils, "configure_subprocess", return_value=contextlib.nullcontext())

    config = VllmConfig.__new__(VllmConfig)
    config.parallel_config = ParallelConfig(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        distributed_executor_backend="uni",
        data_parallel_size=2,
        numa_bind=False,
        numa_bind_nodes=None,
        numa_bind_cpus=None,
    )
    config.shutdown_timeout = 5.0
    manager = module.StageEngineCoreProcManager(
        local_engine_count=2,
        start_index=10,
        local_start_index=0,
        vllm_config=config,
        local_client=True,
        handshake_address="ipc:///unused-test-handshake",
        executor_class=UniProcExecutor,
        log_stats=False,
        omni_stage_id=4,
        omni_replica_base_id=20,
        omni_startup_timing_root="/run-1",
    )
    manager._finalizer.detach()

    assert [item["kwargs"]["omni_startup_timing_root"] for item in captured] == ["/run-1", "/run-1"]
    assert [item["kwargs"]["omni_stage_id"] for item in captured] == [4, 4]
    assert [item["kwargs"]["omni_replica_id"] for item in captured] == [20, 21]
    assert [item["kwargs"]["dp_rank"] for item in captured] == [10, 11]
    assert len({item["kwargs"]["omni_startup_launch_id"] for item in captured}) == 2
    assert os.environ["VLLM_STARTUP_TIMING_DIR"] == "/parent/timing"

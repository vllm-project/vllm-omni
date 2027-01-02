# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.diffusion import test_uniproc_executor as inline_tests
from tests.diffusion.test_async_output_worker import _make_worker_proc
from tests.diffusion.weight_management.offload.test_allgather_lifecycle import release_test_quarantine
from vllm_omni.diffusion.executor import ray_executor
from vllm_omni.diffusion.weight_management import startup
from vllm_omni.diffusion.weight_management.errors import LifecycleError
from vllm_omni.diffusion.worker import diffusion_worker

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
executor = inline_tests.executor


@pytest.fixture(autouse=True)
def healthy_process(monkeypatch):
    monkeypatch.setattr(startup, "_runtime_failure", None)
    monkeypatch.setattr(startup, "_device_quarantine", [])
    yield
    release_test_quarantine()


@pytest.mark.parametrize("collect_status", [False, True])
def test_mp_busy_loop_terminates_before_waiting_outputs_or_sending_status(monkeypatch, collect_status):
    proc = _make_worker_proc()
    original = ValueError("original forward failed after AllGather")

    def fail(*args, **kwargs):
        startup.fail_weight_runtime(str(original))
        raise original

    proc.worker = SimpleNamespace(execute_method=fail)
    proc.recv_message = Mock(
        return_value={
            "type": "rpc",
            "method": "execute_model",
            "args": (),
            "kwargs": {},
            "output_rank": 0,
            "exec_all_ranks": True,
            "collect_rank_status": collect_status,
        }
    )
    proc._wait_chunk_outputs = Mock(side_effect=AssertionError("unsafe output wait"))
    proc._gather_rpc_rank_statuses = Mock(side_effect=AssertionError("unsafe status collective"))
    proc._return_result = Mock(side_effect=AssertionError("recoverable response"))
    empty = Mock(side_effect=AssertionError("unsafe cache release"))
    monkeypatch.setattr(diffusion_worker.current_omni_platform, "empty_cache", empty)
    with pytest.raises(SystemExit, match="original forward") as caught:
        proc._worker_busy_loop()
    assert caught.value.__cause__ is original
    proc._wait_chunk_outputs.assert_not_called()
    proc._gather_rpc_rank_statuses.assert_not_called()
    empty.assert_not_called()


def test_inline_dispatch_preserves_error_marks_dead_and_skips_device_probe(executor, monkeypatch):
    instance, worker = executor
    original = ValueError("inline collective order is untrusted")

    def fail(*args, **kwargs):
        startup.fail_weight_runtime(str(original))
        raise original

    worker.execute_method.side_effect = fail
    probe = Mock(side_effect=AssertionError("unsafe device probe"))
    monkeypatch.setattr(torch.accelerator, "synchronize", probe)
    with pytest.raises(ValueError) as caught:
        instance.collective_rpc("execute_model")
    assert caught.value is original and instance._is_failed
    probe.assert_not_called()
    with pytest.raises(LifecycleError, match="restart the process"):
        startup.set_process_weight_backend(startup.WeightBackend.UNIFIED, owner=object())


def test_ray_dispatch_closes_local_ledger_then_kills_actor_with_original_error(monkeypatch):
    fake_ray = Mock()
    monkeypatch.setattr(ray_executor, "ray", fake_ray)
    actor = ray_executor.RayDiffusionWorkerWrapper(0)
    worker = Mock()
    worker.od_config = SimpleNamespace(streaming_output=False, step_execution=False)
    actor.worker = worker
    original = ValueError("Ray collective failure")

    def fail(*args, **kwargs):
        startup.fail_weight_runtime(str(original))
        raise original

    worker.execute_method.side_effect = fail
    with pytest.raises(ValueError) as caught:
        actor.execute_rpc("execute_model")
    assert caught.value is original and not actor.check_alive()
    worker.shutdown.assert_called_once_with()
    fake_ray.kill.assert_called_once_with(fake_ray.get_runtime_context.return_value.current_actor, no_restart=True)


def test_fatal_worker_shutdown_closes_host_before_retaining_external_device_owners(monkeypatch):
    worker = object.__new__(diffusion_worker.DiffusionWorker)
    closed = []
    runner = SimpleNamespace(close_weight_runtime=lambda: closed.append("host closed"))
    lora = Mock()
    lora.close.side_effect = AssertionError("unsafe LoRA graph or adapter free")
    worker.model_runner = runner
    worker.lora_manager = lora
    worker.weight_transfer_engine = Mock()
    worker._owns_sleep_pool = True
    startup.fail_weight_runtime("terminal assembly")
    allocator = Mock(side_effect=AssertionError("unsafe native pool release"))
    monkeypatch.setattr(diffusion_worker, "_get_mem_allocator_instance", allocator)
    monkeypatch.setattr(diffusion_worker, "destroy_distributed_env", Mock(side_effect=AssertionError("unsafe groups")))
    monkeypatch.setattr(
        diffusion_worker.current_omni_platform, "synchronize", Mock(side_effect=AssertionError("unsafe sync"))
    )
    worker.shutdown()
    worker.shutdown()
    assert closed == ["host closed"] and worker.model_runner is None
    held = [owner for group in startup._device_quarantine for owner in group]
    assert runner in held and lora in held
    lora.close.assert_not_called()
    allocator.assert_not_called()


@pytest.mark.parametrize("fatal", [False, True])
def test_actual_worker_main_bypasses_native_atexit_only_after_terminal_local_close(monkeypatch, fatal, caplog):
    from vllm_omni import plugins

    main = diffusion_worker.WorkerProc.worker_main
    proc = Mock()
    original = ValueError("original failure retained before immediate process exit")

    def run():
        if fatal:
            startup.fail_weight_runtime(str(original))
            raise SystemExit("terminal collective failure") from original

    class ImmediateExit(BaseException):
        """Replace the process exit without terminating the test runner."""

    proc._worker_busy_loop.side_effect = run
    monkeypatch.setattr(diffusion_worker, "WorkerProc", Mock(return_value=proc))
    monkeypatch.setattr(diffusion_worker, "set_death_signal", Mock())
    monkeypatch.setattr(diffusion_worker.signal, "signal", Mock())
    monkeypatch.setattr(diffusion_worker, "configure_logging", Mock())
    monkeypatch.setattr(diffusion_worker, "_setup_diffusion_worker_proc_title_and_log_prefix", Mock())
    monkeypatch.setattr(plugins, "load_omni_general_plugins", Mock())
    immediate = Mock(side_effect=ImmediateExit)
    monkeypatch.setattr(diffusion_worker.os, "_exit", immediate)
    config = SimpleNamespace(
        log_level="INFO",
        parallel_config=SimpleNamespace(
            enable_expert_parallel=False,
            use_hsdp=False,
            hsdp_replicate_size=1,
        ),
    )
    if fatal:
        with pytest.raises(ImmediateExit):
            main(0, config, Mock(), None, Mock())
        immediate.assert_called_once_with(1)
        proc.context.term.assert_not_called()
        assert str(original) in caplog.text
    else:
        main(0, config, Mock(), None, Mock())
        immediate.assert_not_called()
        proc.context.term.assert_called_once_with()
    proc.shutdown.assert_called_once_with()


def test_native_owner_snapshot_includes_pools_created_after_startup(monkeypatch):
    worker = object.__new__(diffusion_worker.DiffusionWorker)
    worker.od_config = SimpleNamespace(enable_sleep_mode=True)
    allocator = SimpleNamespace(get_current_usage=lambda: 0, allocator_and_pools={})
    monkeypatch.setattr(diffusion_worker, "_get_mem_allocator_instance", lambda: allocator)
    monkeypatch.setattr(diffusion_worker.current_omni_platform, "synchronize", lambda: None)
    pools = worker._build_unified_memory_pools()
    owners = tuple(object() for _ in range(4))
    allocator.allocator_and_pools = {"weights": [owners[:2]], "kv_cache": [owners[2:]]}
    assert pools._native_pool_owners == owners
    startup.fail_weight_runtime("test owner snapshot", pools._native_pool_owners)
    allocator.allocator_and_pools.clear()
    assert startup._device_quarantine[-1] == owners

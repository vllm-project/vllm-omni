# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Worker hooks for the VAE tile runtime.

The hooks must be inert when no tile runner is registered and must put the
weight-lifecycle boundary around sleep/wake and weight-update sessions when one is.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from pytest_mock import MockerFixture

from tests.helpers.vae_tile_controlled_backend import ControlledBackend
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.executor.uniproc_executor import UniProcDiffusionExecutor
from vllm_omni.diffusion.vae_tile_admission import VaeTileAdmissionError
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.diffusion.vae_tile_runtime import VaeTileDrainTimeoutError, VaeTileGateClosedError
from vllm_omni.diffusion.worker import diffusion_worker as worker_module
from vllm_omni.diffusion.worker.diffusion_worker import (
    DiffusionWorker,
    WorkerProc,
    WorkerWrapperBase,
)
from vllm_omni.diffusion.worker.utils import _vae_tile_runtime_of, _vae_tile_submission

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _worker(mocker: MockerFixture) -> DiffusionWorker:
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.rank = 0
    worker.od_config = None
    worker._weight_update_active = False
    worker._weight_update_id = None
    worker._sleep_saved_buffers = {}
    worker.model_runner = mocker.Mock()
    worker.model_runner._kv_receive_progress = None
    worker.model_runner.kv_transfer_manager = None
    mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.synchronize")
    return worker


def _runner(backend=None) -> VaeTileRunner:
    return VaeTileRunner(
        runner_id="worker-rt",
        device="cpu",
        execute_fn=lambda x: x * 2 + 1,
        contract=VaeTileContract(
            operation="decode",
            batching_safe=True,
            capture_safe=False,
            mutable_state="none",
            resident_weights=True,
            weight_generation=0,
        ),
        limits=VaeTileLimits(batch_size=1),
        backend=backend or ControlledBackend(),
    )


def _tiles(count=4):
    return [TileTask(i, (i,), torch.full((1, 2, 1, 4, 4), float(i + 1))) for i in range(count)]


def test_hooks_are_inert_without_registered_runners(mocker: MockerFixture):
    worker = _worker(mocker)
    engine = mocker.Mock()
    mocker.patch.object(DiffusionWorker, "_get_weight_transfer_engine", return_value=engine)
    worker.start_weight_update()
    runtime = _vae_tile_runtime_of(worker)
    assert not runtime.mutation_open
    assert runtime.gate.closed_reason is None
    worker.finish_weight_update()
    assert runtime.generation == 0


def test_prepare_rpc_assigns_budget_and_reports_n(mocker: MockerFixture):
    worker = _worker(mocker)
    runner = _runner()
    worker.register_vae_tile_runner(runner, lambda: [_tiles(4)])
    report = worker.prepare_vae_tile_runners(limit_bytes=10**9, peak_headroom_bytes=1024)
    assert report["prepared"]["worker-rt"]["batch_sizes"]
    assert report["prepared"]["worker-rt"]["peak_headroom_bytes"] == 1024
    assert _vae_tile_runtime_of(worker).gate.closed_reason is None


def test_weight_update_session_blocks_admission_then_advances_generation(mocker: MockerFixture):
    worker = _worker(mocker)
    engine = mocker.Mock()
    mocker.patch.object(DiffusionWorker, "_get_weight_transfer_engine", return_value=engine)
    runner = _runner()
    worker.register_vae_tile_runner(runner, lambda: [_tiles(4)])
    worker.prepare_vae_tile_runners(limit_bytes=10**9)
    runtime = _vae_tile_runtime_of(worker)

    worker.start_weight_update()
    assert runtime.mutation_open
    with pytest.raises(VaeTileGateClosedError):
        runner.run(_tiles(4))

    worker.device = torch.device("cpu")
    mocker.patch("vllm_omni.diffusion.vae_tile_serving.derive_vae_tile_budget", return_value=(2 * 10**9, 0))
    worker.finish_weight_update()
    assert not runtime.mutation_open
    assert runtime.generation == 1
    assert runner.generation == 1
    assert runner.prepared_report is not None
    assert runtime.budget.limit_bytes == 2 * 10**9
    assert len(runner.run(_tiles(4))) == 4


@pytest.mark.parametrize("reason", ["sleep", "wake_up"])
def test_weight_update_cannot_take_over_another_mutation(mocker, reason):
    worker = _worker(mocker)
    engine = mocker.Mock()
    mocker.patch.object(worker, "_get_weight_transfer_engine", return_value=engine)
    worker.register_vae_tile_runner(_runner(), lambda: [_tiles(2)])
    runtime = _vae_tile_runtime_of(worker)
    with runtime.weight_mutation(reason):
        with pytest.raises(RuntimeError, match="already open"):
            worker.start_weight_update()
        engine.start_weight_update.assert_not_called()
        assert not worker.abort_weight_update()
        assert runtime.gate.closed_reason == reason
        with pytest.raises(VaeTileGateClosedError):
            worker.execute_model(mocker.Mock(), worker.od_config)
    assert runtime.gate.closed_reason is None
    assert runtime.generation == 1


@pytest.mark.parametrize("confirmation", [True, None])
def test_failed_start_and_abort_close_the_mutation(mocker: MockerFixture, confirmation: bool | None):
    worker = _worker(mocker)
    engine = mocker.Mock()
    mocker.patch.object(DiffusionWorker, "_get_weight_transfer_engine", return_value=engine)
    runner = _runner()
    worker.register_vae_tile_runner(runner, lambda: [_tiles(2)])
    runtime = _vae_tile_runtime_of(worker)

    engine.start_weight_update.side_effect = RuntimeError("start failed")
    with pytest.raises(RuntimeError, match="start failed"):
        worker.start_weight_update()
    assert not runtime.mutation_open
    assert runtime.gate.closed_reason is None

    engine.start_weight_update.side_effect = None
    engine.abort_weight_update.return_value = confirmation
    worker.start_weight_update_with_id("A")
    assert runtime.mutation_open
    assert worker.abort_weight_update("B") is False
    engine.abort_weight_update.assert_not_called()
    assert runtime.mutation_open
    assert worker.abort_weight_update("A") is confirmation
    engine.abort_weight_update.assert_called_once()
    assert not runtime.mutation_open
    assert runtime.generation == 2
    with pytest.raises(VaeTileAdmissionError):
        runner.run(_tiles(2))
    worker.prepare_vae_tile_runners(limit_bytes=10**9)
    assert len(runner.run(_tiles(2))) == 2


def _lifecycle_rank(rank, rendezvous, check):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        worker = DiffusionWorker.__new__(DiffusionWorker)
        worker.rank = rank
        worker.stage_id = 1
        worker.device = torch.device("cpu")
        worker.od_config = worker.model_runner = None
        platform = worker_module.current_omni_platform
        with (
            patch.object(worker_module, "get_world_group", return_value=SimpleNamespace(cpu_group=dist.group.WORLD)),
            patch.object(worker, "_sleep", return_value=2 + rank),
            patch.object(platform, "synchronize"),
            patch.object(platform, "get_free_memory", return_value=0) as free,
            patch.object(platform, "get_device_total_memory", return_value=10),
            patch.object(platform, "get_device_name", return_value="cpu"),
        ):
            check(worker, free)
            dist.barrier()
    finally:
        dist.destroy_process_group()


def _check_sleep_failure(worker, free):
    runner = _runner()
    worker.register_vae_tile_runner(runner, lambda: [_tiles()])
    free.side_effect = [0, 5 - 4 * worker.rank, 0, 0]
    ack = worker.handle_sleep_task({"task_id": "ok", "level": 1})
    if worker.rank == 0:
        assert ack.status == "SUCCESS" and ack.freed_bytes == 8
    else:
        assert ack is None
    with patch.object(
        runner.backend, "release", side_effect=RuntimeError("retirement failed") if worker.rank else None
    ):
        ack = worker.handle_sleep_task({"task_id": "failed", "level": 1})
    assert ack.task_id == "failed" and ack.status == "ERROR"
    assert "rank 1" in ack.error_msg and "retirement failed" in ack.error_msg
    assert not ack.metadata["weights_discarded"]


def _check_partial_discard(worker, _free):
    if worker.rank == 1:
        worker.register_vae_tile_runner(_runner(), lambda: [_tiles()])
        worker._begin_vae_tile_weight_mutation("weight_update")
    ack = worker.handle_sleep_task({"task_id": "partial", "level": 2})
    assert ack.status == "ERROR" and "rank 1" in ack.error_msg
    assert ack.metadata["weights_discarded"] is True


def _check_gather_failure_omits_discard_flag(worker, _free):
    if worker.rank == 0:
        worker.sleep = Mock(side_effect=RuntimeError("preflight failed"))
    with patch.object(worker_module, "_all_gather_rank_values", side_effect=RuntimeError("gather failed")):
        ack = worker.handle_sleep_task({"task_id": "gather", "level": 2})
    assert ack.status == "ERROR" and "gather failed" in ack.error_msg
    assert "weights_discarded" not in ack.metadata
    if worker.rank == 1:
        worker._sleep.assert_called_once()


def _check_wake_retry(worker, _free):
    worker.od_config = SimpleNamespace(enable_sleep_mode=True, diffusion_kv_mode=DiffusionKVCacheMode.PAGED_SCHEDULER)
    worker.model_runner = Mock(kv_transfer_manager=None)
    worker.weight_transfer_engine = Mock()
    worker._weight_update_active = False
    worker._sleep_saved_buffers = {}
    if worker.rank == 1:
        worker.register_vae_tile_runner(_runner(), lambda: [_tiles()])
    with (
        patch.object(worker_module, "_get_mem_allocator_instance") as allocator,
        patch.object(worker_module, "is_unified", return_value=False),
        patch("vllm_omni.diffusion.vae_tile_serving.derive_vae_tile_budget", return_value=(10**9, 0)),
    ):
        worker.sleep(level=1)
        worker.wake_up(["weights"])
        worker.start_weight_update()
        task = {"task_id": "kv", "tags": ["kv_cache"]}
        ack = worker.handle_wake_task(task)
        assert ack.task_id == "kv" and ack.status == "ERROR"
        assert "rank 1" in ack.error_msg and "weight_update" in ack.error_msg
        if worker.rank == 1:
            assert worker._vae_tile_sleeping_pools == {"kv_cache"}
        worker.finish_weight_update()
        ack = worker.handle_wake_task(task)
        if worker.rank == 0:
            assert ack.status == "SUCCESS"
        else:
            assert ack is None
        allocator.return_value.wake_up.assert_called_with(["kv_cache"])
        assert not worker._vae_tile_sleeping_pools


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize(
    "check",
    [_check_sleep_failure, _check_wake_retry, _check_partial_discard, _check_gather_failure_omits_discard_flag],
    ids=["sleep", "wake", "partial", "gather"],
)
def test_lifecycle_agrees_on_one_rank_failure(tmp_path, check):
    torch.multiprocessing.spawn(_lifecycle_rank, args=((tmp_path / "gloo").as_uri(), check), nprocs=2)


def _sleep_worker(mocker: MockerFixture):
    worker = _worker(mocker)
    mocker.patch(
        "vllm_omni.diffusion.worker.diffusion_worker._get_mem_allocator_instance",
        return_value=mocker.Mock(get_current_usage=mocker.Mock(return_value=0)),
    )
    mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.get_free_memory", return_value=0)
    mocker.patch("vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.empty_cache")
    mocker.patch(
        "vllm_omni.diffusion.worker.diffusion_worker.current_omni_platform.get_device_total_memory", return_value=10
    )
    worker.od_config = mocker.Mock()
    worker.device = torch.device("cpu")
    runner = _runner()
    worker.register_vae_tile_runner(runner, lambda: [_tiles(2)])
    worker.model_runner.pipeline.named_buffers.return_value = []
    return worker, runner


def test_level2_sleep_reports_partial_allocator_discard(mocker: MockerFixture):
    worker, _ = _sleep_worker(mocker)
    weights = {"first", "second"}

    def fail_during_discard(*, offload_tags):
        assert offload_tags == ()
        weights.remove("first")
        raise RuntimeError("second unmap failed")

    worker_module._get_mem_allocator_instance().sleep.side_effect = fail_during_discard
    ack = worker.handle_sleep_task({"task_id": "partial", "level": 2})

    assert weights == {"second"}
    assert ack.status == "ERROR" and "second unmap failed" in ack.error_msg
    assert ack.metadata["weights_discarded"] is True


def test_level2_preflight_failure_keeps_wake_recoverable(mocker: MockerFixture):
    worker, _ = _sleep_worker(mocker)
    worker.model_runner.release_captured_graphs.side_effect = RuntimeError("preflight failed")
    ack = worker.handle_sleep_task({"task_id": "preflight", "level": 2})

    worker_module._get_mem_allocator_instance().sleep.assert_not_called()
    assert ack.status == "ERROR" and "preflight failed" in ack.error_msg
    assert ack.metadata["weights_discarded"] is False


def test_level2_gather_failure_omits_discard_flag(mocker: MockerFixture):
    worker, _ = _sleep_worker(mocker)
    worker.model_runner.release_captured_graphs.side_effect = RuntimeError("preflight failed")
    mocker.patch.object(worker_module, "_all_gather_rank_values", side_effect=RuntimeError("gather failed"))
    ack = worker.handle_sleep_task({"task_id": "gather", "level": 2})

    worker_module._get_mem_allocator_instance().sleep.assert_not_called()
    assert ack.status == "ERROR" and "gather failed" in ack.error_msg
    assert "weights_discarded" not in ack.metadata


def test_level2_discard_survives_retirement_error(mocker):
    worker, runner = _sleep_worker(mocker)
    mocker.patch.object(runner.backend, "release", side_effect=RuntimeError("release failed"))
    ack = worker.handle_sleep_task({"task_id": "discarded", "level": 2})
    assert ack.status == "ERROR" and "release failed" in ack.error_msg
    assert ack.metadata["weights_discarded"] is True


@pytest.mark.parametrize("level", [1, 2])
def test_sleep_and_wake_up_invalidate_registered_runners(mocker: MockerFixture, level):
    worker, runner = _sleep_worker(mocker)
    runtime = _vae_tile_runtime_of(worker)
    mocker.patch("vllm_omni.diffusion.vae_tile_serving.derive_vae_tile_budget", return_value=(10**9, 0))
    worker.sleep(level=level)
    assert runtime.generation == 1
    worker.wake_up(tags=["kv_cache"])
    assert runner.prepared_report is None
    worker.wake_up(tags=["weights"])
    report = runner.prepared_report
    assert (report is not None) == (level == 1)
    worker.wake_up(tags=["kv_cache"])
    assert runtime.generation == runner.generation == 2
    assert runner.prepared_report is report
    assert runtime.gate.closed_reason is None


@pytest.mark.parametrize(
    "first,update,level",
    [
        ("weights", None, 1),
        ("weights", "commit", 1),
        ("weights", "abort", 1),
        ("weights", "commit", 2),
        ("kv_cache", None, 1),
        (None, None, 1),
    ],
)
def test_paged_tiles_wait_for_both_pools(mocker, first, update, level):
    worker, runner = _sleep_worker(mocker)
    worker.od_config = SimpleNamespace(
        diffusion_kv_mode=DiffusionKVCacheMode.PAGED_SCHEDULER,
        enable_sleep_mode=True,
        kv_transfer_config=None,
        kv_cache_memory_bytes=8 * 2**30,
    )
    worker.model_runner.kv_cache_config = SimpleNamespace(num_blocks=8)
    mocker.patch.object(worker_module, "is_unified", return_value=False)
    mocker.patch.object(worker, "_get_weight_transfer_engine", return_value=mocker.Mock())
    prepare = mocker.spy(worker, "prepare_vae_tile_runners")
    worker.sleep(level=level)
    free = mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory", return_value=12 * 2**30
    )
    if first:
        worker.wake_up([first])
        if update:
            worker.start_weight_update()
            if update == "commit":
                worker.finish_weight_update()
            else:
                worker.abort_weight_update()
        prepare.assert_not_called()
        assert runner.prepared_report is None
    free.return_value = 4 * 2**30
    remaining = {"weights": ["kv_cache"], "kv_cache": ["weights"], None: None}
    worker.wake_up(remaining[first])
    if update == "abort":
        prepare.assert_not_called()
        assert runner.prepared_report is None
    else:
        prepare.assert_called_once_with(3 * 2**30, 2**30)
        assert runner.prepared_report is not None


@pytest.mark.parametrize("window", ["prepare", "weight_update"])
@pytest.mark.parametrize("chunk", [False, True], ids=["final_output", "chunk"])
def test_exclusive_window_drains_queued_output_before_device_sync(mocker: MockerFixture, window, chunk):
    worker = _worker(mocker)
    worker.device = torch.device("cpu")
    wrapper = WorkerWrapperBase.__new__(WorkerWrapperBase)
    wrapper.worker = worker
    mocker.patch.object(WorkerProc, "_create_worker", return_value=wrapper)
    mocker.patch.object(worker_module, "MessageQueue")
    mocker.patch.object(worker_module.zmq, "Context")
    mocker.patch.object(worker_module.current_omni_platform, "record_device_event", return_value=None)
    pack = mocker.patch.object(worker_module, "pack_diffusion_output_shm")
    mocker.patch.object(worker_module.torch, "Stream")
    start_thread = mocker.patch.object(threading.Thread, "start")
    proc = WorkerProc(mocker.Mock(step_execution=False), 0, mocker.Mock(), mocker.Mock())
    mocker.stop(start_thread)

    runner = _runner()
    worker.register_vae_tile_runner(runner, lambda: [_tiles(2)])
    runtime = _vae_tile_runtime_of(worker)
    output = DiffusionOutput(finished=not chunk)
    if chunk:
        proc._make_emit_chunk("req")(output)
    else:
        proc._return_result(output, rpc_id="req")

    def enter_window():
        if window == "prepare":
            worker.prepare_vae_tile_runners(limit_bytes=10**9, timeout=0)
        else:
            with runtime.weight_mutation("weight_update", timeout=0):
                pass

    with pytest.raises(VaeTileDrainTimeoutError, match="async outputs"):
        enter_window()
    pack.assert_not_called()
    worker_module.current_omni_platform.synchronize.assert_not_called()
    assert runtime.gate.closed_reason is None
    assert runtime.generation == 0
    assert runner.prepared_report is None

    proc._async_output_queue.put(None)
    proc._async_output_loop()
    pack.assert_called_once()
    enter_window()
    worker_module.current_omni_platform.synchronize.assert_called_once()
    assert runtime.generation == (1 if window == "weight_update" else 0)
    assert (runner.prepared_report is not None) == (window == "prepare")


@pytest.mark.parametrize(
    ("entry", "arg_count"),
    [("execute_model", 2), ("execute_model_batch", 2), ("execute_stepwise", 1), ("prepare_kv_for_forward", 1)],
)
def test_weight_window_blocks_lora_activation_and_kv_prefetch(mocker: MockerFixture, entry, arg_count):
    worker = _worker(mocker)
    worker.lora_manager = mocker.Mock()
    runtime = _vae_tile_runtime_of(worker)
    worker._step_lora_state = {}
    request = mocker.Mock(
        finished_req_ids=[], scheduled_new_reqs=[mocker.Mock(request_id="req")], scheduled_request_ids=["req"]
    )
    gather = mocker.spy(worker_module, "_all_gather_rank_values")
    with runtime.weight_mutation("weight_update"):
        with pytest.raises(RuntimeError, match="closed for 'weight_update'"):
            getattr(worker, entry)(*[request, mocker.Mock()][:arg_count])
    worker.lora_manager.set_request_adapters.assert_not_called()
    worker.model_runner.prepare_kv_for_forward.assert_not_called()
    if entry == "prepare_kv_for_forward":
        gather.assert_called_once()
        assert gather.call_args.args[0][0] is False


@pytest.mark.parametrize("finish_fails", [True, False])
def test_finish_preserves_engine_outcome_when_invalidation_fails(mocker, finish_fails):
    worker = _worker(mocker)
    engine = mocker.Mock()
    mocker.patch.object(worker, "_get_weight_transfer_engine", return_value=engine)
    runner = _runner()
    worker.register_vae_tile_runner(runner, lambda: [_tiles()])
    worker.prepare_vae_tile_runners(limit_bytes=10**9)
    worker.start_weight_update()
    mocker.patch.object(runner.backend, "release", side_effect=RuntimeError("release failed"))
    log = mocker.spy(worker_module.logger, "exception")
    if finish_fails:
        engine.finish_weight_update.side_effect = ValueError("transfer failed")
        with pytest.raises(ValueError, match="transfer failed"):
            worker.finish_weight_update()
    else:
        worker.finish_weight_update()
    engine.reset_weight_update_target.assert_called_once_with()
    log.assert_called_once()
    assert not _vae_tile_runtime_of(worker).mutation_open
    assert not worker._weight_update_active and runner.prepared_report is None
    with pytest.raises(RuntimeError, match="failed backend cleanup"):
        runner.run(_tiles())


@pytest.mark.parametrize("replace", [True, False])
def test_worker_retires_registered_runner(mocker, replace):
    worker = _worker(mocker)
    worker.weight_transfer_engine = None
    runner = _runner()
    worker.register_vae_tile_runner(runner, lambda: [_tiles()])
    worker.prepare_vae_tile_runners(limit_bytes=10**9)
    old = _vae_tile_runtime_of(worker)
    if replace:
        mocker.patch("torch.accelerator.empty_cache")
        mocker.patch.object(worker, "_init_weight_transfer_engine")
        mocker.patch.object(worker, "init_lora_manager")
        mocker.patch.object(
            worker,
            "load_model",
            side_effect=lambda **kw: worker.register_vae_tile_runner(_runner(), lambda: [_tiles()]),
        )
        worker_module.CustomPipelineWorkerExtension.re_init_pipeline(worker, {"pipeline_class": "replacement"})
        assert _vae_tile_runtime_of(worker) is not old
    else:
        mocker.patch.object(worker_module, "destroy_distributed_env")
        mocker.patch.object(worker_module, "shutdown_kv_connector")
        worker.shutdown()
        assert "_vae_tile_runtime" not in vars(worker)
    assert not old.has_runners
    with pytest.raises(RuntimeError, match="closed"):
        runner.run(_tiles())


@pytest.mark.parametrize(("update_id", "fail_abort"), [(None, False), ("A", False), ("A", True)])
def test_shutdown_aborts_active_weight_update_before_retiring_tiles(
    mocker: MockerFixture, update_id: str | None, fail_abort: bool
):
    worker = _worker(mocker)
    worker.weight_transfer_engine = engine = mocker.Mock()
    mocker.patch.object(worker_module, "destroy_distributed_env")
    mocker.patch.object(worker_module, "shutdown_kv_connector")
    worker.register_vae_tile_runner(_runner(), lambda: [_tiles()])
    runtime = _vae_tile_runtime_of(worker)
    if fail_abort:
        engine.abort_weight_update.side_effect = RuntimeError("cleanup failed")
    worker.start_weight_update(update_id)
    assert runtime.mutation_open

    worker.shutdown()

    engine.abort_weight_update.assert_called_once_with()
    assert not runtime.mutation_open
    assert not runtime.has_runners
    assert not worker._weight_update_active


@pytest.mark.parametrize("inline", [False, True])
def test_shutdown_preserves_weights_and_retries_retirement(mocker, inline):
    worker = _worker(mocker)
    worker._owns_sleep_pool = True
    worker.lora_manager = lora = mocker.Mock()
    worker.weight_transfer_engine = transfer = mocker.Mock()
    model = worker.model_runner
    mocker.patch.object(worker_module, "is_unified", return_value=True)
    mocker.patch("vllm_omni.diffusion.weight_management.group.destroy_allgather_groups")
    model.kv_transfer_manager = kv = mocker.Mock()
    connector = mocker.patch.object(worker_module, "shutdown_kv_connector")
    destroy = mocker.patch.object(worker_module, "destroy_distributed_env")
    allocator = mocker.patch.object(worker_module, "_get_mem_allocator_instance")
    runner = _runner()
    worker.register_vae_tile_runner(runner, lambda: [_tiles()])
    mocker.patch.object(runner.backend, "release", side_effect=[RuntimeError("graph retirement"), None])
    shutdown = worker.shutdown
    if inline:
        executor = UniProcDiffusionExecutor.__new__(UniProcDiffusionExecutor)
        executor._closed = False
        executor._failure_callbacks = []
        executor.driver_worker = wrapper = WorkerWrapperBase.__new__(WorkerWrapperBase)
        wrapper.worker = worker
        shutdown = executor.shutdown
        lora.close.side_effect = RuntimeError("LoRA cleanup")
    with pytest.raises(RuntimeError, match="graph retirement"):
        shutdown()
    if inline:
        assert executor.driver_worker is wrapper
        with pytest.raises(RuntimeError, match="closed"):
            executor.collective_rpc("execute_model")
    assert worker.model_runner is model
    allocator.assert_not_called()
    model.close_weight_runtime.assert_not_called()
    destroy.assert_not_called()
    worker._owns_sleep_pool = False
    shutdown()
    shutdown()
    if inline:
        assert executor.driver_worker is None
    assert worker.model_runner is None
    destroy.assert_called_once()
    model.close_weight_runtime.assert_called_once()
    lora.close.assert_called_once()
    transfer.shutdown.assert_called_once()
    model.offload_backend.shutdown.assert_called_once()
    kv.close.assert_called_once()
    connector.assert_called_once()


def test_inline_client_retries_shutdown_after_graph_retirement_failure(mocker):
    from concurrent.futures import ThreadPoolExecutor

    from vllm_omni.diffusion.inline_stage_diffusion_client import InlineStageDiffusionClient

    worker = _worker(mocker)
    worker._owns_sleep_pool = True
    worker.lora_manager = lora = mocker.Mock()
    worker.weight_transfer_engine = transfer = mocker.Mock()
    model = worker.model_runner
    mocker.patch.object(worker_module, "is_unified", return_value=True)
    mocker.patch("vllm_omni.diffusion.weight_management.group.destroy_allgather_groups")
    model.kv_transfer_manager = kv = mocker.Mock()
    connector = mocker.patch.object(worker_module, "shutdown_kv_connector")
    destroy = mocker.patch.object(worker_module, "destroy_distributed_env")
    allocator = mocker.patch.object(worker_module, "_get_mem_allocator_instance")
    runner = _runner()
    worker.register_vae_tile_runner(runner, lambda: [_tiles()])
    mocker.patch.object(runner.backend, "release", side_effect=[RuntimeError("graph retirement"), None])

    executor = UniProcDiffusionExecutor.__new__(UniProcDiffusionExecutor)
    executor._closed = False
    executor._failure_callbacks = []
    executor.driver_worker = wrapper = WorkerWrapperBase.__new__(WorkerWrapperBase)
    wrapper.worker = worker

    client = InlineStageDiffusionClient.__new__(InlineStageDiffusionClient)
    client._tasks = {}
    client._shutting_down = False
    client._shutdown_complete = False
    client._executor_stopped = False
    client._shutdown_lock = threading.Lock()
    client._executor = ThreadPoolExecutor(max_workers=1)
    client._engine = mocker.Mock(close=executor.shutdown, shutdown_complete=True)

    with pytest.raises(RuntimeError, match="graph retirement"):
        client.shutdown()
    assert not client._shutdown_complete
    assert executor.driver_worker is wrapper
    assert worker.model_runner is model
    allocator.assert_not_called()
    model.close_weight_runtime.assert_not_called()
    destroy.assert_not_called()

    worker._owns_sleep_pool = False
    client.shutdown()
    client.shutdown()
    assert client._shutdown_complete
    assert executor.driver_worker is None
    assert worker.model_runner is None
    destroy.assert_called_once()
    model.close_weight_runtime.assert_called_once()
    lora.close.assert_called_once()
    transfer.shutdown.assert_called_once()
    model.offload_backend.shutdown.assert_called_once()
    kv.close.assert_called_once()
    connector.assert_called_once()
    assert client._executor._shutdown


@pytest.mark.parametrize("failure", ["commit", "budget", "probe"])
def test_weight_refresh_failure_leaves_runner_unprepared(mocker, failure):
    worker = _worker(mocker)
    worker.device = torch.device("cpu")
    engine = mocker.Mock()
    mocker.patch.object(DiffusionWorker, "_get_weight_transfer_engine", return_value=engine)
    runner = _runner()
    worker.register_vae_tile_runner(runner, lambda: [_tiles(2)])
    worker.prepare_vae_tile_runners(limit_bytes=10**9)
    worker.start_weight_update()
    budget = mocker.patch("vllm_omni.diffusion.vae_tile_serving.derive_vae_tile_budget", return_value=(0, 0))
    if failure == "commit":
        engine.finish_weight_update.side_effect = RuntimeError("commit failed")
        with pytest.raises(RuntimeError, match="commit failed"):
            worker.finish_weight_update()
        budget.assert_not_called()
    else:
        if failure == "probe":
            budget.return_value = (10**9, 0)
            mocker.patch.object(runner, "prepare", side_effect=RuntimeError("probe failed"))
        worker.finish_weight_update()
    assert runner.prepared_report is None
    assert _vae_tile_runtime_of(worker).gate.closed_reason is None


def test_no_tile_runtime_for_native_submission(mocker):
    worker = _worker(mocker)
    with _vae_tile_submission(worker):
        assert "_vae_tile_runtime" not in vars(worker)

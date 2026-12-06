# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Worker hooks for the VAE tile runtime (RFC #10537 PR2).

The hooks must be inert when no tile runner is registered and must put the
weight-lifecycle boundary around sleep/wake and weight-update sessions when one is.
"""

from __future__ import annotations

import pytest
import torch
from pytest_mock import MockerFixture

from tests.helpers.vae_tile_controlled_backend import ControlledBackend
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.diffusion.vae_tile_runtime import VaeTileGateClosedError
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, _vae_tile_runtime_of

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _worker(mocker: MockerFixture) -> DiffusionWorker:
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.rank = 0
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
        decoder_identity="worker-rt",
        device="cpu",
        decode_fn=lambda x: x * 2 + 1,
        contract=VaeTileContract(
            operation="decode",
            batching_safe=True,
            concurrent_safe=True,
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
    assert report["prepared"]["worker-rt"]["selected_n"] == 4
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

    worker.finish_weight_update()
    assert not runtime.mutation_open
    assert runtime.generation == 1
    assert runner.generation == 1
    assert runner.prepared_report is None
    assert len(runner.run(_tiles(4))) == 4


def test_failed_start_and_abort_close_the_mutation(mocker: MockerFixture):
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
    worker.start_weight_update()
    assert runtime.mutation_open
    assert worker.abort_weight_update() is True
    assert not runtime.mutation_open
    assert runtime.generation == 2  # failed start advanced once, abort once more
    assert len(runner.run(_tiles(2))) == 2


def test_sleep_and_wake_up_invalidate_registered_runners(mocker: MockerFixture):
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
    runtime = _vae_tile_runtime_of(worker)

    worker.sleep(level=1)
    assert runtime.generation == 1
    worker.wake_up()
    assert runtime.generation == 2
    assert runner.generation == 2
    assert runtime.gate.closed_reason is None

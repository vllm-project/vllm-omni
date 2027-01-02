# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Eager VAE tile profiling on MPS, which has no stream sync and no torch.mps peak stats."""

import pytest
import torch

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_admission import VaeTileBudget
from vllm_omni.diffusion.vae_tile_backend import EagerTileBackend, create_vae_tile_backend
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.diffusion.vae_tile_runtime import DeviceSubmissionGate

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
def test_mps_measure_uses_device_sync_and_accelerator_stats(mocker):
    sync = mocker.patch.object(torch.mps, "synchronize")
    stream = mocker.patch.object(torch.accelerator, "current_stream")
    reset = mocker.patch.object(torch.accelerator, "reset_peak_memory_stats")
    mocker.patch.object(torch.accelerator, "memory_allocated", return_value=100)
    mocker.patch.object(torch.accelerator, "max_memory_allocated", return_value=164)

    with DeviceSubmissionGate().authorize_capture("prepare") as auth:
        cost = EagerTileBackend("mps").measure(torch.zeros(1, 4), lambda x: x + 1, auth)

    assert (cost.peak_bytes, cost.output_bytes, cost.staging_bytes) == (64, 16, 32)
    reset.assert_called_once_with(torch.device("mps"))
    assert sync.call_count == 2
    stream.assert_not_called()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_mps_budgeted_prepare_and_run():
    device = torch.device("mps:0")
    tasks = [TileTask(i, (i,), torch.randn(1, 4, 64, 64, device=device)) for i in range(5)]
    runner = VaeTileRunner(
        runner_id="mps",
        device=device,
        execute_fn=lambda x: x * 2 + 1,
        contract=VaeTileContract("decode", True, False, "none", True, 0),
        backend=create_vae_tile_backend(device),
        limits=VaeTileLimits(2),
    )

    with DeviceSubmissionGate().authorize_capture("prepare") as auth:
        cost = runner.backend.measure(tasks[0].tensor, lambda x: x * 2 + 1, auth)
        runner.prepare([tasks], VaeTileBudget(1024**3), auth)

    assert cost.peak_bytes >= cost.output_bytes == tasks[0].tensor.nbytes
    outputs = dict(runner.run(tasks))
    assert sorted(outputs) == list(range(len(tasks)))
    for i, output in outputs.items():
        torch.testing.assert_close(output, tasks[i].tensor * 2 + 1)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Failure injection for accelerator graph capture without device allocation."""

from contextlib import nullcontext

import pytest
import torch

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_admission import SignatureCost, VaeTileBudget, VaeTileCostProfile
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileRunner
from vllm_omni.diffusion.vae_tile_runtime import DeviceSubmissionGate
from vllm_omni.platforms.cuda.vae_tile_backend import CudaVaeTileBackend
from vllm_omni.platforms.npu.vae_tile_backend import NpuVaeTileBackend
from vllm_omni.platforms.xpu.vae_tile_backend import XpuVaeTileBackend

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("backend_cls", [CudaVaeTileBackend, NpuVaeTileBackend, XpuVaeTileBackend])
def test_second_capture_failure_resets_first_replica(mocker, backend_cls):
    api = mocker.Mock()
    api.device.return_value = nullcontext()
    mocker.patch.object(torch, "npu", api, create=True)
    mocker.patch.object(torch, "cuda", api)
    mocker.patch.object(torch, "accelerator", api)
    backend = backend_cls.__new__(backend_cls)
    backend.device = torch.device("cpu")
    backend.api = api
    backend.max_streams = 2
    backend.enable_graph = True
    backend._graphs = {}
    backend._streams = []

    def measure(representatives, **kwargs):
        return VaeTileCostProfile(0, {sig: SignatureCost(10, 10) for sig in representatives})

    mocker.patch.object(backend, "measure_costs", side_effect=measure)
    first = mocker.Mock()
    mocker.patch.object(backend, "_capture_one", side_effect=[first, RuntimeError("second capture failed")])
    runner = VaeTileRunner(
        runner_id="partial",
        device="cpu",
        execute_fn=lambda x: x,
        contract=VaeTileContract(
            operation="decode",
            batching_safe=True,
            concurrent_safe=True,
            capture_safe=True,
            mutable_state="none",
            resident_weights=True,
            weight_generation=0,
        ),
        backend=backend,
    )
    tasks = [TileTask(i, (i,), torch.zeros(1, 2, 1, 4, 4)) for i in range(2)]
    with DeviceSubmissionGate().authorize_capture("test") as auth:
        with pytest.raises(RuntimeError, match="second capture failed"):
            runner.prepare([tasks], VaeTileBudget(10**9), auth)
    first.graph.reset.assert_called_once_with()
    assert not backend._graphs and not backend._streams
    assert runner.prepared_report is None

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-stream graph replay on accelerator backends."""

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_admission import VaeTileAdmissionError, VaeTileBudget
from vllm_omni.diffusion.vae_tile_backend import create_vae_tile_backend
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.diffusion.vae_tile_runtime import DeviceSubmissionGate
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"cuda": "L4", "npu": "A2", "xpu": "B60"}, num_cards=1)
@pytest.mark.parametrize("graph,k", [(False, "auto"), (True, 1), (True, 3), (True, "auto")])
@pytest.mark.parametrize("shape", [(1, 2, 4, 4), (1, 2, 1, 4, 4)])
def test_single_stream_replay_and_ownership(graph, k, shape):
    device = current_omni_platform.get_torch_device(0)
    backend = create_vae_tile_backend(device, enable_graph=graph)
    tasks = [TileTask(i, (i,), torch.randn(shape, device=device)) for i in range(7)]
    runner = VaeTileRunner(
        runner_id="single",
        device=device,
        execute_fn=lambda x: x * 2 + 1,
        contract=VaeTileContract("decode", True, graph, "none", True, 0),
        backend=backend,
        limits=VaeTileLimits(k),
    )
    try:
        with DeviceSubmissionGate().authorize_capture("prepare") as auth:
            report = runner.prepare([tasks], VaeTileBudget(1024**3), auth)
        if device.type == "cuda" and torch.version.cuda is not None:
            assert runner.contract.capture_safe == graph
        if k == "auto":
            assert list(report.batch_sizes.values()) == [7]
        first = runner.run(tasks)
        stats = runner.last_run
        assert stats["graph_batches"] == (stats["full_batches"] if runner.contract.capture_safe else 0)
        if runner.contract.capture_safe and k == 3:
            assert stats["graph_batches"] == 2
            assert stats["tail_batches"] == stats["eager_batches"] == 1
        runner.run(list(reversed(tasks)))
        for i, out in first:
            torch.testing.assert_close(out, tasks[i].tensor * 2 + 1)
        runner.invalidate()
        if k == 1:
            runner.run(tasks)
            assert runner.last_run["graph_batches"] == 0
        else:
            with pytest.raises(VaeTileAdmissionError):
                runner.run(tasks)
    finally:
        runner.close()

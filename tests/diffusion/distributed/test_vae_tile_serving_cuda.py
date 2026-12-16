# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA: Hunyuan serving setup attaches runner and matches native tiles (RFC #10537 PR4)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from pytest_mock import MockerFixture

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import (
    DistributedAutoencoderKLHunyuan,
)
from vllm_omni.diffusion.vae_tile_serving import setup_hunyuan_vae_tile_runner
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


class _ComponentHunyuanVAE(DistributedAutoencoderKLHunyuan):
    def init_distributed(self):
        self.distributed_executor = SimpleNamespace(parallel_size=1, parallel_mode="tile")


def _tiny_hunyuan_vae(device: torch.device) -> _ComponentHunyuanVAE:
    vae = _ComponentHunyuanVAE.from_config(
        {
            "in_channels": 3,
            "out_channels": 3,
            "latent_channels": 16,
            "block_out_channels": (32, 64),
            "layers_per_block": 1,
            "ffactor_spatial": 2,
            "ffactor_temporal": 1,
            "sample_size": 8,
            "sample_tsize": 1,
            "only_decoder": True,
        }
    )
    vae = vae.to(device=device, dtype=torch.float32)
    vae.eval()
    vae.use_spatial_tiling = True
    return vae


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("batch_size,graph", [(2, False), (1, True)])
def test_setup_hunyuan_vae_tile_runner_cuda(batch_size: int, graph: bool, mocker: MockerFixture):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    device = torch.device("cuda", torch.accelerator.current_device_index())
    torch.manual_seed(0)
    vae = _tiny_hunyuan_vae(device)

    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.rank = 0
    worker.od_config = OmniDiffusionConfig(
        model="x",
        vae_use_tiling=True,
        vae_tile_batch_size=batch_size,
        vae_tile_graph=graph,
        additional_config={"diffusion_kv_profile_height": 16, "diffusion_kv_profile_width": 16},
    )
    worker.model_runner = mocker.Mock(pipeline=SimpleNamespace(vae=vae))
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory",
        return_value=10**12,
    )

    report = setup_hunyuan_vae_tile_runner(worker)
    assert report is not None
    assert vae.vae_tile_runner is not None
    assert vae.vae_tile_runner.selected_n >= 1

    z = torch.randn(1, 16, 1, 8, 8, device=device, dtype=torch.float32)
    with torch.inference_mode():
        runner = vae.vae_tile_runner
        tasks, grid = vae.tile_split(z)
        run_out = dict(runner.run(tasks))
        native = {task.tile_id: vae.tile_exec(task).detach().clone() for task in tasks}
        for tid, expected in native.items():
            assert torch.allclose(run_out[tid], expected, rtol=1e-3, atol=1e-3)
        merged = vae.tile_merge({task.grid_coord: run_out[task.tile_id] for task in tasks}, grid)
        assert torch.isfinite(merged).all()

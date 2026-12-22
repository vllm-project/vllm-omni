# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Image encode and decode with a real device backend."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import (
    DistributedAutoencoderKLHunyuan,
)
from vllm_omni.diffusion.vae_tile_serving import setup_vae_tile_runners
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker
from vllm_omni.diffusion.worker.utils import _vae_tile_runtime_of
from vllm_omni.platforms import current_omni_platform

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
            "ffactor_temporal": 2,
            "sample_size": 8,
            "sample_tsize": 4,
        }
    )
    vae = vae.to(device=device, dtype=torch.float32)
    vae.eval()
    vae.use_spatial_tiling = True
    return vae


@hardware_test(res={"cuda": "L4", "npu": "A2", "xpu": "B60"}, num_cards=1)
@pytest.mark.parametrize(
    "graph,mixed,step_execution",
    [
        (False, False, False),
        (False, True, False),
        (False, True, True),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
)
@torch.inference_mode()
def test_image_tile_serving(graph: bool, mixed: bool, step_execution: bool):
    device = current_omni_platform.get_torch_device(0)
    backend_cls = current_omni_platform.get_vae_tile_backend_cls()
    if graph and not getattr(backend_cls, "graph_supported", lambda: True)():
        pytest.skip("Graph API unavailable")
    torch.manual_seed(7)
    vae = _tiny_hunyuan_vae(device)
    if mixed:
        vae.to(dtype=torch.bfloat16)
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.rank = 0
    worker.device = device
    worker.od_config = SimpleNamespace(
        vae_use_tiling=True,
        vae_tile_auto_batch=not graph,
        vae_tile_graph=graph,
        step_execution=step_execution,
        additional_config={"diffusion_kv_profile_height": 16, "diffusion_kv_profile_width": 16},
    )
    worker.model_runner = SimpleNamespace(
        pipeline=SimpleNamespace(vae=vae, vae_autocast_dtype=torch.float16 if mixed else None)
    )

    def run(image, latent):
        with torch.autocast(device.type, dtype=torch.float16, enabled=mixed):
            return vae.encode(image).latent_dist.parameters, vae.decode(latent).sample

    latent_dtype = torch.bfloat16 if step_execution else torch.float32
    inputs = [
        (torch.randn(1, 3, 16, 16, device=device), torch.randn(1, 16, 1, 8, 8, device=device, dtype=latent_dtype))
        for _ in range(2)
    ]
    expected = [run(*pair) for pair in inputs]
    try:
        report = setup_vae_tile_runners(worker)
        assert report and not report["failed"] and len(report["prepared"]) == 2, report
        actual = [run(*pair) for pair in inputs]
        for outputs, targets in zip(actual, expected):
            for tensor, target in zip(outputs, targets):
                tol = 1e-2 if mixed else 1e-3
                torch.testing.assert_close(tensor.cpu(), target.cpu(), rtol=tol, atol=tol)
        for runner in (vae.vae_tile_encode_runner, vae.vae_tile_runner):
            assert runner.last_run["tiles"] == 9
            assert runner.contract.capture_safe is graph
            if graph:
                assert runner.last_run["fallback_reason"] is None
                assert runner.last_run["graph_batches"] == runner.last_run["units"]
            else:
                assert runner.last_run["graph_batches"] == 0
                assert runner.last_run["eager_batches"] == runner.last_run["units"]
            assert runner.last_run["units"] == 4
            assert runner.last_run["full_batches"] > 0
    finally:
        _vae_tile_runtime_of(worker).close()

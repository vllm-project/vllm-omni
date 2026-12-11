# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serving wiring for Hunyuan VaeTileRunner (RFC #10537 PR4)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from pytest_mock import MockerFixture

from tests.helpers.vae_tile_controlled_backend import ControlledBackend
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import (
    DistributedAutoencoderKLHunyuan,
)
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.diffusion.vae_tile_serving import (
    build_hunyuan_example_tiles,
    derive_vae_tile_budget,
    setup_hunyuan_vae_tile_runner,
    vae_tile_runner_requested,
)
from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker, _vae_tile_runtime_of

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _HunyuanLike(DistributedAutoencoderKLHunyuan):  # type: ignore[misc]
    """Minimal Hunyuan VAE stand-in that skips the real AutoencoderKLConv3D ctor."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.use_spatial_tiling = True
        self.decoder = torch.nn.Linear(4, 4, bias=False)
        self.vae_tile_runner = None
        self.tile_latent_min_size = 4
        self._tile_cfg = SimpleNamespace(latent_channels=4, ffactor_spatial=16)
        self.distributed_executor = None

    @property
    def config(self):
        return self._tile_cfg

    def attach_vae_tile_runner(self, runner):
        self.vae_tile_runner = runner

    def tile_split(self, z):
        return [TileTask(i, (i,), torch.zeros(1, 4, 1, 4, 4)) for i in range(4)], None


def test_vae_tile_runner_requested_defaults_off():
    od = OmniDiffusionConfig(model="x", vae_use_tiling=True)
    assert od.vae_tile_batch_size == 1
    assert od.vae_tile_graph is False
    assert not vae_tile_runner_requested(od)


def test_vae_tile_runner_requested_when_k_or_graph():
    assert vae_tile_runner_requested(OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=4))
    assert vae_tile_runner_requested(OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_graph=True))
    assert not vae_tile_runner_requested(
        SimpleNamespace(vae_use_tiling=False, vae_tile_batch_size=4, vae_tile_graph=False)
    )
    with pytest.raises(ValueError, match="vae_use_tiling"):
        OmniDiffusionConfig(model="x", vae_use_tiling=False, vae_tile_batch_size=4)


def test_od_config_rejects_graph_without_tiling():
    with pytest.raises(ValueError, match="vae_use_tiling"):
        OmniDiffusionConfig(model="x", vae_tile_graph=True)


def test_od_config_rejects_invalid_batch_size():
    with pytest.raises(ValueError, match="vae_tile_batch_size"):
        OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=0)


def test_derive_budget_subtracts_reserve(mocker: MockerFixture):
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory",
        return_value=8 * 1024**3,
    )
    limit, headroom = derive_vae_tile_budget(torch.device("cpu"), reserve_bytes=2 * 1024**3, peak_headroom_bytes=1024)
    assert limit == 6 * 1024**3
    assert headroom == 1024


def test_setup_skips_when_not_requested(mocker: MockerFixture):
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.od_config = OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=1)
    worker.model_runner = mocker.Mock(pipeline=SimpleNamespace(vae=object()))
    assert setup_hunyuan_vae_tile_runner(worker) is None


def test_setup_skips_non_hunyuan_vae(mocker: MockerFixture):
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.od_config = OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=4)
    worker.model_runner = mocker.Mock(pipeline=SimpleNamespace(vae=object()))
    assert setup_hunyuan_vae_tile_runner(worker) is None


def test_wire_register_prepare_contract(mocker: MockerFixture):
    """CPU stand-in for the load_model wiring: attach → register → prepare."""
    worker = DiffusionWorker.__new__(DiffusionWorker)
    worker.rank = 0
    worker.od_config = OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=2)
    vae = _HunyuanLike()
    worker.model_runner = mocker.Mock(pipeline=SimpleNamespace(vae=vae))
    mocker.patch(
        "vllm_omni.diffusion.vae_tile_serving.current_omni_platform.get_free_memory",
        return_value=10**12,
    )

    backend = ControlledBackend(max_streams=4)
    runner = VaeTileRunner(
        decoder_identity="test-hunyuan",
        device="cpu",
        decode_fn=lambda x: x,
        contract=VaeTileContract(
            operation="decode",
            batching_safe=True,
            concurrent_safe=True,
            capture_safe=False,
            mutable_state="none",
            resident_weights=True,
            weight_generation=0,
        ),
        limits=VaeTileLimits(batch_size=2),
        backend=backend,
    )
    vae.attach_vae_tile_runner(runner)
    worker.register_vae_tile_runner(
        runner,
        lambda: build_hunyuan_example_tiles(vae, worker.od_config, device=torch.device("cpu")),
    )
    limit, headroom = derive_vae_tile_budget(torch.device("cpu"))
    report = worker.prepare_vae_tile_runners(limit_bytes=limit, peak_headroom_bytes=headroom)

    assert vae.vae_tile_runner is runner
    assert runner.selected_n >= 1
    assert "prepared" in report
    assert _vae_tile_runtime_of(worker).has_runners
    # Rank-local dispatch path: exec_many is runner.run once attached.
    assert runner.run is not None
    outs = runner.run(build_hunyuan_example_tiles(vae, worker.od_config, device=torch.device("cpu"))[0])
    assert len(outs) == 4


def test_build_examples_uses_tile_split():
    vae = _HunyuanLike()
    od = OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=2)
    examples = build_hunyuan_example_tiles(vae, od, device=torch.device("cpu"))
    assert len(examples) == 1
    assert len(examples[0]) == 4


def test_build_examples_balances_across_ranks():
    vae = _HunyuanLike()

    class _Exec:
        def _balance_tasks(self, task_list, num_rank):
            assigned = [[] for _ in range(num_rank)]
            for i, task in enumerate(task_list):
                assigned[i % num_rank].append(task)
            return assigned

    vae.distributed_executor = _Exec()
    od = OmniDiffusionConfig(model="x", vae_use_tiling=True, vae_tile_batch_size=2)
    local0 = build_hunyuan_example_tiles(vae, od, device=torch.device("cpu"), rank=0, world_size=2)[0]
    local1 = build_hunyuan_example_tiles(vae, od, device=torch.device("cpu"), rank=1, world_size=2)[0]
    assert len(local0) == 2
    assert len(local1) == 2
    assert {t.tile_id for t in local0}.isdisjoint({t.tile_id for t in local1})

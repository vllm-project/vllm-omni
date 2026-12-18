# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Hunyuan decoder component checks for RFC #10537 PR1.

Uses the real Hunyuan decoder module with native tile split/merge. K=1 is
checked against a sequential decode oracle. K>1 is checked against a manual
full/tail pack-decode-unpack oracle that uses the same execute_fn, so the test
validates runner batching rather than cuDNN batch-size rounding.
"""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from tests.helpers.vae_tile_controlled_backend import prepare_tiles
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import (
    DistributedAutoencoderKLHunyuan,
)
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner


class _ComponentHunyuanVAE(DistributedAutoencoderKLHunyuan):
    """Build the real decoder without requiring a process group."""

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


def _attach_runner(vae: DistributedAutoencoderKLHunyuan, *, batch_size: int) -> VaeTileRunner:
    device = next(vae.decoder.parameters()).device
    runner = VaeTileRunner(
        runner_id="hunyuan-image3-tiny",
        device=device,
        execute_fn=vae.decoder,
        contract=VaeTileContract(
            operation="decode",
            batching_safe=True,
            capture_safe=False,
            mutable_state="none",
            resident_weights=True,
            weight_generation=0,
        ),
        limits=VaeTileLimits(batch_size=batch_size),
    )
    vae.attach_vae_tile_runner(runner)
    return runner


def _clone_tasks(tasks: list[TileTask]) -> list[TileTask]:
    return [
        TileTask(
            tile_id=task.tile_id,
            grid_coord=task.grid_coord,
            tensor=task.tensor.detach().contiguous().clone(),
            workload=task.workload,
        )
        for task in tasks
    ]


def _oracle_run(tasks: list[TileTask], *, execute_fn, batch_size: int, device: torch.device) -> dict[int, torch.Tensor]:
    """Mirror the runner's compatible grouping + full/tail packing with explicit sync."""
    groups: OrderedDict[tuple, list[TileTask]] = OrderedDict()
    for task in tasks:
        key = VaeTileRunner.batch_key(task)
        groups.setdefault(key, []).append(task)

    outputs: dict[int, torch.Tensor] = {}
    for group in groups.values():
        if batch_size == 1 or len(group) == 1:
            batches = [[task] for task in group]
        else:
            full, tail = divmod(len(group), batch_size)
            batches = [group[i * batch_size : (i + 1) * batch_size] for i in range(full)]
            if tail:
                batches.append(group[full * batch_size :])
        for batch in batches:
            packed = batch[0].tensor if len(batch) == 1 else torch.cat([task.tensor for task in batch], dim=0)
            extents = [task.tensor.shape[0] for task in batch]
            raw = execute_fn(packed)
            torch.accelerator.synchronize(device)
            parts = (
                [raw.detach().clone()]
                if len(extents) == 1
                else [part.detach().clone() for part in raw.split(extents, dim=0)]
            )
            for task, part in zip(batch, parts):
                outputs[task.tile_id] = part
    return outputs


@pytest.mark.core_model
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_hunyuan_eager_runner_matches_native_tiles_and_merge(batch_size: int):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the Hunyuan decoder component test")

    device = torch.device("cuda", torch.accelerator.current_device_index())
    torch.manual_seed(0)
    z = torch.randn(1, 16, 1, 8, 8, device=device, dtype=torch.float32)

    vae = _tiny_hunyuan_vae(device)
    tasks, grid = vae.tile_split(z)
    assert len(tasks) > 1
    assert len({tuple(task.tensor.shape) for task in tasks}) > 1

    runner = _attach_runner(vae, batch_size=batch_size)
    prepare_tiles(runner, tasks)
    runner_outputs = dict(runner.run(tasks))
    oracle_outputs = _oracle_run(
        _clone_tasks(tasks),
        execute_fn=vae.decoder,
        batch_size=batch_size,
        device=device,
    )

    assert set(runner_outputs) == set(oracle_outputs)
    for tile_id, oracle_tile in oracle_outputs.items():
        assert torch.equal(runner_outputs[tile_id], oracle_tile)

    native_tasks = _clone_tasks(tasks)
    native_tile_map = {task.tile_id: vae.tile_exec(task).detach().clone() for task in native_tasks}
    native_merged = vae.tile_merge(
        {task.grid_coord: native_tile_map[task.tile_id] for task in native_tasks},
        grid,
    )
    runner_merged = vae.tile_merge(
        {task.grid_coord: runner_outputs[task.tile_id] for task in tasks},
        grid,
    )
    if batch_size == 1:
        assert torch.equal(runner_merged, native_merged)
    else:
        torch.testing.assert_close(runner_merged, native_merged, rtol=1e-4, atol=1e-5)

    optimized_merged = vae.spatial_tiled_decode(z.detach().clone())
    torch.testing.assert_close(optimized_merged, native_merged, rtol=1e-4, atol=1e-5)
    if batch_size == 1:
        assert runner.last_run["tail_batches"] == 0
        assert torch.equal(optimized_merged, native_merged)
    else:
        assert runner.last_run["full_batches"] + runner.last_run["tail_batches"] >= 1

    saved = {tile_id: value.clone() for tile_id, value in runner_outputs.items()}
    fresh, _ = vae.tile_split(z.detach().clone())
    runner.run(fresh)
    for tile_id, value in runner_outputs.items():
        assert torch.equal(value, saved[tile_id])

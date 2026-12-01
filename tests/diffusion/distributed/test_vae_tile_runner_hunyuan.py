# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Hunyuan decoder component checks for RFC #10537 PR1.

Compares the shared eager runner at K=1 and K>1 against native tiled decode
for tile outputs and the merged image, including edge/tail tiles.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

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
    # GroupNorm in ResnetBlock uses 32 groups, so channel widths must be
    # multiples of 32. Keep ffactor/spatial tiles small for a fast component test.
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
        decoder_identity="hunyuan-image3-tiny",
        device=device,
        decode_fn=vae.decoder,
        contract=VaeTileContract(
            operation="decode",
            batching_safe=True,
            concurrent_safe=False,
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


def _normalize_for_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ref = reference.detach().float()
    cand = candidate.detach().float()
    low = torch.minimum(ref.amin(), cand.amin())
    high = torch.maximum(ref.amax(), cand.amax())
    scale = (high - low).clamp_min(1e-6)
    return (ref - low) / scale, (cand - low) / scale


def _image_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> tuple[float, float, float]:
    ref, cand = _normalize_for_metrics(reference, candidate)
    ref = ref.cpu()
    cand = cand.cpu()
    mae = (ref - cand).abs().mean().item()
    mse = (ref - cand).pow(2).mean().item()
    psnr = float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)
    x = ref[0, :, 0]
    y = cand[0, :, 0]
    c1 = (0.01) ** 2
    c2 = (0.03) ** 2
    mu_x = x.mean(dim=(-2, -1), keepdim=True)
    mu_y = y.mean(dim=(-2, -1), keepdim=True)
    sigma_x = ((x - mu_x) ** 2).mean(dim=(-2, -1), keepdim=True)
    sigma_y = ((y - mu_y) ** 2).mean(dim=(-2, -1), keepdim=True)
    sigma_xy = ((x - mu_x) * (y - mu_y)).mean(dim=(-2, -1), keepdim=True)
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / ((mu_x**2 + mu_y**2 + c1) * (sigma_x + sigma_y + c2))
    ssim = ssim_map.mean().item()
    return mae, ssim, psnr


def _assert_quality(reference: torch.Tensor, candidate: torch.Tensor, *, batch_size: int) -> None:
    assert candidate.shape == reference.shape
    if batch_size == 1:
        assert torch.equal(candidate, reference)
        return
    # Tiny random-weight decoders are not calibrated image outputs. Keep the RFC
    # MAE bound on a normalized view and a relative L-inf check; full MAE/SSIM/
    # PSNR gates on real checkpoints remain a serving-qualification item.
    mae, ssim, psnr = _image_metrics(reference, candidate)
    scale = reference.detach().float().abs().amax().clamp_min(1e-6)
    rel = (candidate.detach().float() - reference.detach().float()).abs().amax() / scale
    assert mae <= 0.03, (mae, ssim, psnr, float(rel))
    assert float(rel) <= 0.05, (mae, ssim, psnr, float(rel))


@pytest.fixture
def deterministic_hunyuan_decode(monkeypatch):
    """Prefer portable, deterministic ops for component equality checks."""
    from vllm_omni.diffusion.models.hunyuan_image3.layers.nvidia import autoencoder_blocks

    def native_group_norm_silu(x, weight, bias, num_groups, eps):
        return torch.nn.functional.silu(torch.nn.functional.group_norm(x, num_groups, weight, bias, eps))

    monkeypatch.setattr(autoencoder_blocks, "fused_group_norm_silu", native_group_norm_silu)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


@pytest.mark.core_model
@pytest.mark.cuda
@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_hunyuan_eager_runner_matches_native_tiles_and_merge(batch_size: int, deterministic_hunyuan_decode):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the Hunyuan decoder component test")

    device = torch.device("cuda", torch.accelerator.current_device_index())
    torch.manual_seed(0)
    # 8x8 latent with tile_latent_min_size=4 and 25% overlap produces edge tiles
    # shorter than the nominal tile size (compatible groups plus tails).
    z = torch.randn(1, 16, 1, 8, 8, device=device, dtype=torch.float32)

    vae = _tiny_hunyuan_vae(device)
    tasks, grid = vae.tile_split(z)
    assert len(tasks) > 1
    assert len({tuple(task.tensor.shape) for task in tasks}) > 1

    # Warm the decoder so cuDNN algorithm picks stabilize before comparisons.
    with torch.inference_mode():
        _ = vae.decoder(_clone_tasks(tasks)[0].tensor)
    torch.accelerator.synchronize(device)

    runner = _attach_runner(vae, batch_size=batch_size)
    runner_outputs = dict(runner.run(_clone_tasks(tasks)))
    # Native reference on the same weights after the same warmup.
    native_tasks = _clone_tasks(tasks)
    native_tile_map = {task.tile_id: vae.tile_exec(task).detach().clone() for task in native_tasks}
    native_merged = vae.tile_merge(
        {task.grid_coord: native_tile_map[task.tile_id] for task in native_tasks},
        grid,
    )

    assert set(runner_outputs) == set(native_tile_map)
    for tile_id, native_tile in native_tile_map.items():
        _assert_quality(native_tile, runner_outputs[tile_id], batch_size=batch_size)

    # spatial_tiled_decode with the attached runner covers split/run/merge.
    optimized_merged = vae.spatial_tiled_decode(z.detach().clone())
    _assert_quality(native_merged, optimized_merged, batch_size=batch_size)
    if batch_size == 1:
        assert runner.last_run["tail_batches"] == 0
    else:
        assert runner.last_run["full_batches"] + runner.last_run["tail_batches"] >= 1

    saved = {tile_id: value.clone() for tile_id, value in runner_outputs.items()}
    _ = runner.run(_clone_tasks(tasks))
    for tile_id, value in runner_outputs.items():
        assert torch.equal(value, saved[tile_id])

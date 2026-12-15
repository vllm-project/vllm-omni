# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Hunyuan serving wiring for ``VaeTileRunner`` (RFC #10537 PR4).

Opt-in: only when ``vae_use_tiling`` is set and either ``vae_tile_batch_size > 1``
or ``vae_tile_graph`` is true. Defaults (K=1, Graph off) keep the native
``tile_exec`` path. N is never a public option; the Worker derives it during
authorized preparation from free device memory minus a conservative reserve.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any, Literal

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_hunyuan import (
    DistributedAutoencoderKLHunyuan,
)
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_admission import DEFAULT_QUALIFIED_STREAM_CAP
from vllm_omni.diffusion.vae_tile_backend import create_vae_tile_backend
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

# Hold back a slice of free memory for denoise activations / other resident work
# that is not yet subtracted from the free-memory snapshot after model load.
DEFAULT_BUDGET_RESERVE_BYTES = 1 * 1024 * 1024 * 1024  # 1 GiB
# Downstream packing / gather / merge headroom included in M_bound (RFC probe).
DEFAULT_PEAK_HEADROOM_BYTES = 1 * 1024 * 1024 * 1024  # 1 GiB


def vae_tile_runner_requested(od_config: Any) -> bool:
    """True when the shared runner should be attached for this stage."""
    if not bool(getattr(od_config, "vae_use_tiling", False)):
        return False
    batch_size = int(getattr(od_config, "vae_tile_batch_size", 1) or 1)
    graph = bool(getattr(od_config, "vae_tile_graph", False))
    return batch_size > 1 or graph


def _latent_channels(vae: DistributedAutoencoderKLHunyuan) -> int:
    cfg = getattr(vae, "config", None)
    channels = getattr(cfg, "latent_channels", None) if cfg is not None else None
    if channels is None:
        return int(getattr(vae, "latent_channels", 16))
    return int(channels)


def _example_latent_hw(od_config: Any, vae: DistributedAutoencoderKLHunyuan) -> tuple[int, int]:
    """Pick a bounded latent H×W for preparation examples."""
    additional = getattr(od_config, "additional_config", None) or {}
    if isinstance(additional, dict):
        h = additional.get("diffusion_kv_profile_height")
        w = additional.get("diffusion_kv_profile_width")
        if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
            # Image size → latent size for Hunyuan ffactor_spatial=16 typical; fall
            # back to treating the values as already-latent if they look small.
            ffactor = int(getattr(getattr(vae, "config", None), "ffactor_spatial", 16) or 16)
            if h >= 64 and w >= 64:
                return max(1, h // ffactor), max(1, w // ffactor)
            return h, w

    max_px = getattr(od_config, "max_generated_image_size", None)
    ffactor = int(getattr(getattr(vae, "config", None), "ffactor_spatial", 16) or 16)
    if isinstance(max_px, int) and max_px > 0:
        side = max(1, max_px // ffactor)
        return side, side

    # Match the component-test latent that produces mixed edge/full tiles.
    tile = int(getattr(vae, "tile_latent_min_size", 8) or 8)
    return tile * 2, tile * 2


def build_hunyuan_example_tiles(
    vae: DistributedAutoencoderKLHunyuan,
    od_config: Any,
    *,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
    operation: Literal["encode", "decode"] = "decode",
    input_dtype: torch.dtype | None = None,
) -> list[list[TileTask]]:
    """One bounded example: local tiles after the same rank assignment as serving."""
    h, w = _example_latent_hw(od_config, vae)
    if operation == "encode":
        # Keep the RGB input single-frame. encode_image_tile restores the temporal view.
        factor = vae.ffactor_spatial
        channels = vae.config.in_channels
        dtype = input_dtype or next(vae.encoder.parameters()).dtype
        sample = torch.zeros(1, channels, 1, h * factor, w * factor, device=device, dtype=dtype)
        tasks, _grid = vae.encode_tile_split(sample)
    else:
        dtype = input_dtype or next(vae.decoder.parameters()).dtype
        z = torch.zeros(1, _latent_channels(vae), 1, h, w, device=device, dtype=dtype)
        tasks, _grid = vae.tile_split(z)
    if world_size > 1 and hasattr(vae, "distributed_executor") and vae.distributed_executor is not None:
        # Prefer the executor's balance so local_work_cap matches P>1 serving.
        balance = getattr(vae.distributed_executor, "_balance_tasks", None)
        if callable(balance):
            assigned = balance(tasks, world_size)
            local = assigned[rank] if rank < len(assigned) else []
            return [list(local) or list(tasks[:1])]
        local = [t for i, t in enumerate(tasks) if i % world_size == rank]
        return [local or list(tasks[:1])]
    return [list(tasks)]


def derive_vae_tile_budget(
    device: torch.device,
    *,
    reserve_bytes: int = DEFAULT_BUDGET_RESERVE_BYTES,
    peak_headroom_bytes: int = DEFAULT_PEAK_HEADROOM_BYTES,
) -> tuple[int, int]:
    """Return ``(limit_bytes, peak_headroom_bytes)`` from post-load free memory."""
    free = int(current_omni_platform.get_free_memory(device))
    limit = max(0, free - max(0, reserve_bytes))
    return limit, max(0, peak_headroom_bytes)


def _make_runner(
    vae: DistributedAutoencoderKLHunyuan,
    operation: Literal["encode", "decode"],
    device: torch.device,
    rank: int,
    batch_size: int,
    enable_graph: bool,
    autocast_dtype: torch.dtype | None,
) -> VaeTileRunner | None:
    backend = create_vae_tile_backend(device, max_streams=DEFAULT_QUALIFIED_STREAM_CAP, enable_graph=enable_graph)
    graph = enable_graph and getattr(backend, "enable_graph", False)
    if enable_graph and not graph:
        logger.warning("VAE tile graphs unavailable for %s on %s, keeping eager execution", operation, device)
        if batch_size == 1:
            return None
    concurrent = backend.max_streams > 1 and (batch_size == 1 or getattr(backend, "allow_batch_and_streams", False))
    # Preserve the original decoder identity for Worker diagnostics.
    identity = "hunyuan-image3" if operation == "decode" else "hunyuan-image3-encode"
    execute: Callable[[torch.Tensor], torch.Tensor]
    if operation == "encode":
        execute = vae.encode_image_tile
    else:
        execute = vae.decoder
    return VaeTileRunner(
        decoder_identity=f"{identity}-rank{rank}",
        device=device,
        decode_fn=execute,
        contract=VaeTileContract(
            operation=operation,
            batching_safe=True,
            concurrent_safe=concurrent,
            capture_safe=graph,
            mutable_state="none",
            resident_weights=True,
            weight_generation=0,
            autocast_dtype=autocast_dtype,
        ),
        limits=VaeTileLimits(batch_size=batch_size, max_streams=DEFAULT_QUALIFIED_STREAM_CAP),
        backend=backend,
    )


def setup_hunyuan_vae_tile_runner(worker: Any) -> dict[str, Any] | None:
    """Prepare both image operations under one Worker gate and device budget.

    A missing module (e.g. decoder-only deployments) needs no resources.
    Publish each runner only after successful admission.
    """
    od_config = getattr(worker, "od_config", None)
    if od_config is None or not vae_tile_runner_requested(od_config):
        return None
    pipeline = getattr(getattr(worker, "model_runner", None), "pipeline", None)
    vae = getattr(pipeline, "vae", None)
    if not isinstance(vae, DistributedAutoencoderKLHunyuan) or not vae.use_spatial_tiling:
        return None

    batch_size = od_config.vae_tile_batch_size
    enable_graph = od_config.vae_tile_graph
    if enable_graph and getattr(od_config, "enforce_eager", False):
        logger.info("Honoring explicit vae_tile_graph for VAE tiles while the stage runs eager")

    executor = getattr(vae, "distributed_executor", None)
    rank = int(getattr(executor, "rank", getattr(worker, "rank", 0)))
    world_size = 1
    if executor is not None and vae.is_distributed_enabled():
        world_size = min(executor.parallel_size, executor.world_size)

    # A worker's budget and gate cover a single device. Avoid offloaded modules.
    runners: list[VaeTileRunner] = []
    device = None
    operations: tuple[Literal["decode", "encode"], ...] = ("decode", "encode")
    for operation in operations:
        module = getattr(vae, "decoder" if operation == "decode" else "encoder", None)
        if module is None:
            continue
        param = next(module.parameters())
        if param.device.type == "meta" or (device is not None and param.device != device):
            continue
        if getattr(worker, "device", None) is not None and param.device != worker.device:
            continue
        device = param.device
        autocast_dtype = getattr(pipeline, "vae_autocast_dtype", None)
        runner = _make_runner(vae, operation, device, rank, batch_size, enable_graph, autocast_dtype)
        if runner is not None:
            runners.append(runner)

    if not runners or device is None:
        return None
    try:
        limit_bytes, peak_headroom = derive_vae_tile_budget(device)
    except NotImplementedError:
        logger.warning("No device memory budget available on %s, keeping native VAE tiling", device)
        return None

    registered: list[VaeTileRunner] = []
    try:
        for runner in runners:
            # Hunyuan conditioning images enter the pipeline in float32 before autocast.
            encode = runner.contract.operation == "encode"
            examples = partial(
                build_hunyuan_example_tiles,
                vae,
                od_config,
                device=device,
                rank=rank,
                world_size=world_size,
                operation="encode" if encode else "decode",
                input_dtype=torch.float32 if encode and runner.contract.autocast_dtype is not None else None,
            )
            worker.register_vae_tile_runner(runner, examples)
            registered.append(runner)
        report = worker.prepare_vae_tile_runners(limit_bytes=limit_bytes, peak_headroom_bytes=peak_headroom)
    except Exception as exc:
        logger.warning("VAE tile preparation failed on %s, keeping native tiling: %s", device, exc)
        for runner in registered:
            _unregister(worker, runner)
        return {"failed": {r.decoder_identity: {"error": str(exc), "report": None} for r in runners}}

    for runner in runners:
        name = runner.decoder_identity
        if name not in report["prepared"]:
            logger.warning("VAE tile preparation declined %s: %s", name, report["failed"].get(name))
            _unregister(worker, runner)
            continue
        if runner.contract.operation == "encode":
            vae.attach_vae_tile_encoder(runner)
        else:
            vae.attach_vae_tile_runner(runner)
        logger.info("Prepared %s K=%d graph=%s N=%d", name, batch_size, runner.contract.capture_safe, runner.selected_n)
    return report


def _unregister(worker: Any, runner: VaeTileRunner) -> None:
    from vllm_omni.diffusion.worker.diffusion_worker import _vae_tile_runtime_of

    _vae_tile_runtime_of(worker).unregister(runner.decoder_identity)

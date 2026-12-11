# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Hunyuan serving wiring for ``VaeTileRunner`` (RFC #10537 PR4).

Opt-in: only when ``vae_use_tiling`` is set and either ``vae_tile_batch_size > 1``
or ``vae_tile_graph`` is true. Defaults (K=1, Graph off) keep the native
``tile_exec`` path. N is never a public option; the Worker derives it during
authorized preparation from free device memory minus a conservative reserve.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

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
        channels = getattr(vae, "latent_channels", 16)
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
    return max(tile * 2, 16), max(tile * 2, 16)


def build_hunyuan_example_tiles(
    vae: DistributedAutoencoderKLHunyuan,
    od_config: Any,
    *,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
) -> list[list[TileTask]]:
    """One bounded example: local tiles after the same rank assignment as serving."""
    h, w = _example_latent_hw(od_config, vae)
    channels = _latent_channels(vae)
    dtype = next(vae.decoder.parameters()).dtype
    z = torch.zeros(1, channels, 1, h, w, device=device, dtype=dtype)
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


def setup_hunyuan_vae_tile_runner(worker: Any) -> dict[str, Any] | None:
    """Attach, register and prepare a Hunyuan decode runner when CLI opts in.

    Returns the prepare report dict, or ``None`` when the runner is not requested
    / not applicable. If admission fails under the current memory budget, the
    runner is detached and unregistered so serving falls back to native tiled
    decode instead of failing startup.
    """
    od_config = getattr(worker, "od_config", None)
    if od_config is None or not vae_tile_runner_requested(od_config):
        return None

    pipeline = getattr(getattr(worker, "model_runner", None), "pipeline", None)
    vae = getattr(pipeline, "vae", None)
    if not isinstance(vae, DistributedAutoencoderKLHunyuan):
        return None
    if not bool(getattr(vae, "use_spatial_tiling", False) or getattr(vae, "use_tiling", False)):
        logger.warning("vae_tile_* requested but Hunyuan tiling is off; skipping shared runner")
        return None

    device = next(vae.decoder.parameters()).device
    if device.type not in ("cuda", "npu"):
        logger.warning("vae_tile_* requested on unsupported device %s; skipping", device)
        return None

    batch_size = max(1, int(getattr(od_config, "vae_tile_batch_size", 1) or 1))
    enable_graph = bool(getattr(od_config, "vae_tile_graph", False))
    if enable_graph and bool(getattr(od_config, "enforce_eager", False)):
        logger.info("Honoring explicit vae_tile_graph=True for VAE tile decode while stage enforce_eager=True")

    backend = create_vae_tile_backend(
        device,
        max_streams=DEFAULT_QUALIFIED_STREAM_CAP,
        enable_graph=enable_graph,
    )
    capture_safe = (
        enable_graph
        and bool(getattr(backend, "enable_graph", False))
        and callable(getattr(backend, "capture_replicas", None))
    )
    if enable_graph and not capture_safe:
        logger.warning(
            "vae_tile_graph=True requested but backend %s on %s does not support graph capture; running eager",
            type(backend).__name__,
            device,
        )
        if batch_size == 1:
            return None

    # Only declare multi-stream concurrency when the backend provides >=2 streams.
    # NPU: K>1 combined with N>1 is not combination-qualified by default.
    concurrent_safe = backend.max_streams >= 2 and not (device.type == "npu" and batch_size > 1)

    # Match decoder weight dtype: do not force fp16 autocast on float32 weights
    # (that would diverge from native tile_exec and break quality gates).
    weight_dtype = next(vae.decoder.parameters()).dtype
    autocast_dtype = weight_dtype if weight_dtype in (torch.float16, torch.bfloat16) else None
    runner = VaeTileRunner(
        decoder_identity=f"hunyuan-image3-rank{getattr(worker, 'rank', 0)}",
        device=device,
        decode_fn=vae.decoder,
        contract=VaeTileContract(
            operation="decode",
            batching_safe=True,
            concurrent_safe=concurrent_safe,
            capture_safe=capture_safe,
            mutable_state="none",
            resident_weights=True,
            weight_generation=0,
            autocast_dtype=autocast_dtype,
        ),
        limits=VaeTileLimits(batch_size=batch_size, max_streams=DEFAULT_QUALIFIED_STREAM_CAP),
        backend=backend,
    )
    vae.attach_vae_tile_runner(runner)

    world_size = int(getattr(getattr(od_config, "parallel_config", None), "vae_patch_parallel_size", 1) or 1)
    rank = int(getattr(worker, "rank", 0) or 0)

    def examples() -> Sequence[Sequence[TileTask]]:
        return build_hunyuan_example_tiles(vae, od_config, device=device, rank=rank, world_size=max(1, world_size))

    worker.register_vae_tile_runner(runner, examples)
    limit_bytes, peak_headroom = derive_vae_tile_budget(device)
    try:
        report = worker.prepare_vae_tile_runners(limit_bytes=limit_bytes, peak_headroom_bytes=peak_headroom)
    except Exception as exc:
        logger.warning(
            "Hunyuan VaeTileRunner preparation failed (limit_bytes=%d headroom=%d); "
            "detaching runner and falling back to native tiled decode: %s",
            limit_bytes,
            peak_headroom,
            exc,
        )
        _detach_and_unregister(worker, vae, runner)
        return {"failed": {runner.decoder_identity: {"error": str(exc), "report": None}}}
    if report.get("failed"):
        logger.warning(
            "Hunyuan VaeTileRunner admission failed (limit_bytes=%d headroom=%d); "
            "detaching runner and falling back to native tiled decode: %s",
            limit_bytes,
            peak_headroom,
            report["failed"],
        )
        _detach_and_unregister(worker, vae, runner)
        return report
    logger.info(
        "Hunyuan VaeTileRunner prepared: K=%d graph=%s selected_n=%s limit_bytes=%d headroom=%d report=%s",
        batch_size,
        capture_safe,
        getattr(runner, "selected_n", None),
        limit_bytes,
        peak_headroom,
        report,
    )
    return report


def _detach_and_unregister(worker: Any, vae: DistributedAutoencoderKLHunyuan, runner: VaeTileRunner) -> None:
    vae.attach_vae_tile_runner(None)
    unregister = getattr(worker, "unregister_vae_tile_runner", None)
    if callable(unregister):
        unregister(runner.decoder_identity)
    else:
        from vllm_omni.diffusion.worker.diffusion_worker import _vae_tile_runtime_of

        _vae_tile_runtime_of(worker).unregister(runner.decoder_identity)

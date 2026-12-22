# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register opt-in image tile operations under a shared Worker budget."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_backend import create_vae_tile_backend, packed_signature
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import DistributedVaeMixin
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

logger = init_logger(__name__)

DEFAULT_BUDGET_RESERVE_BYTES = 1 * 1024 * 1024 * 1024
DEFAULT_PEAK_HEADROOM_BYTES = 1 * 1024 * 1024 * 1024


def _profile_hw(config: OmniDiffusionConfig) -> tuple[int, int]:
    profile = getattr(config, "additional_config", None)
    if isinstance(profile, dict):
        h, w = profile.get("diffusion_kv_profile_height"), profile.get("diffusion_kv_profile_width")
        if isinstance(h, int) and isinstance(w, int) and min(h, w) > 0:
            return h, w
    return 1024, 1024


def _image_shape(vae: Any, operation: str, h: int, w: int) -> tuple[int, ...]:
    cfg = vae.config
    if operation == "encode":
        channels = cfg.in_channels
    else:
        channels = getattr(cfg, "latent_channels", None) or vae.latent_channels
        factor = getattr(cfg, "ffactor_spatial", None)
        if factor is None:
            factor = 1 << (len(cfg.block_out_channels) - 1)
        h, w = max(1, h // factor), max(1, w // factor)
    if vae.tile_input_ndim == 4:
        return 1, channels, h, w
    if vae.tile_input_ndim == 5:
        return 1, channels, 1, h, w
    raise ValueError("Image tiles require four or five dimensions")


def build_image_example_tiles(
    vae: Any,
    od_config: OmniDiffusionConfig,
    *,
    device: torch.device,
    operation: Literal["encode", "decode"] = "decode",
    input_dtype: torch.dtype | None = None,
) -> list[list[TileTask]]:
    """One bounded example: local tiles after the same rank assignment as serving."""
    distributed = vae.is_distributed_enabled()
    if distributed and vae.distributed_executor.rank >= vae.distributed_executor.parallel_size:
        return [[]]
    h, w = _profile_hw(od_config)
    if input_dtype is None:
        module = vae.encoder if operation == "encode" else vae.decoder
        input_dtype = next(module.parameters()).dtype
    build = getattr(vae, "build_tile_example", None)
    if build is None:
        sample = torch.zeros(_image_shape(vae, operation, h, w), device=device, dtype=input_dtype)
    else:
        sample = build(operation, h, w, device=device, dtype=input_dtype)
    setattr(vae, f"_tile_{operation}_profile", packed_signature(sample))
    split = vae.encode_tile_split if operation == "encode" else vae.tile_split
    tasks, _ = split(sample)
    if distributed:
        tasks = vae.distributed_executor.local_tasks(tasks)
    return [tasks]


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


_TileExamples = Callable[[], list[list[TileTask]]]


def setup_vae_tile_runners(worker: DiffusionWorker) -> dict[str, Any] | None:
    """Resolve the loaded model's tile bindings only for opt-in stages."""
    config = getattr(worker, "od_config", None)
    if config is None or not getattr(config, "vae_use_tiling", False):
        return None
    if not (config.vae_tile_auto_batch or config.vae_tile_graph):
        return None

    pipeline = getattr(getattr(worker, "model_runner", None), "pipeline", None)
    vae = getattr(pipeline, "vae", None)
    if vae is None or not getattr(vae, "use_spatial_tiling", True):
        return None
    if config.vae_tile_graph and getattr(config, "enforce_eager", False):
        logger.info("Honoring explicit vae_tile_graph for VAE tiles while the stage runs eager")

    bindings = _build_tile_bindings(worker, vae, pipeline)
    return _prepare_and_attach(worker, vae, bindings)


def _build_tile_bindings(worker: DiffusionWorker, vae: Any, pipeline: Any) -> dict[VaeTileRunner, _TileExamples]:
    config = worker.od_config
    generation = getattr(vars(worker).get("_vae_tile_runtime"), "generation", 0)
    rank = getattr(getattr(vae, "distributed_executor", None), "rank", getattr(worker, "rank", 0))
    autocast_dtype = getattr(pipeline, "vae_autocast_dtype", None)
    device = getattr(worker, "device", None)
    bindings: dict[VaeTileRunner, _TileExamples] = {}
    name = getattr(vae, "tile_runner_name", type(vae).__name__)
    operation: Literal["decode", "encode"]
    for operation in ("decode", "encode"):
        if not getattr(vae, f"supports_tile_batch_{operation}", False):
            continue
        module = getattr(vae, "decoder" if operation == "decode" else "encoder", None)
        if module is None:
            continue
        param = next(module.parameters(), None)
        if param is None or param.device.type == "meta" or (device is not None and param.device != device):
            continue
        device = param.device
        backend = create_vae_tile_backend(device, enable_graph=config.vae_tile_graph)
        if config.vae_tile_graph and not backend.enable_graph:
            logger.warning("VAE tile graphs unavailable for %s on %s", operation, device)
            if not config.vae_tile_auto_batch:
                continue

        runner = VaeTileRunner(
            runner_id=f"{name}-rank{rank}" if operation == "decode" else f"{name}-encode-rank{rank}",
            device=device,
            execute_fn=getattr(vae, f"{operation}_tile_batch", module),
            contract=VaeTileContract(
                operation=operation,
                batching_safe=True,
                capture_safe=config.vae_tile_graph,
                mutable_state="none",
                resident_weights=True,
                weight_generation=generation,
                autocast_dtype=autocast_dtype,
            ),
            limits=VaeTileLimits(batch_size="auto" if config.vae_tile_auto_batch else 1),
            backend=backend,
        )
        bindings[runner] = partial(
            build_image_example_tiles,
            vae,
            config,
            device=device,
            operation=operation,
            input_dtype=vae.tile_input_dtype(operation, config, autocast_dtype) or param.dtype,
        )
    return bindings


def _retire_before_fallback(worker: DiffusionWorker, runner_ids: set[str]) -> None:
    if not runner_ids:
        return
    try:
        worker.unregister_vae_tile_runners(runner_ids)
    except Exception as exc:
        raise RuntimeError("Cannot safely fall back to native VAE tiling: runner cleanup failed") from exc


def _tile_budget(worker: DiffusionWorker, device: torch.device) -> tuple[int, int] | None:
    try:
        limit, headroom = derive_vae_tile_budget(device)
    except NotImplementedError:
        logger.warning("No VAE tile budget available on %s", device)
        return None
    config = getattr(worker, "od_config", None)
    if (
        getattr(config, "diffusion_kv_mode", None) == DiffusionKVCacheMode.PAGED_SCHEDULER
        and getattr(worker.model_runner, "kv_cache_config", None) is None
    ):
        cache = getattr(getattr(worker, "vllm_config", None), "cache_config", config)
        limit -= max(0, getattr(cache, "kv_cache_memory_bytes", None) or 0)
    if limit <= headroom:
        logger.warning("Insufficient VAE tile budget on %s", device)
        return None
    return limit, headroom


def reprepare_vae_tile_runners(worker: DiffusionWorker) -> None:
    """Refresh existing registrations only after a successful weight restore."""
    try:
        budget = _tile_budget(worker, worker.device)
        if budget is not None:
            report = worker.prepare_vae_tile_runners(*budget)
            if report["failed"]:
                logger.warning("VAE tile re-preparation declined: %s", report["failed"])
    except Exception:
        logger.exception("VAE tile re-preparation failed after weight restore")


def _prepare_and_attach(
    worker: DiffusionWorker, vae: DistributedVaeMixin, bindings: dict[VaeTileRunner, _TileExamples]
) -> dict[str, Any] | None:
    """Prepare under one Worker gate and publish only the admitted operations."""
    if not bindings:
        return None
    device = next(iter(bindings)).device
    budget = _tile_budget(worker, device)
    if budget is None:
        return None
    limit_bytes, peak_headroom = budget

    registered: set[str] = set()
    try:
        for runner, examples in bindings.items():
            worker.register_vae_tile_runner(runner, examples)
            registered.add(runner.runner_id)
        report = worker.prepare_vae_tile_runners(limit_bytes=limit_bytes, peak_headroom_bytes=peak_headroom)
    except Exception as exc:
        _retire_before_fallback(worker, registered)
        logger.warning("VAE tile preparation failed on %s, keeping native tiling: %s", device, exc)
        return {"failed": {r.runner_id: {"error": str(exc), "report": None} for r in bindings}}

    _retire_before_fallback(worker, registered.difference(report["prepared"]))
    for runner in bindings:
        name = runner.runner_id
        if name not in report["prepared"]:
            logger.warning("VAE tile preparation declined %s: %s", name, report["failed"].get(name))
            continue
        vae.attach_vae_tile_runner(runner)
        sizes = report["prepared"][name]["batch_sizes"]
        logger.info("Prepared %s graph=%s sizes=%s", name, runner.contract.capture_safe, sizes)
    return report

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Register opt-in image tile operations under a shared Worker budget."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.distributed.autoencoders.distributed_vae_executor import TileTask
from vllm_omni.diffusion.vae_tile_backend import create_vae_tile_backend
from vllm_omni.diffusion.vae_tile_runner import VaeTileContract, VaeTileLimits, VaeTileRunner
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.worker.diffusion_worker import DiffusionWorker

logger = init_logger(__name__)

DEFAULT_BUDGET_RESERVE_BYTES = 1 * 1024 * 1024 * 1024
DEFAULT_PEAK_HEADROOM_BYTES = 1 * 1024 * 1024 * 1024


def vae_tile_runner_requested(od_config: OmniDiffusionConfig) -> bool:
    """True when the shared runner should be attached for this stage."""
    return bool(getattr(od_config, "vae_use_tiling", False))


def _latent_channels(vae: Any) -> int:
    cfg = getattr(vae, "config", None)
    channels = getattr(cfg, "latent_channels", None) if cfg is not None else None
    if channels is None:
        return int(getattr(vae, "latent_channels", 16))
    return int(channels)


def _example_latent_hw(od_config: OmniDiffusionConfig, vae: Any) -> tuple[int, int]:
    """Convert the pixel profile or the default 1024×1024 image to latent dimensions."""
    additional = getattr(od_config, "additional_config", None) or {}
    ffactor = vae.config.ffactor_spatial
    if isinstance(additional, dict):
        h = additional.get("diffusion_kv_profile_height")
        w = additional.get("diffusion_kv_profile_width")
        if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
            return max(1, h // ffactor), max(1, w // ffactor)

    side = max(1, 1024 // ffactor)
    return side, side


def build_image_example_tiles(
    vae: Any,
    od_config: OmniDiffusionConfig,
    *,
    device: torch.device,
    operation: Literal["encode", "decode"] = "decode",
    input_dtype: torch.dtype | None = None,
) -> list[list[TileTask]]:
    """One bounded example: local tiles after the same rank assignment as serving."""
    h, w = _example_latent_hw(od_config, vae)
    if operation == "encode":
        factor = vae.config.ffactor_spatial
        channels = vae.config.in_channels
        dtype = input_dtype or next(vae.encoder.parameters()).dtype
        sample = torch.zeros(1, channels, 1, h * factor, w * factor, device=device, dtype=dtype)
        tasks, _grid = vae.encode_tile_split(sample)
    else:
        dtype = input_dtype or next(vae.decoder.parameters()).dtype
        z = torch.zeros(1, _latent_channels(vae), 1, h, w, device=device, dtype=dtype)
        tasks, _grid = vae.tile_split(z)
    executor = getattr(vae, "distributed_executor", None)
    if executor is not None and vae.is_distributed_enabled():
        return [executor.local_tasks(tasks) or tasks[:1]]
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


@dataclass(frozen=True)
class _TileBinding:
    runner: VaeTileRunner
    examples: Callable[[], list[list[TileTask]]]
    attach: Callable[[VaeTileRunner], None]


def _bindings(
    vae: Any,
    config: OmniDiffusionConfig,
    rank: int,
    device: torch.device | None,
    autocast_dtype: torch.dtype | None,
) -> list[_TileBinding]:
    """Resolve model callbacks and example dtypes before registering any work."""
    bindings = []
    name = getattr(vae, "tile_runner_name", type(vae).__name__)
    operation: Literal["decode", "encode"]
    for operation in ("decode", "encode"):
        if not getattr(vae, f"supports_tile_batch_{operation}", False):
            continue
        module = getattr(vae, "decoder" if operation == "decode" else "encoder", None)
        if module is None:
            continue
        param = next(module.parameters(), None)
        if param is None:
            continue
        if param.device.type == "meta" or (device is not None and param.device != device):
            continue
        device = param.device
        backend = create_vae_tile_backend(device, enable_graph=config.vae_tile_graph)
        if config.vae_tile_graph and not backend.enable_graph:
            logger.warning("VAE tile graphs unavailable for %s on %s", operation, device)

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
                weight_generation=0,
                autocast_dtype=autocast_dtype,
            ),
            limits=VaeTileLimits(batch_size="auto"),
            backend=backend,
            native_fallback=True,
        )
        examples = partial(
            build_image_example_tiles,
            vae,
            config,
            device=device,
            operation=operation,
            input_dtype=vae.tile_input_dtype(operation, config, autocast_dtype),
        )
        attach = vae.attach_vae_tile_runner if operation == "decode" else vae.attach_vae_tile_encoder
        bindings.append(_TileBinding(runner, examples, attach))
    return bindings


def _retire_before_fallback(worker: DiffusionWorker, runner_ids: set[str]) -> None:
    if not runner_ids:
        return
    try:
        worker.unregister_vae_tile_runners(runner_ids)
    except Exception as exc:
        raise RuntimeError("Cannot safely fall back to native VAE tiling: runner cleanup failed") from exc


def _prepare_and_attach(worker: DiffusionWorker, bindings: list[_TileBinding]) -> dict[str, Any] | None:
    """Prepare under one Worker gate and publish only the admitted operations."""
    if not bindings:
        return None
    device = bindings[0].runner.device
    try:
        limit_bytes, peak_headroom = derive_vae_tile_budget(device)
    except NotImplementedError:
        logger.warning("No device memory budget available on %s, keeping native VAE tiling", device)
        return None

    if limit_bytes <= peak_headroom:
        logger.warning("Insufficient VAE tile budget on %s, keeping native tiling", device)
        return None

    registered: set[str] = set()
    try:
        for binding in bindings:
            worker.register_vae_tile_runner(binding.runner, binding.examples)
            registered.add(binding.runner.runner_id)
        report = worker.prepare_vae_tile_runners(limit_bytes=limit_bytes, peak_headroom_bytes=peak_headroom)
    except Exception as exc:
        _retire_before_fallback(worker, registered)
        logger.warning("VAE tile preparation failed on %s, keeping native tiling: %s", device, exc)
        return {"failed": {b.runner.runner_id: {"error": str(exc), "report": None} for b in bindings}}

    _retire_before_fallback(worker, registered.difference(report["prepared"]))
    for binding in bindings:
        runner = binding.runner
        name = runner.runner_id
        if name not in report["prepared"]:
            logger.warning("VAE tile preparation declined %s: %s", name, report["failed"].get(name))
            continue
        binding.attach(runner)
        logger.info(
            "Prepared %s K=%s graph=%s sizes=%s",
            name,
            runner.limits.batch_size,
            runner.contract.capture_safe,
            report["prepared"][name]["batch_sizes"],
        )
    return report


def setup_vae_tile_runners(worker: DiffusionWorker) -> dict[str, Any] | None:
    """Resolve the loaded model's tile bindings only for opt-in stages."""
    config = getattr(worker, "od_config", None)
    if config is None or not vae_tile_runner_requested(config):
        return None

    pipeline = getattr(getattr(worker, "model_runner", None), "pipeline", None)
    vae = getattr(pipeline, "vae", None)
    if vae is None or not getattr(vae, "use_spatial_tiling", True):
        return None
    if config.vae_tile_graph and getattr(config, "enforce_eager", False):
        logger.info("Honoring explicit vae_tile_graph for VAE tiles while the stage runs eager")

    rank = getattr(getattr(vae, "distributed_executor", None), "rank", getattr(worker, "rank", 0))
    autocast_dtype = getattr(pipeline, "vae_autocast_dtype", None)
    bindings = _bindings(vae, config, int(rank), getattr(worker, "device", None), autocast_dtype)
    return _prepare_and_attach(worker, bindings)

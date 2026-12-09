# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Torch Tweak backend selection for diffusion pipelines on Intel GPUs.

Torch Tweak measures XPU graphs, Torch Inductor, and eager on the first call with each input
shape and keeps the fastest one for that shape. It replaces torch.compile for the stage, and
``enforce_eager`` turns both off. Enable it with ``additional_config={"torch_tweak": {}}``.

``modules`` lists the pipeline methods to tune, such as ``"unet"`` or ``"vae.decode"``.
It defaults to the forward of the DiT modules.
The selections are shared through ``TORCH_TWEAK_CACHE_DIR``, so a restarted server skips tuning.
"""

import inspect
from typing import Any

import torch
import torch.nn as nn
from vllm.logger import init_logger

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.offloader.config import offload_enabled
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

DEFAULT_DIT_MODULES = ("transformer", "transformer_2")


class _Method(nn.Module):
    """Holds `module` as a child and runs its bound `method`, so the tuned graph covers only that method."""

    def __init__(self, module: nn.Module, method: str) -> None:
        super().__init__()
        self.module = module
        self._method = getattr(module, method)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self._method(*args, **kwargs)


def tune_with_torch_tweak(pipeline: nn.Module, od_config: OmniDiffusionConfig, device: torch.device) -> bool:
    """Routes the configured methods of pipeline through Torch Tweak. Returns False when it is not enabled."""
    settings = od_config.additional_config.get("torch_tweak")
    if settings is None:
        return False
    _check_supported(od_config)

    import torch_tweak.torch as tt

    targets = settings.get("modules") or getattr(pipeline, "_dit_modules", None) or DEFAULT_DIT_MODULES
    tuned = []
    for target in targets:
        attr_name, _, method = target.partition(".")
        module = getattr(pipeline, attr_name, None)
        if module is None:
            continue
        method = method or "forward"
        tuned_method = tt.OnlineTunedModule(_Method(module, method), target, device=device)
        # Pipelines and hooks read `inspect.signature(module.forward)` to decide which arguments to pass.
        tuned_method.__signature__ = inspect.signature(getattr(module, method))
        # An instance attribute shadows the class method, and `nn.Module.__call__` still runs the hooks.
        setattr(module, method, tuned_method)
        tuned.append(target)
    logger.info("Torch Tweak tunes %s on the first call with each shape.", tuned)
    return True


def _check_supported(od_config: OmniDiffusionConfig) -> None:
    if not current_omni_platform.is_xpu():
        raise ValueError(f"Torch Tweak requires an Intel XPU, not {current_omni_platform.device_type}")
    # Each rank tunes on its own and may select another backend, so collectives inside the module would deadlock.
    if od_config.parallel_config.world_size > 1:
        raise ValueError("Torch Tweak requires a single-GPU diffusion stage")
    # Offloading moves weights between calls. A replayed XPU graph reads the addresses it captured.
    if offload_enabled(od_config):
        raise ValueError("Torch Tweak does not support CPU offloading")
    # A recorded XPU graph replays every block that a cache backend would skip.
    if od_config.cache_backend not in (None, "none"):
        raise ValueError("Torch Tweak requires cache_backend='none'")
    # The denoise graph would capture the tuned backend, and an XPU graph cannot be captured inside another.
    if od_config.diffusion_use_graph:
        raise ValueError("Torch Tweak requires diffusion_use_graph=False")
    if getattr(od_config.diffusion_attention_config, "strategy", None) is not None:
        raise ValueError("Torch Tweak does not support attention strategies")

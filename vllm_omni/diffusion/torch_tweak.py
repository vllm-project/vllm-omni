# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Torch Tweak backend selection for diffusion pipelines on Intel GPUs.

Torch Tweak measures XPU graphs, Torch Inductor, OpenVINO, and eager for each input shape and keeps
the fastest one for that shape. It replaces torch.compile for the stage, and ``enforce_eager`` turns
both off. Enable it with ``additional_config={"torch_tweak": {}}``.

The first request with a new shape runs eager. Once the engine has had no work for ``idle_seconds``,
it tunes one waiting shape at a time. A request that arrives during a tune waits for that shape.
``tune_on_call: true`` tunes inside the first request with each shape instead.
Startup warm-up and memory profiling requests never tune their shapes.

``modules`` lists the pipeline methods to tune, such as ``"unet"`` or ``"vae.decode"``.
It defaults to the modules in the pipeline's ``_torch_tweak_modules``.
``max_active_shapes``, ``max_active_weight_copies``, and ``max_pending_shapes`` pass to every
tuned module and default to the Torch Tweak defaults.
Each idle tune logs the free device memory before and after it. With ``min_free_memory_gib`` set,
tuning stops until restart once less memory is free, and a module whose tune leaves less is reset to eager.
The selections are shared through ``TORCH_TWEAK_CACHE_DIR``, so a restarted server restores them.
"""

import inspect
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from vllm.logger import init_logger
from vllm.utils.mem_utils import GiB_bytes, format_gib

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.offloader.config import offload_enabled
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from torch_tweak.torch import OnlineTunedModule

logger = init_logger(__name__)

_MODULE_LIMITS = ("max_active_shapes", "max_active_weight_copies", "max_pending_shapes")


@dataclass(frozen=True)
class TorchTweakSettings:
    """The `additional_config["torch_tweak"]` mapping of a stage."""

    modules: tuple[str, ...] | None = None
    tune_on_call: bool = False
    idle_seconds: float = 5.0
    max_active_shapes: int | None = None
    max_active_weight_copies: int | None = None
    max_pending_shapes: int | None = None
    min_free_memory_gib: float | None = None

    @classmethod
    def from_config(cls, od_config: OmniDiffusionConfig) -> "TorchTweakSettings | None":
        """Returns None when the stage does not use Torch Tweak."""
        settings = (getattr(od_config, "additional_config", None) or {}).get("torch_tweak")
        if settings is None or od_config.enforce_eager:
            return None
        if not isinstance(settings, Mapping):
            raise TypeError(f"additional_config.torch_tweak must be a mapping, got {type(settings).__name__}")
        unknown = sorted(set(settings) - {field.name for field in fields(cls)})
        if unknown:
            raise ValueError(f"Unknown Torch Tweak settings: {unknown}")
        settings = dict(settings)
        modules = settings.get("modules")
        if modules is not None:
            if isinstance(modules, str) or not isinstance(modules, Sequence):
                raise ValueError(f"Torch Tweak modules must be a list of names, got {modules!r}")
            settings["modules"] = tuple(modules)
        return cls(**settings)

    def __post_init__(self) -> None:
        if self.modules is not None and not (self.modules and all(isinstance(target, str) for target in self.modules)):
            raise ValueError(f"Torch Tweak modules must be a list of names, got {self.modules}")
        if not isinstance(self.tune_on_call, bool):
            raise ValueError(f"Torch Tweak tune_on_call must be a bool, got {self.tune_on_call!r}")
        if not _is_positive_number(self.idle_seconds):
            raise ValueError(f"Torch Tweak idle_seconds must be a positive number, got {self.idle_seconds!r}")
        if self.min_free_memory_gib is not None and not _is_positive_number(self.min_free_memory_gib):
            raise ValueError(
                f"Torch Tweak min_free_memory_gib must be a positive number, got {self.min_free_memory_gib!r}"
            )
        if self.min_free_memory_gib is not None and self.tune_on_call:
            raise ValueError("Torch Tweak checks min_free_memory_gib only when it tunes idle, not with tune_on_call")
        for name in _MODULE_LIMITS:
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                raise ValueError(f"Torch Tweak {name} must be an integer of at least 1, got {value!r}")

    @property
    def idle_tuning_seconds(self) -> float | None:
        """Seconds without work before the engine tunes a waiting shape, or None when calls tune."""
        return None if self.tune_on_call else self.idle_seconds


def _is_positive_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value) and value > 0


class _Method(nn.Module):
    """Holds `module` as a child and runs its bound `method`, so the tuned graph covers only that method."""

    def __init__(self, module: nn.Module, method: str) -> None:
        super().__init__()
        self.module = module
        self._method = getattr(module, method)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self._method(*args, **kwargs)


class TorchTweakModules:
    """The tuned methods of one pipeline, by target name in `modules` order."""

    def __init__(
        self,
        modules: "dict[str, OnlineTunedModule]",
        device: torch.device,
        min_free_bytes: int | None = None,
    ) -> None:
        self._modules = modules
        self._device = device
        self._min_free_bytes = min_free_bytes
        self._stopped: set[str] = set()
        self._stopped_scopes = ExitStack()

    @property
    def pending_shapes(self) -> int:
        """The shapes that wait for `tune_one`."""
        return sum(module.pending_shapes for name, module in self._modules.items() if name not in self._stopped)

    @contextmanager
    def untuned(self) -> Iterator[None]:
        """Runs the calls inside the block without tuning their new shapes."""
        with ExitStack() as stack:
            for module in self._modules.values():
                stack.enter_context(module.untuned())
            yield

    def tune_one(self) -> int:
        """Restores or tunes one waiting shape of the first module that has one. Returns the shapes still waiting."""
        for name, module in self._modules.items():
            if name in self._stopped or not module.pending_shapes:
                continue
            free_before = self._free_bytes()
            if self._below_floor(free_before):
                logger.warning(
                    "Torch Tweak stops tuning until restart: %s GiB free is below min_free_memory_gib. "
                    "Lower max_active_shapes or max_active_weight_copies to leave more.",
                    format_gib(free_before),
                )
                for stopped in self._modules:
                    self._stop(stopped)
                break
            start = time.monotonic()
            try:
                module.tune_pending(max_shapes=1)
            except Exception:
                logger.warning(
                    "Torch Tweak stops tuning %s after an error, because it requeues the failed shape",
                    name,
                    exc_info=True,
                )
                self._stop(name)
                break
            free_after = self._free_bytes()
            logger.info(
                "Torch Tweak tuned a shape of %s in %.1f s. %d shapes wait. Free memory %s GiB before, %s GiB after.",
                name,
                time.monotonic() - start,
                module.pending_shapes,
                format_gib(free_before),
                format_gib(free_after),
            )
            if self._below_floor(free_after):
                logger.warning(
                    "Torch Tweak resets %s to eager: %s GiB free is below min_free_memory_gib.",
                    name,
                    format_gib(free_after),
                )
                module.reset()
                self._stop(name)
            break
        return self.pending_shapes

    def _stop(self, name: str) -> None:
        if name not in self._stopped:
            self._stopped.add(name)
            self._stopped_scopes.enter_context(self._modules[name].untuned())

    def _free_bytes(self) -> int:
        current_omni_platform.empty_cache()
        return current_omni_platform.get_free_memory(self._device)

    def _below_floor(self, free_bytes: int) -> bool:
        return self._min_free_bytes is not None and free_bytes < self._min_free_bytes


def tune_with_torch_tweak(
    pipeline: nn.Module, od_config: OmniDiffusionConfig, device: torch.device
) -> TorchTweakModules | None:
    """Routes the configured methods of pipeline through Torch Tweak.

    Returns None when it is not enabled.
    """
    settings = TorchTweakSettings.from_config(od_config)
    if settings is None:
        return None
    _check_supported(od_config)

    import torch_tweak.torch as tt

    limits = {name: getattr(settings, name) for name in _MODULE_LIMITS if getattr(settings, name) is not None}
    targets = settings.modules or getattr(pipeline, "_torch_tweak_modules", None)
    if not targets:
        raise ValueError(
            f"{type(pipeline).__name__} declares no Torch Tweak modules. "
            "Set torch_tweak.modules to modules that read no request state from the forward context, "
            "because an idle tune runs without it."
        )
    resolved_targets: dict[str, tuple[nn.Module, str]] = {}
    for target in targets:
        resolved = _resolve_method(pipeline, target)
        if resolved is None:
            raise ValueError(f"Torch Tweak cannot find the module {target!r} in {type(pipeline).__name__}")
        overlapping = next(
            (
                other
                for other, (other_module, _) in resolved_targets.items()
                if _contains(resolved[0], other_module) or _contains(other_module, resolved[0])
            ),
            None,
        )
        if overlapping is not None:
            raise ValueError(
                f"Torch Tweak modules {overlapping!r} and {target!r} overlap. "
                "A module inside another tuned module would run inside its candidates, such as an XPU graph capture."
            )
        resolved_targets[target] = resolved
    tuned = {}
    for target, (module, method) in resolved_targets.items():
        tuned[target] = tt.OnlineTunedModule(
            _Method(module, method), target, device=device, tune_on_call=settings.tune_on_call, **limits
        )
        tuned[target].__signature__ = inspect.signature(getattr(module, method))
        setattr(module, method, tuned[target])
    logger.info(
        "Torch Tweak tunes %s %s with limits %s.",
        list(tuned),
        "on the first call with each shape" if settings.tune_on_call else "when the engine is idle",
        limits or "at their defaults",
    )
    min_free_bytes = None if settings.min_free_memory_gib is None else int(settings.min_free_memory_gib * GiB_bytes)
    return TorchTweakModules(tuned, device, min_free_bytes)


def _resolve_method(pipeline: nn.Module, target: str) -> tuple[nn.Module, str] | None:
    """Resolves a dotted `target` to a module and its method: `forward` of a module path, or a named method."""
    owner = pipeline
    names = target.split(".")
    for index, name in enumerate(names):
        child = getattr(owner, name, None)
        if isinstance(child, nn.Module):
            owner = child
        elif index == len(names) - 1 and index > 0 and callable(child):
            return owner, name
        else:
            return None
    return owner, "forward"


def _contains(outer: nn.Module, inner: nn.Module) -> bool:
    return any(module is inner for module in outer.modules())


def _check_supported(od_config: OmniDiffusionConfig) -> None:
    if not current_omni_platform.is_xpu():
        raise ValueError(f"Torch Tweak requires an Intel XPU, not {current_omni_platform.device_type}")
    conflicts = {
        "a single-GPU stage: each rank may select another backend around its collectives": (
            od_config.parallel_config.world_size > 1
        ),
        "no CPU offloading: a replayed XPU graph reads the weight addresses it captured": offload_enabled(od_config),
        "no sleep mode: sleep releases the weights its backends read": od_config.enable_sleep_mode,
        "no weight transfer: an update changes the weights its backends read": (
            getattr(od_config, "weight_transfer_config", None) is not None
        ),
        "no MixFusion: its chunked module calls were never tuned": getattr(od_config, "enable_mixfusion", False),
        "cache_backend='none': a replayed XPU graph runs every block a cache would skip": (
            od_config.cache_backend not in (None, "none")
        ),
        "diffusion_use_graph=False: an XPU graph cannot be captured inside another": od_config.diffusion_use_graph,
        "no attention strategies": getattr(od_config.diffusion_attention_config, "strategy", None) is not None,
        "no diffusion_attention_schedule: an idle tune runs without the request's schedule": (
            od_config.diffusion_attention_schedule is not None
        ),
        "no diffusion_kv_mode='paged_scheduler': an idle tune runs without the request's pages": (
            od_config.diffusion_kv_mode is DiffusionKVCacheMode.PAGED_SCHEDULER
        ),
    }
    for requirement, conflict in conflicts.items():
        if conflict:
            raise ValueError(f"Torch Tweak requires {requirement}")

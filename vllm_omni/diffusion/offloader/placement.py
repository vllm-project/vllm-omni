# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Load-time placement for diffusion components.

Every pipeline materializes its components (text encoders, VaE, DiT) on the
host and then moves them to the serving device. Two things go wrong on small
devices:

* the move happens before that component's offload hooks exist, so a component
  selected for offload must stay on the host until the hooks stream it;
* a component that is *not* selected can still be larger than the device, and
  the failure surfaces as a raw CUDA OOM after the whole checkpoint has been
  read and partially moved.

:func:`place_component` centralizes both: it keeps offloaded components on the
host, and otherwise checks the component's weight footprint against the
device's free memory and raises :class:`ComponentFitError` with the config that
would make it fit. The check is a lower bound: it covers resident weights, not
the activation working set of the first forward, so the existing OOM handling
stays in place behind it.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.offloader.config import resolve_offload
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

logger = init_logger(__name__)

SKIP_FIT_CHECK_ENV = "VLLM_OMNI_SKIP_FIT_CHECK"
TIGHT_FIT_RATIO = 0.9

_GIB = float(1 << 30)


class ComponentFitError(ValueError):
    """A component's weights do not fit on the serving device."""

    def __init__(
        self,
        component: str,
        needed_bytes: int,
        free_bytes: int,
        total_bytes: int,
        device: torch.device,
        model: str | None,
    ):
        self.component = component
        self.needed_bytes = needed_bytes
        self.free_bytes = free_bytes
        self.total_bytes = total_bytes
        self.device = device
        self.model = model
        where = f" for {model}" if model else ""
        super().__init__(
            f"Cannot place {component} on {device}{where}: {needed_bytes / _GIB:.1f} GiB of weights "
            f"exceeds {free_bytes / _GIB:.1f} GiB free of {total_bytes / _GIB:.1f} GiB. Options:\n"
            f'  - stream it:  --diffusion-offload-config \'{{"mode":"layer","components":["{component}"]}}\'\n'
            f'  - swap it:    --diffusion-offload-config \'{{"mode":"module","components":["{component}"]}}\'\n'
            "  - quantize it (docs/user_guide/quantization/fp8.md)\n"
            "  - or edit stages[].diffusion_offload_config in your --deploy-config YAML\n"
            f"Set {SKIP_FIT_CHECK_ENV}=1 to bypass this check (not recommended)."
        )


def component_weight_bytes(module: nn.Module) -> int:
    """Resident parameter and buffer bytes in their current dtype."""
    total = 0
    for tensor in module.parameters(recurse=True):
        total += tensor.numel() * tensor.element_size()
    for tensor in module.buffers(recurse=True):
        total += tensor.numel() * tensor.element_size()
    return total


def check_component_fit(
    component: str,
    weight_bytes: int,
    free_bytes: int,
    total_bytes: int,
    device: torch.device,
    model: str | None = None,
) -> None:
    """Raise :class:`ComponentFitError` when the weights exceed free memory.

    Logs a warning instead when fewer than ``1 - TIGHT_FIT_RATIO`` of the free
    memory would remain, since the first forward's activations are not counted.
    """
    if weight_bytes > free_bytes:
        raise ComponentFitError(component, weight_bytes, free_bytes, total_bytes, device, model)
    if weight_bytes > TIGHT_FIT_RATIO * free_bytes:
        logger.warning(
            "Tight fit for %s: %.1f GiB of weights vs %.1f GiB free on %s; "
            "the first forward may run out of memory. Consider offloading this component.",
            component,
            weight_bytes / _GIB,
            free_bytes / _GIB,
            device,
        )


def place_component(
    module: nn.Module,
    component: str,
    od_config: OmniDiffusionConfig,
    device: torch.device | str,
    *,
    model: str | None = None,
) -> nn.Module:
    """Move a freshly loaded component to its serving device.

    Components selected by the offload policy stay where they were loaded
    (host memory) so their hooks can stream them; configs without offload
    fields resolve to "not selected". Everything else is checked against the
    device's free memory before the move, so an impossible placement fails
    with an actionable error instead of a raw OOM.

    Returns the module on ``device``, or unchanged when it is selected for
    offload. Raises :class:`ComponentFitError` when the weights do not fit.
    """
    try:
        selected_for_offload = resolve_offload(od_config).offloads(component)
    except (TypeError, AttributeError):
        selected_for_offload = False
    if selected_for_offload:
        logger.info("place %s: kept on the host for offload streaming", component)
        return module

    target = torch.device(device)
    if target.type == "cpu" or os.environ.get(SKIP_FIT_CHECK_ENV) == "1":
        return module.to(target)

    weight_bytes = component_weight_bytes(module)
    free_bytes, total_bytes = current_omni_platform.get_device_memory(target)
    check_component_fit(component, weight_bytes, free_bytes, total_bytes, target, model)
    logger.info(
        "place %s: %.1f GiB fits (%s free %.1f / %.1f GiB)",
        component,
        weight_bytes / _GIB,
        target,
        free_bytes / _GIB,
        total_bytes / _GIB,
    )
    return module.to(target)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-facing component placement and staging for diffusion pipelines."""

from collections.abc import Callable

import torch
from torch import nn

from vllm_omni.diffusion.offloader.layerwise_backend import enable_plan_encoder_layerwise_offload
from vllm_omni.diffusion.offloader.module_residency import PinnedModuleStager
from vllm_omni.diffusion.offloader.offload_plan import BackingKind, OffloadPlan
from vllm_omni.diffusion.offloader.plan_resolver import BlockStack, ResolvedComponent
from vllm_omni.diffusion.weight_management.startup import execution_offload_facts
from vllm_omni.platforms import current_omni_platform

__all__ = [
    "BackingKind",
    "OffloadPlan",
    "PinnedModuleStager",
    "enable_text_encoder_staging",
    "execution_offload_facts",
    "offload_encoder_layers",
    "stage_for_component",
]


def enable_text_encoder_staging(
    encoder: nn.Module, layers: nn.ModuleList, device: torch.device, *, pin_memory: bool
) -> None:
    """Stage one decoder stack while the encoder manages its remaining weights on demand."""
    component = ResolvedComponent(
        path="text_encoder",
        module=encoder,
        selected=True,
        stacks=(BlockStack(blocks=tuple(layers)),),
        on_demand=True,
    )
    enable_plan_encoder_layerwise_offload(
        component, device=device, stream=current_omni_platform.Stream(), pin_memory=pin_memory
    )


def offload_encoder_layers(encoder: nn.Module) -> None:
    """Release current and prefetched layers without removing hooks used by the next prompt."""
    for hook in getattr(encoder, "_omni_layerwise_hooks", ()):
        hook.offload_layer()


def stage_for_component(
    blocks: nn.ModuleList,
    incoming: nn.Module,
    device: torch.device,
    headroom_bytes: int,
    *,
    pin_memory: bool,
    prepare: Callable[[nn.Module], None],
) -> PinnedModuleStager | None:
    """Select trailing blocks until the incoming component and its workspace fit."""

    def size(module: nn.Module) -> int:
        return sum(t.nbytes for t in (*module.parameters(), *module.buffers()))

    current_omni_platform.empty_cache()
    missing = size(incoming) + headroom_bytes
    missing -= current_omni_platform.get_free_memory(device)
    layers: list[nn.Module] = []
    for layer in reversed(blocks):
        if missing <= 0:
            break
        layers.append(layer)
        missing -= size(layer)
    if not layers:
        return None
    for module in nn.ModuleList(layers).modules():
        prepare(module)
    stager = PinnedModuleStager(layers, device, pin_memory=pin_memory)
    current_omni_platform.empty_cache()
    return stager

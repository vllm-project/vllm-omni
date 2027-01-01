# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepare fused MHMoE operands on the owning MAGI-2 layer, once per load."""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch

from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from ...modeling import Magi2MoELayer, Magi2Transformer


_MXFP8_CEIL = 1
_MXFP4_UOS = 2
_MXFP4_UOS_QMAX = 7.25
_MX_GROUP_SIZE = 32
_EXPERT_LOAD_BATCH_SIZE = 8


def _quantize_mx(tile: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, *, fp4: bool) -> None:
    """Encode a batch of local experts on the current NPU into D512 host buffers."""
    import torch_npu

    low, high = torch.aminmax(tile)
    if not math.isfinite(low.item()) or not math.isfinite(high.item()):
        raise ValueError("MAGI-2 MX weights must be finite")

    dtype = torch_npu.float4_e2m1fn_x2 if fp4 else torch_npu.float8_e4m3fn
    device = current_omni_platform.device_type
    packed, scales = torch_npu.npu_dynamic_mx_quant(
        tile.contiguous().to(device),
        dst_type=dtype,
        axis=-1,
        block_size=_MX_GROUP_SIZE,
        round_mode="rint",
        scale_alg=_MXFP4_UOS if fp4 else _MXFP8_CEIL,
        **({"dst_type_max": _MXFP4_UOS_QMAX} if fp4 else {}),
    )
    weight.copy_(packed.view(torch.uint8))
    scale.copy_(scales.view(torch.uint8).flatten(-2)[..., : scale.size(-1)])

    if scale.amin().item() == 0:
        mask = scale == 0
        groups = tile.unflatten(-1, (-1, _MX_GROUP_SIZE))[mask]
        if groups.any():
            normalized = groups.float().div_(torch.finfo(torch.float32).tiny)
            fixed = torch_npu.npu_dtype_cast(normalized.to(device), dtype)
            weight.unflatten(-1, (scale.size(-1), -1))[mask] = fixed.view(torch.uint8).cpu()
        scale[mask] = 1


def allocate_experts(count: int, outputs: int, width: int, *, fp4: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate the final D512 operand and E8M0 scale for either checkpoint format."""
    if width % _MX_GROUP_SIZE:
        raise ValueError(f"MAGI-2 MX requires K divisible by {_MX_GROUP_SIZE}")
    with torch.inference_mode(False):
        weight = torch.empty(count, outputs, width // (2 if fp4 else 1), dtype=torch.uint8, device="cpu")
        scale = torch.empty(count, outputs, width // _MX_GROUP_SIZE, dtype=torch.uint8, device="cpu")
    return weight, scale


@torch.no_grad()
def _pack_experts(layer: Magi2MoELayer, name: str, *sources: torch.Tensor, fp4: bool = False) -> None:
    """Write each source into its final expert range without a BF16 stack."""
    _, outputs, width = sources[0].shape
    if width % _MX_GROUP_SIZE or any(
        x.shape[1:] != (outputs, width) or x.dtype != torch.bfloat16 or x.device.type != "cpu" for x in sources
    ):
        raise ValueError(f"MAGI-2 {name} requires matching BF16 CPU matrices with K divisible by {_MX_GROUP_SIZE}")
    count = sum(len(x) for x in sources)
    weight, scale = allocate_experts(count, outputs, width, fp4=fp4)
    offset = 0
    for source in sources:
        for tile in source.split(_EXPERT_LOAD_BATCH_SIZE):
            span = slice(offset, offset + len(tile))
            _quantize_mx(tile, weight[span], scale[span], fp4=fp4)
            offset += len(tile)
    register_expert_buffers(layer, name, weight, scale)


def register_expert_buffers(layer: Magi2MoELayer, name: str, weight: torch.Tensor, scale: torch.Tensor) -> None:
    layer.register_buffer(name, weight, persistent=False)
    layer.register_buffer(name + "_scale", scale, persistent=False)


def attach_mhmoe_loaders(layer: Magi2MoELayer) -> None:
    """Keep both BF16 meta parameters visible to the ordinary rank-local checkpoint loader."""
    moe = layer.moe_mlp
    fp4 = moe.npu_precision_mode == "mxfp4_mxfp8"

    def load_gate_up(target: torch.Tensor, source: torch.Tensor) -> None:
        gate, up = source.chunk(2, dim=1)
        _pack_experts(layer, "gate", gate, fp4=fp4)
        _pack_experts(layer, "up", up, fp4=fp4)

    def load_down(target: torch.Tensor, source: torch.Tensor) -> None:
        _pack_experts(layer, "down", source, fp4=fp4)

    moe.W_gate_up.weight_loader = load_gate_up
    moe.W_down.weight_loader = load_down


@torch.no_grad()
def finalize_mhmoe_weights(transformer: Magi2Transformer) -> None:
    """Pack the ordinary dense weights after strict loading and before DLO inventories layers."""
    from ...modeling import Magi2MoELayer

    for block in transformer.layers:
        layer = block.mlp
        if not isinstance(layer, Magi2MoELayer) or layer.moe_mlp.npu_precision_mode is None:
            continue
        if not layer.use_mhmoe or not all(hasattr(layer, name) for name in ("gate", "up", "down")):
            raise RuntimeError("MAGI-2 MX routed experts were not loaded")
        for role, shared, modality in shared_expert_weights(layer):
            _pack_experts(layer, role, shared, modality)
        release_expert_weights(layer)


def shared_expert_weights(layer: Magi2MoELayer) -> Iterator[tuple[str, torch.Tensor, torch.Tensor]]:
    """Expose each D512 stack in shared-first order without copying the source weights."""
    groups = layer.modality_gate_up_proj.num_modality
    if groups < 1 or groups != layer.modality_down_proj.num_modality:
        raise ValueError("MAGI-2 MX requires matching modality counts")
    for role, shared, modality in (
        ("fc1", layer.shared_gate_up_proj, layer.modality_gate_up_proj),
        ("fc2", layer.shared_down_proj, layer.modality_down_proj),
    ):
        outputs, width = shared.weight.shape
        if modality.weight.shape != (groups * outputs, width):
            raise ValueError("MAGI-2 MX requires equal shared and modality expert shapes")
        yield role, shared.weight.unsqueeze(0), modality.weight.unflatten(0, (groups, outputs))


def release_expert_weights(layer: Magi2MoELayer) -> None:
    """Drop the original projections once all five MX banks are registered."""
    del layer.moe_mlp.W_gate_up, layer.moe_mlp.W_down
    del layer.shared_gate_up_proj, layer.shared_down_proj
    del layer.modality_gate_up_proj, layer.modality_down_proj


def get_mx_operands(layer: Magi2MoELayer) -> dict[str, tuple[torch.Tensor, ...]]:
    """Read current DLO views. The global expert precedes the modality experts in both stacks."""
    fc = (layer.fc1, layer.fc2, layer.fc1_scale, layer.fc2_scale)
    return dict(
        gate_weight=(layer.gate, layer.gate_scale),
        up_weight=(layer.up, layer.up_scale),
        down_weight=(layer.down, layer.down_scale),
        shared_expert=tuple(x[:1] for x in fc),
        modality_expert=tuple(x[1:] for x in fc),
    )

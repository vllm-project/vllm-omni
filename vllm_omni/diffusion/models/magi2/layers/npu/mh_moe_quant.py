# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepare fused MHMoE operands on the owning MAGI-2 layer, once per load."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ...modeling import Magi2MoELayer, Magi2Transformer


_FP32_MANTISSA_BITS = 23
_FP32_MANTISSA_MASK = (1 << _FP32_MANTISSA_BITS) - 1
_E8M0_EXPONENT_BIAS = 127
_FP4_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_MXFP4_UOS_QMAX = 7.25
_FP8_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max

_MX_GROUP_SIZE = 32
_EXPERT_LOAD_BATCH_SIZE = 8
_MX_TILE_TARGET_ELEMENTS = 1 << 20


def _pack_fp4(x: torch.Tensor) -> torch.Tensor:
    """E2M1, nearest even at midpoints, negative zero preserved, low nibble first."""
    magnitude = x.abs()
    code = torch.signbit(x).to(torch.uint8) << 3
    for i, midpoint in enumerate(_FP4_E2M1_MIDPOINTS):
        code.add_(magnitude >= midpoint if i % 2 else magnitude > midpoint)
    return code[..., ::2] | (code[..., 1::2] << 4)


def _quantize_mx(tile: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, *, fp4: bool) -> None:
    """Encode groups of 32 K values as D512 clip725 MXFP4 or OCP MXFP8.

    Adding the mantissa mask rounds the binary exponent up. With the
    E8M0 bias of 127, the reciprocal uses the biased exponent 254 - e.
    """
    qmax = _MXFP4_UOS_QMAX if fp4 else _FP8_E4M3_MAX
    batch, rows, width = tile.shape
    step = max(1, _MX_TILE_TARGET_ELEMENTS // (batch * width))
    for start in range(0, rows, step):
        span = slice(start, start + step)
        groups = tile[:, span].float().unflatten(-1, (-1, _MX_GROUP_SIZE))
        peak = groups.abs().amax(-1)
        if not torch.isfinite(peak).all():
            raise ValueError("MAGI-2 MX weights must be finite")
        bits = (peak * (1.0 / qmax)).contiguous().view(torch.int32)
        exponent = (bits + _FP32_MANTISSA_MASK) >> _FP32_MANTISSA_BITS
        exponent.clamp_(1, 2 * _E8M0_EXPONENT_BIAS - 1)
        scale[:, span].copy_(exponent)
        inverse = ((2 * _E8M0_EXPONENT_BIAS - exponent) << _FP32_MANTISSA_BITS).view(torch.float32)
        x = (groups * inverse.unsqueeze(-1)).flatten(-2)
        weight[:, span].copy_(
            _pack_fp4(x) if fp4 else x.clamp_(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
        )


@torch.no_grad()
def _pack(layer: Magi2MoELayer, name: str, *sources: torch.Tensor, fp4: bool = False) -> None:
    """Write each source into its final expert range without a BF16 stack."""
    _, outputs, width = sources[0].shape
    if width % _MX_GROUP_SIZE or any(
        x.shape[1:] != (outputs, width) or x.dtype != torch.bfloat16 or x.device.type != "cpu" for x in sources
    ):
        raise ValueError(f"MAGI-2 {name} requires matching BF16 CPU matrices with K divisible by {_MX_GROUP_SIZE}")
    count = sum(len(x) for x in sources)
    # DLO rebinds the buffers outside inference mode. Keep normal tensor version counters.
    with torch.inference_mode(False):
        weight = torch.empty(count, outputs, width // (2 if fp4 else 1), dtype=torch.uint8, device="cpu")
        scale = torch.empty(count, outputs, width // _MX_GROUP_SIZE, dtype=torch.uint8, device="cpu")
    offset = 0
    for source in sources:
        for tile in source.split(_EXPERT_LOAD_BATCH_SIZE):
            span = slice(offset, offset + len(tile))
            _quantize_mx(tile, weight[span], scale[span], fp4=fp4)
            offset += len(tile)
    layer.register_buffer(name, weight, persistent=False)
    layer.register_buffer(name + "_scale", scale, persistent=False)


def attach_mhmoe_loaders(layer: Magi2MoELayer) -> None:
    """Keep both BF16 meta parameters visible to the ordinary rank-local checkpoint loader."""
    moe = layer.moe_mlp
    fp4 = moe.npu_mx == "mxfp4_mxfp8"

    def load_gate_up(target: torch.Tensor, source: torch.Tensor) -> None:
        gate, up = source.chunk(2, dim=1)
        _pack(layer, "gate", gate, fp4=fp4)
        _pack(layer, "up", up, fp4=fp4)

    def load_down(target: torch.Tensor, source: torch.Tensor) -> None:
        _pack(layer, "down", source, fp4=fp4)

    moe.W_gate_up.weight_loader = load_gate_up
    moe.W_down.weight_loader = load_down


@torch.no_grad()
def finalize_mhmoe_weights(transformer: Magi2Transformer) -> None:
    """Pack the ordinary dense weights after strict loading and before DLO inventories layers."""
    from ...modeling import Magi2MoELayer

    for block in transformer.layers:
        layer = block.mlp
        if not isinstance(layer, Magi2MoELayer) or layer.moe_mlp.npu_mx is None:
            continue
        moe = layer.moe_mlp
        if not layer.use_mhmoe or not all(hasattr(layer, name) for name in ("gate", "up", "down")):
            raise RuntimeError("MAGI-2 MX routed experts were not loaded")
        modalities = layer.modality_gate_up_proj.num_modality
        if modalities < 1 or modalities != layer.modality_down_proj.num_modality:
            raise ValueError("MAGI-2 MX requires matching modality counts")
        for role, shared, modality in (
            ("fc1", layer.shared_gate_up_proj, layer.modality_gate_up_proj),
            ("fc2", layer.shared_down_proj, layer.modality_down_proj),
        ):
            _pack(layer, role, shared.weight.unsqueeze(0), modality.weight.unflatten(0, (modalities, -1)))
        del moe.W_gate_up, moe.W_down
        del layer.shared_gate_up_proj, layer.shared_down_proj
        del layer.modality_gate_up_proj, layer.modality_down_proj


def mx_operands(layer: Magi2MoELayer) -> dict[str, tuple[torch.Tensor, ...]]:
    """Read current DLO views. The global expert precedes the modality experts in both stacks."""
    fc = (layer.fc1, layer.fc2, layer.fc1_scale, layer.fc2_scale)
    return dict(
        gate_weight=(layer.gate, layer.gate_scale),
        up_weight=(layer.up, layer.up_scale),
        down_weight=(layer.down, layer.down_scale),
        shared_expert=tuple(x[:1] for x in fc),
        modality_expert=tuple(x[1:] for x in fc),
    )

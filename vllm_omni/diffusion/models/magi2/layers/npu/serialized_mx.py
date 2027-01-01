# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Load ModelSlim tensors directly into the host buffers used by MAGI-2 NPU MX."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from ...weight_loading import _MX_TYPES, MX_DESCRIPTION, iter_mx_tensors
from .linear_quant import GroupedMXFP8Method
from .mh_moe_quant import allocate_experts

if TYPE_CHECKING:
    from ...modeling import Magi2GroupedLinear, Magi2MoELayer, Magi2Transformer


def _experts(layer: Magi2MoELayer, prefix: str, bits: int) -> Iterator[tuple[str, torch.Tensor]]:
    """Map local expert files to the same banks as the online D512 packer."""
    moe = layer.moe_mlp
    first, last = moe.checkpoint_rows("W_gate_up")
    count, twice_hidden, width = moe.W_gate_up.shape
    if not layer.use_mhmoe or last - first != count:
        raise ValueError("MAGI-2 offline MX requires D512 MHMoE and complete rank-local expert heads")
    for part in ("gate", "up", "down"):
        n, k = (width, twice_hidden // 2) if part == "down" else (twice_hidden // 2, width)
        weight, scale = allocate_experts(count, n, k, fp4=bits == 4)
        layer.register_buffer(part, weight, persistent=False)
        layer.register_buffer(part + "_scale", scale, persistent=False)
        source = weight if bits == 4 else weight.view(torch.float8_e4m3fn)
        for i, expert in enumerate(range(first, last)):
            key = f"{prefix}.moe_mlp.{expert}.{part}_proj"
            yield key + ".weight", source[i]
            yield key + ".weight_scale", scale[i]
    del moe.W_gate_up, moe.W_down

    # D512 reads the global expert first, then one expert per modality.
    for role, shared, modality in (
        ("fc1", layer.shared_gate_up_proj, layer.modality_gate_up_proj),
        ("fc2", layer.shared_down_proj, layer.modality_down_proj),
    ):
        outputs, width = shared.weight.shape
        groups = modality.num_modality
        if modality.weight.shape != (groups * outputs, width):
            raise ValueError("MAGI-2 offline MX requires equal shared and modality expert shapes")
        weight, scale = allocate_experts(1 + groups, outputs, width, fp4=False)
        layer.register_buffer(role, weight, persistent=False)
        layer.register_buffer(role + "_scale", scale, persistent=False)
        for suffix, bank in (("weight", weight.view(torch.float8_e4m3fn)), ("weight_scale", scale)):
            for kind, rows in (("shared", bank[:1]), ("modality", bank[1:])):
                if role == "fc2":
                    yield f"{prefix}.{kind}_down_proj.{suffix}", rows
                else:
                    gate, up = rows.chunk(2, dim=1)
                    yield f"{prefix}.{kind}_gate_proj.{suffix}", gate
                    yield f"{prefix}.{kind}_up_proj.{suffix}", up
    del layer.shared_gate_up_proj, layer.shared_down_proj
    del layer.modality_gate_up_proj, layer.modality_down_proj


def _projection(layer: Magi2GroupedLinear, prefix: str) -> Iterator[tuple[str, torch.Tensor]]:
    """Return writable checkpoint-order views of K-major weights and paired E8M0 scales."""
    m, n, k = layer.num_modality, layer.out_features, layer.in_features
    if k % 64 or layer.tp_group.world_size != 1 or layer.bias is not None:
        raise ValueError("MAGI-2 offline MX attention requires TP1, no bias and K divisible by 64")
    batch = () if m == 1 else (m,)
    weight = torch.empty((*batch, k, n), dtype=torch.float8_e4m3fn, device="cpu")
    scale = torch.empty((*batch, k // 64, n, 2), dtype=torch.uint8, device="cpu")
    del layer.weight
    layer.register_buffer("weight", weight, persistent=False)
    layer.register_buffer("weight_scale", scale, persistent=False)
    layer.quant_method = GroupedMXFP8Method()

    for suffix, tensor in (("weight", weight), ("weight_scale", scale)):
        view = (tensor if m > 1 else tensor.unsqueeze(0)).transpose(1, 2)
        if prefix.endswith(".linear_qkv"):
            parent = prefix.removesuffix(".linear_qkv")
            for part, rows in zip("qkv", view.split(layer.qkv_splits, dim=1), strict=True):
                yield f"{parent}.{part}_proj.{suffix}", rows
        else:
            yield f"{prefix}.{suffix}", view


def _destinations(model: Magi2Transformer, bits: int) -> Iterator[tuple[str, torch.Tensor]]:
    from ...modeling import Magi2MoELayer

    for i, block in enumerate(model.layers):
        prefix = f"block.layers.{i}"
        for name in ("linear_qkv", "linear_proj"):
            yield from _projection(getattr(block.attention, name), f"{prefix}.attention.{name}")
        if isinstance(block.mlp, Magi2MoELayer):
            yield from _experts(block.mlp, prefix + ".mlp", bits)

    # The new buffers are non-persistent. Only unquantized components remain here.
    for key, target in model.state_dict().items():
        if key.endswith(".gate_up_proj.weight"):
            layer = model.get_submodule(key.removesuffix(".weight"))
            grouped = target.view(layer.num_modality, -1, target.shape[-1])
            for part, rows in zip(("gate", "up"), grouped.split(layer.qkv_splits, dim=1), strict=True):
                yield key.replace(".gate_up_proj.", f".{part}_proj."), rows
        else:
            yield key, target


@torch.inference_mode(False)
@torch.no_grad()
def load_mxfp_weights(model: Magi2Transformer, root: Path, bits: int) -> set[str]:
    """Assemble CPU operands once. Rank-local DLO pins them before the first denoising step."""
    with (root / MX_DESCRIPTION).open() as file:
        description = json.load(file)
    loaded = set(model.state_dict())
    targets = dict(_destinations(model, bits))
    for name, view in targets.items():
        quantized = view.dtype in (torch.float8_e4m3fn, torch.uint8)
        kind = _MX_TYPES[bits if ".moe_mlp." in name else 8] if quantized else "FLOAT"
        if description.get(name) != kind:
            raise ValueError(f"Expected MAGI-2 {kind} metadata for {name}, got {description.get(name)}")
    del description
    for name, tensor in iter_mx_tensors(root, targets):
        view = targets[name]
        shape = tuple(view.shape)
        if view.ndim >= 3:
            shape = (shape[0] * shape[1], view.numel() // (shape[0] * shape[1]))
        if tensor.dtype != view.dtype or tuple(tensor.shape) != shape:
            raise ValueError(f"MAGI-2 {name}: expected {shape} {view.dtype}, got {tuple(tensor.shape)} {tensor.dtype}")
        view.copy_(tensor.view_as(view))
    return loaded

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MUSA-only offline E4M3 block-128 support for MAGI-2."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from ...common_layers import ModalityDispatcher
    from ...parallel import Magi2ParallelGroup

FP8_BLOCK_SIZE = 128
_EXPERT_WEIGHT_NAMES = ("W_gate_up", "W_down")


def dequantize_block128(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference dequantization for 2D or expert-stacked FP8 tensors."""

    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"expected FP8 E4M3 weight, got {weight.dtype}")
    if weight.ndim < 2:
        raise ValueError("offline FP8 weight must have at least two dimensions")
    if weight.shape[-1] % FP8_BLOCK_SIZE or weight.shape[-2] % FP8_BLOCK_SIZE:
        raise ValueError(f"weight shape is not block-128 aligned: {tuple(weight.shape)}")
    expected = (
        *weight.shape[:-2],
        weight.shape[-2] // FP8_BLOCK_SIZE,
        weight.shape[-1] // FP8_BLOCK_SIZE,
    )
    if tuple(scale_inv.shape) != expected:
        raise ValueError(f"scale shape {tuple(scale_inv.shape)} does not match expected {expected}")
    rows, cols = weight.shape[-2:]
    grouped = weight.float().reshape(
        *weight.shape[:-2],
        rows // FP8_BLOCK_SIZE,
        FP8_BLOCK_SIZE,
        cols // FP8_BLOCK_SIZE,
        FP8_BLOCK_SIZE,
    )
    restored = grouped * scale_inv.float().unsqueeze(-1).unsqueeze(-3)
    return restored.reshape_as(weight).to(dtype)


def offline_fp8_block128_enabled(config: object | None) -> bool:
    """Whether the serialized E4M3 block-128 contract is configured."""
    if config is None:
        return False
    from vllm_omni.quantization.component_config import ComponentQuantizationConfig

    if isinstance(config, ComponentQuantizationConfig):
        if config.default_config is not None or any(
            name.startswith("transformer.") or (value is not None and name != "transformer")
            for name, value in config.component_configs.items()
        ):
            raise ValueError("MAGI-2 quantization only targets the transformer component")
        config = config.resolve("transformer")
    if not getattr(config, "is_checkpoint_fp8_serialized", False):
        return False
    block = getattr(config, "weight_block_size", None)
    if block is None or tuple(block) != (FP8_BLOCK_SIZE, FP8_BLOCK_SIZE):
        return False
    if getattr(config, "ignored_layers", None):
        raise ValueError("MAGI-2 offline FP8 block-128 requires the full transformer checkpoint")
    return True


def configure_offline_fp8_config(config: object) -> object:
    """Set the MUSA offline block-128 flags on a MAGI-2 configuration."""
    from dataclasses import replace

    return replace(
        config,
        moe=replace(
            config.moe,
            online_fp8=False,
            online_mxfp8=False,
            offline_fp8_block128=True,
            stage_experts_on_cpu=False,
        ),
    )


def validate_offline_fp8_tp(tp: int) -> None:
    if tp > 1:
        raise ValueError("MAGI-2 W8A8 requires tensor parallelism 1")


def register_grouped_scale(module: torch.nn.Module) -> None:
    """Allocate the persistent block-128 scale buffer for one grouped linear."""
    rows, cols = module.weight.shape
    if rows % FP8_BLOCK_SIZE or cols % FP8_BLOCK_SIZE:
        raise ValueError(
            f"MAGI-2 offline FP8 block-128 grouped linear needs block-aligned shapes, got ({rows}, {cols})"
        )
    shape = (rows // FP8_BLOCK_SIZE, cols // FP8_BLOCK_SIZE)
    module.register_buffer("weight_scale_inv", torch.empty(shape, dtype=torch.float32), persistent=True)


def _slice_expert_scale(module: torch.nn.Module, source: torch.Tensor) -> torch.Tensor:
    module.check_global_rows(source.shape)
    first, last = module.checkpoint_rows("W_gate_up")
    return module.fit_rows(source[first:last], module.local_heads * module.num_experts)


def setup_offline_expert_scales(module: torch.nn.Module, *, sharded: bool) -> None:
    """Allocate routed-expert block scales and their checkpoint slicing transforms."""
    for key in _EXPERT_WEIGHT_NAMES:
        weight = getattr(module, key)
        shape = (*weight.shape[:-2], weight.shape[-2] // FP8_BLOCK_SIZE, weight.shape[-1] // FP8_BLOCK_SIZE)
        module.register_buffer(f"{key}_scale_inv", torch.empty(shape, dtype=torch.float32), persistent=True)
        if sharded:
            scale = getattr(module, f"{key}_scale_inv")
            scale.mmap_weight_transform = partial(_slice_expert_scale, module)


def dequantize_expert_banks(
    module: torch.nn.Module,
    index: int,
    gate_up: torch.Tensor,
    down: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference-dequantize one routed expert's block-128 FP8 banks."""
    return (
        dequantize_block128(gate_up, module.W_gate_up_scale_inv[index]),
        dequantize_block128(down, module.W_down_scale_inv[index]),
    )


def grouped_projection_offline_fp8(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    num_modality: int,
    modality_dispatcher: ModalityDispatcher | list[int] | None,
    reduce: bool,
    tp_group: Magi2ParallelGroup,
) -> torch.Tensor:
    """Apply block-128 FP8 weights without materializing their BF16 form."""

    local_out_features = weight.shape[0] // num_modality
    in_features = weight.shape[1]
    if local_out_features % FP8_BLOCK_SIZE or in_features % FP8_BLOCK_SIZE:
        raise ValueError("offline FP8 grouped projection must be block-128 aligned")
    if num_modality == 1:
        sizes = [tensor.shape[0]]
    elif modality_dispatcher is None:
        raise ValueError("a per-modality linear needs the modality slice sizes")
    else:
        sizes = modality_dispatcher if isinstance(modality_dispatcher, list) else modality_dispatcher.group_size_cpu

    weight = weight.view(num_modality, local_out_features, in_features)
    scales = weight_scale_inv.view(num_modality, local_out_features // FP8_BLOCK_SIZE, in_features // FP8_BLOCK_SIZE)
    out_dtype = torch.float32 if reduce else tensor.dtype
    out = tensor.new_empty((tensor.shape[0], local_out_features), dtype=out_dtype)
    row_offset = 0
    for index, size in enumerate(sizes):
        rows = tensor[row_offset : row_offset + size]
        out_rows = out[row_offset : row_offset + size]
        row_offset += size
        if not rows.shape[0]:
            continue
        chunk_rows = 1024
        for start in range(0, local_out_features, chunk_rows):
            stop = min(start + chunk_rows, local_out_features)
            block = dequantize_block128(
                weight[index, start:stop],
                scales[index, start // FP8_BLOCK_SIZE : (stop + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE],
                dtype=rows.dtype,
            )
            if reduce and rows.dtype != out_dtype:
                if rows.is_cuda:
                    torch.mm(rows, block.t(), out_dtype=torch.float32, out=out_rows[:, start:stop])
                else:
                    torch.mm(rows.float(), block.float().t(), out=out_rows[:, start:stop])
            else:
                torch.mm(rows, block.t(), out=out_rows[:, start:stop])
    if reduce:
        dist.all_reduce(out, group=tp_group.group)
    return out.to(tensor.dtype)


__all__ = [
    "FP8_BLOCK_SIZE",
    "configure_offline_fp8_config",
    "dequantize_block128",
    "dequantize_expert_banks",
    "grouped_projection_offline_fp8",
    "offline_fp8_block128_enabled",
    "register_grouped_scale",
    "setup_offline_expert_scales",
    "validate_offline_fp8_tp",
]

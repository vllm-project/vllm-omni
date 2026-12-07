# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact inference helpers for vision projections and static SP positions."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from .encoder import MiniMaxH3Qwen3VLVisionModel

_ENABLED = os.environ.get("MINIMAX_H3_VISION_EXACT_OPT", "1") != "0"


def _tensor_key(value: torch.Tensor) -> tuple:
    return (
        value.untyped_storage()._cdata,
        value.data_ptr(),
        value.storage_offset(),
        value._version,
        tuple(value.shape),
        tuple(value.stride()),
        value.dtype,
        value.device,
    )


def fused_bias(owner: nn.Module | None, bias: torch.Tensor | None) -> list[torch.Tensor] | None:
    if bias is None:
        return None
    if not _ENABLED or owner is None or owner.training or torch.is_grad_enabled():
        return [bias.float()]
    key = (bias.untyped_storage()._cdata, bias.data_ptr(), bias._version, bias.shape, bias.dtype)
    cached = getattr(owner, "_vision_fp32_bias", None)
    if cached is None or cached[0] != key:
        cached = (key, [bias.float()])
        setattr(owner, "_vision_fp32_bias", cached)
    return cached[1]


def clear_bias(owner: nn.Module) -> None:
    setattr(owner, "_vision_fp32_bias", None)


def rotary_fp32(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        not _ENABLED
        or q.device.type != "npu"
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or q.ndim != 3
        or q.shape[-1] >= 896
        or torch.is_grad_enabled()
    ):
        return None
    import torch_npu

    cosine = cos[None, :, None].float()
    sine = sin[None, :, None].float()
    return (
        torch_npu.npu_rotary_mul(q[None].float(), cosine, sine).squeeze(0).to(q.dtype),
        torch_npu.npu_rotary_mul(k[None].float(), cosine, sine).squeeze(0).to(k.dtype),
    )


def clear_positions(model: nn.Module) -> None:
    setattr(model, "_vision_static_positions", None)


def positions(
    model: MiniMaxH3Qwen3VLVisionModel, grid: torch.Tensor, token_indices: tuple[int, ...]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cache only static position values, never image features or attention."""
    enabled = _ENABLED and not model.training and not torch.is_grad_enabled()
    key = None
    if enabled:
        key = (
            tuple(map(tuple, grid.cpu().tolist())),
            token_indices,
            _tensor_key(model.pos_embed.weight),
            _tensor_key(model.rotary_pos_emb._inv_freq),
            model.spatial_merge_size,
            model.num_grid_per_side,
            torch.get_default_dtype(),
            torch.get_default_device(),
        )
        cached = getattr(model, "_vision_static_positions", None)
        if cached is not None and cached[0] == key:
            return cached[1]
    position = model.fast_pos_embed_interpolate(grid, token_indices=token_indices)
    rope = model.rot_pos_emb(grid, token_indices=token_indices)
    angle = torch.cat((rope, rope), dim=-1)
    result = (position, angle.cos(), angle.sin())
    if enabled:
        setattr(model, "_vision_static_positions", (key, result))
    return result

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Routed experts of MAGI-2 on the vllm-xpu-kernels fused MoE, in BF16 or MXFP8."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

if TYPE_CHECKING:
    from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe

MX_BLOCK = 32
_CHUNK_TOKENS = 16384


def quantize_mxfp8(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 values and one E8M0 scale per 32 values of the last dim."""
    from vllm_xpu_kernels.moe_utils import quant_mxfp_act_xpu

    values, scales = quant_mxfp_act_xpu(rows.reshape(-1, rows.shape[-1]).contiguous(), "mxfp8")
    return values.view(rows.shape), scales.view(*rows.shape[:-1], rows.shape[-1] // MX_BLOCK)


def build_fused_moe(
    gate_up: torch.Tensor,
    down: torch.Tensor,
    gate_up_scale: torch.Tensor | None,
    down_scale: torch.Tensor | None,
    top_k: int,
) -> XpuFusedMoe:
    """Rewrite the ``[experts, out, in]`` banks in place into the kernel layout.

    ``swigluoai`` is MAGI-2's SwiGLU: gate * sigmoid(1.702 * gate) * (up + 1), clamped to 7.
    """
    from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe

    moe = XpuFusedMoe(
        gate_up,
        gate_up_scale,
        None,
        down,
        down_scale,
        None,
        top_k,
        "swigluoai",
        gate_up.shape[0],
        gemm1_clamp_limit=7.0,
    )
    if not moe._use_gate_up:
        raise RuntimeError("MAGI-2 on XPU needs vllm-xpu-kernels with the fused gate/up kernel")
    moe.prepack_weights()
    return moe


def routed_experts(
    moe: XpuFusedMoe, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor, num_experts: int, mxfp8: bool
) -> torch.Tensor:
    """x ``[tokens, heads, d]``; probs and head-local ids ``[heads, tokens, top_k]``.

    Every (token, head) is one row routed among the experts of its own head.
    Launches below ``GATE_UP_MIN_ROWS`` take an unfused path that reads gate and
    up interleaved instead of MAGI-2's ``[gate | up]``, so they are zero-padded.
    """
    from vllm_xpu_kernels.fused_moe_interface import GATE_UP_MIN_ROWS

    heads, _, top_k = ids.shape
    ids = ids.to(torch.int32) + torch.arange(heads, device=ids.device, dtype=torch.int32)[:, None, None] * num_experts
    ids = ids.transpose(0, 1).contiguous()
    probs = probs.transpose(0, 1).contiguous()
    out = torch.empty_like(x)
    for start in range(0, x.shape[0], _CHUNK_TOKENS):
        part = slice(start, start + _CHUNK_TOKENS)
        rows, scale = x[part].reshape(-1, x.shape[-1]).contiguous(), None
        weights, routes = probs[part].view(-1, top_k), ids[part].view(-1, top_k)
        count = rows.shape[0]
        if pad := max(0, GATE_UP_MIN_ROWS - count):
            rows, weights, routes = (F.pad(t, (0, 0, 0, pad)) for t in (rows, weights, routes))
        if mxfp8:
            rows, scale = quantize_mxfp8(rows)
        result = torch.empty(rows.shape, dtype=x.dtype, device=x.device)
        moe.apply(result, rows, weights, routes, a1q_scale=scale)
        out[part] = result[:count].view_as(out[part])
    return out


__all__ = ["MX_BLOCK", "build_fused_moe", "quantize_mxfp8", "routed_experts"]

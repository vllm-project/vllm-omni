# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in triangular solve for the MAGI-2 Base Qwen3.5 encoder."""

import torch
from torch.overrides import TorchFunctionMode


def _solve(a: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    from vllm_ascend.ops.triton.fla.solve_tril import solve_tril

    # Qwen supplies [batch, heads, chunks, 64, 64] with arbitrary upper
    # triangle and diagonal. FLA expects strictly lower A in [B, T, H, 64]
    # and returns (I + A)^-1. Keep both inversion and application in FP32.
    batch, heads, chunks, size, _ = a.shape
    lower = a.tril(-1).reshape(batch, heads, chunks * size, size).transpose(1, 2).contiguous()
    inv = solve_tril(lower, output_dtype=torch.float32)
    return inv.transpose(1, 2).contiguous().view_as(a) @ rhs


class GdnSolveMode(TorchFunctionMode):
    """Limit dispatch to the two Qwen unit-lower solves in this thread's forward."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if (
            func is torch.linalg.solve_triangular
            and len(args) == 2
            and kwargs == {"upper": False, "unitriangular": True}
        ):
            a, rhs = args
            if (
                a.device.type == "npu"
                and rhs.device == a.device
                and a.dtype == rhs.dtype == torch.float32
                and a.ndim == 5
                and a.shape[-2:] == (64, 64)
                and rhs.shape == (*a.shape[:-1], 128)
                and a.numel() > 0
                and not torch.is_grad_enabled()
            ):
                with torch.autocast("npu", enabled=False):
                    return _solve(a, rhs)
        return func(*args, **kwargs)

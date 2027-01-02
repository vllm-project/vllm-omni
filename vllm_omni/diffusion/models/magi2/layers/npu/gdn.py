# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in triangular solve for the MAGI-2 Base Qwen3.5 encoder."""

from collections.abc import Callable

import torch
from torch.overrides import TorchFunctionMode


class GdnSolveMode(TorchFunctionMode):
    """Dispatch Qwen3.5 unit-lower solves only during this thread's encoder forward."""

    def __torch_function__(
        self,
        func: Callable[..., object],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        if (
            func is not torch.linalg.solve_triangular
            or len(args) != 2
            or kwargs != {"upper": False, "unitriangular": True}
        ):
            return func(*args, **(kwargs or {}))

        matrix, rhs = args
        if (
            not isinstance(matrix, torch.Tensor)
            or not isinstance(rhs, torch.Tensor)
            or matrix.device.type != "npu"
            or rhs.device != matrix.device
            or matrix.dtype != torch.float32
            or rhs.dtype != torch.float32
            or matrix.ndim != 5
            or matrix.shape[-2:] != (64, 64)
            or rhs.shape != (*matrix.shape[:-1], 128)
            or not matrix.numel()
            or torch.is_grad_enabled()
        ):
            return func(*args, **kwargs)

        from vllm_ascend.ops.triton.fla.solve_tril import solve_tril

        batch, heads, chunks, size, _ = matrix.shape
        with torch.autocast("npu", enabled=False):
            lower = matrix.tril(-1).reshape(batch, heads, chunks * size, size)
            inverse = solve_tril(lower.transpose(1, 2).contiguous(), output_dtype=torch.float32)
            return inverse.transpose(1, 2).contiguous().view_as(matrix) @ rhs

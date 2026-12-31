# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FastH3 Omni's Grid32 integration and head-major output projections.

The shift fixes 0.999, unlike the original H3/DMD2 shift which fixes 1.0.
Each forward uses the integration-weighted mean of four consecutive heads.
The ordinary H3 Euler update then applies the total interval increment.
"""

from __future__ import annotations

import functools

import torch
from torch import nn

PDD_STEPS = 32
PDD_INDICES = tuple(range(0, 33, 4))
PDD_MAX_T = 0.999


def pdd_node_sigmas(shift: float) -> torch.Tensor:
    """Float64 noise levels of the nine fused-block boundaries on the shifted grid."""
    base = torch.linspace(PDD_MAX_T, 0.0, PDD_STEPS + 1, dtype=torch.float64)[list(PDD_INDICES)]
    return shift * base * PDD_MAX_T / (base * (shift - 1.0) + PDD_MAX_T)


def pdd_sigmas(shift: float) -> list[float]:
    """The node sigmas as the float32 values FastVideo feeds into MiniMaxH3Scheduler."""
    return pdd_node_sigmas(shift).float().tolist()


def _validate_pdd_step(step: int) -> None:
    if isinstance(step, bool) or not isinstance(step, int) or not 0 <= step < len(PDD_INDICES) - 1:
        raise ValueError(f"FastH3 Omni pdd_step must be an integer in [0, 7], got {step!r}")


def pdd_interval_increments(shift: float) -> torch.Tensor:
    """Float64 sigma increment of each of the 32 fine-grid intervals (negative: the grid descends).

    The analytic difference of the shifted sigmas avoids cancellation between neighbouring nodes.
    """
    grid = torch.linspace(PDD_MAX_T, 0.0, PDD_STEPS + 1, dtype=torch.float64)
    a, b = grid[:-1], grid[1:]
    return shift * PDD_MAX_T**2 * (b - a) / ((PDD_MAX_T + (shift - 1) * a) * (PDD_MAX_T + (shift - 1) * b))


def pdd_partition(num_steps: int) -> tuple[int, ...]:
    """Fine-grid nodes of a ``num_steps``-block runtime partition: FastVideo's ``pdd_student_step_indices``.

    The balanced subset ``arange(n + 1) * 32 // n``; eight steps give the trained partition ``PDD_INDICES``.
    """
    if isinstance(num_steps, bool) or not isinstance(num_steps, int) or not 1 <= num_steps <= PDD_STEPS:
        raise ValueError(f"A PDD partition needs 1 to {PDD_STEPS} steps, got {num_steps!r}")
    return tuple(int(node) for node in torch.arange(num_steps + 1) * PDD_STEPS // num_steps)


def pdd_block_increment(shift: float, start: int, end: int) -> float:
    """Total sigma increment of the fine-grid block ``[start, end)``: the sum of its intervals' float64 increments."""
    return float(pdd_interval_increments(shift)[start:end].sum())


@functools.lru_cache(maxsize=256)
def pdd_block_weights(shift: float, start: int, end: int) -> torch.Tensor:
    """FP32 integration weights of the heads of fine-grid block ``[start, end)``, normalized to sum to one."""
    if not 0 <= start < end <= PDD_STEPS:
        raise ValueError(f"A PDD block needs 0 <= start < end <= {PDD_STEPS}, got [{start}, {end})")
    delta = pdd_interval_increments(shift)[start:end]
    return (delta / delta.sum()).float()


def pdd_head_weights(shift: float, step: int) -> torch.Tensor:
    """FP32 integration weights of block ``step``'s four heads, normalized to sum to one."""
    _validate_pdd_step(step)
    return pdd_block_weights(shift, *PDD_INDICES[step : step + 2]).clone()


class MiniMaxH3PDDOutput(nn.Module):
    """Replicated output heads (FP32 unless ``params_dtype`` says otherwise); the block stack retains TP/SP support.

    The heads are fused in FP32 and cast back to the parameter dtype before the projection, as FastVideo's
    ``PDDReplicatedLinear`` does with ``precision_decoding=float32``.

    A head must stay intact while fusing its parameters. These small output
    projections are replicated on TP ranks, like the reference implementation.
    The step is an explicit input so interleaved requests cannot share mutable
    fusion state. No widened per-token output tensor is materialized. A
    ``partition`` other than the trained ``PDD_INDICES`` (FastPAN2's runtime
    step counts) fuses block ``step`` of that partition instead.
    """

    def __init__(
        self, input_size: int, output_size: int, *, shift: float, params_dtype: torch.dtype = torch.float32
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(PDD_STEPS * output_size, input_size, dtype=params_dtype))
        self.bias = nn.Parameter(torch.empty(PDD_STEPS * output_size, dtype=params_dtype))
        self.output_size = output_size
        self.shift = shift
        self.register_buffer(
            "coefficients",
            torch.stack([pdd_head_weights(shift, step) for step in range(len(PDD_INDICES) - 1)]),
            persistent=False,
        )

    def forward(self, x: torch.Tensor, step: int, partition: tuple[int, ...] | None = None) -> torch.Tensor:
        """Project ``x`` with the fused heads of block ``step`` of ``partition`` (default: the trained one)."""
        if partition is None or tuple(partition) == PDD_INDICES:
            _validate_pdd_step(step)
            coefficients = self.coefficients[step]
            start, end = PDD_INDICES[step : step + 2]
        else:
            start, end = partition[step : step + 2]
            coefficients = pdd_block_weights(self.shift, start, end).to(self.coefficients.device)

        def fuse(parameter: torch.Tensor) -> torch.Tensor:
            heads = parameter.unflatten(0, (PDD_STEPS, self.output_size))[start:end]
            return torch.einsum("n,n...->...", coefficients, heads.float()).to(parameter.dtype)

        return nn.functional.linear(x, fuse(self.weight), fuse(self.bias))

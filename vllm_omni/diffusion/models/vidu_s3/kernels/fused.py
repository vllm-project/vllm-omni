# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803  # Triton kernel arguments keep the math names X, OUT, BLOCK
"""Single-launch forms of elementwise expressions in the Vidu S3 blocks."""

from __future__ import annotations

import torch
from torch import Tensor
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

from vllm_omni.platforms import current_omni_platform


@triton.jit
def _swiglu(X, OUT, NUMEL: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < NUMEL
    row = offsets // WIDTH
    column = offsets - row * WIDTH
    gate = tl.load(X + row * (2 * WIDTH) + column, valid, other=0).to(tl.float32)
    up = tl.load(X + row * (2 * WIDTH) + WIDTH + column, valid, other=0).to(tl.float32)
    # torch computes SiLU as x / (1 + exp(-x)); the correctly rounded division keeps its bits.
    hidden = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    tl.store(OUT + offsets, (hidden * up).to(OUT.dtype.element_ty, fp_downcast_rounding="rtne"), valid)


def swiglu(x: Tensor) -> Tensor:
    """Return ``silu(gate) * up`` for ``x = [gate | up]`` on the last dimension, in ``x``'s dtype.

    Bit-identical to ``(F.silu(gate.float()) * up.float()).to(x.dtype)`` on CUDA.
    """
    flat = x.reshape(-1, x.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    rows, width = flat.shape[0], flat.shape[1] // 2
    out = torch.empty((rows, width), device=x.device, dtype=x.dtype)
    if rows:
        with current_omni_platform.device(x.device):
            _swiglu[(triton.cdiv(rows * width, 1024),)](
                flat, out, rows * width, width, 1024, num_warps=4, enable_fp_fusion=False
            )
    return out.reshape(*x.shape[:-1], width)

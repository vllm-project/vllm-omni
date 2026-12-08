# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Runtime dtype of the MiniMax H3 packed hidden-state stream.

The released checkpoints are BF16 and that stays the default. Platforms
without BF16 matrix hardware (Ascend 310P computes BF16 matmul on the vector
unit, roughly two orders of magnitude slower than FP16) serve the same
checkpoint in FP16. The pipeline pins the dtype once, before any module
allocates parameters, and every block, AdaLN projection, text tower and VAE
decoder reads it here so the whole model agrees on one stream dtype.

That dtype is the dtype of the matmul operands. The residual stream that the
block stack accumulates is a separate decision (:func:`residual_dtype`): H3's
activations overflow FP16, so on an FP16 platform the stream accumulates in
FP32 while every projection keeps FP16 operands.
"""

from __future__ import annotations

import torch

_SEQUENCE_DTYPE = torch.bfloat16

# FP16 serving pre-scale of the two branch projections whose output feeds the
# residual stream (attention `out_proj`, MLP `fc2`).
#
# H3's residual stream is not FP16-bounded: with the released BF16 weights the
# stream reaches per-element magnitudes in the millions and both branches reach
# values above the FP16 maximum 65504 (the MLP's SwiGLU product is the first to
# overflow). BF16 covers that range with its FP32 exponent, FP16 does not, so
# each branch is pre-divided by a power of two and the compensating factor is
# folded into the AdaLN gate that consumes the branch (`residual + gate *
# branch`, so `(gate * k) * (branch / k)` is exact).
#
# A power of two keeps both operations exact. The two branches differ by about
# two orders of magnitude (measured per-layer over the 50 blocks: attention
# output up to ~1e5, MLP output up to ~2e7 near the last block), so each gets
# the largest scale its own range tolerates. That keeps both FP16 tensors a
# couple of decades below the maximum -- the ~1e-3 relative precision of FP16
# is independent of the exponent as long as values stay normal.
_FP16_ATTENTION_BRANCH_SCALE = 2.0**-5
_FP16_MLP_BRANCH_SCALE = 2.0**-11


def set_sequence_dtype(dtype: torch.dtype) -> None:
    """Select the runtime dtype used for every packed hidden-state tensor."""
    global _SEQUENCE_DTYPE
    _SEQUENCE_DTYPE = dtype


def sequence_dtype() -> torch.dtype:
    """Current packed hidden-state dtype (see :func:`set_sequence_dtype`)."""
    return _SEQUENCE_DTYPE


def residual_dtype() -> torch.dtype:
    """Dtype of the packed residual stream that the block stack accumulates.

    BF16 serving keeps the stream in the sequence dtype. The FP16 stream is
    promoted to FP32 because H3's residual activations exceed the FP16 range
    (see :data:`_FP16_ATTENTION_BRANCH_SCALE`); every consumer of the stream is
    an RMSNorm, which is scale invariant, so the promotion changes no semantics.
    """
    dtype = _SEQUENCE_DTYPE
    return torch.float32 if dtype == torch.float16 else dtype


def attention_branch_scale() -> float:
    """Power-of-two pre-scale of the attention branch's ``out_proj`` operand.

    Undone by the block through the gated residual, so the returned value is
    only an internal pre-scale and callers never see it.
    """
    return _FP16_ATTENTION_BRANCH_SCALE if _SEQUENCE_DTYPE == torch.float16 else 1.0


def mlp_branch_scale() -> float:
    """Power-of-two pre-scale of the MLP branch's ``fc2`` operand.

    Applied to the ``up`` half of the fused ``fc1`` output before the SwiGLU,
    which scales the product exactly.
    """
    return _FP16_MLP_BRANCH_SCALE if _SEQUENCE_DTYPE == torch.float16 else 1.0

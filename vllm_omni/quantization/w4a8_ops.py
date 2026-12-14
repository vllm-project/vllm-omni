# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared NPU W4 (groupwise symmetric INT4) quantization ops.

Thin, lazily-importing wrappers around the torch_npu W4 operators so model
code (e.g. MAGI-2 grouped linears / multi-head MoE experts) can reuse the
exact op calling conventions of the W4A8 linear method without importing
torch_npu at module import time (CPU tests must stay importable).

W4 format: symmetric int4 weights (values in [-8, 7]) with one BF16 scale
per group of ``W4A8_GROUP_SIZE`` consecutive K-dimension elements, packed
8-values-per-INT32 by ``torch_npu.npu_convert_weight_to_int4pack``.

Hardware note (validated on 950PR / CANN 9.3 / torch_npu 2.10.0.post4):
``npu_weight_quant_batchmatmul`` rejects the ``quant_scale`` activation-
quant input on this SoC ("Current Soc do not support quantScaleOptional"),
so the fused GEMM runs W4 weights against BF16 activations — the W4A8
activation path degrades to A16 in hardware. The int4 weight storage and
the fused dequant-on-the-fly GEMM are real; single-GEMM cosine vs BF16 is
~0.994 at group size 64.

Shape contract (all derived, no hidden state):

  weight (checkpoint layout) : (N, K) BF16, K % W4A8_GROUP_SIZE == 0, N % 8 == 0
  packed GEMM operand        : (K, N // 8) INT32   (int4x8 packed along N)
  scale GEMM operand         : (K // W4A8_GROUP_SIZE, N) BF16

The activation-side ``npu_w4_quantize`` is a deliberate identity: it exists
so the shared ``(x_q, x_scale) -> quant_matmul(x_q, x_scale, w, w_scale)``
calling convention used by MAGI-2 grouped linears and the MoE expert loop
stays uniform across quant formats.
"""

from __future__ import annotations

import torch

# Group size (K-dim elements sharing one scale). Validated against the
# kernel at 32/64/128; 64 matches the common Ascend W4 recipes. The kernel
# additionally requires 32 <= group <= K - 1, so narrow-K layers fall back
# to 32 before giving up (see _resolve_w4_group_size).
W4A8_GROUP_SIZE = 64


def _resolve_w4_group_size(k: int) -> int | None:
    """Largest validated group size for a K-dim of ``k``, or None.

    The kernel constraint is ``32 <= group <= k - 1`` with ``group`` a
    multiple of 32 dividing ``k``; prefer 64 (production recipe) and fall
    back to 32 for narrow layers (e.g. d_head 64 in small configs).
    """
    for group in (W4A8_GROUP_SIZE, 32):
        if k % group == 0 and 32 <= group <= k - 1:
            return group
    return None


def _quantize_weight_int4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Symmetric groupwise INT4 quantization of a 2-D ``(N, K)`` BF16 tensor.

    Returns ``(q_signed (N, K) int32 in [-8, 7], scale (N, K // group) BF16,
    group)``. The group size is derived from K (64, else 32) and returned so
    callers can assert the layout they will later re-derive at GEMM time.
    Runs on whatever device the input lives on (NPU for serving, CPU stays
    possible for tooling).
    """
    import torch_npu  # noqa: F401  (device context only; math below is plain torch)

    n, k = weight.shape
    group_size = _resolve_w4_group_size(k)
    if group_size is None:
        raise ValueError(f"W4 quantization found no valid group size for K={k}")
    if n % 8:
        raise ValueError(f"W4 int4 packing requires N % 8 == 0, got N={n}")
    w = weight.float().view(n, k // group_size, group_size)
    absmax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = absmax / 7.0
    q = torch.clamp(torch.round(w / scale), -8, 7)
    return q.reshape(n, k).to(torch.int32), scale.squeeze(-1).to(torch.bfloat16), group_size


def npu_w4_quantize(tensor_2d: torch.Tensor) -> tuple[torch.Tensor, None]:
    """Activation no-op for the shared quant-op-pair contract (see module doc).

    The fused kernel consumes BF16 activations on current SoCs, so the
    "quantized" activation is the input itself and the scale slot is None.
    The GEMM additionally requires a contiguous x (or a last-two-dims
    transpose); MoE expert gathers hand over a ``[:, head]`` view, so
    materialize one here — a no-op for already-contiguous inputs.
    """
    return tensor_2d.contiguous(), None


def npu_w4_pack_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize + pack a 2-D ``(N, K)`` BF16 weight into GEMM operands.

    Returns ``(packed (K, N // 8) INT32, scale (K // group, N) BF16)`` —
    both already in the K-major orientation ``npu_weight_quant_batchmatmul``
    consumes, mirroring how the INT8 method stores its ``(K, N)`` int8
    weight. The group size is self-describing in the shapes (the GEMM side
    re-derives it), 64 where K allows and 32 for narrow layers.
    Mirrors the op call in ``NPUW4A8OnlineLinearMethod``.
    """
    import torch_npu

    q, scale, _group = _quantize_weight_int4(weight)
    packed = torch_npu.npu_convert_weight_to_int4pack(q.t().contiguous(), inner_k_tiles=0)
    return packed, scale.t().contiguous()


def npu_w4_quant_matmul(
    x_q: torch.Tensor,
    x_scale: None,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    output_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused W4 GEMM with the canonical prepared layouts.

    ``x_q`` is the BF16 activation (``x_scale`` unused — see module doc),
    ``weight`` the packed ``(K, N // 8)`` INT32 operand and ``weight_scale``
    the ``(K // group, N)`` BF16 scales produced by ``npu_w4_pack_weight``.
    The group size is derived from the two shapes, so no hidden state is
    shared between the quantize and matmul sides.
    """
    import torch_npu

    del x_scale  # BF16-activation path; kept for the shared op-pair signature
    if bias is not None:
        bias = bias.to(x_q.dtype)
    if weight.storage_offset() or weight.untyped_storage().nbytes() != weight.numel() * weight.element_size():
        # The aclnn int4 GEMM misreads a packed weight that is a slice of a
        # larger storage (validated on 950PR: per-expert stacks of (K, N//8)
        # int32 packs read back as expert 0 for every offset). Scale slices
        # are unaffected; hand the kernel a compact copy of the weight only.
        weight = weight.clone()
    k = weight.shape[0]
    group_size = k // weight_scale.shape[0]
    output = torch_npu.npu_weight_quant_batchmatmul(
        x_q,
        weight,
        weight_scale,
        bias=bias,
        antiquant_group_size=group_size,
    )
    return output if output.dtype == output_dtype else output.to(output_dtype)


__all__ = [
    "W4A8_GROUP_SIZE",
    "npu_w4_pack_weight",
    "npu_w4_quant_matmul",
    "npu_w4_quantize",
]

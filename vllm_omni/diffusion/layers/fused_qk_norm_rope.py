# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Q/K RMSNorm followed by packed RoPE (non-interleaved or interleaved).

The public contract is shared by diffusion attention implementations:

* ``q`` and ``k`` are ``[tokens, heads, head_dim]``;
* norm weights are one-dimensional ``[head_dim]`` tensors;
* ``rope_table`` is ``[tokens, rotary_dim]`` and stores
  ``[cos(theta), sin(theta)]`` with ``theta`` of width ``rotary_dim // 2``;
  its dtype is either the activation dtype or float32;
* ``interleaved=False`` rotates half-split pairs ``(d, d + rotary_dim/2)``
  (MiniMax-H3); ``interleaved=True`` rotates adjacent pairs ``(2i, 2i + 1)``
  with ``theta_i`` (Boogu-Image, matching its ``apply_rotary_emb``).

``fused_joint_qkv_norm_rope`` is the dual-stream variant: two ``[B, S_i, H, D]``
streams with their own norm weights (text / image in Flux.2) are normalized,
rotated and written — together with their V rows — straight into the joint
``[B, S_0 + S_1, H, D]`` Q/K/V that attention consumes, replacing the block's
four norms, three ``cat`` copies and two RoPE passes with one launch.

The CUDA fast path fuses RMSNorm and RoPE without materializing normalized Q/K
or rotary-product intermediates. The interleaved mode supports any even
``rotary_dim <= head_dim <= 256`` (``tl.arange`` padding to the next power of
two); the half-split mode keeps the pre-existing kernel and its MiniMax-H3
geometry contract (``head_dim == 128``, ``rotary_dim == 96``). Ascend
composes its RMSNorm and rotary fused primitives on the MiniMax-H3 geometry;
unsupported inputs use the eager reference. The packed MiniMax-H3 entry point
``fused_qkv_split_norm_rope`` uses MindIE-SD's Eagle operator when available
on Ascend.

``cuda_rms_norm=True`` (single-stream and joint ops) reproduces the vLLM CUDA
RMSNorm reduction order and keeps the rotation free of FMA contraction, so for
BF16 ``head_dim == rotary_dim == 128`` the fused output is bit-identical to
vLLM ``RMSNorm`` followed by eager RoPE. Consumers whose eager chain is that
CUDA kernel pass it; consumers whose reference is the Triton reduction (the
per-stream fused path) keep the default.
"""

from __future__ import annotations

import importlib
import os

import torch
import torch.nn.functional as F
from torch.library import Library
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_omni.diffusion import envs
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

_FUSED_HEAD_DIM = 128
_FUSED_ROTARY_DIM = 96
# Interleaved-mode geometry bounds (any even rotary_dim <= head_dim <= this).
_FUSED_MAX_HEAD_DIM = 256
_HEADS_PER_PROGRAM = 8
# The per-token Q/K kernel unrolls this many head groups of _HEADS_PER_PROGRAM heads each.
_TOKEN_QK_MAX_GROUPS = 8
# The combined interleaved kernel: one warp per program, eight heads per
# program (bitwise-identical to four; faster in 51 of 52 measured H200 cases
# across 320 to 16K tokens and 8 to 64 heads, slower only at 20 heads, by 2.6%).
_INTERLEAVED_HEADS_PER_PROGRAM = 8


def _apply_rope_table(
    x: torch.Tensor,
    rope_table: torch.Tensor,
    rotary_dim: int,
    *,
    interleaved: bool = False,
    dtype: torch.dtype | None = None,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Eager RoPE application: the fallback and the unit-test reference.

    Shapes: ``x`` is the normalized ``[tokens, heads, head_dim]`` tensor;
    ``rope_table`` is ``[tokens, rotary_dim]`` storing
    ``[cos(theta) | sin(theta)]`` with ``theta`` of width ``rotary_dim // 2``.

    ``interleaved`` selects the pairing: half-split ``(d, d + rotary_dim/2)``
    sharing ``theta_d`` (MiniMax-H3) or adjacent pairs ``(2i, 2i + 1)``
    sharing ``theta_i`` (Boogu-Image). ``dtype`` is the precision the
    rotation arithmetic runs in and ``output_dtype`` the precision the result
    is cast to; both default to ``x``'s dtype (the historical half-split
    behaviour). The interleaved caller passes ``dtype=torch.float32`` to
    match the Triton kernel's composition — fp32 rotation of the
    bf16-rounded normalized value, one final rounding — which is also how
    vLLM's own ``fused_qk_norm_rope`` Triton kernel and Boogu's eager
    ``apply_rotary_emb`` order their rounding.
    """
    compute_dtype = x.dtype if dtype is None else dtype
    out_dtype = x.dtype if output_dtype is None else output_dtype
    half = rotary_dim // 2
    x_c = x.to(compute_dtype)
    cos = rope_table[..., :half].to(compute_dtype).unsqueeze(1)
    sin = rope_table[..., half:].to(compute_dtype).unsqueeze(1)
    first = x_c[..., 0:rotary_dim:2] if interleaved else x_c[..., :half]
    second = x_c[..., 1:rotary_dim:2] if interleaved else x_c[..., half:rotary_dim]
    rotated_first = first * cos - second * sin
    rotated_second = second * cos + first * sin
    if interleaved:
        # stack(..., dim=-1) pairs (new_even_i, new_odd_i) into
        # [..., half, 2]; flatten(-2) lays the pairs back out as
        # [e0, o0, e1, o1, ...] — back to their interleaved positions.
        rotated = torch.stack(
            (rotated_first, rotated_second),
            dim=-1,
        ).flatten(-2)
        return torch.cat((rotated, x_c[..., rotary_dim:]), dim=-1).to(out_dtype)
    else:
        return torch.cat(
            (
                rotated_first,
                rotated_second,
                x_c[..., rotary_dim:],
            ),
            dim=-1,
        ).to(out_dtype)


if HAS_TRITON:

    @triton.jit
    def _rms_norm_rope_kernel(
        x_ptr,
        weight_ptr,
        rope_table_ptr,
        out_ptr,
        x_stride_t,
        x_stride_h,
        x_stride_d,
        rope_stride_t,
        out_stride_t,
        out_stride_h,
        out_stride_d,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        rotary_half: tl.constexpr,
        eps: tl.constexpr,
        heads_per_program: tl.constexpr,
    ):
        # Long-video Q/K views can span more than 2**31 elements of fused QKV storage.
        token = tl.program_id(0).to(tl.int64)
        head_group = tl.program_id(1)
        heads = head_group * heads_per_program + tl.arange(0, heads_per_program)
        dims = tl.arange(0, head_dim)
        mask = heads[:, None] < num_heads
        offsets = token * x_stride_t + heads[:, None] * x_stride_h + dims[None, :] * x_stride_d

        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + dims).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / head_dim + eps)
        normalized = (x * inv_rms[:, None] * weight[None, :]).to(tl.bfloat16)

        rotary_dim = rotary_half * 2
        pair_dims = tl.where(
            dims < rotary_half,
            dims + rotary_half,
            tl.where(dims < rotary_dim, dims - rotary_half, dims),
        )
        pair_offsets = token * x_stride_t + heads[:, None] * x_stride_h + pair_dims[None, :] * x_stride_d
        pair_x = tl.load(x_ptr + pair_offsets, mask=mask, other=0.0).to(tl.float32)
        pair_weight = tl.load(weight_ptr + pair_dims).to(tl.float32)
        pair_normalized = (pair_x * inv_rms[:, None] * pair_weight[None, :]).to(tl.bfloat16)

        freq_dims = tl.where(
            dims < rotary_half,
            dims,
            tl.where(dims < rotary_dim, dims - rotary_half, 0),
        )
        table_offsets = token * rope_stride_t + freq_dims
        cos = tl.load(rope_table_ptr + table_offsets).to(tl.float32)
        sin = tl.load(rope_table_ptr + table_offsets + rotary_half).to(tl.float32)
        first = normalized.to(tl.float32) * cos - pair_normalized.to(tl.float32) * sin
        second = normalized.to(tl.float32) * cos + pair_normalized.to(tl.float32) * sin
        output = tl.where(
            dims < rotary_dim,
            tl.where(dims < rotary_half, first, second),
            normalized.to(tl.float32),
        )

        out_offsets = token * out_stride_t + heads[:, None] * out_stride_h + dims[None, :] * out_stride_d
        tl.store(out_ptr + out_offsets, output, mask=mask)

    @triton.jit
    def _token_qk_load_group(
        in_ptr,
        group: tl.constexpr,
        dims,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        heads_per_program: tl.constexpr,
    ):
        heads = group * heads_per_program + tl.arange(0, heads_per_program)
        return tl.load(in_ptr + heads[:, None] * head_dim + dims[None, :], mask=heads[:, None] < num_heads, other=0.0)

    @triton.jit
    def _token_qk_store_group(
        out_ptr,
        group: tl.constexpr,
        x,
        dims,
        pair_dims,
        weight,
        cos,
        signed_sin,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        rotary_half: tl.constexpr,
        eps: tl.constexpr,
        heads_per_program: tl.constexpr,
    ):
        heads = group * heads_per_program + tl.arange(0, heads_per_program)
        x = x.to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / head_dim + eps)
        normalized = (x * inv_rms[:, None] * weight[None, :]).to(tl.bfloat16)
        pair_normalized = tl.gather(normalized, tl.broadcast_to(pair_dims[None, :], normalized.shape), axis=1)
        rotated = normalized.to(tl.float32) * cos + pair_normalized.to(tl.float32) * signed_sin
        output = tl.where(dims < 2 * rotary_half, rotated, normalized.to(tl.float32))
        tl.store(out_ptr + heads[:, None] * head_dim + dims[None, :], output, mask=heads[:, None] < num_heads)

    @triton.jit
    def _token_qk_norm_rope_kernel(
        q_ptr,
        k_ptr,
        q_weight_ptr,
        k_weight_ptr,
        rope_table_ptr,
        out_q_ptr,
        out_k_ptr,
        q_stride_t,
        k_stride_t,
        rope_stride_t,
        out_q_stride_t,
        out_k_stride_t,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        rotary_half: tl.constexpr,
        eps: tl.constexpr,
        heads_per_program: tl.constexpr,
    ):
        """Half-split RMSNorm + RoPE of every head of one token of Q (even programs) or K (odd programs)."""
        tl.static_assert(num_heads <= 8 * heads_per_program)  # eight unrolled head groups below
        pid = tl.program_id(0)
        token = (pid // 2).to(tl.int64)
        if pid % 2 == 0:
            in_ptr = q_ptr + token * q_stride_t
            weight_ptr = q_weight_ptr
            out_ptr = out_q_ptr + token * out_q_stride_t
        else:
            in_ptr = k_ptr + token * k_stride_t
            weight_ptr = k_weight_ptr
            out_ptr = out_k_ptr + token * out_k_stride_t
        dims = tl.arange(0, head_dim)
        rotary_dim = rotary_half * 2
        pair_dims = tl.where(
            dims < rotary_half,
            dims + rotary_half,
            tl.where(dims < rotary_dim, dims - rotary_half, dims),
        )
        freq_dims = tl.where(
            dims < rotary_half,
            dims,
            tl.where(dims < rotary_dim, dims - rotary_half, 0),
        )
        x0 = _token_qk_load_group(in_ptr, 0, dims, num_heads, head_dim, heads_per_program)
        if num_heads > heads_per_program:
            x1 = _token_qk_load_group(in_ptr, 1, dims, num_heads, head_dim, heads_per_program)
        if num_heads > 2 * heads_per_program:
            x2 = _token_qk_load_group(in_ptr, 2, dims, num_heads, head_dim, heads_per_program)
        if num_heads > 3 * heads_per_program:
            x3 = _token_qk_load_group(in_ptr, 3, dims, num_heads, head_dim, heads_per_program)
        if num_heads > 4 * heads_per_program:
            x4 = _token_qk_load_group(in_ptr, 4, dims, num_heads, head_dim, heads_per_program)
        if num_heads > 5 * heads_per_program:
            x5 = _token_qk_load_group(in_ptr, 5, dims, num_heads, head_dim, heads_per_program)
        if num_heads > 6 * heads_per_program:
            x6 = _token_qk_load_group(in_ptr, 6, dims, num_heads, head_dim, heads_per_program)
        if num_heads > 7 * heads_per_program:
            x7 = _token_qk_load_group(in_ptr, 7, dims, num_heads, head_dim, heads_per_program)
        weight = tl.load(weight_ptr + dims).to(tl.float32)
        table_offsets = token * rope_stride_t + freq_dims
        cos = tl.load(rope_table_ptr + table_offsets).to(tl.float32)
        sin = tl.load(rope_table_ptr + table_offsets + rotary_half).to(tl.float32)
        signed_sin = tl.where(dims < rotary_half, -sin, sin)
        _token_qk_store_group(
            out_ptr, 0, x0, dims, pair_dims, weight, cos, signed_sin, num_heads, head_dim, rotary_half, eps,
            heads_per_program,
        )  # fmt: skip
        if num_heads > heads_per_program:
            _token_qk_store_group(
                out_ptr, 1, x1, dims, pair_dims, weight, cos, signed_sin, num_heads, head_dim, rotary_half, eps,
                heads_per_program,
            )  # fmt: skip
        if num_heads > 2 * heads_per_program:
            _token_qk_store_group(
                out_ptr, 2, x2, dims, pair_dims, weight, cos, signed_sin, num_heads, head_dim, rotary_half, eps,
                heads_per_program,
            )  # fmt: skip
        if num_heads > 3 * heads_per_program:
            _token_qk_store_group(
                out_ptr, 3, x3, dims, pair_dims, weight, cos, signed_sin, num_heads, head_dim, rotary_half, eps,
                heads_per_program,
            )  # fmt: skip
        if num_heads > 4 * heads_per_program:
            _token_qk_store_group(
                out_ptr, 4, x4, dims, pair_dims, weight, cos, signed_sin, num_heads, head_dim, rotary_half, eps,
                heads_per_program,
            )  # fmt: skip
        if num_heads > 5 * heads_per_program:
            _token_qk_store_group(
                out_ptr, 5, x5, dims, pair_dims, weight, cos, signed_sin, num_heads, head_dim, rotary_half, eps,
                heads_per_program,
            )  # fmt: skip
        if num_heads > 6 * heads_per_program:
            _token_qk_store_group(
                out_ptr, 6, x6, dims, pair_dims, weight, cos, signed_sin, num_heads, head_dim, rotary_half, eps,
                heads_per_program,
            )  # fmt: skip
        if num_heads > 7 * heads_per_program:
            _token_qk_store_group(
                out_ptr, 7, x7, dims, pair_dims, weight, cos, signed_sin, num_heads, head_dim, rotary_half, eps,
                heads_per_program,
            )  # fmt: skip

    @triton.jit
    def _norm_rope_tile(
        in_ptr,
        weight_ptr,
        rope_table_ptr,
        out_ptr,
        in_row,
        out_row,
        in_stride_t,
        in_stride_h,
        in_stride_d,
        rope_stride_t,
        out_stride_t,
        out_stride_h,
        out_stride_d,
        heads,
        mask,
        dims,
        dim_mask,
        head_dim: tl.constexpr,
        rotary_half: tl.constexpr,
        eps: tl.constexpr,
        interleaved: tl.constexpr,
        cuda_rms_norm: tl.constexpr = False,
    ):
        """One ``[heads_per_program, padded_dim]`` RMSNorm + RoPE tile.

        Shared by ``_qk_norm_rope_kernel`` (``in_row == out_row``) and
        ``_joint_qkv_norm_rope_kernel``, which gathers each output row from
        one of two streams (``in_row`` into that stream's projection,
        ``out_row`` into the joint sequence and the rope table).
        """
        offsets = in_row * in_stride_t + heads[:, None] * in_stride_h + dims[None, :] * in_stride_d
        x = tl.load(in_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + dims, mask=dim_mask, other=0.0).to(tl.float32)
        if cuda_rms_norm:
            # Match vLLM CUDA's vector accumulation and ordered lane reduction.
            tl.static_assert(head_dim == 128 and rotary_half == 64 and interleaved)
            hpp: tl.constexpr = heads.shape[0]
            groups = tl.arange(0, 16)
            head_mask = tl.gather(mask, tl.full((hpp, 1), 0, tl.int32), axis=1)
            row = in_row * in_stride_t + heads[:, None] * in_stride_h
            acc = tl.full((hpp, 16), 0, tl.float32)
            for element in tl.static_range(8):
                xv = tl.load(
                    in_ptr + row + (groups * 8 + element)[None, :] * in_stride_d, mask=head_mask, other=0.0
                ).to(tl.float32)
                acc = tl.fma(xv, xv, acc)
            for step in tl.static_range(4):
                distance = 1 << step
                indices = tl.broadcast_to(((groups + distance) & 15)[None, :], (hpp, 16))
                other = tl.gather(acc, indices, axis=1)
                acc = tl.where((groups + distance)[None, :] < 16, acc + other, acc)
            total = tl.sum(tl.where(groups[None, :] == 0, acc, 0.0), axis=1)
            inv_rms = tl.rsqrt(total / head_dim + eps)
        else:
            inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / head_dim + eps)
        normalized = (x * inv_rms[:, None] * weight[None, :]).to(tl.bfloat16)

        rotary_dim = rotary_half * 2
        if interleaved:
            pair_dims = tl.where(dims < rotary_dim, dims ^ 1, dims)
            freq_dims = tl.where(dims < rotary_dim, dims // 2, 0)
            is_first = (dims % 2) == 0
        else:
            pair_dims = tl.where(
                dims < rotary_half,
                dims + rotary_half,
                tl.where(dims < rotary_dim, dims - rotary_half, dims),
            )
            freq_dims = tl.where(
                dims < rotary_half,
                dims,
                tl.where(dims < rotary_dim, dims - rotary_half, 0),
            )
            is_first = dims < rotary_half
        pair_offsets = in_row * in_stride_t + heads[:, None] * in_stride_h + pair_dims[None, :] * in_stride_d
        pair_x = tl.load(in_ptr + pair_offsets, mask=mask, other=0.0).to(tl.float32)
        pair_weight = tl.load(weight_ptr + pair_dims, mask=pair_dims < head_dim, other=0.0).to(tl.float32)
        pair_normalized = (pair_x * inv_rms[:, None] * pair_weight[None, :]).to(tl.bfloat16)
        table_offsets = out_row * rope_stride_t + freq_dims
        cos = tl.load(rope_table_ptr + table_offsets).to(tl.float32)
        sin = tl.load(rope_table_ptr + table_offsets + rotary_half).to(tl.float32)
        first = normalized.to(tl.float32) * cos - pair_normalized.to(tl.float32) * sin
        second = normalized.to(tl.float32) * cos + pair_normalized.to(tl.float32) * sin
        output = tl.where(
            dims < rotary_dim,
            tl.where(is_first, first, second),
            normalized.to(tl.float32),
        )
        out_offsets = out_row * out_stride_t + heads[:, None] * out_stride_h + dims[None, :] * out_stride_d
        tl.store(out_ptr + out_offsets, output, mask=mask)

    @triton.jit
    def _qk_norm_rope_kernel(
        q_ptr,
        k_ptr,
        q_weight_ptr,
        k_weight_ptr,
        rope_table_ptr,
        out_q_ptr,
        out_k_ptr,
        q_stride_t,
        q_stride_h,
        q_stride_d,
        k_stride_t,
        k_stride_h,
        k_stride_d,
        rope_stride_t,
        out_q_stride_t,
        out_q_stride_h,
        out_q_stride_d,
        out_k_stride_t,
        out_k_stride_h,
        out_k_stride_d,
        num_q_heads: tl.constexpr,
        num_kv_heads: tl.constexpr,
        head_dim: tl.constexpr,
        padded_dim: tl.constexpr,  # next power of 2 >= head_dim (tl.arange needs a power of 2)
        rotary_half: tl.constexpr,
        eps: tl.constexpr,
        heads_per_program: tl.constexpr,
        q_head_groups: tl.constexpr,
        interleaved: tl.constexpr,
        cuda_rms_norm: tl.constexpr = False,
    ):
        """Fused per-head RMSNorm + RoPE for Q and K in one launch.

        Grid axis 1 assigns the first ``q_head_groups`` programs of a token
        to Q and the rest to K, so the small K grid hides inside Q's waves
        instead of paying its own latency-bound launch. ``interleaved``
        selects the pairing, mirroring ``_apply_rope_table``:

        * ``True`` — adjacent pairs ``(2i, 2i+1)`` sharing ``theta_i``.
        * ``False`` — half-split pairs ``(d, d + rotary_half)`` sharing
          ``theta_d``. Production traffic still routes half-split inputs
          through ``_rms_norm_rope_kernel``; this mode is test-covered and
          awaits the maintainers' call before taking over that path.

        The modes differ only in the pair/frequency/selector index
        expressions; the arithmetic lives in ``_norm_rope_tile``, shared
        with the two-stream kernel. Beyond the rotary width (partial rotary
        or lane padding) the output is the normalized value unchanged.
        """
        # Long-video Q/K views can span more than 2**31 elements of fused QKV storage.
        token = tl.program_id(0).to(tl.int64)
        head_group = tl.program_id(1)
        dims = tl.arange(0, padded_dim)
        dim_mask = dims < head_dim
        if head_group < q_head_groups:
            heads = head_group * heads_per_program + tl.arange(0, heads_per_program)
            # Valid-domain mask: rows beyond the head count (when it is not a
            # multiple of heads_per_program) and padded lanes beyond head_dim.
            mask = (heads[:, None] < num_q_heads) & dim_mask[None, :]
            in_ptr = q_ptr
            weight_ptr = q_weight_ptr
            out_ptr = out_q_ptr
            in_stride_t, in_stride_h, in_stride_d = q_stride_t, q_stride_h, q_stride_d
            out_stride_t, out_stride_h, out_stride_d = (
                out_q_stride_t,
                out_q_stride_h,
                out_q_stride_d,
            )
        else:
            heads = (head_group - q_head_groups) * heads_per_program + tl.arange(0, heads_per_program)
            mask = (heads[:, None] < num_kv_heads) & dim_mask[None, :]
            in_ptr = k_ptr
            weight_ptr = k_weight_ptr
            out_ptr = out_k_ptr
            in_stride_t, in_stride_h, in_stride_d = k_stride_t, k_stride_h, k_stride_d
            out_stride_t, out_stride_h, out_stride_d = (
                out_k_stride_t,
                out_k_stride_h,
                out_k_stride_d,
            )

        _norm_rope_tile(
            in_ptr,
            weight_ptr,
            rope_table_ptr,
            out_ptr,
            token,
            token,
            in_stride_t,
            in_stride_h,
            in_stride_d,
            rope_stride_t,
            out_stride_t,
            out_stride_h,
            out_stride_d,
            heads,
            mask,
            dims,
            dim_mask,
            head_dim,
            rotary_half,
            eps,
            interleaved,
            cuda_rms_norm,
        )

    @triton.jit
    def _joint_qkv_norm_rope_kernel(
        q0_ptr,
        k0_ptr,
        v0_ptr,
        q1_ptr,
        k1_ptr,
        v1_ptr,
        q0_weight_ptr,
        k0_weight_ptr,
        q1_weight_ptr,
        k1_weight_ptr,
        rope_table_ptr,
        out_q_ptr,
        out_k_ptr,
        out_v_ptr,
        q0_stride_t,
        q0_stride_h,
        q0_stride_d,
        k0_stride_t,
        k0_stride_h,
        k0_stride_d,
        v0_stride_t,
        v0_stride_h,
        v0_stride_d,
        q1_stride_t,
        q1_stride_h,
        q1_stride_d,
        k1_stride_t,
        k1_stride_h,
        k1_stride_d,
        v1_stride_t,
        v1_stride_h,
        v1_stride_d,
        rope_stride_t,
        out_q_stride_t,
        out_q_stride_h,
        out_q_stride_d,
        out_k_stride_t,
        out_k_stride_h,
        out_k_stride_d,
        out_v_stride_t,
        out_v_stride_h,
        out_v_stride_d,
        seq_len_0,
        seq_len_1,
        num_q_heads: tl.constexpr,
        num_kv_heads: tl.constexpr,
        head_dim: tl.constexpr,
        padded_dim: tl.constexpr,
        rotary_half: tl.constexpr,
        eps: tl.constexpr,
        heads_per_program: tl.constexpr,
        q_head_groups: tl.constexpr,
        kv_head_groups: tl.constexpr,
        cuda_rms_norm: tl.constexpr,
    ):
        """Two-stream Q/K RMSNorm + RoPE and V gather, written in attention's
        joint input layout.

        Dual-stream DiT blocks (Flux.2, SD3, ...) normalize the text and the
        image Q/K with separate weights, concatenate the two streams along the
        sequence, apply RoPE and hand ``[B, S_0 + S_1, H, D]`` Q/K/V to
        attention. This kernel reads each stream straight from its own
        ``[B * S_i, H, D]`` projection view and writes the normalized, rotated
        Q/K rows and the V rows directly into the joint ``[B * (S_0 + S_1),
        H, D]`` outputs (stream 0 first) — the tensors attention consumes —
        so neither the normalized tensors nor the three ``cat`` copies are
        materialized.

        Grid axis 0 enumerates joint output rows; axis 1 assigns Q, then K,
        then V head groups (V programs only gather). Q/K use
        ``_norm_rope_tile`` in its interleaved mode — ``_qk_norm_rope_kernel``'s
        arithmetic unchanged, including ``cuda_rms_norm``; the row selects its
        stream's pointer, weights and strides. ``rope_table`` is indexed by the
        joint output row.
        """
        # Preserve 64-bit addressing when a stream's projection view spans 2**31 elements.
        token = tl.program_id(0).to(tl.int64)
        head_group = tl.program_id(1)
        seq_total = seq_len_0 + seq_len_1
        batch = token // seq_total
        pos = token % seq_total
        in_stream_1 = pos >= seq_len_0
        if in_stream_1:
            in_row = batch * seq_len_1 + (pos - seq_len_0)
        else:
            in_row = batch * seq_len_0 + pos

        dims = tl.arange(0, padded_dim)
        dim_mask = dims < head_dim
        is_qk = head_group < q_head_groups + kv_head_groups
        if head_group < q_head_groups:
            heads = head_group * heads_per_program + tl.arange(0, heads_per_program)
            mask = (heads[:, None] < num_q_heads) & dim_mask[None, :]
            out_ptr = out_q_ptr
            out_stride_t, out_stride_h, out_stride_d = out_q_stride_t, out_q_stride_h, out_q_stride_d
            if in_stream_1:
                in_ptr, weight_ptr = q1_ptr, q1_weight_ptr
                in_stride_t, in_stride_h, in_stride_d = q1_stride_t, q1_stride_h, q1_stride_d
            else:
                in_ptr, weight_ptr = q0_ptr, q0_weight_ptr
                in_stride_t, in_stride_h, in_stride_d = q0_stride_t, q0_stride_h, q0_stride_d
        elif is_qk:
            heads = (head_group - q_head_groups) * heads_per_program + tl.arange(0, heads_per_program)
            mask = (heads[:, None] < num_kv_heads) & dim_mask[None, :]
            out_ptr = out_k_ptr
            out_stride_t, out_stride_h, out_stride_d = out_k_stride_t, out_k_stride_h, out_k_stride_d
            if in_stream_1:
                in_ptr, weight_ptr = k1_ptr, k1_weight_ptr
                in_stride_t, in_stride_h, in_stride_d = k1_stride_t, k1_stride_h, k1_stride_d
            else:
                in_ptr, weight_ptr = k0_ptr, k0_weight_ptr
                in_stride_t, in_stride_h, in_stride_d = k0_stride_t, k0_stride_h, k0_stride_d
        else:
            heads = (head_group - q_head_groups - kv_head_groups) * heads_per_program + tl.arange(0, heads_per_program)
            mask = (heads[:, None] < num_kv_heads) & dim_mask[None, :]
            out_ptr = out_v_ptr
            out_stride_t, out_stride_h, out_stride_d = out_v_stride_t, out_v_stride_h, out_v_stride_d
            # V is gathered, not normalized: the weight pointer is unused.
            if in_stream_1:
                in_ptr, weight_ptr = v1_ptr, q0_weight_ptr
                in_stride_t, in_stride_h, in_stride_d = v1_stride_t, v1_stride_h, v1_stride_d
            else:
                in_ptr, weight_ptr = v0_ptr, q0_weight_ptr
                in_stride_t, in_stride_h, in_stride_d = v0_stride_t, v0_stride_h, v0_stride_d

        if is_qk:
            _norm_rope_tile(
                in_ptr,
                weight_ptr,
                rope_table_ptr,
                out_ptr,
                in_row,
                token,
                in_stride_t,
                in_stride_h,
                in_stride_d,
                rope_stride_t,
                out_stride_t,
                out_stride_h,
                out_stride_d,
                heads,
                mask,
                dims,
                dim_mask,
                head_dim,
                rotary_half,
                eps,
                True,
                cuda_rms_norm,
            )
        else:
            offsets = in_row * in_stride_t + heads[:, None] * in_stride_h + dims[None, :] * in_stride_d
            rows = tl.load(in_ptr + offsets, mask=mask, other=0.0)
            out_offsets = token * out_stride_t + heads[:, None] * out_stride_h + dims[None, :] * out_stride_d
            tl.store(out_ptr + out_offsets, rows, mask=mask)


def _eager_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    head_dim: int,
    rotary_dim: int,
    interleaved: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_norm = F.rms_norm(q, (head_dim,), q_weight, eps)
    k_norm = F.rms_norm(k, (head_dim,), k_weight, eps)
    # fp32 rotation for the interleaved (Boogu) semantics; the half-split
    # (H3) reference keeps its historical x-dtype arithmetic via the defaults.
    rope_dtype = torch.float32 if interleaved else None
    return (
        _apply_rope_table(q_norm, rope_table, rotary_dim, interleaved=interleaved, dtype=rope_dtype),
        _apply_rope_table(k_norm, rope_table, rotary_dim, interleaved=interleaved, dtype=rope_dtype),
    )


def _npu_get_expanded_cos_sin(
    rope_table: torch.Tensor,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand half-width cos/sin once per ``rope_table`` with inference-tensor safety."""
    if rope_table.is_inference():
        version = -1
    else:
        try:
            version = int(rope_table._version)
        except RuntimeError:
            version = -1
    cached = getattr(rope_table, "_npu_cos_sin_cache", None)
    if cached is not None and cached[0] == rotary_dim and cached[1] == version:
        return cached[2], cached[3]
    half = rotary_dim // 2
    cos = rope_table[..., :half].unsqueeze(0).unsqueeze(2).repeat(1, 1, 1, 2).contiguous()
    sin = rope_table[..., half:].unsqueeze(0).unsqueeze(2).repeat(1, 1, 1, 2).contiguous()
    try:
        rope_table._npu_cos_sin_cache = (rotary_dim, version, cos, sin)
    except Exception:
        pass
    return cos, sin


def _npu_apply_rope_table(
    x: torch.Tensor,
    rope_table: torch.Tensor,
    rotary_dim: int,
    *,
    cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply H3's rotary dimensions through Ascend's fused rotary kernel."""
    import torch_npu

    x_rot = x[..., :rotary_dim]
    cos, sin = _npu_get_expanded_cos_sin(rope_table, rotary_dim) if cos_sin is None else cos_sin
    x_rot = torch_npu.npu_rotary_mul(x_rot.unsqueeze(0), cos, sin).squeeze(0)
    if os.getenv("VLLM_OMNI_NPU_ROPE_INPLACE", "0") == "1":
        x[..., :rotary_dim].copy_(x_rot)
        return x
    return torch.cat((x_rot, x[..., rotary_dim:]), dim=-1)


if HAS_TRITON:

    @triton.jit
    def _npu_rms_norm_rope96_3chunk48_bt_kernel(
        out_ptr,
        x_ptr,
        w_ptr,
        rope_ptr,
        total_toks,
        tok_offset,
        x_stride_t,
        x_stride_h,
        out_stride_t,
        out_stride_h,
        rope_stride_t,
        bh: tl.constexpr,
        bt: tl.constexpr,
        eps: tl.constexpr,
    ):
        tb = tl.program_id(0).to(tl.int64) * bt + tok_offset
        hg = tl.program_id(1).to(tl.int64)
        h = hg * bh + tl.arange(0, bh)
        d48 = tl.arange(0, 48)
        d32 = tl.arange(0, 32)
        w0 = tl.load(w_ptr + d48).to(tl.float32)[None, :]
        w1 = tl.load(w_ptr + 48 + d48).to(tl.float32)[None, :]
        w2 = tl.load(w_ptr + 96 + d32).to(tl.float32)[None, :]
        for i in tl.static_range(bt):
            tok = tb + i
            if tok < total_toks:
                xbase = x_ptr + tok * x_stride_t + h[:, None] * x_stride_h
                x0 = tl.load(xbase + d48[None, :]).to(tl.float32)
                x1 = tl.load(xbase + 48 + d48[None, :]).to(tl.float32)
                x2 = tl.load(xbase + 96 + d32[None, :]).to(tl.float32)
                sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
                inv_rms = tl.rsqrt(sq / 128.0 + eps)
                n0 = (x0 * inv_rms[:, None] * w0).to(tl.bfloat16).to(tl.float32)
                n1 = (x1 * inv_rms[:, None] * w1).to(tl.bfloat16).to(tl.float32)
                n2 = (x2 * inv_rms[:, None] * w2).to(tl.bfloat16)
                rbase = rope_ptr + tok * rope_stride_t
                cos = tl.load(rbase + d48).to(tl.float32)[None, :]
                sin = tl.load(rbase + 48 + d48).to(tl.float32)[None, :]
                obase = out_ptr + tok * out_stride_t + h[:, None] * out_stride_h
                tl.store(obase + d48[None, :], (n0 * cos - n1 * sin).to(tl.bfloat16))
                tl.store(obase + 48 + d48[None, :], (n1 * cos + n0 * sin).to(tl.bfloat16))
                tl.store(obase + 96 + d32[None, :], n2)

    @triton.jit
    def _npu_rms_norm_rope96_to_wire_2shard_bt_kernel(
        wire_ptr,
        x_ptr,
        w_ptr,
        rope_ptr,
        total_toks,
        tok_offset,
        x_stride_t,
        x_stride_h,
        wire_stride_n,
        wire_stride_t,
        wire_stride_h,
        rope_stride_t,
        h_shard: tl.constexpr,
        bt: tl.constexpr,
        eps: tl.constexpr,
    ):
        tb = tl.program_id(0).to(tl.int64) * bt + tok_offset
        h0 = tl.arange(0, h_shard)
        d48 = tl.arange(0, 48)
        d32 = tl.arange(0, 32)
        w0 = tl.load(w_ptr + d48).to(tl.float32)[None, :]
        w1 = tl.load(w_ptr + 48 + d48).to(tl.float32)[None, :]
        w2 = tl.load(w_ptr + 96 + d32).to(tl.float32)[None, :]
        for i in tl.static_range(bt):
            tok = tb + i
            if tok < total_toks:
                rbase = rope_ptr + tok * rope_stride_t
                cos = tl.load(rbase + d48).to(tl.float32)[None, :]
                sin = tl.load(rbase + 48 + d48).to(tl.float32)[None, :]

                xb0 = x_ptr + tok * x_stride_t + h0[:, None] * x_stride_h
                x0 = tl.load(xb0 + d48[None, :]).to(tl.float32)
                x1 = tl.load(xb0 + 48 + d48[None, :]).to(tl.float32)
                x2 = tl.load(xb0 + 96 + d32[None, :]).to(tl.float32)
                inv0 = tl.rsqrt(
                    (tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / 128.0 + eps
                )
                n0 = (x0 * inv0[:, None] * w0).to(tl.bfloat16).to(tl.float32)
                n1 = (x1 * inv0[:, None] * w1).to(tl.bfloat16).to(tl.float32)
                n2 = (x2 * inv0[:, None] * w2).to(tl.bfloat16)
                ob0 = wire_ptr + tok * wire_stride_t + h0[:, None] * wire_stride_h
                tl.store(ob0 + d48[None, :], (n0 * cos - n1 * sin).to(tl.bfloat16))
                tl.store(ob0 + 48 + d48[None, :], (n1 * cos + n0 * sin).to(tl.bfloat16))
                tl.store(ob0 + 96 + d32[None, :], n2)

                xb1 = x_ptr + tok * x_stride_t + (h_shard + h0)[:, None] * x_stride_h
                y0 = tl.load(xb1 + d48[None, :]).to(tl.float32)
                y1 = tl.load(xb1 + 48 + d48[None, :]).to(tl.float32)
                y2 = tl.load(xb1 + 96 + d32[None, :]).to(tl.float32)
                inv1 = tl.rsqrt(
                    (tl.sum(y0 * y0, axis=1) + tl.sum(y1 * y1, axis=1) + tl.sum(y2 * y2, axis=1)) / 128.0 + eps
                )
                m0 = (y0 * inv1[:, None] * w0).to(tl.bfloat16).to(tl.float32)
                m1 = (y1 * inv1[:, None] * w1).to(tl.bfloat16).to(tl.float32)
                m2 = (y2 * inv1[:, None] * w2).to(tl.bfloat16)
                ob1 = wire_ptr + wire_stride_n + tok * wire_stride_t + h0[:, None] * wire_stride_h
                tl.store(ob1 + d48[None, :], (m0 * cos - m1 * sin).to(tl.bfloat16))
                tl.store(ob1 + 48 + d48[None, :], (m1 * cos + m0 * sin).to(tl.bfloat16))
                tl.store(ob1 + 96 + d32[None, :], m2)

    @triton.jit
    def _npu_rms_norm_rope96_to_wire_nshard_bt_kernel(
        wire_ptr,
        x_ptr,
        w_ptr,
        rope_ptr,
        total_toks,
        tok_offset,
        x_stride_t,
        x_stride_h,
        wire_stride_n,
        wire_stride_t,
        wire_stride_h,
        rope_stride_t,
        h_shard: tl.constexpr,
        bt: tl.constexpr,
        eps: tl.constexpr,
    ):
        tb = tl.program_id(0).to(tl.int64) * bt + tok_offset
        shard = tl.program_id(1).to(tl.int64)
        h_local = tl.arange(0, h_shard)
        h_src = shard * h_shard + h_local
        d48 = tl.arange(0, 48)
        d32 = tl.arange(0, 32)
        w0 = tl.load(w_ptr + d48).to(tl.float32)[None, :]
        w1 = tl.load(w_ptr + 48 + d48).to(tl.float32)[None, :]
        w2 = tl.load(w_ptr + 96 + d32).to(tl.float32)[None, :]
        for i in tl.static_range(bt):
            tok = tb + i
            if tok < total_toks:
                xbase = x_ptr + tok * x_stride_t + h_src[:, None] * x_stride_h
                x0 = tl.load(xbase + d48[None, :]).to(tl.float32)
                x1 = tl.load(xbase + 48 + d48[None, :]).to(tl.float32)
                x2 = tl.load(xbase + 96 + d32[None, :]).to(tl.float32)
                sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
                inv_rms = tl.rsqrt(sq / 128.0 + eps)
                n0 = (x0 * inv_rms[:, None] * w0).to(tl.bfloat16).to(tl.float32)
                n1 = (x1 * inv_rms[:, None] * w1).to(tl.bfloat16).to(tl.float32)
                n2 = (x2 * inv_rms[:, None] * w2).to(tl.bfloat16)
                rbase = rope_ptr + tok * rope_stride_t
                cos = tl.load(rbase + d48).to(tl.float32)[None, :]
                sin = tl.load(rbase + 48 + d48).to(tl.float32)[None, :]
                obase = wire_ptr + shard * wire_stride_n + tok * wire_stride_t + h_local[:, None] * wire_stride_h
                tl.store(obase + d48[None, :], (n0 * cos - n1 * sin).to(tl.bfloat16))
                tl.store(obase + 48 + d48[None, :], (n1 * cos + n0 * sin).to(tl.bfloat16))
                tl.store(obase + 96 + d32[None, :], n2)


_NPU_ROPE96_MAX_GRID_T = 65535
_NPU_ROPE96_BT = 4
_NPU_TRITON_ROPE96_UNSUPPORTED = False


def _is_triton_compile_rejection(exc: BaseException) -> bool:
    """Return True only for expected Triton compile or specialization rejections."""
    if isinstance(exc, MemoryError):
        return False
    oom_type = getattr(torch, "OutOfMemoryError", None)
    if oom_type is not None and isinstance(exc, oom_type):
        return False
    exc_types: list[type[BaseException]] = []
    for mod_path, cls_name in (
        ("triton.compiler.errors", "CompilationError"),
        ("triton.runtime.errors", "OutOfResources"),
        ("triton.runtime.errors", "InterpreterError"),
    ):
        try:
            mod = importlib.import_module(mod_path)
            cls = getattr(mod, cls_name, None)
            if isinstance(cls, type) and issubclass(cls, BaseException):
                exc_types.append(cls)
        except Exception:
            pass
    if exc_types and isinstance(exc, tuple(exc_types)):
        return True
    if isinstance(exc, (ValueError, TypeError, RuntimeError)):
        msg = str(exc).lower()
        return any(
            token in msg
            for token in (
                "power of 2",
                "power of two",
                "pow2",
                "arange",
                "triton",
                "compile",
                "mlir",
            )
        )
    return False


def _npu_triton_rope96_enabled() -> bool:
    if not HAS_TRITON or _NPU_TRITON_ROPE96_UNSUPPORTED:
        return False
    return os.getenv("VLLM_OMNI_NPU_TRITON_QK_ROPE", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
        "off",
    )


def _try_launch_npu_rope96_chunks(
    kernel,
    tokens: int,
    bt: int,
    grid_fn,
    launch_fn,
) -> bool:
    """Launch NPU Triton RoPE96 chunks, falling back to torch_npu only on chunk-0 compile rejection."""
    global _NPU_TRITON_ROPE96_UNSUPPORTED
    max_toks_chunk = _NPU_ROPE96_MAX_GRID_T * bt
    offsets = iter(range(0, tokens, max_toks_chunk))
    first_off = next(offsets, None)
    if first_off is None:
        return True
    chunk_toks = min(max_toks_chunk, tokens - first_off)
    try:
        launch_fn(kernel, grid_fn(chunk_toks), first_off)
    except Exception as exc:
        if not _is_triton_compile_rejection(exc):
            raise
        _NPU_TRITON_ROPE96_UNSUPPORTED = True
        logger.warning(
            "NPU Triton RMSNorm+RoPE96 kernel rejected at compile time (%s); falling back to torch_npu primitives.",
            exc,
        )
        return False
    for tok_off in offsets:
        chunk_toks = min(max_toks_chunk, tokens - tok_off)
        launch_fn(kernel, grid_fn(chunk_toks), tok_off)
    return True


def npu_fused_rms_norm_rope_single(
    x: torch.Tensor,
    weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    rotary_dim: int = 96,
    out_ulysses: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-tensor NPU fused RMSNorm + partial-96 RoPE with optional direct Ulysses wire output.

    Supports strided ``x`` of shape ``(S, H, 128)`` (e.g. direct slice from fused ``qkv_proj``).
    When ``out_ulysses`` is provided with shape ``(P, S, H//P, 128)`` or ``(P, S, 1, H//P, 128)``,
    writes rotated results directly into the All-to-All wire buffer, eliminating both intermediate
    ``(S, H, 128)`` allocation and the permute-copy into the collective staging buffer.
    """
    tokens, heads, head_dim = x.shape
    can_triton = (
        _npu_triton_rope96_enabled()
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and head_dim == _FUSED_HEAD_DIM
        and rotary_dim == _FUSED_ROTARY_DIM
        and rope_table.ndim == 2
        and rope_table.shape[-1] == rotary_dim
        and x.stride(-1) == 1
        and weight.stride(-1) == 1
        and rope_table.stride(-1) == 1
    )

    if can_triton and out_ulysses is not None:
        wire_view = out_ulysses.squeeze(2) if (out_ulysses.ndim == 5 and out_ulysses.shape[2] == 1) else out_ulysses
        if (
            wire_view.ndim == 4
            and wire_view.dtype == torch.bfloat16
            and wire_view.device == x.device
            and wire_view.stride(-1) == 1
            and wire_view.shape[1] == tokens
            and wire_view.shape[3] == head_dim
            and wire_view.shape[0] * wire_view.shape[2] == heads
        ):
            n_shards, _, h_shard, _ = wire_view.shape
            if tokens == 0:
                return out_ulysses
            bt = _NPU_ROPE96_BT
            wire_mode = os.getenv("VLLM_OMNI_NPU_TRITON_QK_ROPE_WIRE_MODE", "2shard").strip().lower()
            if n_shards == 2 and h_shard in (14, 28) and wire_mode != "nshard":
                if _try_launch_npu_rope96_chunks(
                    _npu_rms_norm_rope96_to_wire_2shard_bt_kernel,
                    tokens,
                    bt,
                    lambda chunk_toks: ((chunk_toks + bt - 1) // bt,),
                    lambda k, grid, tok_off: k[grid](
                        wire_view,
                        x,
                        weight,
                        rope_table,
                        tokens,
                        tok_off,
                        x.stride(0),
                        x.stride(1),
                        wire_view.stride(0),
                        wire_view.stride(1),
                        wire_view.stride(2),
                        rope_table.stride(0),
                        h_shard=h_shard,
                        bt=bt,
                        eps=eps,
                    ),
                ):
                    return out_ulysses
            elif h_shard in (7, 8, 14, 16, 28, 32, 56):
                if _try_launch_npu_rope96_chunks(
                    _npu_rms_norm_rope96_to_wire_nshard_bt_kernel,
                    tokens,
                    bt,
                    lambda chunk_toks: ((chunk_toks + bt - 1) // bt, n_shards),
                    lambda k, grid, tok_off: k[grid](
                        wire_view,
                        x,
                        weight,
                        rope_table,
                        tokens,
                        tok_off,
                        x.stride(0),
                        x.stride(1),
                        wire_view.stride(0),
                        wire_view.stride(1),
                        wire_view.stride(2),
                        rope_table.stride(0),
                        h_shard=h_shard,
                        bt=bt,
                        eps=eps,
                    ),
                ):
                    return out_ulysses

    if can_triton and out_ulysses is None:
        bh = 0
        for cand in (56, 28, 14, 8):
            if heads % cand == 0:
                bh = cand
                break
        if bh > 0:
            out = torch.empty((tokens, heads, head_dim), dtype=x.dtype, device=x.device)
            if tokens == 0:
                return out
            bt = _NPU_ROPE96_BT
            n_hg = heads // bh
            if _try_launch_npu_rope96_chunks(
                _npu_rms_norm_rope96_3chunk48_bt_kernel,
                tokens,
                bt,
                lambda chunk_toks: ((chunk_toks + bt - 1) // bt, n_hg),
                lambda k, grid, tok_off: k[grid](
                    out,
                    x,
                    weight,
                    rope_table,
                    tokens,
                    tok_off,
                    x.stride(0),
                    x.stride(1),
                    out.stride(0),
                    out.stride(1),
                    rope_table.stride(0),
                    bh=bh,
                    bt=bt,
                    eps=eps,
                ),
            ):
                return out

    import torch_npu

    cos_sin = _npu_get_expanded_cos_sin(rope_table, rotary_dim)
    x_norm = torch_npu.npu_rms_norm(x, weight, epsilon=eps)[0]
    x_rot = _npu_apply_rope_table(x_norm, rope_table, rotary_dim, cos_sin=cos_sin)
    if out_ulysses is not None:
        if out_ulysses.ndim == 5:
            n_s, s_l, _, h_s, d_l = out_ulysses.shape
            out_ulysses.copy_(x_rot.view(s_l, n_s, h_s, d_l).unsqueeze(0).permute(2, 1, 0, 3, 4))
        else:
            n_s, s_l, h_s, d_l = out_ulysses.shape
            out_ulysses.copy_(x_rot.view(s_l, n_s, h_s, d_l).permute(1, 0, 2, 3))
        return out_ulysses
    return x_rot


def _npu_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use opt-in Triton-Ascend RMSNorm+RoPE96 (or Ascend primitives by default) for MiniMax-H3 DiT."""
    if _npu_triton_rope96_enabled():
        return (
            npu_fused_rms_norm_rope_single(q, q_weight, rope_table, eps, rotary_dim=rotary_dim),
            npu_fused_rms_norm_rope_single(k, k_weight, rope_table, eps, rotary_dim=rotary_dim),
        )
    import torch_npu

    cos_sin = _npu_get_expanded_cos_sin(rope_table, rotary_dim)
    q_norm = torch_npu.npu_rms_norm(q, q_weight, epsilon=eps)[0]
    k_norm = torch_npu.npu_rms_norm(k, k_weight, epsilon=eps)[0]
    return (
        _npu_apply_rope_table(q_norm, rope_table, rotary_dim, cos_sin=cos_sin),
        _npu_apply_rope_table(k_norm, rope_table, rotary_dim, cos_sin=cos_sin),
    )


def fused_qk_norm_rope_available(
    device: torch.device,
    dtype: torch.dtype,
    head_dim: int,
    rotary_dim: int,
    interleaved: bool = True,
) -> bool:
    """Whether the fused CUDA kernels would run for activations of this
    device/dtype/geometry. Consumers gate their per-forward rope-table packing
    on it so CPU, NPU, ROCm and non-bf16 paths pay no allocation or copy."""
    if not (HAS_TRITON and current_platform.is_cuda() and device.type == "cuda" and dtype == torch.bfloat16):
        return False
    if interleaved:
        return rotary_dim % 2 == 0 and 2 <= rotary_dim <= head_dim <= _FUSED_MAX_HEAD_DIM
    return head_dim == _FUSED_HEAD_DIM and rotary_dim == _FUSED_ROTARY_DIM


def _fused_cuda_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    head_dim: int,
    rotary_dim: int,
    interleaved: bool = False,
) -> bool:
    if not (q.is_cuda and k.is_cuda and q.dtype == k.dtype):
        return False
    if interleaved:
        return fused_qk_norm_rope_available(q.device, q.dtype, head_dim, rotary_dim, interleaved=True)
    if not (HAS_TRITON and current_platform.is_cuda() and q.dtype == torch.bfloat16):
        return False
    # Half-split traffic keeps the pre-existing per-tensor kernel and its
    # exact MiniMax-H3 geometry contract (that kernel is untouched by the
    # interleaved extension).
    return head_dim == _FUSED_HEAD_DIM and rotary_dim == _FUSED_ROTARY_DIM


def _fused_npu_supported(
    q: torch.Tensor,
    k: torch.Tensor,
    head_dim: int,
    rotary_dim: int,
    interleaved: bool = False,
) -> bool:
    """Return whether the MiniMax-H3 Ascend fused-op contract is satisfied."""
    return (
        not interleaved
        and current_omni_platform.is_npu()
        and q.device.type == "npu"
        and k.device.type == "npu"
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and head_dim == _FUSED_HEAD_DIM
        and rotary_dim == _FUSED_ROTARY_DIM
    )


def _launch_fused_rms_norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    tokens, heads, head_dim = x.shape
    rotary_half = rope_table.shape[-1] // 2
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if tokens == 0:
        return out
    grid = (tokens, triton.cdiv(heads, _HEADS_PER_PROGRAM))
    _rms_norm_rope_kernel[grid](
        x,
        weight,
        rope_table,
        out,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        rope_table.stride(0),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        num_heads=heads,
        head_dim=head_dim,
        rotary_half=rotary_half,
        eps=eps,
        heads_per_program=_HEADS_PER_PROGRAM,
        num_warps=8,
    )
    return out


def _token_qk_norm_rope_supported(q: torch.Tensor, k: torch.Tensor) -> bool:
    return (
        q.shape == k.shape
        and q.dtype == torch.bfloat16
        and q.shape[1] <= _TOKEN_QK_MAX_GROUPS * _HEADS_PER_PROGRAM
        and q.stride(2) == 1
        and k.stride(2) == 1
        and q.stride(1) == q.shape[2]
        and k.stride(1) == k.shape[2]
    )


def _launch_token_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, heads, head_dim = q.shape
    out_q = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    out_k = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    if tokens == 0:
        return out_q, out_k
    _token_qk_norm_rope_kernel[(2 * tokens,)](
        q,
        k,
        q_weight,
        k_weight,
        rope_table,
        out_q,
        out_k,
        q.stride(0),
        k.stride(0),
        rope_table.stride(0),
        out_q.stride(0),
        out_k.stride(0),
        num_heads=heads,
        head_dim=head_dim,
        rotary_half=rope_table.shape[-1] // 2,
        eps=eps,
        heads_per_program=_HEADS_PER_PROGRAM,
        num_warps=8,
    )
    return out_q, out_k


def _launch_fused_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    interleaved: bool,
    cuda_rms_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, q_heads, head_dim = q.shape
    kv_heads = k.shape[1]
    rotary_half = rope_table.shape[-1] // 2
    out_q = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    out_k = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    if tokens == 0:
        return out_q, out_k
    if interleaved:
        heads_per_program = _INTERLEAVED_HEADS_PER_PROGRAM
        num_warps, num_stages = 1, 2
    else:
        # Match the historical per-tensor launch shape (8 heads per program,
        # 8 warps) so the half-split arithmetic keeps its reduction tree.
        heads_per_program = _HEADS_PER_PROGRAM
        num_warps, num_stages = 8, 3
    q_head_groups = triton.cdiv(q_heads, heads_per_program)
    kv_head_groups = triton.cdiv(kv_heads, heads_per_program)
    grid = (tokens, q_head_groups + kv_head_groups)
    _qk_norm_rope_kernel[grid](
        q,
        k,
        q_weight,
        k_weight,
        rope_table,
        out_q,
        out_k,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        rope_table.stride(0),
        out_q.stride(0),
        out_q.stride(1),
        out_q.stride(2),
        out_k.stride(0),
        out_k.stride(1),
        out_k.stride(2),
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        padded_dim=triton.next_power_of_2(head_dim),
        rotary_half=rotary_half,
        eps=eps,
        heads_per_program=heads_per_program,
        q_head_groups=q_head_groups,
        interleaved=interleaved,
        num_warps=num_warps,
        num_stages=num_stages,
        cuda_rms_norm=cuda_rms_norm,
        enable_fp_fusion=not cuda_rms_norm,
    )
    return out_q, out_k


def _fused_qk_norm_rope_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    head_dim: int,
    rotary_dim: int,
    interleaved: bool,
    cuda_rms_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if _fused_npu_supported(q, k, head_dim, rotary_dim, interleaved):
        return _npu_qk_norm_rope(
            q,
            k,
            q_weight,
            k_weight,
            rope_table,
            eps,
            rotary_dim,
        )
    if not _fused_cuda_supported(q, k, head_dim, rotary_dim, interleaved):
        return _eager_qk_norm_rope(
            q,
            k,
            q_weight,
            k_weight,
            rope_table,
            eps,
            head_dim,
            rotary_dim,
            interleaved,
        )
    if interleaved:
        return _launch_fused_qk_norm_rope(
            q, k, q_weight, k_weight, rope_table, eps, interleaved=True, cuda_rms_norm=cuda_rms_norm
        )
    if _token_qk_norm_rope_supported(q, k):
        return _launch_token_qk_norm_rope(q, k, q_weight, k_weight, rope_table, eps)
    # Other half-split layouts keep the historical per-tensor kernel;
    # _qk_norm_rope_kernel's half-split mode awaits the maintainers' call.
    return (
        _launch_fused_rms_norm_rope(q, q_weight, rope_table, eps),
        _launch_fused_rms_norm_rope(k, k_weight, rope_table, eps),
    )


def _fused_qk_norm_rope_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    head_dim: int,
    rotary_dim: int,
    interleaved: bool,
    cuda_rms_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    del q_weight, k_weight, rope_table, eps, head_dim, rotary_dim, interleaved, cuda_rms_norm
    return torch.empty_like(q), torch.empty_like(k)


_OMNI_OP_LIB = Library("vllm_omni", "FRAGMENT")
if not hasattr(torch.ops.vllm_omni, "fused_qk_norm_rope"):
    direct_register_custom_op(
        op_name="fused_qk_norm_rope",
        op_func=_fused_qk_norm_rope_impl,
        fake_impl=_fused_qk_norm_rope_fake,
        mutates_args=[],
        target_lib=_OMNI_OP_LIB,
    )


def _launch_fused_joint_qkv_norm_rope(
    q0: torch.Tensor,
    k0: torch.Tensor,
    v0: torch.Tensor,
    q1: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    q0_weight: torch.Tensor,
    k0_weight: torch.Tensor,
    q1_weight: torch.Tensor,
    k1_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    cuda_rms_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch the two-stream kernel; ``q_i``/``k_i``/``v_i`` are ``[B, S_i, H, D]``."""
    batch, seq_len_0, q_heads, head_dim = q0.shape
    seq_len_1 = q1.shape[1]
    kv_heads = k0.shape[2]
    seq_total = seq_len_0 + seq_len_1
    rotary_half = rope_table.shape[-1] // 2
    out_q = torch.empty((batch, seq_total, q_heads, head_dim), dtype=q0.dtype, device=q0.device)
    out_k = torch.empty((batch, seq_total, kv_heads, head_dim), dtype=k0.dtype, device=k0.device)
    out_v = torch.empty((batch, seq_total, kv_heads, head_dim), dtype=v0.dtype, device=v0.device)
    tokens = batch * seq_total
    if tokens == 0:
        return out_q, out_k, out_v
    # Each stream's [B, S_i, H, D] projection view merges (B, S_i) without a
    # copy when the batch stride is S_i times the sequence stride, which holds
    # for chunked-QKV projections; reshape copies otherwise.
    q0_v, k0_v, v0_v = (t.reshape(-1, t.shape[2], head_dim) for t in (q0, k0, v0))
    q1_v, k1_v, v1_v = (t.reshape(-1, t.shape[2], head_dim) for t in (q1, k1, v1))
    out_q_v = out_q.view(tokens, q_heads, head_dim)
    out_k_v = out_k.view(tokens, kv_heads, head_dim)
    out_v_v = out_v.view(tokens, kv_heads, head_dim)
    heads_per_program = _INTERLEAVED_HEADS_PER_PROGRAM
    q_head_groups = triton.cdiv(q_heads, heads_per_program)
    kv_head_groups = triton.cdiv(kv_heads, heads_per_program)
    grid = (tokens, q_head_groups + 2 * kv_head_groups)
    _joint_qkv_norm_rope_kernel[grid](
        q0_v,
        k0_v,
        v0_v,
        q1_v,
        k1_v,
        v1_v,
        q0_weight,
        k0_weight,
        q1_weight,
        k1_weight,
        rope_table,
        out_q_v,
        out_k_v,
        out_v_v,
        *q0_v.stride(),
        *k0_v.stride(),
        *v0_v.stride(),
        *q1_v.stride(),
        *k1_v.stride(),
        *v1_v.stride(),
        rope_table.stride(0),
        *out_q_v.stride(),
        *out_k_v.stride(),
        *out_v_v.stride(),
        seq_len_0,
        seq_len_1,
        num_q_heads=q_heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        padded_dim=triton.next_power_of_2(head_dim),
        rotary_half=rotary_half,
        eps=eps,
        heads_per_program=heads_per_program,
        q_head_groups=q_head_groups,
        kv_head_groups=kv_head_groups,
        cuda_rms_norm=cuda_rms_norm,
        num_warps=1,
        num_stages=2,
        enable_fp_fusion=not cuda_rms_norm,
    )
    return out_q, out_k, out_v


def _eager_joint_qkv_norm_rope(
    q0: torch.Tensor,
    k0: torch.Tensor,
    v0: torch.Tensor,
    q1: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    q0_weight: torch.Tensor,
    k0_weight: torch.Tensor,
    q1_weight: torch.Tensor,
    k1_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    head_dim: int,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference: per-stream RMSNorm, concatenate along the sequence, interleaved RoPE."""
    q = torch.cat((F.rms_norm(q0, (head_dim,), q0_weight, eps), F.rms_norm(q1, (head_dim,), q1_weight, eps)), dim=1)
    k = torch.cat((F.rms_norm(k0, (head_dim,), k0_weight, eps), F.rms_norm(k1, (head_dim,), k1_weight, eps)), dim=1)
    v = torch.cat((v0, v1), dim=1)
    batch, seq_total, q_heads, _ = q.shape
    kv_heads = k.shape[2]
    q = _apply_rope_table(
        q.reshape(-1, q_heads, head_dim), rope_table, rotary_dim, interleaved=True, dtype=torch.float32
    )
    k = _apply_rope_table(
        k.reshape(-1, kv_heads, head_dim), rope_table, rotary_dim, interleaved=True, dtype=torch.float32
    )
    return q.view(batch, seq_total, q_heads, head_dim), k.view(batch, seq_total, kv_heads, head_dim), v


def _fused_joint_qkv_norm_rope_impl(
    q0: torch.Tensor,
    k0: torch.Tensor,
    v0: torch.Tensor,
    q1: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    q0_weight: torch.Tensor,
    k0_weight: torch.Tensor,
    q1_weight: torch.Tensor,
    k1_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    head_dim: int,
    rotary_dim: int,
    cuda_rms_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not _fused_cuda_supported(q0, k0, head_dim, rotary_dim, interleaved=True):
        return _eager_joint_qkv_norm_rope(
            q0,
            k0,
            v0,
            q1,
            k1,
            v1,
            q0_weight,
            k0_weight,
            q1_weight,
            k1_weight,
            rope_table,
            eps,
            head_dim,
            rotary_dim,
        )
    return _launch_fused_joint_qkv_norm_rope(
        q0, k0, v0, q1, k1, v1, q0_weight, k0_weight, q1_weight, k1_weight, rope_table, eps, cuda_rms_norm
    )


def _fused_joint_qkv_norm_rope_fake(
    q0: torch.Tensor,
    k0: torch.Tensor,
    v0: torch.Tensor,
    q1: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    q0_weight: torch.Tensor,
    k0_weight: torch.Tensor,
    q1_weight: torch.Tensor,
    k1_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    head_dim: int,
    rotary_dim: int,
    cuda_rms_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del q0_weight, k0_weight, q1_weight, k1_weight, rope_table, eps, head_dim, rotary_dim, cuda_rms_norm
    seq_total = q0.shape[1] + q1.shape[1]
    return tuple(t.new_empty((t.shape[0], seq_total, t.shape[2], t.shape[3])) for t in (q0, k0, v0))


if not hasattr(torch.ops.vllm_omni, "fused_joint_qkv_norm_rope"):
    direct_register_custom_op(
        op_name="fused_joint_qkv_norm_rope",
        op_func=_fused_joint_qkv_norm_rope_impl,
        fake_impl=_fused_joint_qkv_norm_rope_fake,
        mutates_args=[],
        target_lib=_OMNI_OP_LIB,
    )


def fused_joint_qkv_norm_rope(
    q0: torch.Tensor,
    k0: torch.Tensor,
    v0: torch.Tensor,
    q1: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    q0_weight: torch.Tensor,
    k0_weight: torch.Tensor,
    q1_weight: torch.Tensor,
    k1_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    *,
    rotary_dim: int | None = None,
    cuda_rms_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused two-stream Q/K RMSNorm + interleaved RoPE (and V gather) into the joint sequence.

    ``q_i``/``k_i``/``v_i`` are ``[B, S_i, H, D]`` (stream 0 = text, stream
    1 = image for Flux.2); each stream's Q/K is normalized with its own
    ``[D]`` weights, and the result is ``[B, S_0 + S_1, H, D]`` Q, K and V
    with stream 0 first — exactly the tensors the dual-stream block hands
    to attention after its norm / ``cat`` / RoPE chain, in one launch and
    with no intermediate copies. ``rope_table`` is
    ``[B * (S_0 + S_1), rotary_dim]`` in joint token order
    (``[cos(theta) | sin(theta)]``, activation dtype or float32), so the
    same per-forward table serves this op and ``fused_qk_norm_rope`` on the
    single-stream blocks that follow. ``cuda_rms_norm`` is the single-stream
    op's: bit-identical to vLLM's CUDA RMSNorm + eager RoPE for BF16
    ``head_dim == rotary_dim == 128``.
    """
    streams = (q0, k0, v0, q1, k1, v1)
    if any(t.ndim != 4 for t in streams):
        raise ValueError("q0, k0, v0, q1, k1, v1 must be [batch, seq, heads, head_dim]")
    batch, seq_len_0, q_heads, head_dim = q0.shape
    seq_len_1 = q1.shape[1]
    kv_heads = k0.shape[2]
    expected = (
        (batch, seq_len_0, kv_heads, head_dim),
        (batch, seq_len_0, kv_heads, head_dim),
        (batch, seq_len_1, q_heads, head_dim),
        (batch, seq_len_1, kv_heads, head_dim),
        (batch, seq_len_1, kv_heads, head_dim),
    )
    if any(t.shape != shape for t, shape in zip(streams[1:], expected)):
        raise ValueError(f"stream shapes are incompatible: {[tuple(t.shape) for t in streams]}")
    if any(t.dtype != q0.dtype or t.device != q0.device for t in streams):
        raise ValueError("q0, k0, v0, q1, k1, v1 must share dtype and device")
    if q0.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"Fused QK RMSNorm/RoPE requires floating inputs, got {q0.dtype}")
    rotary_dim = rope_table.shape[-1] if rotary_dim is None else rotary_dim
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError(f"rotary_dim must be even and in [2, {head_dim}], got {rotary_dim}")
    weights = (q0_weight, k0_weight, q1_weight, k1_weight)
    if any(w.shape != (head_dim,) for w in weights):
        raise ValueError(f"Expected norm weights [{head_dim}], got {[tuple(w.shape) for w in weights]}")
    if any(w.device != q0.device for w in weights):
        raise ValueError("Q/K norm weights must be on the activation device")
    if rope_table.device != q0.device or rope_table.dtype not in (q0.dtype, torch.float32):
        raise ValueError("rope_table must be on q/k's device with their dtype or float32")
    tokens = batch * (seq_len_0 + seq_len_1)
    if rope_table.shape != (tokens, rotary_dim):
        raise ValueError(f"Expected rope_table [{tokens}, {rotary_dim}], got {tuple(rope_table.shape)}")
    if cuda_rms_norm and not (
        _fused_cuda_supported(q0, k0, head_dim, rotary_dim, interleaved=True)
        and head_dim == rotary_dim == 128
        and all(w.dtype == torch.bfloat16 for w in weights)
    ):
        raise ValueError("cuda_rms_norm requires BF16 CUDA inputs/weights and head_dim=rotary_dim=128")

    weights = tuple(w.contiguous() for w in weights)
    rope_table = rope_table.contiguous()
    if not _fused_cuda_supported(q0, k0, head_dim, rotary_dim, interleaved=True):
        return _fused_joint_qkv_norm_rope_impl(*streams, *weights, rope_table, eps, head_dim, rotary_dim, cuda_rms_norm)
    return torch.ops.vllm_omni.fused_joint_qkv_norm_rope(
        *streams, *weights, rope_table, eps, head_dim, rotary_dim, cuda_rms_norm
    )


_MIN_TOKENS_ENV = "VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS"


def fused_qk_norm_rope_min_tokens(default: int) -> int:
    """Resolve a per-stream token threshold, using the caller's default when unset."""
    raw = envs.VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0:
        raise ValueError(f"{_MIN_TOKENS_ENV} must be a non-negative integer, got {raw!r}")
    return value


def pack_qk_norm_rope_table(
    cos: torch.Tensor,
    sin: torch.Tensor,
    batch_size: int,
    *,
    dtype: torch.dtype,
    activation_dtype: torch.dtype | None = None,
    head_dim: int | None = None,
    sequence_parallel_size: int | None = None,
    identity_rows: int = 0,
    cuda_rms_norm: bool = False,
) -> torch.Tensor | None:
    """Pack shared ``[S, D/2]`` coefficients into a ``[B*S, D]`` table.

    Append identity rotations for trailing unrotated tokens, then repeat
    the table per batch. Return ``None`` for unsupported CUDA inputs or
    sequence parallelism, where attention keeps its per-stream path.
    ``cuda_rms_norm`` additionally requires the geometry the CUDA-matching
    reduction supports (``head_dim == rotary_dim == 128``), so consumers
    passing it to the ops never fuse outside that contract.
    """
    if sequence_parallel_size is not None and sequence_parallel_size > 1:
        return None
    rotary_dim = 2 * cos.shape[-1]
    head_dim = rotary_dim if head_dim is None else head_dim
    if not fused_qk_norm_rope_available(cos.device, activation_dtype or dtype, head_dim, rotary_dim):
        return None
    if cuda_rms_norm and not head_dim == rotary_dim == 128:
        return None
    tokens = batch_size * (cos.shape[0] + identity_rows)
    table = torch.cat((cos, sin), dim=-1).to(dtype)
    if identity_rows:
        half = cos.shape[-1]
        identity = torch.cat((table.new_ones((identity_rows, half)), table.new_zeros((identity_rows, half))), dim=-1)
        table = torch.cat((table, identity), dim=0)
    if batch_size > 1:
        table = table.unsqueeze(0).expand(batch_size, -1, -1).reshape(tokens, -1)
    return table


def fused_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    *,
    head_dim: int | None = None,
    rotary_dim: int | None = None,
    interleaved: bool = False,
    cuda_rms_norm: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Q/K RMSNorm and packed RoPE (half-split or adjacent pairs).

    ``cuda_rms_norm`` preserves the CUDA RMSNorm reduction for BF16 D=128
    followed by eager interleaved RoPE.
    """
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError(f"q and k must be [tokens, heads, head_dim], got {q.shape} and {k.shape}")
    if q.shape[0] != k.shape[0] or q.shape[2] != k.shape[2]:
        raise ValueError(f"q and k shapes are incompatible: {q.shape} and {k.shape}")
    if q.dtype != k.dtype or q.device != k.device:
        raise ValueError("q and k must have the same dtype and device")
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"Fused QK RMSNorm/RoPE requires floating inputs, got {q.dtype}")

    head_dim = q.shape[-1] if head_dim is None else head_dim
    rotary_dim = rope_table.shape[-1] if rotary_dim is None else rotary_dim
    if q.shape[-1] != head_dim:
        raise ValueError(f"Expected q/k head_dim={head_dim}, got {q.shape[-1]}")
    if rotary_dim <= 0 or rotary_dim > head_dim or rotary_dim % 2:
        raise ValueError(f"rotary_dim must be even and in [2, {head_dim}], got {rotary_dim}")
    if q_weight.shape != (head_dim,) or k_weight.shape != (head_dim,):
        raise ValueError(f"Expected norm weights [{head_dim}], got {tuple(q_weight.shape)} and {tuple(k_weight.shape)}")
    if q_weight.device != q.device or k_weight.device != q.device:
        raise ValueError("Q/K norm weights must be on the activation device")
    if rope_table.device != q.device or rope_table.dtype not in (
        q.dtype,
        torch.float32,
    ):
        raise ValueError("rope_table must be on q/k's device with their dtype or float32")
    if rope_table.shape != (q.shape[0], rotary_dim):
        raise ValueError(f"Expected rope_table [{q.shape[0]}, {rotary_dim}], got {tuple(rope_table.shape)}")
    if cuda_rms_norm and not (
        _fused_cuda_supported(q, k, head_dim, rotary_dim, interleaved)
        and head_dim == rotary_dim == 128
        and q_weight.dtype == k_weight.dtype == torch.bfloat16
    ):
        raise ValueError("cuda_rms_norm requires BF16 CUDA inputs/weights and interleaved head_dim=rotary_dim=128")

    q_weight = q_weight.contiguous()
    k_weight = k_weight.contiguous()
    rope_table = rope_table.contiguous()
    if not _fused_cuda_supported(q, k, head_dim, rotary_dim, interleaved):
        return _fused_qk_norm_rope_impl(
            q,
            k,
            q_weight,
            k_weight,
            rope_table,
            eps,
            head_dim,
            rotary_dim,
            interleaved,
            cuda_rms_norm,
        )
    return torch.ops.vllm_omni.fused_qk_norm_rope(
        q,
        k,
        q_weight,
        k_weight,
        rope_table,
        eps,
        head_dim,
        rotary_dim,
        interleaved,
        cuda_rms_norm,
    )


def fused_qkv_split_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Split QKV and apply Q/K norm and RoPE. The fallback also returns its raw Q/K views."""
    packed = qkv.unflatten(-1, (-1, head_dim))
    head_counts = [num_heads, num_kv_heads, num_kv_heads]
    if current_omni_platform.is_npu():
        try:
            from mindiesd.fused_ops import eagle_split_norm_rope_concat
        except ImportError:
            pass
        else:
            rotary_dim = rope_table.shape[-1]
            cos, sin = rope_table.reshape(qkv.shape[0], 2, rotary_dim // 2).transpose(0, 1).contiguous().unbind(0)
            q, k, v = eagle_split_norm_rope_concat(
                packed,
                q_weight,
                k_weight,
                cos,
                sin,
                head_counts,
                norm_type=3,
                rope_mode=1,
                rotary_dim=rotary_dim,
                epsilon=eps,
                output_bnsd=False,
            )
            return q, k, v, None, None

    q_raw, k_raw, v = packed.split(head_counts, dim=1)
    q, k = fused_qk_norm_rope(q_raw, k_raw, q_weight, k_weight, rope_table, eps)
    return q, k, v, q_raw, k_raw


# ``joint_attention_kwargs`` key under which a model forward hands the packed
# table of the current forward to its attention sites.
QK_NORM_ROPE_TABLE_KEY = "qk_norm_rope_table"

__all__ = [
    "QK_NORM_ROPE_TABLE_KEY",
    "fused_joint_qkv_norm_rope",
    "fused_qk_norm_rope",
    "fused_qk_norm_rope_available",
    "fused_qk_norm_rope_min_tokens",
    "fused_qkv_split_norm_rope",
    "pack_qk_norm_rope_table",
]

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

The CUDA fast path, and the Triton kernels on RDNA4 (gfx1200/gfx1201), fuse RMSNorm
and RoPE without materializing normalized Q/K or rotary-product intermediates. The
interleaved mode supports any even ``rotary_dim <= head_dim <= 256`` (``tl.arange``
padding to the next power of two); the half-split mode keeps the pre-existing kernel
and its MiniMax-H3 geometry contract (``head_dim == 128``, ``rotary_dim == 96``).
Ascend composes its RMSNorm and rotary fused primitives on the MiniMax-H3 geometry;
unsupported inputs use the eager reference. The packed MiniMax-H3 entry point
``fused_qkv_split_norm_rope`` uses MindIE-SD's Eagle operator when available
on Ascend.

``cuda_rms_norm=True`` (single-stream and joint ops) reproduces the vLLM CUDA
RMSNorm reduction order and keeps the rotation free of FMA contraction, so for
BF16 ``head_dim == rotary_dim == 128`` the fused output is bit-identical to
vLLM ``RMSNorm`` followed by eager RoPE. It requires a CUDA build: the RDNA4
Triton kernels are not validated bit-identical against it. Consumers whose eager
chain is that CUDA kernel pass it; consumers whose reference is the Triton
reduction (the per-stream fused path) keep the default.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch.library import Library
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_omni.diffusion import envs
from vllm_omni.platforms import current_omni_platform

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


def _npu_apply_rope_table(
    x: torch.Tensor,
    rope_table: torch.Tensor,
    rotary_dim: int,
) -> torch.Tensor:
    """Apply H3's rotary dimensions through Ascend's fused rotary kernel.

    ``torch_npu.npu_rotary_mul`` takes a 4-D BSND tensor, whereas MiniMax-H3
    keeps packed activations as ``[tokens, heads, head_dim]``; normalize the
    3-D layout to BSND and restore it afterwards. The kernel receives the
    half-width cos/sin values from the packed table; expand them to H3's
    non-interleaved 96-D rotary layout. The 32 non-rotary head dimensions
    bypass the kernel.
    """
    import torch_npu

    half = rotary_dim // 2
    x_rot, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    cos = rope_table[..., :half]
    sin = rope_table[..., half:]

    # npu_rotary_mul uses BSND and full rotary-width cos/sin. H3 uses
    # NeoX/rotated-half ordering, so duplicate rather than interleave the
    # half-width table along the final dimension.
    cos = cos.unsqueeze(0).unsqueeze(2).repeat(1, 1, 1, 2)
    sin = sin.unsqueeze(0).unsqueeze(2).repeat(1, 1, 1, 2)
    x_rot = torch_npu.npu_rotary_mul(x_rot.unsqueeze(0), cos, sin).squeeze(0)

    return torch.cat((x_rot, x_pass), dim=-1)


def _npu_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    rotary_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use Ascend RMSNorm and RoPE fused primitives for MiniMax-H3 DiT."""
    import torch_npu

    q_norm = torch_npu.npu_rms_norm(q, q_weight, epsilon=eps)[0]
    k_norm = torch_npu.npu_rms_norm(k, k_weight, epsilon=eps)[0]
    return (
        _npu_apply_rope_table(q_norm, rope_table, rotary_dim),
        _npu_apply_rope_table(k_norm, rope_table, rotary_dim),
    )


def _on_rocm_rdna4() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_rdna4

    return on_rdna4()


def fused_qk_norm_rope_available(
    device: torch.device,
    dtype: torch.dtype,
    head_dim: int,
    rotary_dim: int,
    interleaved: bool = True,
) -> bool:
    """Whether the fused Triton QK-norm+RoPE kernels would run for activations of
    this device/dtype/geometry (CUDA and RDNA4 gfx1200/gfx1201). Consumers gate
    their per-forward rope-table packing on it so CPU, NPU, other ROCm archs and
    non-bf16 paths pay no allocation or copy."""
    if not (
        HAS_TRITON
        and (current_platform.is_cuda() or _on_rocm_rdna4())
        and device.type == "cuda"
        and dtype == torch.bfloat16
    ):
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
    """Whether the fused Triton path serves q/k: CUDA or RDNA4 ROCm
    (gfx1200/gfx1201), matching dtypes, and the per-mode geometry contract
    (interleaved: any even ``rotary_dim <= head_dim <= 256``; half-split:
    the MiniMax-H3 ``head_dim == 128`` / ``rotary_dim == 96`` geometry)."""
    if not (q.is_cuda and k.is_cuda and q.dtype == k.dtype):
        return False
    if interleaved:
        return fused_qk_norm_rope_available(q.device, q.dtype, head_dim, rotary_dim, interleaved=True)
    # MACA uses the CUDA dispatch key. Keep its compiled path visible to Inductor.
    if not (
        HAS_TRITON
        and q.dtype == torch.bfloat16
        and (
            current_platform.is_cuda()
            or _on_rocm_rdna4()
            or (current_platform.device_name == "maca" and not torch.compiler.is_compiling())
        )
    ):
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


# The per-tensor and token-path kernels must agree bit for bit. AMDGPU contracts
# their RoPE multiply-adds into different FMAs, so keep them unfused on ROCm.
_TOKEN_PATH_FP_FUSION = not current_platform.is_rocm()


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
        enable_fp_fusion=_TOKEN_PATH_FP_FUSION,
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
        enable_fp_fusion=_TOKEN_PATH_FP_FUSION,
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
        current_platform.is_cuda()
        and _fused_cuda_supported(q0, k0, head_dim, rotary_dim, interleaved=True)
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
    ``cuda_rms_norm`` additionally requires a CUDA build and the geometry
    the CUDA-matching reduction supports (``head_dim == rotary_dim == 128``),
    so consumers passing it to the ops never fuse outside that contract.
    """
    if sequence_parallel_size is not None and sequence_parallel_size > 1:
        return None
    rotary_dim = 2 * cos.shape[-1]
    head_dim = rotary_dim if head_dim is None else head_dim
    if not fused_qk_norm_rope_available(cos.device, activation_dtype or dtype, head_dim, rotary_dim):
        return None
    # The CUDA-RMSNorm-matching reduction is only bit-identical against CUDA builds.
    if cuda_rms_norm and not (current_platform.is_cuda() and head_dim == rotary_dim == 128):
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
        current_platform.is_cuda()
        and _fused_cuda_supported(q, k, head_dim, rotary_dim, interleaved)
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


def supports_eagle_head_partitions() -> bool:
    """Probe the optional MindIE-SD keyword once during model setup."""
    from inspect import signature

    from vllm_omni.platforms.npu import is_a5

    if not is_a5():
        return False
    try:
        from mindiesd.fused_ops import eagle_split_norm_rope_concat
    except ImportError:
        return False
    return "num_head_partitions" in signature(eagle_split_norm_rope_concat).parameters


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
    num_head_partitions: int = 1,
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
                **({"num_head_partitions": num_head_partitions} if num_head_partitions > 1 else {}),
            )
            return q, k, v, None, None

    q_raw, k_raw, v = packed.split(head_counts, dim=1)
    q, k = fused_qk_norm_rope(q_raw, k_raw, q_weight, k_weight, rope_table, eps)
    return q, k, v, q_raw, k_raw


_PRO_ROPE_ARITH_MODES = ("separate_fp32", "fma_fp32")
_PRO_ROPE_K_CACHE_MODES = {"none": 0, "raw_k": 1, "normalized_k": 2}
_PRO_ROPE_NPU_SUPPORTED_WIDTHS = ((32, 48, 48), (32,))


def _pro_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Pro RMSNorm: normalize in FP32, cast to input dtype, then multiply by gain."""
    fp32 = x.float()
    normalized = (fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + eps)).to(x.dtype)
    return normalized * weight.to(x.dtype)


def _validate_pro_rope_common(
    tokens: int,
    head_dim: int,
    device: torch.device,
    cos: torch.Tensor,
    sin: torch.Tensor,
    widths: tuple[int, ...],
    arith_mode: str,
    weights: tuple[torch.Tensor | None, ...],
) -> None:
    if arith_mode not in _PRO_ROPE_ARITH_MODES:
        raise ValueError(f"Unsupported arith_mode={arith_mode!r}; expected one of {_PRO_ROPE_ARITH_MODES}")
    if len(widths) not in (1, 3) or any(w <= 0 or w % 2 != 0 for w in widths):
        raise ValueError(f"widths must have 1 or 3 positive even entries, got {widths!r}")
    rotary_dim = sum(widths)
    if rotary_dim > head_dim:
        raise ValueError(f"sum(widths)={rotary_dim} exceeds head_dim={head_dim}")
    expected_phase = (tokens, rotary_dim // 2)
    if cos.shape != expected_phase or sin.shape != expected_phase:
        raise ValueError(f"Expected cos/sin shape {expected_phase}, got {tuple(cos.shape)} and {tuple(sin.shape)}")
    if cos.dtype != torch.float32 or sin.dtype != torch.float32:
        raise ValueError(f"Expected FP32 cos/sin, got {cos.dtype} and {sin.dtype}")
    if cos.device != device or sin.device != device:
        raise ValueError(f"cos/sin device ({cos.device}/{sin.device}) must match input device ({device})")
    for w in weights:
        if w is not None:
            if w.shape != (head_dim,):
                raise ValueError(f"Expected weight shape ({head_dim},), got {tuple(w.shape)}")
            if w.device != device:
                raise ValueError(f"weight device ({w.device}) must match input device ({device})")


def _is_supported_pro_single_stream_layout(x: torch.Tensor) -> bool:
    if x.is_contiguous():
        return True
    _, heads, head_dim = x.shape
    return x.stride() == (3 * heads * head_dim, 3 * head_dim, 1)


def _pro_rope_npu_supported(
    x: torch.Tensor,
    head_dim: int,
    widths: tuple[int, ...],
    weights: tuple[torch.Tensor | None, ...],
) -> bool:
    return (
        current_omni_platform.is_npu()
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and head_dim == 128
        and widths in _PRO_ROPE_NPU_SUPPORTED_WIDTHS
        and all(w is None or w.dtype == torch.bfloat16 for w in weights)
    )


@lru_cache(maxsize=1)
def _supports_pro_qkv_v2(wrapper: Callable, native: torch._ops.OpOverload) -> bool:
    """Require the list-valued rotary_dim API on both sides of the binding."""
    from inspect import signature

    params = signature(wrapper).parameters
    if "rope_sections" in params or not {"rotary_dim", "norm_bf16_gain", "k_cache_mode"} <= params.keys():
        return False
    args = {arg.name for arg in native._schema.arguments}
    return "rope_sections" not in args and {"rotary_dim", "norm_bf16_gain", "k_cache_mode"} <= args


def _get_pro_qkv_rope_v2(
    device: torch.device,
) -> Callable[..., tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]] | None:
    from vllm_omni.platforms.npu import is_a5

    if not is_a5(device):
        return None
    try:
        from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2
    except ImportError:
        return None

    packet = getattr(torch.ops.mindiesd, "eagle_split_norm_rope_concat_v2", None)
    native = getattr(packet, "default", None)
    if native is None or not _supports_pro_qkv_v2(eagle_split_norm_rope_concat_v2, native):
        return None
    return eagle_split_norm_rope_concat_v2


def fused_qkv_split_pro_rmsnorm_grouped_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    widths: tuple[int, ...],
    arith_mode: str = "separate_fp32",
    k_cache_mode: str = "none",
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Split packed ``[T, H, 3, D]`` QKV and apply Pro RMSNorm + grouped RoPE.

    Eligible Ascend 950 inputs use MindIE-SD Eagle V2 when available.
    The operator must match the Pro FP32 rsqrt rounding before BF16 gain.
    """
    if k_cache_mode not in _PRO_ROPE_K_CACHE_MODES:
        raise ValueError(f"Unsupported k_cache_mode={k_cache_mode!r}; expected one of {_PRO_ROPE_K_CACHE_MODES}")
    if num_heads <= 0 or head_dim <= 0:
        raise ValueError(f"num_heads and head_dim must be positive, got ({num_heads}, {head_dim})")

    if qkv.ndim == 2:
        if qkv.shape[-1] != num_heads * 3 * head_dim:
            raise ValueError(f"Expected 2D QKV last dim {num_heads * 3 * head_dim}, got {qkv.shape[-1]}")
        packed = qkv.unflatten(-1, (num_heads, 3, head_dim))
    elif qkv.ndim == 4:
        if qkv.shape[1:] != (num_heads, 3, head_dim):
            raise ValueError(f"Expected 4D QKV shape [T, {num_heads}, 3, {head_dim}], got {tuple(qkv.shape)}")
        packed = qkv
    else:
        raise ValueError(f"Expected 2D or 4D QKV tensor, got {tuple(qkv.shape)}")

    _validate_pro_rope_common(
        packed.shape[0], head_dim, packed.device, cos, sin, widths, arith_mode, (q_weight, k_weight)
    )
    if packed.shape[0] == 0:
        empty = packed.new_empty((0, num_heads, head_dim))
        return empty, empty.clone(), empty.clone(), (empty.clone() if k_cache_mode != "none" else None)

    if (
        _pro_rope_npu_supported(packed, head_dim, widths, (q_weight, k_weight))
        and num_heads <= 128
        and packed.numel() <= 2**31 - 1
    ):
        eagle_v2 = _get_pro_qkv_rope_v2(packed.device)
        if eagle_v2 is not None:
            return eagle_v2(
                packed.contiguous(),
                q_weight.contiguous(),
                k_weight.contiguous(),
                cos.contiguous(),
                sin.contiguous(),
                split_sizes=None,
                norm_type=3,
                rope_mode=1,
                epsilon=eps,
                output_bnsd=False,
                rotary_dim=list(widths),
                rope_fused=arith_mode == "fma_fp32",
                norm_bf16_gain=True,
                k_cache_mode=_PRO_ROPE_K_CACHE_MODES[k_cache_mode],
            )

    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases, apply_rotary

    q, raw_k, v = (part.contiguous() for part in packed.unbind(-2))
    del packed, qkv
    phases = RotaryPhases(cos, sin, widths)
    fused = arith_mode == "fma_fp32"

    def rotate(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if eps == 1e-6:
            return apply_rotary(x, phases, norm_weight=weight, apply_norm=True, norm_bf16_gain=True, fused=fused)
        return apply_rotary(_pro_rms_norm(x, weight, eps), phases, fused=fused)

    q_out = rotate(q, q_weight)
    del q
    if k_cache_mode == "normalized_k":
        k_cache = _pro_rms_norm(raw_k, k_weight, eps)
        k_out = apply_rotary(k_cache, phases, fused=fused)
    else:
        k_cache = raw_k if k_cache_mode == "raw_k" else None
        k_out = rotate(raw_k, k_weight)
    return q_out, k_out, v, k_cache


def fused_pro_rmsnorm_grouped_rope(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    widths: tuple[int, ...],
    arith_mode: str = "separate_fp32",
    eps: float = 1e-6,
) -> torch.Tensor:
    """Apply optional Pro RMSNorm + grouped RoPE to a single ``[T, H, D]`` stream.

    When ``weight`` is ``None``, RMSNorm is skipped completely (used by Editing
    rolling history K which is already normalized). On Ascend NPU, dispatches to
    ``mindiesd.fused_ops.single_stream_pro_rmsnorm_grouped_rope`` when available
    and supported by the v1 contract.
    """
    if x.ndim != 3:
        raise ValueError(f"Expected 3D tensor [T, H, D], got {tuple(x.shape)}")
    head_dim = x.shape[-1]
    _validate_pro_rope_common(x.shape[0], head_dim, x.device, cos, sin, widths, arith_mode, (weight,))
    if x.shape[0] == 0:
        return x.new_empty(x.shape)

    if _pro_rope_npu_supported(x, head_dim, widths, (weight,)) and _is_supported_pro_single_stream_layout(x):
        from importlib import import_module

        try:
            ops = import_module("mindiesd.fused_ops")
        except ImportError:
            ops = None
        single_stream = getattr(ops, "single_stream_pro_rmsnorm_grouped_rope", None)
        if single_stream is not None:
            return single_stream(
                x,
                None if weight is None else weight.contiguous(),
                cos.contiguous(),
                sin.contiguous(),
                widths=list(widths),
                arith_mode=arith_mode,
                epsilon=eps,
            )

    from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases, apply_rotary

    x_in = x.contiguous()
    if weight is not None and eps != 1e-6:
        x_in = _pro_rms_norm(x_in, weight, eps)
        weight = None
    return apply_rotary(
        x_in,
        RotaryPhases(cos, sin, widths),
        norm_weight=weight,
        apply_norm=weight is not None,
        norm_bf16_gain=weight is not None,
        fused=arith_mode == "fma_fp32",
    )


# ``joint_attention_kwargs`` key under which a model forward hands the packed
# table of the current forward to its attention sites.
QK_NORM_ROPE_TABLE_KEY = "qk_norm_rope_table"

__all__ = [
    "QK_NORM_ROPE_TABLE_KEY",
    "fused_joint_qkv_norm_rope",
    "fused_pro_rmsnorm_grouped_rope",
    "fused_qk_norm_rope",
    "fused_qk_norm_rope_available",
    "fused_qk_norm_rope_min_tokens",
    "fused_qkv_split_norm_rope",
    "fused_qkv_split_pro_rmsnorm_grouped_rope",
    "pack_qk_norm_rope_table",
]

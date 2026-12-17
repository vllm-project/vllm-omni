# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Produce a packed Ulysses send buffer directly from a QKV projection.

The input is ``[tokens, 3 * heads * head_dim]``, in Q, K, V order. The
output is contiguous ``[world_size, 1, tokens, heads // world_size, 3,
head_dim]``: destination rank precedes token, and the Q/K/V slot follows
head. It is a *send buffer*, not three normalized activation tensors.

This inference-only ROCm gfx950 path follows the compiled MiniMax-H3 C1
normalization/RoPE policy: FP32 arithmetic until the final BF16 store. The
finished RoPE table is BF16; its frequencies and trigonometry are computed
upstream. The 64-element reduction and expression order follow the qualified
Inductor layout; algebraic reassociation can change final BF16 ties.
Admission is restricted to SP8, 4720 local tokens, 56 heads, head width 128,
rotary width 96 and epsilon 1e-5. The model selects it only while compiling;
eager and unsupported requests retain their original normalization path.
Eligibility never changes a collective protocol by itself.
"""

from __future__ import annotations

import torch
from torch._inductor import config as inductor_config
from torch.library import Library
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_omni.platforms import current_omni_platform

_HEAD_DIM = 128
_ROTARY_DIM = 96
_HEADS_PER_PROGRAM = 4
_REDUCTION_BLOCK = 64
_LOCAL_TOKENS = 4720
_HEADS = 56
_OMNI_OP_LIB = Library("vllm_omni", "FRAGMENT")


def fused_qkv_norm_rope_wire_supported(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    world_size: int,
) -> bool:
    """Check local tensor support before the caller selects packed transport.

    The caller also owns topology/attention eligibility and rank-symmetric
    dispatch. A false result requires its original projection consumer.
    """
    if not HAS_TRITON or not current_omni_platform.is_rocm() or inductor_config.emulate_precision_casts:
        return False
    if qkv.device.type != "cuda":
        return False
    capability = current_omni_platform.get_device_capability(device_id=qkv.device.index or 0)
    if capability is None or (capability.major, capability.minor) != (9, 5):
        return False
    if world_size != 8:
        return False
    if qkv.shape != (_LOCAL_TOKENS, 3 * _HEADS * _HEAD_DIM):
        return False
    if q_weight.shape != (_HEAD_DIM,) or k_weight.shape != (_HEAD_DIM,):
        return False
    if rope_table.shape != (qkv.shape[0], _ROTARY_DIM):
        return False
    tensors = (qkv, q_weight, k_weight, rope_table)
    if any(t.device != qkv.device for t in tensors):
        return False
    if any(t.dtype != torch.bfloat16 for t in (qkv, q_weight, k_weight)):
        return False
    if rope_table.dtype != torch.bfloat16:
        return False
    if any(not t.is_contiguous() or t.is_conj() or t.is_neg() for t in tensors):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        return False
    return eps == 1e-5


if HAS_TRITON:

    @triton.jit
    def _norm_rope_wire_kernel(
        in_ptr0,
        in_ptr1,
        in_ptr2,
        in_ptr3,
        wire,
        ks0: tl.constexpr,
        xnumel: tl.constexpr,
        r0_numel: tl.constexpr,
        rows_per_program: tl.constexpr,
        reduction_block: tl.constexpr,
    ):
        r0_numel = 128
        xoffset = tl.program_id(0) * rows_per_program
        xindex = xoffset + tl.arange(0, rows_per_program)[:, None]
        xmask = xindex < xnumel
        r0_base = tl.arange(0, reduction_block)[None, :]
        x0 = xindex % 56
        x1 = xindex // 56
        _tmp4 = tl.full([rows_per_program, reduction_block], 0, tl.float32)
        _tmp10 = tl.full([rows_per_program, reduction_block], 0, tl.float32)
        for r0_offset in tl.range(0, r0_numel, reduction_block, num_stages=2):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            r0_2 = r0_index
            tmp0 = tl.load(
                in_ptr0 + (7168 + r0_2 + 128 * x0 + 21504 * x1),
                r0_mask & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp6 = tl.load(
                in_ptr0 + (r0_2 + 128 * x0 + 21504 * x1), r0_mask & xmask, eviction_policy="evict_last", other=0.0
            ).to(tl.float32)
            tmp1 = tmp0.to(tl.float32)
            tmp2 = tmp1 * tmp1
            tmp3 = tl.broadcast_to(tmp2, [rows_per_program, reduction_block])
            tmp5 = _tmp4 + tmp3
            _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
            tmp7 = tmp6.to(tl.float32)
            tmp8 = tmp7 * tmp7
            tmp9 = tl.broadcast_to(tmp8, [rows_per_program, reduction_block])
            tmp11 = _tmp10 + tmp9
            _tmp10 = tl.where(r0_mask & xmask, tmp11, _tmp10)
        tmp4 = tl.sum(_tmp4, 1)[:, None]
        tmp10 = tl.sum(_tmp10, 1)[:, None]
        for r0_offset in tl.range(0, r0_numel, reduction_block, num_stages=2):
            r0_index = r0_offset + r0_base
            r0_mask = r0_index < r0_numel
            r0_2 = r0_index
            tmp12 = (r0_2).to(tl.int32)
            tl.full([1, 1], 0, tl.int64)
            tmp15 = (r0_2).to(tl.int64)
            tmp16 = (tmp15).to(tl.int64)
            tmp17 = tl.full([1, 1], ks0 // 2, tl.int64)
            tmp18 = (tmp17).to(tl.int64)
            tmp19 = tmp16 < tmp18
            tmp20 = tmp19.to(tl.int1)
            tmp21 = tl.load(
                in_ptr0 + (128 * x0 + 21504 * x1 + (r0_2)),
                r0_mask & tmp20 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp22 = tmp21.to(tl.float32)
            tmp23 = tl.full([1, 1], 128.0, tl.float32)
            tmp24 = tmp10 / tmp23
            tmp25 = tl.full([1, 1], 1e-05, tl.float32)
            tmp26 = tmp24 + tmp25
            tmp27 = tl.rsqrt(tmp26)
            tmp28 = tmp22 * tmp27
            tmp29 = tl.load(
                in_ptr1 + (tl.broadcast_to(r0_2, [rows_per_program, reduction_block])),
                r0_mask & tmp20 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp30 = tmp29.to(tl.float32)
            tmp31 = tmp28 * tmp30
            tmp32 = tmp31.to(tl.float32)
            tmp33 = tl.load(
                in_ptr2 + (ks0 * x1 + (r0_2)), r0_mask & tmp20 & xmask, eviction_policy="evict_last", other=0.0
            ).to(tl.float32)
            tmp34 = tmp32 * tmp33
            tmp35 = tl.load(
                in_ptr0 + (128 * x0 + 21504 * x1 + (ks0 // 2) + (r0_2)),
                r0_mask & tmp20 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp36 = tmp35.to(tl.float32)
            tmp37 = tmp36 * tmp27
            tmp38 = tl.load(
                in_ptr1 + (tl.broadcast_to((ks0 // 2) + (r0_2), [rows_per_program, reduction_block])),
                r0_mask & tmp20 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp39 = tmp38.to(tl.float32)
            tmp40 = tmp37 * tmp39
            tmp41 = tmp40.to(tl.float32)
            tmp42 = tl.load(
                in_ptr2 + (ks0 * x1 + (ks0 // 2) + (r0_2)),
                r0_mask & tmp20 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp43 = tmp41 * tmp42
            tmp44 = tmp34 - tmp43
            tmp45 = tl.full(tmp44.shape, 0.0, tmp44.dtype)
            tmp46 = tl.where(tmp20, tmp44, tmp45)
            tmp47 = tmp16 >= tmp18
            tmp48 = tl.full([1, 1], ks0, tl.int64)
            tmp49 = (tmp48).to(tl.int64)
            tmp50 = tmp16 < tmp49
            tmp51 = tmp47 & tmp50
            tmp52 = tmp51.to(tl.int1)
            tmp53 = tl.load(
                in_ptr0 + (128 * x0 + 21504 * x1 + (ks0 // 2) + (r0_2 + (-1) * (ks0 // 2))),
                r0_mask & tmp52 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp54 = tmp53.to(tl.float32)
            tmp55 = tl.full([1, 1], 128.0, tl.float32)
            tmp56 = tmp10 / tmp55
            tmp57 = tl.full([1, 1], 1e-05, tl.float32)
            tmp58 = tmp56 + tmp57
            tmp59 = tl.rsqrt(tmp58)
            tmp60 = tmp54 * tmp59
            tmp61 = tl.load(
                in_ptr1
                + (tl.broadcast_to((ks0 // 2) + (r0_2 + (-1) * (ks0 // 2)), [rows_per_program, reduction_block])),
                r0_mask & tmp52 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp62 = tmp61.to(tl.float32)
            tmp63 = tmp60 * tmp62
            tmp64 = tmp63.to(tl.float32)
            tmp65 = tl.load(
                in_ptr2 + (ks0 * x1 + (r0_2 + (-1) * (ks0 // 2))),
                r0_mask & tmp52 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp66 = tmp64 * tmp65
            tmp67 = tl.load(
                in_ptr0 + (128 * x0 + 21504 * x1 + (r0_2 + (-1) * (ks0 // 2))),
                r0_mask & tmp52 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp68 = tmp67.to(tl.float32)
            tmp69 = tmp68 * tmp59
            tmp70 = tl.load(
                in_ptr1 + (tl.broadcast_to(r0_2 + (-1) * (ks0 // 2), [rows_per_program, reduction_block])),
                r0_mask & tmp52 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp71 = tmp70.to(tl.float32)
            tmp72 = tmp69 * tmp71
            tmp73 = tmp72.to(tl.float32)
            tmp74 = tl.load(
                in_ptr2 + (ks0 * x1 + (ks0 // 2) + (r0_2 + (-1) * (ks0 // 2))),
                r0_mask & tmp52 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp75 = tmp73 * tmp74
            tmp76 = tmp66 + tmp75
            tmp77 = tl.full(tmp76.shape, 0.0, tmp76.dtype)
            tmp78 = tl.where(tmp52, tmp76, tmp77)
            tmp79 = tl.full([1, 1], ks0, tl.int32)
            tmp80 = tmp12 >= tmp79
            tl.full([1, 1], 128, tl.int64)
            tmp83 = tmp80.to(tl.int1)
            tmp84 = tl.load(
                in_ptr0 + (ks0 + 128 * x0 + 21504 * x1 + (r0_2 + ((-1) * ks0))),
                r0_mask & tmp83 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp85 = tmp84.to(tl.float32)
            tmp86 = tl.full([1, 1], 128.0, tl.float32)
            tmp87 = tmp10 / tmp86
            tmp88 = tl.full([1, 1], 1e-05, tl.float32)
            tmp89 = tmp87 + tmp88
            tmp90 = tl.rsqrt(tmp89)
            tmp91 = tmp85 * tmp90
            tmp92 = tl.load(
                in_ptr1 + (tl.broadcast_to(ks0 + (r0_2 + ((-1) * ks0)), [rows_per_program, reduction_block])),
                r0_mask & tmp83 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp93 = tmp92.to(tl.float32)
            tmp94 = tmp91 * tmp93
            tmp95 = tmp94.to(tl.float32)
            tmp96 = tl.full(tmp95.shape, 0.0, tmp95.dtype)
            tmp97 = tl.where(tmp83, tmp95, tmp96)
            tmp98 = tl.where(tmp51, tmp78, tmp97)
            tmp99 = tl.where(tmp19, tmp46, tmp98)
            tmp100 = tl.load(
                in_ptr0 + (7168 + 128 * x0 + 21504 * x1 + (r0_2)),
                r0_mask & tmp20 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp101 = tmp100.to(tl.float32)
            tmp102 = tmp4 / tmp23
            tmp103 = tmp102 + tmp25
            tmp104 = tl.rsqrt(tmp103)
            tmp105 = tmp101 * tmp104
            tmp106 = tl.load(
                in_ptr3 + (tl.broadcast_to(r0_2, [rows_per_program, reduction_block])),
                r0_mask & tmp20 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp107 = tmp106.to(tl.float32)
            tmp108 = tmp105 * tmp107
            tmp109 = tmp108.to(tl.float32)
            tmp110 = tmp109 * tmp33
            tmp111 = tl.load(
                in_ptr0 + (7168 + 128 * x0 + 21504 * x1 + (ks0 // 2) + (r0_2)),
                r0_mask & tmp20 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp112 = tmp111.to(tl.float32)
            tmp113 = tmp112 * tmp104
            tmp114 = tl.load(
                in_ptr3 + (tl.broadcast_to((ks0 // 2) + (r0_2), [rows_per_program, reduction_block])),
                r0_mask & tmp20 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp115 = tmp114.to(tl.float32)
            tmp116 = tmp113 * tmp115
            tmp117 = tmp116.to(tl.float32)
            tmp118 = tmp117 * tmp42
            tmp119 = tmp110 - tmp118
            tmp120 = tl.full(tmp119.shape, 0.0, tmp119.dtype)
            tmp121 = tl.where(tmp20, tmp119, tmp120)
            tmp122 = tl.load(
                in_ptr0 + (7168 + 128 * x0 + 21504 * x1 + (ks0 // 2) + (r0_2 + (-1) * (ks0 // 2))),
                r0_mask & tmp52 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp123 = tmp122.to(tl.float32)
            tmp124 = tmp4 / tmp55
            tmp125 = tmp124 + tmp57
            tmp126 = tl.rsqrt(tmp125)
            tmp127 = tmp123 * tmp126
            tmp128 = tl.load(
                in_ptr3
                + (tl.broadcast_to((ks0 // 2) + (r0_2 + (-1) * (ks0 // 2)), [rows_per_program, reduction_block])),
                r0_mask & tmp52 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp129 = tmp128.to(tl.float32)
            tmp130 = tmp127 * tmp129
            tmp131 = tmp130.to(tl.float32)
            tmp132 = tmp131 * tmp65
            tmp133 = tl.load(
                in_ptr0 + (7168 + 128 * x0 + 21504 * x1 + (r0_2 + (-1) * (ks0 // 2))),
                r0_mask & tmp52 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp134 = tmp133.to(tl.float32)
            tmp135 = tmp134 * tmp126
            tmp136 = tl.load(
                in_ptr3 + (tl.broadcast_to(r0_2 + (-1) * (ks0 // 2), [rows_per_program, reduction_block])),
                r0_mask & tmp52 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp137 = tmp136.to(tl.float32)
            tmp138 = tmp135 * tmp137
            tmp139 = tmp138.to(tl.float32)
            tmp140 = tmp139 * tmp74
            tmp141 = tmp132 + tmp140
            tmp142 = tl.full(tmp141.shape, 0.0, tmp141.dtype)
            tmp143 = tl.where(tmp52, tmp141, tmp142)
            tmp144 = tl.load(
                in_ptr0 + (7168 + ks0 + 128 * x0 + 21504 * x1 + (r0_2 + ((-1) * ks0))),
                r0_mask & tmp83 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp145 = tmp144.to(tl.float32)
            tmp146 = tmp4 / tmp86
            tmp147 = tmp146 + tmp88
            tmp148 = tl.rsqrt(tmp147)
            tmp149 = tmp145 * tmp148
            tmp150 = tl.load(
                in_ptr3 + (tl.broadcast_to(ks0 + (r0_2 + ((-1) * ks0)), [rows_per_program, reduction_block])),
                r0_mask & tmp83 & xmask,
                eviction_policy="evict_last",
                other=0.0,
            ).to(tl.float32)
            tmp151 = tmp150.to(tl.float32)
            tmp152 = tmp149 * tmp151
            tmp153 = tmp152.to(tl.float32)
            tmp154 = tl.full(tmp153.shape, 0.0, tmp153.dtype)
            tmp155 = tl.where(tmp83, tmp153, tmp154)
            tmp156 = tl.where(tmp51, tmp143, tmp155)
            tmp157 = tl.where(tmp19, tmp121, tmp156)
            wire_offset = (((x0 // 7 * 4720 + x1) * 7 + x0 % 7) * 3) * 128 + r0_2
            tl.store(wire + wire_offset, tmp99, r0_mask & xmask)
            tl.store(wire + wire_offset + 128, tmp157, r0_mask & xmask)
            val = tl.load(in_ptr0 + 14336 + 21504 * x1 + 128 * x0 + r0_2, r0_mask & xmask, other=0.0)
            tl.store(wire + wire_offset + 256, val, r0_mask & xmask)


def _fused_qkv_norm_rope_wire_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    world_size: int,
) -> torch.Tensor:
    del q_weight, k_weight, rope_table, eps
    return qkv.new_empty((world_size, 1, qkv.shape[0], qkv.shape[1] // (3 * _HEAD_DIM * world_size), 3, _HEAD_DIM))


def _fused_qkv_norm_rope_wire_impl(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    world_size: int,
) -> torch.Tensor:
    if not fused_qkv_norm_rope_wire_supported(qkv, q_weight, k_weight, rope_table, eps, world_size):
        raise ValueError("Unsupported fused QKV norm/RoPE wire inputs; select the original attention path")
    wire = _fused_qkv_norm_rope_wire_fake(qkv, q_weight, k_weight, rope_table, eps, world_size)
    tokens, width = qkv.shape
    heads = width // (3 * _HEAD_DIM)
    _norm_rope_wire_kernel[(triton.cdiv(tokens * heads, _HEADS_PER_PROGRAM),)](
        qkv,
        q_weight,
        rope_table,
        k_weight,
        wire,
        _ROTARY_DIM,
        tokens * heads,
        _HEAD_DIM,
        rows_per_program=_HEADS_PER_PROGRAM,
        reduction_block=_REDUCTION_BLOCK,
        num_warps=2,
        num_stages=1,
        enable_fp_fusion=True,
    )
    return wire


if not hasattr(torch.ops.vllm_omni, "fused_qkv_norm_rope_wire"):
    direct_register_custom_op(
        op_name="fused_qkv_norm_rope_wire",
        op_func=_fused_qkv_norm_rope_wire_impl,
        fake_impl=_fused_qkv_norm_rope_wire_fake,
        mutates_args=[],
        target_lib=_OMNI_OP_LIB,
    )


def fused_qkv_norm_rope_wire(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    eps: float,
    world_size: int,
) -> torch.Tensor:
    """Normalize/rotate QK and copy V into one Ulysses send allocation.

    Call ``fused_qkv_norm_rope_wire_supported`` before selecting the
    attention strategy. This op never falls back to a different wire format.
    It does not invoke the QKV projection or communicate between devices.
    The returned allocation owns all values, including V, independently of
    the projection and of future invocations.
    """
    return torch.ops.vllm_omni.fused_qkv_norm_rope_wire(qkv, q_weight, k_weight, rope_table, eps, world_size)

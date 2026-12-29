# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# ruff: noqa: N803 - Triton constexpr parameters use kernel-style capitals.

"""Single-quantization FP8 Ulysses + SageAttention for MAGI-2 on MUSA.

The base Sage path exchanges BF16 Q/K/V through Ulysses and quantizes the
post-exchange tensors.  The Preview implementation instead builds the exact
global block-128 topology, quantizes each rank-local sub-block before the
exchange, and carries FP8 across Ulysses.  Blocks that straddle a rank
boundary are rescaled to one shared block scale after the exchange.  This
module ports that exchange/sage subset so the construction is reusable by the
Base model without pulling in the Preview modules.  The dense MUSA
``sageattention`` compatibility API has no equivalent FP8 single-quant Ulysses
exchange, so this MUSA-specific path stays separate from it.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
import torch.distributed as dist
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

from ...execution_policy import deterministic

FP8_BLOCK_SIZE = 128
FP8_E4M3_MAX = 448.0
MAX_PLAN_CACHE = 32


def _empty_fp8(shape: tuple[int, ...], *, device: torch.device) -> torch.Tensor:
    """Allocate an E4M3 tensor through a uint8 view (safe on MUSA)."""

    return torch.empty(shape, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)


@dataclass(frozen=True)
class Fp8UlyssesBlockPlan:
    """Cached rank-local and global block-128 topology for one SP shape."""

    seqlens: tuple[int, ...]
    split_sizes: tuple[int, ...]
    rank: int
    world_size: int
    total_tokens: int
    total_blocks: int
    local_num_subblocks: int
    local_starts: torch.Tensor
    local_lens: torch.Tensor
    subblock_counts_by_rank: tuple[int, ...]
    subblock_global_block_id: torch.Tensor
    block_first_sub: torch.Tensor
    block_num_subs: torch.Tensor
    straddled_block_ids: torch.Tensor
    straddled_tok_starts: torch.Tensor
    straddled_tok_ends: torch.Tensor
    token_subblock_id: torch.Tensor


_PLAN_CACHE: OrderedDict[tuple[Any, ...], Fp8UlyssesBlockPlan] = OrderedDict()


def get_fp8_ulysses_block_plan(
    seqlens: tuple[int, ...],
    split_sizes: Sequence[int],
    rank: int,
    world_size: int,
    device: torch.device,
) -> Fp8UlyssesBlockPlan:
    """Build or fetch the block-128 sub-block plan for ``(seqlens, split_sizes)``."""

    split_tuple = tuple(int(v) for v in split_sizes)
    key = (seqlens, split_tuple, int(rank), int(world_size), device)
    hit = _PLAN_CACHE.get(key)
    if hit is not None:
        _PLAN_CACHE.move_to_end(key)
        return hit

    total_tokens = sum(seqlens)
    if sum(split_tuple) != total_tokens:
        raise ValueError(f"split_sizes sum {sum(split_tuple)} != total_tokens {total_tokens}")

    block_spans: list[tuple[int, int]] = []
    seq_off = 0
    for s in seqlens:
        for lb in range(0, s, FP8_BLOCK_SIZE):
            block_spans.append((seq_off + lb, seq_off + min(lb + FP8_BLOCK_SIZE, s)))
        seq_off += s
    total_blocks = len(block_spans)

    tok_to_blk = [0] * total_tokens
    for b_id, (t0, t1) in enumerate(block_spans):
        for t in range(t0, t1):
            tok_to_blk[t] = b_id

    rank_sub_starts: list[list[int]] = []
    rank_sub_lens: list[list[int]] = []
    all_sub_blk_ids: list[int] = []
    tok_to_sub = [0] * total_tokens

    r_off = 0
    for r_len in split_tuple:
        starts_r: list[int] = []
        lens_r: list[int] = []
        pos = 0
        while pos < r_len:
            g_pos = r_off + pos
            b_id = tok_to_blk[g_pos]
            _, b_end = block_spans[b_id]
            seg_end_global = min(b_end, r_off + r_len)
            seg_len = seg_end_global - g_pos
            sub_id = len(all_sub_blk_ids)
            starts_r.append(pos)
            lens_r.append(seg_len)
            all_sub_blk_ids.append(b_id)
            for gt in range(g_pos, seg_end_global):
                tok_to_sub[gt] = sub_id
            pos += seg_len
        rank_sub_starts.append(starts_r)
        rank_sub_lens.append(lens_r)
        r_off += r_len

    block_first_sub = [0] * total_blocks
    block_num_subs = [0] * total_blocks
    for sub_id, b_id in enumerate(all_sub_blk_ids):
        if block_num_subs[b_id] == 0:
            block_first_sub[b_id] = sub_id
        block_num_subs[b_id] += 1

    strad_ids: list[int] = []
    strad_t0: list[int] = []
    strad_t1: list[int] = []
    for b_id, count in enumerate(block_num_subs):
        if count > 1:
            t0, t1 = block_spans[b_id]
            strad_ids.append(b_id)
            strad_t0.append(t0)
            strad_t1.append(t1)

    plan = Fp8UlyssesBlockPlan(
        seqlens=seqlens,
        split_sizes=split_tuple,
        rank=int(rank),
        world_size=int(world_size),
        total_tokens=total_tokens,
        total_blocks=total_blocks,
        local_num_subblocks=len(rank_sub_starts[rank]),
        local_starts=torch.tensor(rank_sub_starts[rank], dtype=torch.int32, device=device),
        local_lens=torch.tensor(rank_sub_lens[rank], dtype=torch.int32, device=device),
        subblock_counts_by_rank=tuple(len(s) for s in rank_sub_starts),
        subblock_global_block_id=torch.tensor(all_sub_blk_ids, dtype=torch.int32, device=device),
        block_first_sub=torch.tensor(block_first_sub, dtype=torch.int32, device=device),
        block_num_subs=torch.tensor(block_num_subs, dtype=torch.int32, device=device),
        straddled_block_ids=torch.tensor(strad_ids, dtype=torch.int32, device=device),
        straddled_tok_starts=torch.tensor(strad_t0, dtype=torch.int32, device=device),
        straddled_tok_ends=torch.tensor(strad_t1, dtype=torch.int32, device=device),
        token_subblock_id=torch.tensor(tok_to_sub, dtype=torch.int32, device=device),
    )
    _PLAN_CACHE[key] = plan
    while len(_PLAN_CACHE) > MAX_PLAN_CACHE:
        _PLAN_CACHE.popitem(last=False)
    return plan


if HAS_TRITON:

    @triton.jit
    def _pack_ulysses_bf16_to_fp8_subblocks_kernel(  # noqa: N803
        q_ptr,
        k_ptr,
        v_ptr,
        sub_starts_ptr,
        sub_lens_ptr,
        packed_fp8_ptr,
        packed_scales_ptr,
        local_tokens,
        num_subblocks,
        stride_qt,
        stride_qr,
        stride_qh,
        stride_kt,
        stride_kr,
        stride_kh,
        stride_vt,
        stride_vr,
        stride_vh,
        HQ_LOCAL: tl.constexpr,
        HKV_LOCAL: tl.constexpr,
        CHUNK_T: tl.constexpr,
    ):
        """Quantize Q/K/V into destination-rank-major ``[W, T_local, F, 128]`` FP8."""

        pid_sb = tl.program_id(0)
        pid_r = tl.program_id(1)
        pid_wh = tl.program_id(2)
        FUSED_LOCAL: tl.constexpr = HQ_LOCAL + 2 * HKV_LOCAL

        sb_start = tl.load(sub_starts_ptr + pid_sb).to(tl.int64)
        sb_len = tl.load(sub_lens_ptr + pid_sb).to(tl.int64)

        is_q = pid_wh < HQ_LOCAL
        is_k = (pid_wh >= HQ_LOCAL) & (pid_wh < (HQ_LOCAL + HKV_LOCAL))
        local_h = tl.where(is_q, pid_wh, tl.where(is_k, pid_wh - HQ_LOCAL, pid_wh - HQ_LOCAL - HKV_LOCAL)).to(tl.int64)

        cols = tl.arange(0, 128)
        offs = tl.arange(0, CHUNK_T).to(tl.int64)

        amax = 1e-12
        for c_off in range(0, 128, CHUNK_T):
            rel_t = c_off + offs
            m = rel_t < sb_len
            tok = sb_start + rel_t
            if is_q:
                ptrs = q_ptr + tok[:, None] * stride_qt + pid_r * stride_qr + local_h * stride_qh + cols[None, :]
            elif is_k:
                ptrs = k_ptr + tok[:, None] * stride_kt + pid_r * stride_kr + local_h * stride_kh + cols[None, :]
            else:
                ptrs = v_ptr + tok[:, None] * stride_vt + pid_r * stride_vr + local_h * stride_vh + cols[None, :]
            vals = tl.load(ptrs, mask=m[:, None], other=0.0).to(tl.float32)
            chunk_max = tl.max(tl.abs(vals))
            amax = tl.maximum(amax, chunk_max)

        scale = amax / 448.0
        inv_scale = 448.0 / amax
        sc_idx = (pid_r.to(tl.int64) * num_subblocks + pid_sb.to(tl.int64)) * FUSED_LOCAL + pid_wh.to(tl.int64)
        tl.store(packed_scales_ptr + sc_idx, scale)

        for c_off in range(0, 128, CHUNK_T):
            rel_t = c_off + offs
            m = rel_t < sb_len
            tok = sb_start + rel_t
            if is_q:
                ptrs = q_ptr + tok[:, None] * stride_qt + pid_r * stride_qr + local_h * stride_qh + cols[None, :]
            elif is_k:
                ptrs = k_ptr + tok[:, None] * stride_kt + pid_r * stride_kr + local_h * stride_kh + cols[None, :]
            else:
                ptrs = v_ptr + tok[:, None] * stride_vt + pid_r * stride_vr + local_h * stride_vh + cols[None, :]
            vals = tl.load(ptrs, mask=m[:, None], other=0.0).to(tl.float32)
            q_fp8 = tl.minimum(tl.maximum(vals * inv_scale, -448.0), 448.0).to(packed_fp8_ptr.dtype.element_ty)
            out_row = (pid_r.to(tl.int64) * local_tokens + tok) * FUSED_LOCAL + pid_wh.to(tl.int64)
            tl.store(packed_fp8_ptr + out_row[:, None] * 128 + cols[None, :], q_fp8, mask=m[:, None])

    @triton.jit
    def _reduce_subblock_scales_kernel(  # noqa: N803
        recv_scales_ptr,
        block_first_sub_ptr,
        block_num_subs_ptr,
        q_scale_out_ptr,
        k_scale_out_ptr,
        v_scale_out_ptr,
        total_blocks,
        HQ_LOCAL: tl.constexpr,
        HKV_LOCAL: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_wh = tl.program_id(1)
        if pid_b >= total_blocks:
            return
        FUSED_LOCAL: tl.constexpr = HQ_LOCAL + 2 * HKV_LOCAL
        first_sub = tl.load(block_first_sub_ptr + pid_b)
        num_subs = tl.load(block_num_subs_ptr + pid_b)

        max_sc = tl.load(recv_scales_ptr + first_sub.to(tl.int64) * FUSED_LOCAL + pid_wh)
        for s_idx in range(1, 8):
            if s_idx < num_subs:
                sc = tl.load(recv_scales_ptr + (first_sub + s_idx).to(tl.int64) * FUSED_LOCAL + pid_wh)
                max_sc = tl.maximum(max_sc, sc)

        if pid_wh < HQ_LOCAL:
            tl.store(q_scale_out_ptr + pid_b.to(tl.int64) * HQ_LOCAL + pid_wh, max_sc)
        elif pid_wh < (HQ_LOCAL + HKV_LOCAL):
            tl.store(k_scale_out_ptr + pid_b.to(tl.int64) * HKV_LOCAL + (pid_wh - HQ_LOCAL), max_sc)
        else:
            tl.store(v_scale_out_ptr + pid_b.to(tl.int64) * HKV_LOCAL + (pid_wh - HQ_LOCAL - HKV_LOCAL), max_sc)

    @triton.jit
    def _rescale_straddled_fp8_blocks_kernel(  # noqa: N803
        recv_fp8_ptr,
        recv_scales_ptr,
        q_scale_ptr,
        k_scale_ptr,
        v_scale_ptr,
        strad_blk_ids_ptr,
        strad_t0_ptr,
        strad_t1_ptr,
        tok_sub_id_ptr,
        HQ_LOCAL: tl.constexpr,
        HKV_LOCAL: tl.constexpr,
        CHUNK_T: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_wh = tl.program_id(1)
        FUSED_LOCAL: tl.constexpr = HQ_LOCAL + 2 * HKV_LOCAL

        b_id = tl.load(strad_blk_ids_ptr + pid_s).to(tl.int64)
        t0 = tl.load(strad_t0_ptr + pid_s).to(tl.int64)
        t1 = tl.load(strad_t1_ptr + pid_s).to(tl.int64)
        blk_len = t1 - t0

        if pid_wh < HQ_LOCAL:
            max_sc = tl.load(q_scale_ptr + b_id * HQ_LOCAL + pid_wh)
        elif pid_wh < (HQ_LOCAL + HKV_LOCAL):
            max_sc = tl.load(k_scale_ptr + b_id * HKV_LOCAL + (pid_wh - HQ_LOCAL))
        else:
            max_sc = tl.load(v_scale_ptr + b_id * HKV_LOCAL + (pid_wh - HQ_LOCAL - HKV_LOCAL))

        cols = tl.arange(0, 128)
        offs = tl.arange(0, CHUNK_T).to(tl.int64)
        for c_off in range(0, 128, CHUNK_T):
            rel_t = c_off + offs
            m = rel_t < blk_len
            tok = t0 + rel_t
            sub_id = tl.load(tok_sub_id_ptr + tok, mask=m, other=0).to(tl.int64)
            sub_sc = tl.load(recv_scales_ptr + sub_id * FUSED_LOCAL + pid_wh, mask=m, other=max_sc)
            ratio = sub_sc / max_sc
            row_base = recv_fp8_ptr + (tok * FUSED_LOCAL + pid_wh)[:, None] * 128 + cols[None, :]
            vals = tl.load(row_base, mask=m[:, None], other=0.0).to(tl.float32)
            rescaled = tl.minimum(tl.maximum(vals * ratio[:, None], -448.0), 448.0).to(recv_fp8_ptr.dtype.element_ty)
            tl.store(row_base, rescaled, mask=m[:, None])


@lru_cache(maxsize=1)
def _mate_sage_varlen() -> Any | None:
    try:
        from mate import sage_attn_quantized_varlen
    except (ImportError, ModuleNotFoundError):
        return None
    return sage_attn_quantized_varlen


_MP31_CACHE: dict[int, bool] = {}


def _is_musa_mp31_or_newer(device: torch.device | None = None) -> bool:
    """Whether the current MUSA device supports the MP31 Sage kernels."""

    if not current_omni_platform.is_musa():
        return False
    idx = 0 if device is None or device.index is None else int(device.index)
    hit = _MP31_CACHE.get(idx)
    if hit is not None:
        return hit
    capability = current_omni_platform.get_device_capability(idx)
    ok = capability is not None and (capability.major, capability.minor) >= (3, 1)
    _MP31_CACHE[idx] = ok
    return ok


def is_musa_sage_ulysses_enabled(q: torch.Tensor) -> bool:
    """Whether the single-quant FP8 Ulysses Sage path may run on this tensor."""

    return (
        os.environ.get("MAGI2_DETERMINISTIC", "0") != "1"
        and not deterministic()
        and HAS_TRITON
        and current_omni_platform.is_musa()
        and q.device.type == "musa"
        and q.dtype == torch.bfloat16
        and q.shape[-1] == 128
        and q.shape[0] > 0
        and q.shape[1] > 0
        and _is_musa_mp31_or_newer(q.device)
    )


_BOUNDS_CACHE: OrderedDict[tuple[Any, ...], torch.Tensor] = OrderedDict()


def _varlen_bounds(device: torch.device, valid: int, total: int) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Return a cached int32 ``cu_seqlens`` and the matching host lengths."""

    if valid <= 0 or valid > total:
        raise ValueError(f"valid={valid} must be in (0, {total}]")
    seqlens = (valid,) if valid == total else (valid, total - valid)
    key = (str(device), seqlens)
    bounds = _BOUNDS_CACHE.get(key)
    if bounds is None:
        values = [0]
        for length in seqlens:
            values.append(values[-1] + length)
        bounds = torch.tensor(values, dtype=torch.int32, device=device)
        _BOUNDS_CACHE[key] = bounds
        while len(_BOUNDS_CACHE) > 32:
            _BOUNDS_CACHE.popitem(last=False)
    return bounds, seqlens


def ulysses_fp8_sage_attention_with_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    split_sizes: Sequence[int],
    sinks: torch.Tensor,
    valid: int,
    group: Any,
) -> torch.Tensor | None:
    """Run single-quant FP8 Ulysses + SageAttention with fused sinks.

    ``q``/``k``/``v`` enter in the pre-exchange layout
    ``[S_rank, world * H_local, 128]``.  ``sinks`` is the full ``[H_q]`` vector
    (it is sharded here).  The return has the pre-exchange layout with the
    padding rows zeroed, matching the non-FP8 exchange path.
    """

    if not is_musa_sage_ulysses_enabled(q):
        return None
    if q.ndim not in (3, 4) or k.ndim not in (3, 4) or v.ndim not in (3, 4):
        return None
    q = q.reshape(q.shape[0], q.shape[1:-1].numel(), q.shape[-1])
    k = k.reshape(k.shape[0], k.shape[1:-1].numel(), k.shape[-1])
    v = v.reshape(v.shape[0], v.shape[1:-1].numel(), v.shape[-1])
    kernel = _mate_sage_varlen()
    world_size = int(group.world_size)
    if kernel is None or world_size <= 1 or group.group is None:
        return None
    if world_size > 8:
        return None
    if q.shape[0] != int(split_sizes[group.rank]):
        return None
    if q.shape[1] % world_size or k.shape[1] % world_size or v.shape[1] % world_size:
        return None
    if sinks.numel() != q.shape[1]:
        return None

    total_tokens = int(sum(split_sizes))
    local_tokens = int(q.shape[0])
    if total_tokens != local_tokens * world_size:
        return None
    if valid < 32 or valid > total_tokens:
        return None
    bounds, seqlens = _varlen_bounds(q.device, valid, total_tokens)
    plan = get_fp8_ulysses_block_plan(seqlens, split_sizes, group.rank, world_size, q.device)

    q_4d = q.view(local_tokens, world_size, q.shape[1] // world_size, 128)
    k_4d = k.view(local_tokens, world_size, k.shape[1] // world_size, 128)
    v_4d = v.view(local_tokens, world_size, v.shape[1] // world_size, 128)
    hq_local = int(q_4d.shape[2])
    hkv_local = int(k_4d.shape[2])
    fused_local = hq_local + 2 * hkv_local

    num_sb_local = plan.local_num_subblocks
    send_fp8 = _empty_fp8((world_size * local_tokens, fused_local, 128), device=q.device)
    send_scales = torch.empty((world_size * num_sb_local, fused_local), dtype=torch.float32, device=q.device)

    if local_tokens > 0 and num_sb_local > 0:
        _pack_ulysses_bf16_to_fp8_subblocks_kernel[(num_sb_local, world_size, fused_local)](
            q_4d,
            k_4d,
            v_4d,
            plan.local_starts,
            plan.local_lens,
            send_fp8,
            send_scales,
            local_tokens,
            num_sb_local,
            q_4d.stride(0),
            q_4d.stride(1),
            q_4d.stride(2),
            k_4d.stride(0),
            k_4d.stride(1),
            k_4d.stride(2),
            v_4d.stride(0),
            v_4d.stride(1),
            v_4d.stride(2),
            HQ_LOCAL=hq_local,
            HKV_LOCAL=hkv_local,
            CHUNK_T=32,
            num_warps=4,
        )

    recv_fp8 = _empty_fp8((total_tokens, fused_local, 128), device=q.device)
    dist.all_to_all_single(
        recv_fp8.view(torch.uint8),
        send_fp8.view(torch.uint8),
        output_split_sizes=list(plan.split_sizes),
        input_split_sizes=[local_tokens] * world_size,
        group=group.group,
    )
    del send_fp8

    total_subblocks = sum(plan.subblock_counts_by_rank)
    recv_scales = torch.empty((total_subblocks, fused_local), dtype=torch.float32, device=q.device)
    dist.all_to_all_single(
        recv_scales,
        send_scales,
        output_split_sizes=list(plan.subblock_counts_by_rank),
        input_split_sizes=[num_sb_local] * world_size,
        group=group.group,
    )
    del send_scales

    total_blocks = plan.total_blocks
    q_scale = torch.empty((total_blocks, hq_local, 1), dtype=torch.float32, device=q.device)
    k_scale = torch.empty((total_blocks, hkv_local, 1), dtype=torch.float32, device=q.device)
    v_scale = torch.empty((total_blocks, hkv_local, 1), dtype=torch.float32, device=q.device)
    if total_blocks > 0:
        _reduce_subblock_scales_kernel[(total_blocks, fused_local)](
            recv_scales,
            plan.block_first_sub,
            plan.block_num_subs,
            q_scale,
            k_scale,
            v_scale,
            total_blocks,
            HQ_LOCAL=hq_local,
            HKV_LOCAL=hkv_local,
            num_warps=1,
        )

    num_straddled = int(plan.straddled_block_ids.numel())
    if num_straddled > 0:
        _rescale_straddled_fp8_blocks_kernel[(num_straddled, fused_local)](
            recv_fp8,
            recv_scales,
            q_scale,
            k_scale,
            v_scale,
            plan.straddled_block_ids,
            plan.straddled_tok_starts,
            plan.straddled_tok_ends,
            plan.token_subblock_id,
            HQ_LOCAL=hq_local,
            HKV_LOCAL=hkv_local,
            CHUNK_T=32,
            num_warps=4,
        )

    recv_u8 = recv_fp8.view(torch.uint8)
    q_fp8 = recv_u8[:, :hq_local].contiguous().view(torch.float8_e4m3fn)
    k_fp8 = recv_u8[:, hq_local : hq_local + hkv_local].contiguous().view(torch.float8_e4m3fn)
    v_fp8 = recv_u8[:, hq_local + hkv_local :].contiguous().view(torch.float8_e4m3fn)
    del recv_fp8, recv_u8, recv_scales

    sink_local = sinks.chunk(world_size)[group.rank].contiguous()
    attn_out = kernel(
        q_fp8,
        k_fp8,
        v_fp8,
        bounds,
        bounds,
        q_scale,
        k_scale,
        v_scale,
        seqlens_q=seqlens,
        seqlens_k=seqlens,
        softmax_scale=128**-0.5,
        quant_recipe=(128, 128, -1, 128),
        sink_lse=sink_local,
    )
    del q_fp8, k_fp8, v_fp8
    if total_tokens > valid:
        attn_out[valid:] = 0

    from ...parallel import scatter_seqlen_gather_heads

    output = scatter_seqlen_gather_heads(attn_out.contiguous(), list(split_sizes), group)
    del attn_out
    return output

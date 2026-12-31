# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in Ascend NPU TP2 Residual-SP Wave + Pitched LaserFA for MiniMax-H3.

Preserves exact BF16 dense computation, zero quantization, zero approximate
sparsity, and zero cross-request feature caching:
  - Keeps residual stream sequence-sharded across consecutive DiT blocks
    while overlapping BF16 ReduceScatter / AllGather with projections;
  - Optionally replaces QKV AllGather+Linear with Ascend native
    ``torch_npu.npu_all_gather_base_mm`` (BF16, ``comm_mode="ai_cpu"``);
  - Optionally writes 256-aligned pitched BNSD Q/K/V directly for
    ``AscendLaserAttention`` (eliminating wrapper pad+cat copies and output
    re-contiguous copies while preserving V BF16 rounding before FP16 cast);
  - Verifies MindIE-SD wrapper ABI SHA256 and runs a first-hit bitwise
    self-check per ``(T, valid_kv)`` shape label, with automatic fallback to
    compact execution when ``npu_tp2_wave_strict=False``.
"""

from __future__ import annotations

import hashlib
import inspect
import os
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

logger = init_logger(__name__)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

VALID_TP2_WAVE_MODES = ("off", "fuse", "wave", "qkv", "pitch", "joint")
EXPECTED_LASER_WRAPPER_SHA256 = "faef86e6cf0a0ba4a08af42282512de9c5f90051cd0cc18f4aa238fc53ee15a5"
LASER_SOFTMAX_SCALE = (128.0**-0.5) * (256.0**2)
MAX_PRE_TOKENS = (2**31) - 1


def align_laser_pitch(seq_len: int) -> int:
    """Round sequence length up to AscendLaserAttention's 256-row pitch."""
    return ((int(seq_len) + 255) // 256) * 256


def compute_laser_pre_tokens(valid_kv: int) -> int:
    """Compute ``pre_tokens`` to mask padded [valid_kv, P) KV rows."""
    diff = align_laser_pitch(valid_kv) - int(valid_kv)
    return diff if diff > 0 else MAX_PRE_TOKENS


def can_use_pitched_laser(total: int, valid: int) -> bool:
    """Require Q and K/V to share the same 256-aligned physical row pitch."""
    return 16384 <= valid <= total <= 32768 and (total + 255) // 256 == (valid + 255) // 256


def validate_single_request_lengths(
    *,
    packed_total: Any,
    max_seqlen: Any,
    cu_seqlens: Any,
    total: int,
    num_requests: int = 1,
    check_cu: bool = True,
) -> int:
    """Validate single-request packed_total, max_seqlen and cu_seqlens metadata."""
    if (
        num_requests != 1
        or type(max_seqlen) is not int
        or type(packed_total) is not int
        or not (0 < max_seqlen <= packed_total == total)
    ):
        raise ValueError(
            f"Inconsistent single-request sequence metadata: T={total}, "
            f"packed_total={packed_total}, max_seqlen={max_seqlen}, num_requests={num_requests}"
        )
    if check_cu:
        if (
            cu_seqlens is None
            or not isinstance(cu_seqlens, torch.Tensor)
            or cu_seqlens.ndim != 1
            or cu_seqlens.dtype not in (torch.int32, torch.int64)
            or cu_seqlens.numel() not in (2, 3)
        ):
            raise ValueError("Unexpected single-request cu_seqlens layout")
        limits = cu_seqlens.tolist()
        if limits not in ([0, max_seqlen], [0, max_seqlen, total]):
            raise ValueError(f"cu_seqlens mismatch: limits={limits}, max_seqlen={max_seqlen}, T={total}")
    return max_seqlen


@lru_cache(maxsize=1)
def verify_laser_wrapper_backend(expected_sha: str = EXPECTED_LASER_WRAPPER_SHA256) -> tuple[Any, Any]:
    """Verify MindIE-SD AscendLaserAttention wrapper SHA256 before direct ABI use."""
    from mindiesd.layers.flash_attn.ascend_laser_attention import (
        AscendLaserAttention,
        ops,
    )

    path = Path(inspect.getfile(AscendLaserAttention))
    actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"AscendLaserAttention wrapper SHA256 mismatch for {path}: "
            f"got {actual_sha}, expected {expected_sha}; refusing direct Laser ABI."
        )
    return AscendLaserAttention, ops


if HAS_TRITON:

    @triton.jit
    def _zero_tail_kernel(q_ptr, k_ptr, v_ptr, start_row, pitch: tl.constexpr, blocks: tl.constexpr):
        pid = tl.program_id(0)
        h = pid // blocks
        row = start_row + (pid % blocks) * 32 + tl.arange(0, 32)
        offsets = (h * pitch + row[:, None]) * 128 + tl.arange(0, 128)[None, :]
        keep = row[:, None] < pitch
        tl.store(q_ptr + offsets, 0.0, mask=keep)
        tl.store(k_ptr + offsets, 0.0, mask=keep)
        tl.store(v_ptr + offsets, 0.0, mask=keep)

    @triton.jit
    def _produce_pitched_qkv_kernel(
        qkv_ptr,
        qw_ptr,
        kw_ptr,
        rope_ptr,
        qb_ptr,
        kb_ptr,
        vb_ptr,
        seq_len,
        kv_len,
        pitch: tl.constexpr,
        inv_scale: tl.constexpr,
        num_heads: tl.constexpr,
        eps: tl.constexpr,
        block_t: tl.constexpr,
        num_progs: tl.constexpr,
        compact: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_tb_q = (seq_len + block_t - 1) // block_t
        n_tb_kv = (kv_len + block_t - 1) // block_t
        q_tasks = num_heads * n_tb_q
        kv_tasks = num_heads * n_tb_kv
        total_tasks = q_tasks + 2 * kv_tasks
        stride_t = 3 * num_heads * 128

        if compact:
            o48 = tl.arange(0, 48)
        else:
            o48 = tl.arange(0, 64)
        m48 = o48 < 48
        o32 = tl.arange(0, 32)
        d128 = tl.arange(0, 128)

        qwa = tl.load(qw_ptr + o48, mask=m48, other=0.0).to(tl.float32)[None, :] * inv_scale
        qwb = tl.load(qw_ptr + 48 + o48, mask=m48, other=0.0).to(tl.float32)[None, :] * inv_scale
        qwc = tl.load(qw_ptr + 96 + o32).to(tl.float32)[None, :] * inv_scale
        kwa = tl.load(kw_ptr + o48, mask=m48, other=0.0).to(tl.float32)[None, :] * inv_scale
        kwb = tl.load(kw_ptr + 48 + o48, mask=m48, other=0.0).to(tl.float32)[None, :] * inv_scale
        kwc = tl.load(kw_ptr + 96 + o32).to(tl.float32)[None, :] * inv_scale

        task = pid
        while task < total_tasks:
            if task < q_tasks:
                kind = 0
                h = task // n_tb_q
                tb = task - h * n_tb_q
                t_lim = seq_len
            elif task < q_tasks + kv_tasks:
                kind = 1
                rem = task - q_tasks
                h = rem // n_tb_kv
                tb = rem - h * n_tb_kv
                t_lim = kv_len
            else:
                kind = 2
                rem = task - q_tasks - kv_tasks
                h = rem // n_tb_kv
                tb = rem - h * n_tb_kv
                t_lim = kv_len

            t_offs = tb * block_t + tl.arange(0, block_t)
            t_mask = t_offs < t_lim
            dst_base = (h * pitch + t_offs)[:, None] * 128
            src_base = t_offs[:, None] * stride_t + (kind * num_heads + h) * 128

            if kind == 2:
                v = (
                    tl.load(qkv_ptr + src_base + d128[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
                    * inv_scale
                )
                # Preserve the original wrapper's BF16 rounding before FP16 cast.
                tl.store(
                    vb_ptr + dst_base + d128[None, :],
                    v.to(tl.bfloat16).to(tl.float32).to(vb_ptr.dtype.element_ty),
                    mask=t_mask[:, None],
                )
            else:
                xa = tl.load(qkv_ptr + src_base + o48[None, :], mask=t_mask[:, None] & m48[None, :], other=0.0).to(
                    tl.float32
                )
                xb = tl.load(
                    qkv_ptr + src_base + (48 + o48)[None, :], mask=t_mask[:, None] & m48[None, :], other=0.0
                ).to(tl.float32)
                xc = tl.load(qkv_ptr + src_base + (96 + o32)[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
                var = (tl.sum(xa * xa, axis=1) + tl.sum(xb * xb, axis=1) + tl.sum(xc * xc, axis=1)) / 128.0
                rstd = tl.rsqrt(var + eps)[:, None]
                wa = tl.where(kind == 0, qwa, kwa)
                wb = tl.where(kind == 0, qwb, kwb)
                wc = tl.where(kind == 0, qwc, kwc)
                ya = xa * rstd * wa
                yb = xb * rstd * wb
                yc = xc * rstd * wc
                r_base = t_offs[:, None] * 96
                cos = tl.load(rope_ptr + r_base + o48[None, :], mask=t_mask[:, None] & m48[None, :], other=0.0).to(
                    tl.float32
                )
                sin = tl.load(
                    rope_ptr + r_base + (48 + o48)[None, :], mask=t_mask[:, None] & m48[None, :], other=0.0
                ).to(tl.float32)
                ra = ya * cos - yb * sin
                rb = yb * cos + ya * sin
                if kind == 0:
                    tl.store(
                        qb_ptr + dst_base + o48[None, :],
                        ra.to(qb_ptr.dtype.element_ty),
                        mask=t_mask[:, None] & m48[None, :],
                    )
                    tl.store(
                        qb_ptr + dst_base + (48 + o48)[None, :],
                        rb.to(qb_ptr.dtype.element_ty),
                        mask=t_mask[:, None] & m48[None, :],
                    )
                    tl.store(
                        qb_ptr + dst_base + (96 + o32)[None, :], yc.to(qb_ptr.dtype.element_ty), mask=t_mask[:, None]
                    )
                else:
                    tl.store(
                        kb_ptr + dst_base + o48[None, :],
                        ra.to(kb_ptr.dtype.element_ty),
                        mask=t_mask[:, None] & m48[None, :],
                    )
                    tl.store(
                        kb_ptr + dst_base + (48 + o48)[None, :],
                        rb.to(kb_ptr.dtype.element_ty),
                        mask=t_mask[:, None] & m48[None, :],
                    )
                    tl.store(
                        kb_ptr + dst_base + (96 + o32)[None, :], yc.to(kb_ptr.dtype.element_ty), mask=t_mask[:, None]
                    )
            task += num_progs

    @triton.jit
    def _consume_pitched_out_kernel(
        src_ptr,
        dst_ptr,
        seq_len,
        pitch: tl.constexpr,
        scale: tl.constexpr,
        num_heads: tl.constexpr,
        block_t: tl.constexpr,
        num_progs: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_tb = (seq_len + block_t - 1) // block_t
        total_tasks = num_heads * n_tb
        d128 = tl.arange(0, 128)
        task = pid
        while task < total_tasks:
            h = task // n_tb
            tb = task - h * n_tb
            t_offs = tb * block_t + tl.arange(0, block_t)
            t_mask = t_offs < seq_len
            src_base = (h * pitch + t_offs)[:, None] * 128
            dst_base = t_offs[:, None] * (num_heads * 128) + h * 128
            val = tl.load(src_ptr + src_base + d128[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32) * scale
            tl.store(dst_ptr + dst_base + d128[None, :], val.to(dst_ptr.dtype.element_ty), mask=t_mask[:, None])
            task += num_progs


def prepare_pitched_qkv(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
    heads: int,
    eps: float,
    valid: int,
    *,
    compact: bool = True,
    verify_abi: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Produce 256-aligned pitched BNSD Q/K (BF16) and V (FP16) with zeroed tails."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for pitched LaserFA")
    t = int(qkv.shape[0])
    p = align_laser_pitch(t)
    if not (
        heads == 28
        and qkv.ndim == 2
        and qkv.shape == (t, heads * 384)
        and qkv.dtype == torch.bfloat16
        and rope_table.shape == (t, 96)
        and q_weight.numel() == 128
        and k_weight.numel() == 128
        and can_use_pitched_laser(t, valid)
    ):
        raise ValueError(f"Unsupported pitched LaserFA input: shape={tuple(qkv.shape)}, T={t}, valid={valid}")
    if verify_abi:
        verify_laser_wrapper_backend()

    shape = (1, heads, p, 128)
    q = qkv.new_empty(shape)
    k = qkv.new_empty(shape)
    v = qkv.new_empty(shape, dtype=torch.float16)
    if p > valid:
        blocks = (p - valid + 31) // 32
        _zero_tail_kernel[(heads * blocks,)](q, k, v, valid, p, blocks)
    use_compact = compact and qkv.device.type == "npu"
    nprogs = 7 if qkv.device.type == "cpu" else (1536 if use_compact else 768)
    _produce_pitched_qkv_kernel[(nprogs,)](
        qkv.contiguous(),
        q_weight.contiguous(),
        k_weight.contiguous(),
        rope_table.contiguous(),
        q,
        k,
        v,
        t,
        valid,
        p,
        1.0 / 256.0,
        heads,
        float(eps),
        64,
        nprogs,
        use_compact,
    )
    return q, k, v


def finish_pitched_output(y: torch.Tensor, *, compact: bool = True) -> torch.Tensor:
    """Scale pitched LaserFA output by 256 and transpose directly to [T, H*128]."""
    if not HAS_TRITON:
        raise RuntimeError("Triton is required for pitched LaserFA")
    b, h, t, d = y.shape
    p = align_laser_pitch(t)
    if b != 1 or d != 128 or y.dtype != torch.bfloat16 or y.stride()[1:] != (p * 128, 128, 1):
        raise ValueError(f"Unexpected pitched LaserFA output layout: shape={y.shape}, stride={y.stride()}")
    dst = y.new_empty((t, h * 128))
    use_compact = compact and y.device.type == "npu"
    if y.device.type == "cpu":
        nprogs, block_t = 5, 64
    elif use_compact:
        nprogs, block_t = 4096, 128
    else:
        nprogs, block_t = 768, 64
    _consume_pitched_out_kernel[(nprogs,)](y, dst, t, p, 256.0, h, block_t, nprogs)
    return dst


def make_checked_pitched_dense(
    base_dense: Callable[[Any, torch.Tensor, torch.Tensor, int], torch.Tensor],
    laser_input_scale: float,
    *,
    enabled: bool,
    strict: bool = False,
) -> Callable[[Any, torch.Tensor, torch.Tensor, int], torch.Tensor]:
    """Run pitched LaserFA with first-hit per-shape bitwise verification.

    Stores only verified ``(T, valid)`` shape labels; never caches any request
    tensors or outputs.
    """
    checked_shapes: set[tuple[int, int]] = set()
    state = {"disabled": not enabled}

    def dense(attn: Any, qkv: torch.Tensor, rope: torch.Tensor, valid: int) -> torch.Tensor:
        t = int(qkv.shape[0])
        if state["disabled"] or not can_use_pitched_laser(t, valid):
            return base_dense(attn, qkv, rope, valid)
        if laser_input_scale != 256.0 or int(attn.head_dim) != 128:
            if strict:
                raise ValueError(f"Unexpected H3 scale/head_dim: {laser_input_scale}/{attn.head_dim}")
            state["disabled"] = True
            return base_dense(attn, qkv, rope, valid)
        try:
            q, k, v = prepare_pitched_qkv(
                qkv,
                attn.q_norm.weight,
                attn.k_norm.weight,
                rope,
                int(attn.num_heads),
                float(attn.q_norm.variance_epsilon),
                valid,
            )
            laser_cls, ops = verify_laser_wrapper_backend()
            _, raw_out = ops.laser_attention(
                q,
                k,
                v,
                None,
                None,
                None,
                LASER_SOFTMAX_SCALE,
                int(attn.num_heads),
                "BNSD",
                1.0,
                compute_laser_pre_tokens(valid),
                1,
                True,
            )
            out = finish_pitched_output(laser_cls.la_postprocess_output(raw_out, q.dtype, t, 128))
            if (t, valid) not in checked_shapes:
                ref = base_dense(attn, qkv, rope, valid)
                ok = (
                    ref.shape == out.shape
                    and ref.dtype == out.dtype
                    and bool(torch.isfinite(out).all().item())
                    and torch.equal(ref.contiguous().view(torch.int16), out.contiguous().view(torch.int16))
                )
                if not ok:
                    msg = f"Pitched LaserFA bitwise check failed for T={t}, valid={valid}"
                    if strict:
                        raise RuntimeError(msg)
                    state["disabled"] = True
                    logger.warning("%s; falling back to compact LaserFA.", msg)
                    return ref
                checked_shapes.add((t, valid))
            return out
        except Exception as exc:
            if strict:
                raise
            state["disabled"] = True
            logger.warning("Pitched LaserFA failed (%s); falling back to compact LaserFA.", exc)
            return base_dense(attn, qkv, rope, valid)

    return dense


@dataclass
class WaveTransfer:
    """Async collective wrapper retaining source storage until wait()."""

    source: torch.Tensor | None
    result: torch.Tensor | None
    work: Any

    def take(self) -> torch.Tensor:
        if self.work is not None:
            self.work.wait()
        self.source = None
        self.work = None
        result = self.result
        self.result = None
        assert result is not None
        return result


@dataclass
class WaveBoundary:
    """Cross-block pending BF16 ReduceScatter state passed solely by return value."""

    layer: int
    residual: torch.Tensor
    gate: torch.Tensor
    branch: WaveTransfer


def issue_collective(x: torch.Tensor, group: dist.ProcessGroup, *, scatter: bool = False) -> WaveTransfer:
    x_c = x.contiguous()
    out_rows = (x_c.shape[0] // 2) if scatter else (2 * x_c.shape[0])
    out = x_c.new_empty((out_rows, x_c.shape[1]))
    op = dist.reduce_scatter_tensor if scatter else dist.all_gather_into_tensor
    return WaveTransfer(x_c, out, op(out, x_c, group=group, async_op=True))


def local_first_projection(
    h: torch.Tensor,
    weight: torch.Tensor,
    group: dist.ProcessGroup,
    rank: int,
    *,
    before_mm: Any = None,
) -> torch.Tensor:
    """Compute local M-slice immediately while overlapping AllGather of peer slice."""
    rows = h.shape[0]
    exchange = issue_collective(h, group, scatter=False)
    out = h.new_empty((rows * 2, weight.shape[0]))
    for owner in (rank, 1 - rank):
        z = h if owner == rank else exchange.take().narrow(0, owner * rows, rows)
        if before_mm is not None:
            hidden, _ = before_mm.fc1(z)
            z = before_mm.act_fn(hidden)
            del hidden
        torch.mm(z, weight.t(), out=out.narrow(0, owner * rows, rows))
    return out


@lru_cache(maxsize=4)
def _tp2_hccl_comm_name(group: dist.ProcessGroup, device: torch.device) -> str:
    if dist.get_world_size(group) != 2 or dist.get_world_size() != 2 or dist.get_rank(group) != dist.get_rank():
        raise ValueError("Native QKV AGMM requires TP2 ranks 0 and 1 in rank order")
    return group._get_backend(device).get_hccl_comm_name(dist.get_rank())


def native_qkv_agmm(h: torch.Tensor, weight: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """Run Ascend native BF16 TP2 ``npu_all_gather_base_mm`` for QKV projection."""
    import torch_npu

    if (
        weight.shape != (10752, 5376)
        or h.ndim != 2
        or h.shape[1] != 5376
        or not weight.is_contiguous()
        or h.dtype != torch.bfloat16
        or weight.dtype != h.dtype
        or weight.device != h.device
    ):
        raise ValueError("Unsupported QKV AGMM shape, layout, or precision")
    comm = _tp2_hccl_comm_name(group, h.device)
    y, _ = torch_npu.npu_all_gather_base_mm(
        h.contiguous(),
        weight.t(),
        comm,
        2,
        gather_output=False,
        comm_mode="ai_cpu",
    )
    if y.shape != (2 * h.shape[0], 10752) or y.device != h.device or y.dtype != h.dtype:
        raise RuntimeError("Unexpected npu_all_gather_base_mm output")
    return y


def _row_linear_p2p_reduce_scatter(
    x: torch.Tensor,
    weight: torch.Tensor,
    group: dist.ProcessGroup,
    rank: int,
    p2p_scratch: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Overlap TP2 RowParallel GEMM with P2P exchange using reusable scratch buffers.

    Reusing a fixed 2-tensor ``(p2p_send, p2p_recv)`` pair across all 50 layers avoids
    per-layer ``batch_isend_irecv`` allocations that otherwise cause NPUCachingAllocator
    cross-stream reserved memory bloat (8,179 MiB -> 189 MiB over 300 exchanges on 910C).
    """
    n = x.shape[0] // 2
    peer = 1 - rank
    p2p_send, p2p_recv = p2p_scratch
    torch.mm(x.narrow(0, peer * n, n), weight.t(), out=p2p_send)
    reqs = dist.batch_isend_irecv(
        [
            dist.P2POp(dist.isend, p2p_send, peer, group=group),
            dist.P2POp(dist.irecv, p2p_recv, peer, group=group),
        ]
    )
    y_mine = F.linear(x.narrow(0, rank * n, n), weight)
    for req in reqs:
        req.wait()
    y_mine.add_(p2p_recv)
    return y_mine


def _mlp_double_overlap_p2p(
    h: torch.Tensor,
    mlp: Any,
    group: dist.ProcessGroup,
    rank: int,
    p2p_scratch: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """3-stage double-overlap TP2 MLP hiding both AllGather and ReduceScatter via P2P."""
    peer = 1 - rank
    p2p_send, p2p_recv = p2p_scratch
    p2p_send.copy_(h)
    reqs_in = dist.batch_isend_irecv(
        [
            dist.P2POp(dist.isend, p2p_send, peer, group=group),
            dist.P2POp(dist.irecv, p2p_recv, peer, group=group),
        ]
    )
    fc1_mine = F.linear(h, mlp.fc1.weight)
    act_mine = mlp.act_fn(fc1_mine)
    del fc1_mine
    for req in reqs_in:
        req.wait()

    fc1_peer = F.linear(p2p_recv, mlp.fc1.weight)
    act_peer = mlp.act_fn(fc1_peer)
    del fc1_peer
    torch.mm(act_peer, mlp.fc2.weight.t(), out=p2p_send)
    del act_peer

    reqs_out = dist.batch_isend_irecv(
        [
            dist.P2POp(dist.isend, p2p_send, peer, group=group),
            dist.P2POp(dist.irecv, p2p_recv, peer, group=group),
        ]
    )
    y_mine = F.linear(act_mine, mlp.fc2.weight)
    del act_mine
    for req in reqs_out:
        req.wait()
    y_mine.add_(p2p_recv)
    return y_mine


def _wave_attention_gate(blocks: Any) -> str | None:
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl

    # Wave calls Laser directly, bypassing both per-layer and per-step dispatch.
    # Resolve every block before starting any collectives; never cache across steps.
    for index, block in enumerate(blocks):
        resolve = getattr(block.attn.attention, "effective_attention", None)
        if resolve is None:
            return f"block {index} has no effective attention backend"
        impl, backend, _ = resolve()
        if backend is not FlashAttentionBackend or type(impl) is not FlashAttentionImpl:
            name = backend.get_name() if backend is not None else "custom"
            return f"block {index} requires standard FLASH_ATTN (got {name}, {type(impl).__name__})"
    return None


def is_supported_dit_block(block: Any) -> bool:
    attn, mlp = block.attn, block.mlp
    return (
        attn.num_heads == attn.num_kv_heads
        and attn.head_dim == 128
        and attn.rot_dim == 96
        and all(getattr(attn, key, None) is None for key in ("vsa_sparsity", "vdn", "to_gate_compress"))
        and all(not getattr(p, "gather_output", False) for p in (attn.qkv_proj, mlp.fc1))
        and all(p.reduce_results and p.input_is_parallel for p in (attn.out_proj, mlp.fc2))
        and all(
            p.bias is None
            and getattr(p, "quant_config", None) is None
            and p.weight.dtype == torch.bfloat16
            and not getattr(p, "_forward_hooks", {})
            and not getattr(p, "_forward_pre_hooks", {})
            for p in (attn.qkv_proj, attn.out_proj, mlp.fc1, mlp.fc2)
        )
    )


def run_tp2_wave_layer(
    block: Any,
    x: torch.Tensor | WaveBoundary,
    *,
    depth: int,
    group: dist.ProcessGroup,
    rank: int,
    op: Any,
    dense: Callable[[Any, torch.Tensor, torch.Tensor, int], torch.Tensor],
    t_emb: torch.Tensor,
    combined_indices: torch.Tensor,
    rope_table: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    packed_total: int,
    mode: str,
    strict: bool = False,
    agmm_state: dict[str, bool] | None = None,
    p2p_scratch: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | WaveBoundary:
    """Execute one TP2 Residual-SP Wave DiT block without module-level state."""
    i = int(block.layer_index)
    total = int(combined_indices.shape[0])
    valid = validate_single_request_lengths(
        packed_total=packed_total,
        max_seqlen=max_seqlen,
        cu_seqlens=cu_seqlens,
        total=total,
        num_requests=1,
        check_cu=(i == 0),
    )
    n = total // 2
    idx = combined_indices.narrow(0, rank * n, n)
    attn, mlp = block.attn, block.mlp

    sa, ca, ga, sm, cm, gm = block.adaln_proj(t_emb)
    norm1_args = (block.norm1.weight, sa, ca, idx, block.norm1.variance_epsilon)
    if i == 0:
        assert isinstance(x, torch.Tensor)
        res = x.narrow(0, rank * n, n)
        h = op.rms_norm_indexed_scale_shift(res, *norm1_args)
    else:
        assert isinstance(x, WaveBoundary)
        res, h = op.indexed_gate_rms_norm_scale_shift(x.residual, x.gate, x.branch.take(), *norm1_args)

    if mode == "fuse":
        qkv, _ = attn.qkv_proj(issue_collective(h, group, scatter=False).take())
    elif mode in ("qkv", "joint") and not (agmm_state and agmm_state.get("disabled", False)):
        try:
            qkv = native_qkv_agmm(h, attn.qkv_proj.weight, group)
        except (ValueError, AttributeError, ImportError) as exc:
            if strict:
                raise
            if agmm_state is not None:
                agmm_state["disabled"] = True
            logger.warning("Native QKV AGMM unavailable (%s); falling back to local_first.", exc)
            qkv = local_first_projection(h, attn.qkv_proj.weight, group, rank)
    else:
        qkv = local_first_projection(h, attn.qkv_proj.weight, group, rank)
    del h

    use_p2p = p2p_scratch is not None and mode != "fuse" and hasattr(dist, "batch_isend_irecv")
    context = dense(attn, qkv, rope_table, valid)
    del qkv
    if use_p2p:
        assert p2p_scratch is not None
        attn_out = _row_linear_p2p_reduce_scatter(context, attn.out_proj.weight, group, rank, p2p_scratch)
        del context
        res, h = op.indexed_gate_rms_norm_scale_shift(
            res, ga, attn_out, block.norm2.weight, sm, cm, idx, block.norm2.variance_epsilon
        )
        del attn_out
        mlp_out = _mlp_double_overlap_p2p(h, mlp, group, rank, p2p_scratch)
        del h
        down = WaveTransfer(None, mlp_out, None)
    else:
        branch = issue_collective(F.linear(context, attn.out_proj.weight), group, scatter=True)
        del context
        res, h = op.indexed_gate_rms_norm_scale_shift(
            res, ga, branch.take(), block.norm2.weight, sm, cm, idx, block.norm2.variance_epsilon
        )
        if mode == "fuse":
            hidden, _ = mlp.fc1(issue_collective(h, group, scatter=False).take())
            partial = F.linear(mlp.act_fn(hidden), mlp.fc2.weight)
            del hidden
        else:
            partial = local_first_projection(h, mlp.fc2.weight, group, rank, before_mm=mlp)
        del h
        down = issue_collective(partial, group, scatter=True)
    if i + 1 < depth:
        return WaveBoundary(i, res, gm, down)
    return issue_collective(op.indexed_gate(res, gm, down.take(), idx), group, scatter=False).take()


def run_tp2_wave_stack(
    blocks: Any,
    hidden: torch.Tensor,
    *,
    group: dist.ProcessGroup,
    op: Any,
    dense: Callable[[Any, torch.Tensor, torch.Tensor, int], torch.Tensor],
    t_emb: torch.Tensor,
    combined_indices: torch.Tensor,
    rope_table: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    packed_total: int,
    mode: str,
    strict: bool = False,
    p2p: bool = False,
) -> torch.Tensor:
    """Run an entire contiguous DiT block stack under TP2 Residual-SP Wave."""
    depth = len(blocks)
    rank = dist.get_rank(group)
    agmm_state = {"disabled": False}
    p2p_scratch: tuple[torch.Tensor, torch.Tensor] | None = None
    if p2p and mode != "fuse" and hasattr(dist, "batch_isend_irecv"):
        shard_shape = (hidden.shape[0] // 2, hidden.shape[1])
        p2p_scratch = (hidden.new_empty(shard_shape), hidden.new_empty(shard_shape))
    state: torch.Tensor | WaveBoundary = hidden
    for block in blocks:
        state = run_tp2_wave_layer(
            block,
            state,
            depth=depth,
            group=group,
            rank=rank,
            op=op,
            dense=dense,
            t_emb=t_emb,
            combined_indices=combined_indices,
            rope_table=rope_table,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            packed_total=packed_total,
            mode=mode,
            strict=strict,
            agmm_state=agmm_state,
            p2p_scratch=p2p_scratch,
        )
    assert isinstance(state, torch.Tensor)
    return state


def apply_minimax_h3_tp2_wave(model: nn.Module, od_config: OmniDiffusionConfig) -> None:
    """Validate and install opt-in TP2 Residual-SP Wave + Pitched LaserFA on MiniMax-H3."""
    additional = od_config.additional_config or {}
    mode = additional.get("npu_tp2_wave_mode", "off")
    if not isinstance(mode, str) or mode not in VALID_TP2_WAVE_MODES:
        raise ValueError(f"npu_tp2_wave_mode must be one of {VALID_TP2_WAVE_MODES}, got {mode!r}")
    strict = additional.get("npu_tp2_wave_strict", False)
    if type(strict) is not bool:
        raise ValueError("npu_tp2_wave_strict must be a bool")
    p2p = additional.get("npu_tp2_wave_p2p", False)
    if type(p2p) is not bool:
        raise ValueError("npu_tp2_wave_p2p must be a bool")
    if mode == "off":
        return

    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline

    if not isinstance(model, MiniMaxH3ImagePipeline):
        return
    transformer = getattr(model, "transformer", None)
    if transformer is None:
        return

    def _runner(
        blocks: Any,
        hidden: torch.Tensor,
        *,
        t_emb: torch.Tensor,
        combined_indices: torch.Tensor,
        rope_table: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int,
        num_requests: int,
    ) -> torch.Tensor | None:
        from vllm.distributed import get_tp_group

        from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks_mod

        tp_grp = get_tp_group()
        group = getattr(tp_grp, "device_group", None)
        total = int(combined_indices.shape[0])
        gate_reason = None
        if group is None or getattr(tp_grp, "world_size", 1) != 2:
            gate_reason = (
                f"requires TP world_size==2 with device_group (got world_size={getattr(tp_grp, 'world_size', 1)})"
            )
        elif hidden.device.type != "npu" or hidden.dtype != torch.bfloat16 or hidden.ndim != 2:
            gate_reason = (
                f"requires 2D BF16 NPU hidden "
                f"(got device={hidden.device.type}, dtype={hidden.dtype}, ndim={hidden.ndim})"
            )
        elif total < 1024 or total % 2 != 0 or hidden.shape[0] != total:
            gate_reason = f"requires even total>=1024 matching hidden rows (total={total}, rows={hidden.shape[0]})"
        elif rope_table is None or rope_table.shape != (total, 96):
            gate_reason = "requires rope_table with shape (total, 96)"
        elif num_requests != 1 or torch.is_grad_enabled():
            gate_reason = f"requires single inference request without grad (num_requests={num_requests})"
        elif os.environ.get("MINDIE_SD_FA_TYPE") != "ascend_laser_attention":
            gate_reason = "requires MINDIE_SD_FA_TYPE=ascend_laser_attention"
        elif len(blocks) == 0 or not all(
            getattr(b, "layer_index", None) == idx and is_supported_dit_block(b) for idx, b in enumerate(blocks)
        ):
            gate_reason = "unsupported DiT block configuration in stack"
        else:
            gate_reason = _wave_attention_gate(blocks)

        if gate_reason is not None:
            if strict:
                raise RuntimeError(f"npu_tp2_wave_mode={mode!r} cannot run: {gate_reason}")
            logger.debug("Bypassing npu_tp2_wave_mode=%s: %s", mode, gate_reason)
            return None
        try:
            validate_single_request_lengths(
                packed_total=packed_total,
                max_seqlen=max_seqlen,
                cu_seqlens=cu_seqlens,
                total=total,
                num_requests=num_requests,
                check_cu=True,
            )
        except ValueError:
            if strict:
                raise
            return None

        from mindiesd import attention_forward

        laser_scale = float(getattr(blocks_mod, "MINIMAX_H3_LASER_INPUT_SCALE", 256.0))

        def _compact_dense(attn: Any, qkv: torch.Tensor, rope: torch.Tensor, valid: int) -> torch.Tensor:
            q, k, v, _, _ = blocks_mod.fused_qkv_split_norm_rope(
                qkv,
                attn.q_norm.weight,
                attn.k_norm.weight,
                rope,
                attn.q_norm.variance_epsilon,
                num_heads=attn.num_heads,
                num_kv_heads=attn.num_kv_heads,
                head_dim=attn.head_dim,
            )
            inv_scale = 1.0 / laser_scale
            qb = (q.transpose(0, 1).unsqueeze(0).float() * inv_scale).to(qkv.dtype).contiguous()
            kb = (k[:valid].transpose(0, 1).unsqueeze(0).float() * inv_scale).to(qkv.dtype).contiguous()
            vb = (v[:valid].transpose(0, 1).unsqueeze(0).float() * inv_scale).to(qkv.dtype).contiguous()
            out_bnsd = attention_forward(
                qb,
                kb,
                vb,
                att_mask=None,
                opt_mode="manual",
                op_type="ascend_laser_attention",
                layout="BNSD",
                head_first=True,
                scale=(float(attn.head_dim) ** -0.5) * (laser_scale**2),
            )
            return (
                (out_bnsd.squeeze(0).transpose(0, 1).float() * laser_scale)
                .to(qkv.dtype)
                .reshape(total, -1)
                .contiguous()
            )

        dense = make_checked_pitched_dense(
            _compact_dense,
            laser_scale,
            enabled=(mode in ("pitch", "joint")),
            strict=strict,
        )
        return run_tp2_wave_stack(
            blocks,
            hidden,
            group=group,
            op=blocks_mod,
            dense=dense,
            t_emb=t_emb,
            combined_indices=combined_indices,
            rope_table=rope_table,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            packed_total=packed_total,
            mode=mode,
            strict=strict,
            p2p=p2p,
        )

    transformer._npu_tp2_wave_runner = _runner

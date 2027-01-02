# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Zero-CPU-update CANN Triton PagedAttention kernel for Ascend NPU FULL ACLGraphs.

vLLM-Ascend's default FIA attention inside FULL ACLGraphs requires 28x per-step
CPU `graph_task_update_begin/end` calls (`UpdatableGraph`) to pass host-side
`actual_seq_lengths_kv`, which costs ~4-6 ms/step on Kunpeng ARM CPUs.

This kernel reads `attn_metadata.query_start_loc_gpu`, `attn_metadata.seq_lens_gpu`,
and `attn_metadata.block_tables` directly from their persistent static NPU tensors
inside the captured ACLGraph, supporting uniform decode, prefill, and mixed batches
with zero per-step CPU graph updates (`0.009 ms` CPU launch).
"""

from __future__ import annotations

import os
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

logger = init_logger(__name__)

_PATCHED = False
_MAX_DECODE_TOKENS = 0

if HAS_TRITON:

    @triton.jit
    def _paged_attn_varlen_gqa_kernel(
        q_ptr,  # [T, H, D] bf16
        kc_ptr,  # [N_blocks, BS, KVH, D] bf16
        vc_ptr,  # [N_blocks, BS, KVH, D] bf16
        bt_ptr,  # [B_bt, max_blocks] int32
        sl_ptr,  # [B_sl] int32
        qsl_ptr,  # [B_sl + 1] int32
        out_ptr,  # [T, H, D] bf16
        scale,
        n_reqs_cap,
        stride_qt,
        stride_qh,
        stride_kn,
        stride_ks,
        stride_kh,
        stride_btb,
        stride_out_t,
        stride_oh,
        H: tl.constexpr,
        KVH: tl.constexpr,
        D: tl.constexpr,
        BS: tl.constexpr,
        BLK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t = pid // H
        h = pid % H
        kvh = h // (H // KVH)
        d = tl.arange(0, D)

        req_b = -1
        q_end = 0
        if t < n_reqs_cap:
            qs_fast = tl.load(qsl_ptr + t)
            qe_fast = tl.load(qsl_ptr + t + 1)
            if qs_fast == t and qe_fast == t + 1:
                req_b = t
                q_end = qe_fast

        if req_b < 0:
            for b in range(0, n_reqs_cap):
                qs = tl.load(qsl_ptr + b)
                qe = tl.load(qsl_ptr + b + 1)
                if t >= qs and t < qe:
                    req_b = b
                    q_end = qe

        if req_b < 0:
            tl.store(out_ptr + t * stride_out_t + h * stride_oh + d, tl.zeros([D], dtype=tl.bfloat16))
            return

        seq_len = tl.load(sl_ptr + req_b)
        kv_len = seq_len - (q_end - 1 - t)
        if kv_len <= 0:
            tl.store(out_ptr + t * stride_out_t + h * stride_oh + d, tl.zeros([D], dtype=tl.bfloat16))
            return

        q = tl.load(q_ptr + t * stride_qt + h * stride_qh + d).to(tl.float32) * scale

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros([D], dtype=tl.float32)

        num_blocks = (kv_len + BS - 1) // BS
        for blk_idx in range(0, num_blocks):
            phys = tl.load(bt_ptr + req_b * stride_btb + blk_idx).to(tl.int64)
            base_pos = blk_idx * BS
            for sub in range(0, BS, BLK):
                offs = sub + tl.arange(0, BLK)
                pos = base_pos + offs
                mask = pos < kv_len
                k_ptrs = kc_ptr + phys * stride_kn + offs[:, None] * stride_ks + kvh * stride_kh + d[None, :]
                v_ptrs = vc_ptr + phys * stride_kn + offs[:, None] * stride_ks + kvh * stride_kh + d[None, :]
                k = tl.load(k_ptrs, mask=mask[:, None], other=0.0).to(tl.float32)
                v = tl.load(v_ptrs, mask=mask[:, None], other=0.0).to(tl.float32)
                qk = tl.sum(k * q[None, :], axis=1)
                qk = tl.where(mask, qk, -float("inf"))
                m_new = tl.maximum(m_i, tl.max(qk, axis=0))
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(qk - m_new)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                m_i = m_new

        out = (acc / tl.maximum(l_i, 1e-6)).to(tl.bfloat16)
        tl.store(out_ptr + t * stride_out_t + h * stride_oh + d, out)

    @triton.jit
    def _paged_attn_varlen_gqa2_kernel(
        q_ptr,  # [T, H, D] bf16 (H == 2 * KVH)
        kc_ptr,  # [N_blocks, BS, KVH, D] bf16
        vc_ptr,  # [N_blocks, BS, KVH, D] bf16
        bt_ptr,  # [B_bt, max_blocks] int32
        sl_ptr,  # [B_sl] int32
        qsl_ptr,  # [B_sl + 1] int32
        out_ptr,  # [T, H, D] bf16
        scale,
        n_reqs_cap,
        stride_qt,
        stride_qh,
        stride_kn,
        stride_ks,
        stride_kh,
        stride_btb,
        stride_out_t,
        stride_oh,
        KVH: tl.constexpr,
        D: tl.constexpr,
        BS: tl.constexpr,
        BLK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t = pid // KVH
        kvh = pid % KVH
        h0 = kvh * 2
        h1 = h0 + 1
        d = tl.arange(0, D)

        req_b = -1
        q_end = 0
        if t < n_reqs_cap:
            qs_fast = tl.load(qsl_ptr + t)
            qe_fast = tl.load(qsl_ptr + t + 1)
            if qs_fast == t and qe_fast == t + 1:
                req_b = t
                q_end = qe_fast

        if req_b < 0:
            for b in range(0, n_reqs_cap):
                qs = tl.load(qsl_ptr + b)
                qe = tl.load(qsl_ptr + b + 1)
                if t >= qs and t < qe:
                    req_b = b
                    q_end = qe

        if req_b < 0:
            z = tl.zeros([D], dtype=tl.bfloat16)
            tl.store(out_ptr + t * stride_out_t + h0 * stride_oh + d, z)
            tl.store(out_ptr + t * stride_out_t + h1 * stride_oh + d, z)
            return

        seq_len = tl.load(sl_ptr + req_b)
        kv_len = seq_len - (q_end - 1 - t)
        if kv_len <= 0:
            z = tl.zeros([D], dtype=tl.bfloat16)
            tl.store(out_ptr + t * stride_out_t + h0 * stride_oh + d, z)
            tl.store(out_ptr + t * stride_out_t + h1 * stride_oh + d, z)
            return

        q0 = tl.load(q_ptr + t * stride_qt + h0 * stride_qh + d).to(tl.float32) * scale
        q1 = tl.load(q_ptr + t * stride_qt + h1 * stride_qh + d).to(tl.float32) * scale

        m0 = -float("inf")
        l0 = 0.0
        acc0 = tl.zeros([D], dtype=tl.float32)
        m1 = -float("inf")
        l1 = 0.0
        acc1 = tl.zeros([D], dtype=tl.float32)

        num_blocks = (kv_len + BS - 1) // BS
        for blk_idx in range(0, num_blocks):
            phys = tl.load(bt_ptr + req_b * stride_btb + blk_idx).to(tl.int64)
            base_pos = blk_idx * BS
            for sub in range(0, BS, BLK):
                offs = sub + tl.arange(0, BLK)
                pos = base_pos + offs
                mask = pos < kv_len
                k_ptrs = kc_ptr + phys * stride_kn + offs[:, None] * stride_ks + kvh * stride_kh + d[None, :]
                v_ptrs = vc_ptr + phys * stride_kn + offs[:, None] * stride_ks + kvh * stride_kh + d[None, :]
                k = tl.load(k_ptrs, mask=mask[:, None], other=0.0).to(tl.float32)
                v = tl.load(v_ptrs, mask=mask[:, None], other=0.0).to(tl.float32)

                qk0 = tl.where(mask, tl.sum(k * q0[None, :], axis=1), -float("inf"))
                m0_new = tl.maximum(m0, tl.max(qk0, axis=0))
                a0 = tl.exp(m0 - m0_new)
                p0 = tl.exp(qk0 - m0_new)
                l0 = l0 * a0 + tl.sum(p0, axis=0)
                acc0 = acc0 * a0 + tl.sum(p0[:, None] * v, axis=0)
                m0 = m0_new

                qk1 = tl.where(mask, tl.sum(k * q1[None, :], axis=1), -float("inf"))
                m1_new = tl.maximum(m1, tl.max(qk1, axis=0))
                a1 = tl.exp(m1 - m1_new)
                p1 = tl.exp(qk1 - m1_new)
                l1 = l1 * a1 + tl.sum(p1, axis=0)
                acc1 = acc1 * a1 + tl.sum(p1[:, None] * v, axis=0)
                m1 = m1_new

        tl.store(out_ptr + t * stride_out_t + h0 * stride_oh + d, (acc0 / tl.maximum(l0, 1e-6)).to(tl.bfloat16))
        tl.store(out_ptr + t * stride_out_t + h1 * stride_oh + d, (acc1 / tl.maximum(l1, 1e-6)).to(tl.bfloat16))

    @triton.jit
    def _mtp_post_embed_kernel(
        codes_in_ptr,  # [B, Q] int64
        codes_out_ptr,  # [B, Q] int64
        emb_ptr,  # [Q-1, V, H] bf16
        last_hid_ptr,  # [B, H] bf16
        text_step_ptr,  # [B, H] bf16
        out_emb_ptr,  # [B, H] bf16
        vocab_size,
        V_emb,
        H: tl.constexpr,
        BH: tl.constexpr,
        Q: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        hb = tl.program_id(1).to(tl.int64)
        h = hb * BH + tl.arange(0, BH)
        hm = h < H

        c0 = tl.load(codes_in_ptr + b * Q)
        is_invalid = (c0 < 0) | (c0 >= vocab_size)

        if hb == 0:
            q_idx = tl.arange(0, Q)
            c_all = tl.load(codes_in_ptr + b * Q + q_idx)
            c_clean = tl.where(is_invalid, tl.zeros([Q], dtype=tl.int64), c_all)
            tl.store(codes_out_ptr + b * Q + q_idx, c_clean)

        acc = tl.load(last_hid_ptr + b * H + h, mask=hm, other=0.0).to(tl.float32) + tl.load(
            text_step_ptr + b * H + h, mask=hm, other=0.0
        ).to(tl.float32)
        for s in tl.static_range(0, Q - 1):
            cs = tl.load(codes_in_ptr + b * Q + (s + 1))
            code = tl.where(is_invalid, 0, cs)
            e = tl.load(emb_ptr + (s * V_emb + code) * H + h, mask=hm, other=0.0).to(tl.float32)
            acc += e
        tl.store(out_emb_ptr + b * H + h, acc.to(tl.bfloat16), mask=hm)


def fused_mtp_post_embed(
    audio_codes: torch.Tensor,
    stacked_codec_embed: torch.Tensor,
    last_id_hidden: torch.Tensor,
    text_step: torch.Tensor,
    vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused invalid-code masking + 15-codebook embedding sum + text_step add (1 Triton launch)."""
    bsz, q = int(audio_codes.shape[0]), int(audio_codes.shape[1])
    v_emb, hidden = int(stacked_codec_embed.shape[1]), int(stacked_codec_embed.shape[2])
    codes_in = audio_codes.contiguous()
    if codes_in.dtype != torch.long:
        codes_in = codes_in.to(torch.long)
    codes_out = torch.empty_like(codes_in)
    out_emb = torch.empty((bsz, hidden), dtype=last_id_hidden.dtype, device=last_id_hidden.device)
    bh = 512
    grid = (bsz, (hidden + bh - 1) // bh)
    _mtp_post_embed_kernel[grid](
        codes_in,
        codes_out,
        stacked_codec_embed,
        last_id_hidden.reshape(bsz, hidden).contiguous(),
        text_step.reshape(bsz, hidden).contiguous(),
        out_emb,
        int(vocab_size),
        v_emb,
        H=hidden,
        BH=bh,
        Q=q,
    )
    return out_emb, codes_out


def triton_paged_attention_varlen(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens_gpu: torch.Tensor,
    query_start_loc_gpu: torch.Tensor,
    output: torch.Tensor,
    scale: float,
    num_heads: int,
    num_kv_heads: int,
) -> None:
    """Launch zero-CPU-update CANN Triton PagedAttention inside an ACLGraph."""
    num_tokens = int(query.shape[0])
    head_dim = int(query.shape[-1])
    block_size = int(key_cache.shape[1])
    n_reqs_cap = min(int(seq_lens_gpu.shape[0]), int(query_start_loc_gpu.shape[0]) - 1, int(block_tables.shape[0]))
    if block_size % 32 != 0:
        raise ValueError(f"block_size must be divisible by 32, got {block_size}")
    if num_heads == 2 * num_kv_heads and block_size >= 64 and block_size % 64 == 0:
        _paged_attn_varlen_gqa2_kernel[(num_tokens * num_kv_heads,)](
            query,
            key_cache,
            value_cache,
            block_tables,
            seq_lens_gpu,
            query_start_loc_gpu,
            output,
            float(scale),
            n_reqs_cap,
            query.stride(0),
            query.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            block_tables.stride(0),
            output.stride(0),
            output.stride(1),
            KVH=num_kv_heads,
            D=head_dim,
            BS=block_size,
            BLK=64,
        )
        return
    _paged_attn_varlen_gqa_kernel[(num_tokens * num_heads,)](
        query,
        key_cache,
        value_cache,
        block_tables,
        seq_lens_gpu,
        query_start_loc_gpu,
        output,
        float(scale),
        n_reqs_cap,
        query.stride(0),
        query.stride(1),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        block_tables.stride(0),
        output.stride(0),
        output.stride(1),
        H=num_heads,
        KVH=num_kv_heads,
        D=head_dim,
        BS=block_size,
        BLK=32,
    )


def install_npu_triton_decode_attention_patch(max_decode_tokens: int = 64) -> bool:
    """Patch vllm_ascend's AscendAttentionBackendImpl.full_graph_fia for FULL ACLGraphs."""
    global _PATCHED, _MAX_DECODE_TOKENS
    _MAX_DECODE_TOKENS = max(_MAX_DECODE_TOKENS, int(max_decode_tokens))
    if _PATCHED or not HAS_TRITON:
        return _PATCHED
    if os.environ.get("VLLM_OMNI_NPU_TRITON_DECODE_ATTN", "1") == "0":
        return False
    try:
        from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl
    except ImportError:
        return False

    orig_full_graph_fia = AscendAttentionBackendImpl.full_graph_fia

    def _patched_full_graph_fia(
        self: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: Any,
        output: torch.Tensor,
        layer: Any = None,
    ):
        seq_lengths_q = getattr(attn_metadata, "actual_seq_lengths_q", None)
        num_tokens = int(seq_lengths_q[-1]) if seq_lengths_q else 0
        seq_lens_gpu = getattr(attn_metadata, "seq_lens_gpu", None)
        query_start_loc_gpu = getattr(attn_metadata, "query_start_loc_gpu", None)
        block_tables = getattr(attn_metadata, "block_tables", None)
        if (
            0 < num_tokens <= min(_MAX_DECODE_TOKENS, query.shape[0], output.shape[0])
            and query.ndim == 3
            and query.dtype == torch.bfloat16
            and attn_metadata.causal
            and self.sliding_window is None
            and not getattr(self, "enable_c8_quant", False)
            and self.key_cache is not None
            and self.value_cache is not None
            and self.key_cache.ndim == 4
            and self.key_cache.shape[1] % 32 == 0
            and self.key_cache.dtype == torch.bfloat16
            and self.head_size == 128
            and self.num_heads % self.num_kv_heads == 0
            and seq_lens_gpu is not None
            and query_start_loc_gpu is not None
            and block_tables is not None
            and seq_lens_gpu.device.type == "npu"
            and query_start_loc_gpu.device.type == "npu"
            and block_tables.device.type == "npu"
        ):
            triton_paged_attention_varlen(
                query[:num_tokens],
                self.key_cache,
                self.value_cache,
                block_tables,
                seq_lens_gpu,
                query_start_loc_gpu,
                output[:num_tokens],
                float(self.scale),
                int(self.num_heads),
                int(self.num_kv_heads),
            )
            return output, num_tokens
        return orig_full_graph_fia(self, query, key, value, attn_metadata, output, layer)

    AscendAttentionBackendImpl.full_graph_fia = _patched_full_graph_fia
    _PATCHED = True
    logger.info(
        "Installed zero-CPU-update CANN Triton PagedAttention patch for FULL ACLGraphs (max_decode_tokens=%d)",
        _MAX_DECODE_TOKENS,
    )
    return True

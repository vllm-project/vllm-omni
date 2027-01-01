# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803

from __future__ import annotations

import torch
from vllm.utils.mem_utils import get_max_shared_memory_bytes

try:
    import triton
    import triton.language as tl
except Exception as exc:  # pragma: no cover - depends on optional Triton install
    triton = None
    tl = None
    _LOAD_ERROR: Exception | None = exc
else:
    _LOAD_ERROR = None

_BLOCK_SIZE = 16
_HEAD_DIM = 128
_BLOCK_N = 128
_SMEM_64KB_LIMIT = 65536


def _long_decode_launch_config(device: torch.device) -> tuple[int, int]:
    gpu_index = 0 if device.index is None else int(device.index)
    if get_max_shared_memory_bytes(gpu_index) <= _SMEM_64KB_LIMIT:
        return 64, 2
    return _BLOCK_N, 3


def is_available() -> bool:
    return _LOAD_ERROR is None and triton is not None and tl is not None


def load_error() -> Exception | None:
    return _LOAD_ERROR


if is_available():

    @triton.jit
    def _kv_cache_offsets(
        physical_block,
        block_offset,
        kv_head,
        offs_d,
        STRIDE_BLOCK: tl.constexpr,
        STRIDE_TOKEN: tl.constexpr,
        STRIDE_HEAD: tl.constexpr,
        STRIDE_DIM: tl.constexpr,
    ):
        # Packed caches can exceed the signed int32 range in element offsets.
        return (
            physical_block[:, None].to(tl.int64) * STRIDE_BLOCK
            + block_offset[:, None].to(tl.int64) * STRIDE_TOKEN
            + kv_head.to(tl.int64) * STRIDE_HEAD
            + offs_d[None, :].to(tl.int64) * STRIDE_DIM
        )

    @triton.jit(do_not_specialize=["MAX_BLOCKS_PER_SEQ"])
    def _small_decode_kernel(
        Q,
        K,
        V,
        BLOCK_TABLE,
        SEQ_LENS,
        OUT,
        MAX_BLOCKS_PER_SEQ,
        SCALE: tl.constexpr,
        NUM_Q_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        KV_GROUP: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        K_STRIDE_BLOCK: tl.constexpr,
        K_STRIDE_TOKEN: tl.constexpr,
        K_STRIDE_HEAD: tl.constexpr,
        K_STRIDE_DIM: tl.constexpr,
        V_STRIDE_BLOCK: tl.constexpr,
        V_STRIDE_TOKEN: tl.constexpr,
        V_STRIDE_HEAD: tl.constexpr,
        V_STRIDE_DIM: tl.constexpr,
        GUARD_MAX_SEQ_LEN: tl.constexpr,
    ):
        batch_id = tl.program_id(0)
        kv_head = tl.program_id(1)

        offs_h = tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, BLOCK_D)
        offs_n = tl.arange(0, BLOCK_N)
        q_heads = kv_head * KV_GROUP + offs_h
        mask_h = offs_h < KV_GROUP

        q_offsets = batch_id * NUM_Q_HEADS * BLOCK_D + q_heads[:, None] * BLOCK_D + offs_d[None, :]
        q = tl.load(Q + q_offsets, mask=mask_h[:, None], other=0.0)

        seq_len = tl.load(SEQ_LENS + batch_id)
        if GUARD_MAX_SEQ_LEN and seq_len > GUARD_MAX_SEQ_LEN:
            return

        m_i = tl.full((BLOCK_H,), -float("inf"), tl.float32)
        l_i = tl.zeros((BLOCK_H,), tl.float32)
        acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

        start_n = 0
        while start_n < seq_len:
            cur_n = start_n + offs_n
            mask_n = cur_n < seq_len
            logical_block = cur_n // 16
            block_offset = cur_n - logical_block * 16
            physical_block = tl.load(
                BLOCK_TABLE + batch_id * MAX_BLOCKS_PER_SEQ + logical_block,
                mask=mask_n,
                other=0,
            )

            k_offsets = _kv_cache_offsets(
                physical_block,
                block_offset,
                kv_head,
                offs_d,
                K_STRIDE_BLOCK,
                K_STRIDE_TOKEN,
                K_STRIDE_HEAD,
                K_STRIDE_DIM,
            )
            k = tl.load(K + k_offsets, mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * SCALE
            qk = tl.where(mask_h[:, None] & mask_n[None, :], qk, -float("inf"))

            v_offsets = _kv_cache_offsets(
                physical_block,
                block_offset,
                kv_head,
                offs_d,
                V_STRIDE_BLOCK,
                V_STRIDE_TOKEN,
                V_STRIDE_HEAD,
                V_STRIDE_DIM,
            )
            v = tl.load(V + v_offsets, mask=mask_n[:, None], other=0.0)
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_new[:, None])
            alpha = tl.exp(m_i - m_new)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new
            start_n += BLOCK_N

        denom = tl.where(l_i > 0.0, l_i, 1.0)
        result = tl.where(l_i[:, None] > 0.0, acc / denom[:, None], 0.0)
        out_offsets = batch_id * NUM_Q_HEADS * BLOCK_D + q_heads[:, None] * BLOCK_D + offs_d[None, :]
        tl.store(OUT + out_offsets, result, mask=mask_h[:, None])

    @triton.jit(do_not_specialize=["MAX_BLOCKS_PER_SEQ", "BATCH_SIZE"])
    def _split_partial_decode_kernel(
        Q,
        K,
        V,
        BLOCK_TABLE,
        SEQ_LENS,
        PARTIAL_M,
        PARTIAL_L,
        PARTIAL_ACC,
        MAX_BLOCKS_PER_SEQ,
        BATCH_SIZE,
        SCALE: tl.constexpr,
        NUM_Q_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        KV_GROUP: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
        K_STRIDE_BLOCK: tl.constexpr,
        K_STRIDE_TOKEN: tl.constexpr,
        K_STRIDE_HEAD: tl.constexpr,
        K_STRIDE_DIM: tl.constexpr,
        V_STRIDE_BLOCK: tl.constexpr,
        V_STRIDE_TOKEN: tl.constexpr,
        V_STRIDE_HEAD: tl.constexpr,
        V_STRIDE_DIM: tl.constexpr,
        SPLIT_TOKENS: tl.constexpr,
        MIN_SEQ_LEN: tl.constexpr,
    ):
        batch_id = tl.program_id(0)
        kv_head = tl.program_id(1)
        split_id = tl.program_id(2)

        offs_h = tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, BLOCK_D)
        offs_n = tl.arange(0, BLOCK_N)
        q_heads = kv_head * KV_GROUP + offs_h
        mask_h = offs_h < KV_GROUP

        partial_head_offsets = (split_id * BATCH_SIZE + batch_id) * NUM_Q_HEADS + q_heads
        partial_acc_offsets = partial_head_offsets[:, None] * BLOCK_D + offs_d[None, :]

        seq_len = tl.load(SEQ_LENS + batch_id)
        if MIN_SEQ_LEN and seq_len < MIN_SEQ_LEN:
            return

        m_i = tl.full((BLOCK_H,), -float("inf"), tl.float32)
        l_i = tl.zeros((BLOCK_H,), tl.float32)
        acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)

        split_begin = split_id * SPLIT_TOKENS
        if split_begin >= seq_len:
            tl.store(PARTIAL_M + partial_head_offsets, m_i, mask=mask_h)
            tl.store(PARTIAL_L + partial_head_offsets, l_i, mask=mask_h)
            tl.store(PARTIAL_ACC + partial_acc_offsets, acc, mask=mask_h[:, None])
            return

        q_offsets = batch_id * NUM_Q_HEADS * BLOCK_D + q_heads[:, None] * BLOCK_D + offs_d[None, :]
        q = tl.load(Q + q_offsets, mask=mask_h[:, None], other=0.0)

        for split_offset in tl.range(0, SPLIT_TOKENS, BLOCK_N):
            cur_n = split_begin + split_offset + offs_n
            mask_n = cur_n < seq_len
            logical_block = cur_n // 16
            block_offset = cur_n - logical_block * 16
            physical_block = tl.load(
                BLOCK_TABLE + batch_id * MAX_BLOCKS_PER_SEQ + logical_block,
                mask=mask_n,
                other=0,
            )

            k_offsets = _kv_cache_offsets(
                physical_block,
                block_offset,
                kv_head,
                offs_d,
                K_STRIDE_BLOCK,
                K_STRIDE_TOKEN,
                K_STRIDE_HEAD,
                K_STRIDE_DIM,
            )
            k = tl.load(K + k_offsets, mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * SCALE
            qk = tl.where(mask_h[:, None] & mask_n[None, :], qk, -float("inf"))

            v_offsets = _kv_cache_offsets(
                physical_block,
                block_offset,
                kv_head,
                offs_d,
                V_STRIDE_BLOCK,
                V_STRIDE_TOKEN,
                V_STRIDE_HEAD,
                V_STRIDE_DIM,
            )
            v = tl.load(V + v_offsets, mask=mask_n[:, None], other=0.0)
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_new[:, None])
            alpha = tl.exp(m_i - m_new)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        tl.store(PARTIAL_M + partial_head_offsets, m_i, mask=mask_h)
        tl.store(PARTIAL_L + partial_head_offsets, l_i, mask=mask_h)
        tl.store(PARTIAL_ACC + partial_acc_offsets, acc, mask=mask_h[:, None])

    @triton.jit(do_not_specialize=["BATCH_SIZE", "NUM_SPLITS"])
    def _split_combine_decode_kernel(
        SEQ_LENS,
        PARTIAL_M,
        PARTIAL_L,
        PARTIAL_ACC,
        OUT,
        BATCH_SIZE,
        NUM_SPLITS,
        NUM_Q_HEADS: tl.constexpr,
        NUM_KV_HEADS: tl.constexpr,
        KV_GROUP: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
        MIN_SEQ_LEN: tl.constexpr,
    ):
        batch_id = tl.program_id(0)
        kv_head = tl.program_id(1)

        seq_len = tl.load(SEQ_LENS + batch_id)
        if MIN_SEQ_LEN and seq_len < MIN_SEQ_LEN:
            return

        offs_h = tl.arange(0, BLOCK_H)
        offs_d = tl.arange(0, BLOCK_D)
        q_heads = kv_head * KV_GROUP + offs_h
        mask_h = offs_h < KV_GROUP

        global_m = tl.full((BLOCK_H,), -float("inf"), tl.float32)
        for split_id in tl.range(0, NUM_SPLITS):
            partial_head_offsets = (split_id * BATCH_SIZE + batch_id) * NUM_Q_HEADS + q_heads
            split_m = tl.load(PARTIAL_M + partial_head_offsets, mask=mask_h, other=-float("inf"))
            global_m = tl.maximum(global_m, split_m)

        global_l = tl.zeros((BLOCK_H,), tl.float32)
        acc = tl.zeros((BLOCK_H, BLOCK_D), tl.float32)
        for split_id in tl.range(0, NUM_SPLITS):
            partial_head_offsets = (split_id * BATCH_SIZE + batch_id) * NUM_Q_HEADS + q_heads
            split_m = tl.load(PARTIAL_M + partial_head_offsets, mask=mask_h, other=-float("inf"))
            split_l = tl.load(PARTIAL_L + partial_head_offsets, mask=mask_h, other=0.0)
            weight = tl.exp(split_m - global_m)
            partial_acc_offsets = partial_head_offsets[:, None] * BLOCK_D + offs_d[None, :]
            split_acc = tl.load(PARTIAL_ACC + partial_acc_offsets, mask=mask_h[:, None], other=0.0)
            global_l += split_l * weight
            acc += split_acc * weight[:, None]

        denom = tl.where(global_l > 0.0, global_l, 1.0)
        result = tl.where(global_l[:, None] > 0.0, acc / denom[:, None], 0.0)
        out_offsets = batch_id * NUM_Q_HEADS * BLOCK_D + q_heads[:, None] * BLOCK_D + offs_d[None, :]
        tl.store(OUT + out_offsets, result, mask=mask_h[:, None])


def fish_decode_kvcache_attn_triton(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    max_seq_len: int,
    small_path_max_seq_len: int,
    long_split_tokens: int,
    partial_m: torch.Tensor,
    partial_l: torch.Tensor,
    partial_acc: torch.Tensor,
) -> torch.Tensor:
    if not is_available():
        raise RuntimeError(f"Fish Triton attention is unavailable: {_LOAD_ERROR!r}")
    batch_size, num_q_heads, head_dim = query.shape
    block_size = key_cache.shape[1]
    num_kv_heads = key_cache.shape[2]
    if head_dim != _HEAD_DIM or block_size != _BLOCK_SIZE:
        raise RuntimeError("Fish Triton attention only supports head_dim=128 and block_size=16")
    if num_q_heads % num_kv_heads != 0:
        raise RuntimeError("num_q_heads must be divisible by num_kv_heads")

    kv_group = num_q_heads // num_kv_heads
    block_h = triton.next_power_of_2(kv_group)
    max_blocks_per_seq = block_table.shape[1]
    k_stride_block, k_stride_token, k_stride_head, k_stride_dim = key_cache.stride()
    v_stride_block, v_stride_token, v_stride_head, v_stride_dim = value_cache.stride()

    if max_seq_len <= small_path_max_seq_len:
        _small_decode_kernel[(batch_size, num_kv_heads)](
            query,
            key_cache,
            value_cache,
            block_table,
            seq_lens,
            out,
            max_blocks_per_seq,
            SCALE=float(scale),
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            KV_GROUP=kv_group,
            BLOCK_H=block_h,
            BLOCK_D=head_dim,
            BLOCK_N=_BLOCK_N,
            K_STRIDE_BLOCK=k_stride_block,
            K_STRIDE_TOKEN=k_stride_token,
            K_STRIDE_HEAD=k_stride_head,
            K_STRIDE_DIM=k_stride_dim,
            V_STRIDE_BLOCK=v_stride_block,
            V_STRIDE_TOKEN=v_stride_token,
            V_STRIDE_HEAD=v_stride_head,
            V_STRIDE_DIM=v_stride_dim,
            GUARD_MAX_SEQ_LEN=0,
            num_warps=4,
            num_stages=3,
        )
        return out

    long_block_n, long_stages = _long_decode_launch_config(query.device)
    _small_decode_kernel[(batch_size, num_kv_heads)](
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        out,
        max_blocks_per_seq,
        SCALE=float(scale),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        KV_GROUP=kv_group,
        BLOCK_H=block_h,
        BLOCK_D=head_dim,
        BLOCK_N=_BLOCK_N,
        K_STRIDE_BLOCK=k_stride_block,
        K_STRIDE_TOKEN=k_stride_token,
        K_STRIDE_HEAD=k_stride_head,
        K_STRIDE_DIM=k_stride_dim,
        V_STRIDE_BLOCK=v_stride_block,
        V_STRIDE_TOKEN=v_stride_token,
        V_STRIDE_HEAD=v_stride_head,
        V_STRIDE_DIM=v_stride_dim,
        GUARD_MAX_SEQ_LEN=small_path_max_seq_len,
        num_warps=4,
        num_stages=3,
    )
    num_splits = triton.cdiv(int(max_seq_len), long_split_tokens)
    expected_partial_acc_shape = (num_splits, batch_size, num_q_heads, head_dim)
    if tuple(partial_acc.shape) != expected_partial_acc_shape:
        raise RuntimeError(
            "Fish Triton long attention workspace shape mismatch: "
            f"expected partial_acc={expected_partial_acc_shape}, got {tuple(partial_acc.shape)}"
        )
    _split_partial_decode_kernel[(batch_size, num_kv_heads, num_splits)](
        query,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        partial_m,
        partial_l,
        partial_acc,
        max_blocks_per_seq,
        batch_size,
        SCALE=float(scale),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        KV_GROUP=kv_group,
        BLOCK_H=block_h,
        BLOCK_D=head_dim,
        BLOCK_N=long_block_n,
        K_STRIDE_BLOCK=k_stride_block,
        K_STRIDE_TOKEN=k_stride_token,
        K_STRIDE_HEAD=k_stride_head,
        K_STRIDE_DIM=k_stride_dim,
        V_STRIDE_BLOCK=v_stride_block,
        V_STRIDE_TOKEN=v_stride_token,
        V_STRIDE_HEAD=v_stride_head,
        V_STRIDE_DIM=v_stride_dim,
        SPLIT_TOKENS=long_split_tokens,
        MIN_SEQ_LEN=small_path_max_seq_len + 1,
        num_warps=4,
        num_stages=long_stages,
    )
    _split_combine_decode_kernel[(batch_size, num_kv_heads)](
        seq_lens,
        partial_m,
        partial_l,
        partial_acc,
        out,
        batch_size,
        num_splits,
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        KV_GROUP=kv_group,
        BLOCK_H=block_h,
        BLOCK_D=head_dim,
        MIN_SEQ_LEN=small_path_max_seq_len + 1,
        num_warps=4,
        num_stages=3,
    )
    return out

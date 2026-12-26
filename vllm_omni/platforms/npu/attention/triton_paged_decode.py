# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Zero-CPU-update paged-decode attention kernel for Ascend 910B (Triton-Ascend).

For long-context decoders where fixed-capacity ``pse_shift`` graphs decline,
``npu_fused_infer_attention_score`` takes ``actual_seq_lengths_kv`` as a host
list, forcing vllm-ascend to re-issue ``graph_task_update_begin/_end`` for every
attention layer on every decode step. These generic GQA paged-decode kernels
read ``seq_lens`` and ``block_tables`` directly from persistent NPU buffers so
``FULL_DECODE_ONLY`` ACLGraphs capture with zero updatable tasks and replay
without CPU update stalls or ``ExternalEvent`` waits.

When ``splits`` > 1 (default 4), a Split-KV GQA ``tl.dot`` kernel reuses each
KV head across its query group on the AI Cube and writes contiguous
``[tokens, splits, q_heads]`` LSE metadata (avoiding the strided-1D-LSE
slowdown on Triton-Ascend), with a single-block early-out fast path that skips
partial buffers and combine work when ``seq_len <= block_size``.
"""

# ruff: noqa: N803

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from typing import Any

import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.utils import is_950

from vllm_omni.platforms.npu._310p import is_310p

logger = init_logger(__name__)

_DEFAULT_SPLITS = 4
_LOG2E = 1.4426950408889634
_logged_enabled = False
_scratch_cache: dict[tuple[int, int, int, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
_retired_scratch: list[tuple[torch.Tensor, torch.Tensor]] = []


def is_enabled() -> bool:
    """Whether generic Triton paged-decode is enabled on this platform."""
    return not is_310p() and not is_950()


def install_if_applicable(vllm_config: Any) -> bool:
    """Install the omni attention backend for long-context Ascend 910B AR workers."""
    if not is_enabled():
        return False
    from vllm_omni.platforms.npu.attention import static_shape_decode

    model_len = int(getattr(getattr(vllm_config, "model_config", None), "max_model_len", 0) or 0)
    block_size = int(getattr(getattr(vllm_config, "cache_config", None), "block_size", 0) or 0)
    if model_len <= 0 or block_size <= 0 or static_shape_decode.capacity_for(model_len, block_size) != 0:
        return False
    static_shape_decode.install_into_ascend_backend()
    return True


@cache
def _triton_runtime_ready() -> bool:
    return hasattr(triton, "jit") and hasattr(tl, "load")


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _q_pad_for(group_size: int) -> int:
    return max(16, 1 << (group_size - 1).bit_length())


def _uniform_single_token_count(actual_seq_lengths_q: Sequence[int] | None) -> int:
    """Return batch size if cumulative query lengths are [1, 2, ..., N], else 0."""
    if not actual_seq_lengths_q:
        return 0
    num_tokens = len(actual_seq_lengths_q)
    if int(actual_seq_lengths_q[-1]) != num_tokens:
        return 0
    for idx, val in enumerate(actual_seq_lengths_q):
        if int(val) != idx + 1:
            return 0
    return num_tokens


def _get_scratch(
    device: torch.device,
    num_tokens: int,
    num_q_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    splits: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    dev_idx = device.index if device.index is not None else torch.npu.current_device()
    scratch = _scratch_cache.get((dev_idx, num_q_heads, head_dim, dtype))
    if scratch is not None and scratch[0].shape[0] >= num_tokens and scratch[0].shape[1] >= splits:
        return scratch
    return None


def prewarm_scratch(
    max_num_tokens: int,
    num_q_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    splits: int = _DEFAULT_SPLITS,
) -> None:
    """Preallocate persistent Split-KV scratch buffers outside graph capture."""
    if not is_enabled() or splits <= 1:
        return
    if max_num_tokens <= 0 or num_q_heads <= 0 or head_dim <= 0:
        return
    if dtype not in (torch.float16, torch.bfloat16):
        return
    dev_idx = device.index if device.index is not None else torch.npu.current_device()
    key = (dev_idx, num_q_heads, head_dim, dtype)
    existing = _scratch_cache.get(key)
    if existing is not None and existing[0].shape[0] >= max_num_tokens and existing[0].shape[1] >= splits:
        return
    if existing is not None:
        _retired_scratch.append(existing)
    po = torch.empty((max_num_tokens, splits, num_q_heads, head_dim), dtype=dtype, device=device)
    pl = torch.empty((max_num_tokens, splits, num_q_heads), dtype=torch.float32, device=device)
    _scratch_cache[key] = (po, pl)


@triton.jit
def _paged_decode_attn_vec_kernel(
    Q,
    K_cache,
    V_cache,
    Block_table,
    Seq_lens,
    Out,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_bt0,
    stride_ot,
    stride_oh,
    sm_scale,
    max_num_blocks,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    t_idx = tl.program_id(0)
    qh = tl.program_id(1)
    kv_h = qh // GROUP_SIZE
    offs_d = tl.arange(0, HEAD_DIM)
    seq_len = tl.load(Seq_lens + t_idx).to(tl.int32)
    if seq_len <= 0:
        zeros = tl.zeros([HEAD_DIM], dtype=Out.dtype.element_ty)
        tl.store(Out + t_idx * stride_ot + qh * stride_oh + offs_d, zeros)
        return

    num_blocks = tl.minimum((seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE, max_num_blocks)
    offs_c = tl.arange(0, CHUNK)
    q = tl.load(Q + t_idx * stride_qt + qh * stride_qh + offs_d).to(tl.float32) * sm_scale

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for blk in range(0, num_blocks):
        phys_blk = tl.load(Block_table + t_idx * stride_bt0 + blk).to(tl.int64)
        blk_start = blk * BLOCK_SIZE
        k_base = K_cache + phys_blk * stride_kb + kv_h * stride_kh
        v_base = V_cache + phys_blk * stride_vb + kv_h * stride_vh
        for s_off in range(0, BLOCK_SIZE, CHUNK):
            pos = blk_start + s_off + offs_c
            valid = pos < seq_len
            k = tl.load(
                k_base + (s_off + offs_c)[:, None] * stride_ks + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            qk = tl.sum(k * q[None, :], axis=1)
            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.max(qk, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            v = tl.load(
                v_base + (s_off + offs_c)[:, None] * stride_vs + offs_d[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(v * p[:, None], axis=0)
            m_i = m_new

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = acc / l_safe
    tl.store(Out + t_idx * stride_ot + qh * stride_oh + offs_d, out.to(Out.dtype.element_ty))


@triton.jit
def _paged_decode_gqa_splitk_kernel(
    Q,
    K_cache,
    V_cache,
    Block_table,
    Seq_lens,
    Partial_out,
    Partial_lse,
    Out,
    stride_qt,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_bt0,
    stride_pt,
    stride_ps,
    stride_ph,
    stride_lt,
    stride_ls,
    stride_ot,
    stride_oh,
    sm_scale_log2,
    max_num_blocks,
    NUM_KV_HEADS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    Q_PAD: tl.constexpr,
    CHUNK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    tk = tl.program_id(0)
    sp = tl.program_id(1)
    kv_h = tk % NUM_KV_HEADS
    t_idx = tk // NUM_KV_HEADS
    offs_d = tl.arange(0, HEAD_DIM)
    offs_g = tl.arange(0, Q_PAD)
    q_mask = offs_g < GROUP_SIZE
    qh = kv_h * GROUP_SIZE + offs_g
    seq_len = tl.load(Seq_lens + t_idx).to(tl.int32)
    num_blocks = tl.minimum((seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE, max_num_blocks)
    blocks_per_split = (num_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    b_start = sp * blocks_per_split
    b_end = tl.minimum(b_start + blocks_per_split, num_blocks)

    offs_c = tl.arange(0, CHUNK)
    q_in = tl.load(Q + t_idx * stride_qt + qh[:, None] * stride_qh + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    q_scaled = (q_in.to(tl.float32) * sm_scale_log2).to(q_in.dtype)
    m_i = tl.full([Q_PAD], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([Q_PAD], dtype=tl.float32)
    acc = tl.zeros([Q_PAD, HEAD_DIM], dtype=tl.float32)

    for blk in range(b_start, b_end):
        phys_blk = tl.load(Block_table + t_idx * stride_bt0 + blk).to(tl.int64)
        blk_start = blk * BLOCK_SIZE
        k_base = K_cache + phys_blk * stride_kb + kv_h * stride_kh
        v_base = V_cache + phys_blk * stride_vb + kv_h * stride_vh
        for s_off in range(0, BLOCK_SIZE, CHUNK):
            pos = blk_start + s_off + offs_c
            valid = pos < seq_len
            k = tl.load(
                k_base + (s_off + offs_c)[:, None] * stride_ks + offs_d[None, :], mask=valid[:, None], other=0.0
            )
            qk = tl.dot(q_scaled, tl.trans(k))
            qk = tl.where(valid[None, :], qk, -float("inf"))
            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            v = tl.load(
                v_base + (s_off + offs_c)[:, None] * stride_vs + offs_d[None, :], mask=valid[:, None], other=0.0
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = (acc / l_safe[:, None]).to(Partial_out.dtype.element_ty)
    if num_blocks <= 1:
        if sp == 0:
            tl.store(Out + t_idx * stride_ot + qh[:, None] * stride_oh + offs_d[None, :], out, mask=q_mask[:, None])
        return

    tl.store(
        Partial_out + t_idx * stride_pt + sp * stride_ps + qh[:, None] * stride_ph + offs_d[None, :],
        out,
        mask=q_mask[:, None],
    )
    lse = tl.where(l_i > 0.0, m_i + tl.log(l_safe) * 1.4426950408889634, -float("inf"))
    tl.store(Partial_lse + t_idx * stride_lt + sp * stride_ls + qh, lse, mask=q_mask)


@triton.jit
def _paged_decode_splitk_combine_kernel(
    Partial_out,
    Partial_lse,
    Seq_lens,
    Out,
    stride_pt,
    stride_ps,
    stride_ph,
    stride_lt,
    stride_ls,
    stride_ot,
    stride_oh,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    t_idx = tl.program_id(0)
    qh = tl.program_id(1)
    seq_len = tl.load(Seq_lens + t_idx).to(tl.int32)
    if seq_len <= BLOCK_SIZE:
        return
    offs_d = tl.arange(0, HEAD_DIM)
    offs_s = tl.arange(0, NUM_SPLITS)
    lse = tl.load(Partial_lse + t_idx * stride_lt + offs_s * stride_ls + qh)
    m = tl.max(lse, axis=0)
    w = tl.where(lse > -float("inf"), tl.math.exp2(lse - m), 0.0)
    w_sum = tl.sum(w, axis=0)
    w_norm = tl.where(w_sum > 0.0, w / tl.where(w_sum > 0.0, w_sum, 1.0), 0.0)
    po = tl.load(Partial_out + t_idx * stride_pt + offs_s[:, None] * stride_ps + qh * stride_ph + offs_d[None, :]).to(
        tl.float32
    )
    out = tl.sum(po * w_norm[:, None], axis=0)
    tl.store(Out + t_idx * stride_ot + qh * stride_oh + offs_d, out.to(Out.dtype.element_ty))


def launch_paged_decode(
    q: torch.Tensor,
    k_cache_4d: torch.Tensor,
    v_cache_4d: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    scale: float,
    *,
    block_size: int,
    chunk: int | None = None,
    splits: int | None = None,
) -> torch.Tensor:
    """Launch static-address paged-decode attention into ``out``."""
    num_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = int(k_cache_4d.shape[2])
    group_size = num_q_heads // num_kv_heads
    chunk_size = min(block_size, 128) if chunk is None else chunk
    ns = _DEFAULT_SPLITS if splits is None else splits
    scratch = (
        _get_scratch(q.device, num_tokens, num_q_heads, head_dim, q.dtype, ns) if ns > 1 and group_size <= 32 else None
    )
    if scratch is not None:
        po, pl = scratch
        q_pad = _q_pad_for(group_size)
        _paged_decode_gqa_splitk_kernel[(num_tokens * num_kv_heads, ns)](
            q,
            k_cache_4d,
            v_cache_4d,
            block_table,
            seq_lens,
            po,
            pl,
            out,
            q.stride(0),
            q.stride(1),
            k_cache_4d.stride(0),
            k_cache_4d.stride(1),
            k_cache_4d.stride(2),
            v_cache_4d.stride(0),
            v_cache_4d.stride(1),
            v_cache_4d.stride(2),
            block_table.stride(0),
            po.stride(0),
            po.stride(1),
            po.stride(2),
            pl.stride(0),
            pl.stride(1),
            out.stride(0),
            out.stride(1),
            float(scale) * _LOG2E,
            int(block_table.shape[1]),
            NUM_KV_HEADS=num_kv_heads,
            BLOCK_SIZE=block_size,
            HEAD_DIM=head_dim,
            GROUP_SIZE=group_size,
            Q_PAD=q_pad,
            CHUNK=chunk_size,
            NUM_SPLITS=ns,
        )
        _paged_decode_splitk_combine_kernel[(num_tokens, num_q_heads)](
            po,
            pl,
            seq_lens,
            out,
            po.stride(0),
            po.stride(1),
            po.stride(2),
            pl.stride(0),
            pl.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_SIZE=block_size,
            HEAD_DIM=head_dim,
            NUM_SPLITS=ns,
        )
        return out

    _paged_decode_attn_vec_kernel[(num_tokens, num_q_heads)](
        q,
        k_cache_4d,
        v_cache_4d,
        block_table,
        seq_lens,
        out,
        q.stride(0),
        q.stride(1),
        k_cache_4d.stride(0),
        k_cache_4d.stride(1),
        k_cache_4d.stride(2),
        v_cache_4d.stride(0),
        v_cache_4d.stride(1),
        v_cache_4d.stride(2),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        float(scale),
        int(block_table.shape[1]),
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        GROUP_SIZE=group_size,
        CHUNK=chunk_size,
    )
    return out


def maybe_full_graph_decode(
    impl: Any,
    query: torch.Tensor,
    attn_metadata: Any,
    output: torch.Tensor,
) -> tuple[torch.Tensor, int] | None:
    """Run zero-CPU-update Triton paged-decode when all invariants hold.

    Returns ``(output, num_tokens)`` on match or ``None`` to fall back to the
    stock updatable FIA graph capture path.
    """
    global _logged_enabled
    if not is_enabled() or not _triton_runtime_ready():
        return None
    if getattr(impl, "use_bnsd_kv_cache", False):
        return None
    if impl.sinks is not None or impl.sliding_window is not None:
        return None
    if getattr(impl, "enable_c8_quant", False) or getattr(impl, "enable_hamming_sparse", False):
        return None
    if _EXTRA_CTX.is_draft_model:
        return None
    if attn_metadata.attn_state != AscendAttentionState.DecodeOnly or not attn_metadata.causal:
        return None
    if not getattr(attn_metadata, "fia_inputs_persistent", False):
        return None

    block_table = attn_metadata.block_tables
    seq_lens = getattr(attn_metadata, "seq_lens_gpu", None)
    if block_table is None or seq_lens is None:
        return None
    if block_table.ndim != 2 or seq_lens.ndim != 1:
        return None
    if block_table.dtype not in (torch.int32, torch.int64) or seq_lens.dtype not in (torch.int32, torch.int64):
        return None
    if block_table.stride(-1) != 1 or seq_lens.stride(0) != 1:
        return None

    num_tokens = _uniform_single_token_count(getattr(attn_metadata, "actual_seq_lengths_q", None))
    if num_tokens <= 0:
        return None
    if block_table.shape[0] < num_tokens or seq_lens.shape[0] < num_tokens:
        return None

    key_cache = impl.key_cache
    value_cache = impl.value_cache
    if key_cache is None or value_cache is None:
        return None
    if key_cache.ndim != 4 or value_cache.shape != key_cache.shape:
        return None
    if query.ndim != 3 or output.ndim != 3:
        return None
    if query.shape[0] < num_tokens or output.shape[0] < num_tokens:
        return None
    if query.dtype not in (torch.float16, torch.bfloat16):
        return None
    if key_cache.dtype != query.dtype or value_cache.dtype != query.dtype or output.dtype != query.dtype:
        return None
    if (
        not getattr(query, "is_npu", False)
        or key_cache.device != query.device
        or value_cache.device != query.device
        or output.device != query.device
        or block_table.device != query.device
        or seq_lens.device != query.device
    ):
        return None
    if query.stride(-1) != 1 or output.stride(-1) != 1 or key_cache.stride(-1) != 1 or value_cache.stride(-1) != 1:
        return None

    num_q_heads = int(query.shape[1])
    head_dim = int(query.shape[2])
    block_size = int(key_cache.shape[1])
    num_kv_heads = int(key_cache.shape[2])
    if num_q_heads != impl.num_heads or num_kv_heads != impl.num_kv_heads or head_dim != impl.head_size:
        return None
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return None
    if block_size < 16 or head_dim < 16 or not _is_power_of_two(block_size) or not _is_power_of_two(head_dim):
        return None

    launch_paged_decode(
        query[:num_tokens],
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        output[:num_tokens],
        float(impl.scale),
        block_size=block_size,
    )
    if not _logged_enabled:
        scratch = (
            _get_scratch(query.device, num_tokens, num_q_heads, head_dim, query.dtype, _DEFAULT_SPLITS)
            if (num_q_heads // num_kv_heads) <= 32
            else None
        )
        mode = f"gqa-splitk(ns={_DEFAULT_SPLITS})" if scratch is not None else "vec"
        logger.info(
            "Using zero-CPU-update Triton paged-decode attention "
            "(mode=%s, nt=%d, q=%s, kv=%s, bt=%s/%s, seq_lens=%s/%s)",
            mode,
            num_tokens,
            tuple(query[:num_tokens].shape),
            tuple(key_cache.shape),
            tuple(block_table.shape),
            block_table.dtype,
            tuple(seq_lens.shape),
            seq_lens.dtype,
        )
        _logged_enabled = True
    return output, num_tokens

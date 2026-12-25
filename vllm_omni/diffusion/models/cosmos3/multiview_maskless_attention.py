# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Maskless Cosmos3 multiview attention: unmasked varlen passes merged by log-sum-exp.

Planning is host-side (:mod:`.multiview_maskless_plan`).  This module owns the
pass kernels, the FP32 merge and the custom op that keeps both opaque to
Dynamo so the GEN layers compile around a single call.

Pass-kernel contract (``PASS_KERNELS``): packed ``[total, H, D]`` queries and
``[total, H_kv, D]`` keys/values with ``H_kv | H``, int32 cumulative sequence
offsets, no causal masking, no dropout, no zero-length segment; returns the
attention output in the query dtype and the per-row log-sum-exp as natural-log
FP32 ``[total_q, H]``.  Only vLLM's bundled FlashAttention is registered for
production; a pure-torch kernel serves CPU tests.
"""

import logging
import math
import os
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache
from typing import Any

import torch
import torch.nn.functional as F

from .multiview_flex_attention import MultiviewAttentionContext, MultiviewLayout, npu_available
from .multiview_maskless_plan import (
    META_GEN_TOKENS,
    META_IDENTITY_K,
    META_IDENTITY_Q,
    META_KEYS_FROM_UND,
    META_MAX_SEQLEN_K,
    META_MAX_SEQLEN_Q,
    TENSORS_PER_PASS,
    MultiviewMasklessPlan,
    build_multiview_maskless_plan,
)

logger = logging.getLogger(__name__)

#: Rows merged per step: bounds the FP32 temporaries to a few hundred MiB.
MERGE_CHUNK_SIZE = 8192
_INT32_LIMIT = 2**31

PassKernel = Callable[..., tuple[torch.Tensor, torch.Tensor]]
PASS_KERNELS: dict[str, Callable[[], PassKernel]] = {}


def register_pass_kernel(name: str, factory: Callable[[], PassKernel]) -> None:
    PASS_KERNELS[name] = factory


@cache
def get_pass_kernel(name: str) -> PassKernel:
    factory = PASS_KERNELS.get(name)
    if factory is None:
        raise ValueError(f"Unknown Cosmos3 maskless pass kernel {name!r}; expected one of {sorted(PASS_KERNELS)}.")
    return factory()


def validate_indexing(lengths: list[int], heads: int, head_dim: int) -> None:
    """Check before allocating indices or converting cumulative offsets to int32."""
    if heads <= 0 or head_dim <= 0 or any(length < 0 for length in lengths):
        raise ValueError("Maskless attention requires nonnegative lengths and positive head geometry.")
    if sum(lengths) >= _INT32_LIMIT or any(length * heads * head_dim >= _INT32_LIMIT for length in lengths):
        raise ValueError(
            "Maskless attention exceeds int32 indexing (length × local heads × head_dim or cumulative offsets). "
            "Reduce frames/resolution/views or increase supported TP/Ulysses head partitioning."
        )


def normalize_varlen_lse(lse: torch.Tensor, tokens: int, query_heads: int) -> torch.Tensor:
    """vLLM FA2/FA3/FA4 varlen return LSE as ``[heads, total_q]``; merge wants ``[total_q, heads]`` FP32."""
    if lse.ndim != 2 or lse.shape != (query_heads, tokens):
        raise ValueError(f"Expected FlashAttention LSE [heads,tokens]={query_heads, tokens}, got {tuple(lse.shape)}.")
    return lse.transpose(0, 1).float().contiguous()


def _make_vllm_flash_attn_kernel(fa_version: int, num_splits: int = 0) -> PassKernel:
    def kernel(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        softmax_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm_omni.diffusion.attention.backends.utils.fa import vllm_flash_attn_varlen_with_lse

        out, lse = vllm_flash_attn_varlen_with_lse(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=False,
            fa_version=fa_version,
            num_splits=num_splits,
        )
        return out, normalize_varlen_lse(lse, q.shape[0], q.shape[1])

    return kernel


def torch_reference_pass_kernel(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The pass-kernel contract as per-segment dense softmax, for any device and dtype."""
    compute_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(q.shape[-1])
    ratio = q.shape[1] // k.shape[1]
    out = torch.empty_like(q)
    lse = torch.empty(q.shape[0], q.shape[1], dtype=torch.float32, device=q.device)
    bounds = zip(
        cu_seqlens_q[:-1].tolist(), cu_seqlens_q[1:].tolist(), cu_seqlens_k[:-1].tolist(), cu_seqlens_k[1:].tolist()
    )
    for qa, qb, ka, kb in bounds:
        keys = k[ka:kb].to(compute_dtype).repeat_interleave(ratio, 1)
        values = v[ka:kb].to(compute_dtype).repeat_interleave(ratio, 1)
        scores = torch.einsum("qhd,khd->hqk", q[qa:qb].to(compute_dtype), keys) * scale
        out[qa:qb] = torch.einsum("hqk,khd->qhd", scores.softmax(-1), values).to(q.dtype)
        lse[qa:qb] = scores.logsumexp(-1).transpose(0, 1).float()
    return out, lse


@cache
def _laser_segment_enabled() -> bool:
    """Whether the LASER (mindiesd ``la``) kernel serves eligible self-attention segments."""
    return os.environ.get("COSMOS3_FA_LASER", "1") != "0"


def _laser_segment_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    heads: int,
    scale: float,
    align: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """LASER segment attention with its softmax LSE (natural log).

    ~1.6x faster than npu_fusion_attention on the self-attention shapes this pass
    produces.  The vendor kernel must be the patched build that publishes
    ``softmaxLogMaxSumOut`` (see laser_lse_kernel.patch).  Requires |q| == |k|,
    length >= 4000, head_dim <= 128, bf16 q/k with fp16 v, and sequences padded
    to a multiple of ``align``; the padding is trimmed from both outputs.
    """
    import mindiesd  # noqa: F401  (registers torch.ops.mindiesd and the custom opp path)
    from mindiesd.layers import _custom_ops as mindie_ops

    length = queries.shape[0]
    pad = (-length) % align
    padded = length + pad

    def _bnsd(tensor: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
        view = tensor.transpose(0, 1).unsqueeze(0)
        if dtype is not None:
            view = view.to(dtype)
        if not pad:
            return view.contiguous()
        buf = torch.zeros(1, view.shape[1], padded, view.shape[3], dtype=view.dtype, device=view.device)
        buf[:, :, :length] = view
        return buf

    lse_out, attn_out = mindie_ops.laser_attention(
        _bnsd(queries),
        _bnsd(keys),
        _bnsd(values, torch.float16),
        None,
        None,
        None,
        scale,
        heads,
        "BNSD",
        1.0,
        pad,
        1,
        True,
    )
    return attn_out[0, :, :length].transpose(0, 1), lse_out[0, :, :length].float().transpose(0, 1)


@cache
def _nfa_batch_enabled() -> bool:
    """Batch same-geometry NPU pass segments into one BSND npu_fusion_attention call."""
    return os.environ.get("COSMOS3_NFA_BATCH", "1") != "0"


@cache
def _nfa_fia_enabled() -> bool:
    """Use the inference-specialized fused attention for passes without laser segments.

    ``npu_fused_infer_attention_score`` (TND, with softmax_lse_flag) measures
    ~1.43x faster than batched ``npu_fusion_attention`` on non-laser pass
    geometry: LSE matches the reference (bias ~0) and output stays within bf16
    tolerance (~5e-4 max). On 7-view 480p/61f/12-step 2-card SP=2 this reduces
    E2E from 238.7 s to 223.6 s (-6.3%, 17.25 -> 15.58 s/it steady), with
    unchanged rowStruct quality. Passes carrying laser-eligible segments keep
    the LASER/BSND path because LASER is faster on the big square windows.
    Set COSMOS3_NFA_FIA=0 to restore the batched BSND path.
    """
    return os.environ.get("COSMOS3_NFA_FIA", "1") != "0"


def _make_npu_pass_kernel() -> PassKernel:
    """Ascend pass kernel: one BSND ``npu_fusion_attention`` call per varlen segment.

    The op returns per-row softmax statistics as ``softmax_max`` / ``softmax_sum``
    with the trailing stat axis replicated, so slot 0 reconstructs the natural-log
    LSE the FP32 merge consumes: ``lse = max + log(sum)``.

    One call per segment is deliberate: with a single packed TND varlen call the
    returned statistics are not row-accurate on CANN 9.3 (LSE off by 0.1-2.5 in
    log space, which corrupts ``sigmoid(lse - acc_lse)`` merge weights), while the
    per-segment BSND statistics match a float32 logsumexp reference.

    NPU batch optimization: segments sharing identical (seqlen_q, seqlen_k) are
    stacked along the batch axis and served by ONE BSND call, collapsing the
    per-segment FA launches and per-segment LSE assembly (transpose/float/log).
    Attention is independent per batch row, so results are mathematically
    identical to per-segment calls.
    """
    import torch_npu

    def kernel(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        softmax_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"Cosmos3 maskless on NPU requires fp16 or bf16 passes, got {q.dtype}.")
        tokens, heads, head_dim = q.shape
        scale = softmax_scale if softmax_scale is not None else head_dim**-0.5
        cq_list = _cached_tolist(cu_seqlens_q)
        ck_list = _cached_tolist(cu_seqlens_k)
        bounds = list(zip(cq_list[:-1], cq_list[1:], ck_list[:-1], ck_list[1:]))
        has_laser = (
            _laser_segment_enabled()
            and head_dim <= 128
            and any(
                (qb - qa) == (kb - ka) and (qb - qa) >= 4000
                for qa, qb, ka, kb in bounds
            )
        )
        if _nfa_fia_enabled() and not has_laser:
            # Inference-specialized fused attention, one packed TND call: rows are
            # already in pass order so out/lse land in place; LSE matches the
            # BSND path and output stays within bf16 rounding tolerance.
            fia_out, fia_lse = torch_npu.npu_fused_infer_attention_score(
                q,
                k,
                v,
                num_heads=heads,
                num_key_value_heads=k.shape[1],
                scale=scale,
                input_layout="TND",
                actual_seq_lengths=cq_list,
                actual_seq_lengths_kv=ck_list,
                softmax_lse_flag=True,
            )
            return fia_out, fia_lse.squeeze(-1)
        out = torch.empty_like(q)
        lse = torch.empty(tokens, heads, dtype=torch.float32, device=q.device)
        laser_eligible = _laser_segment_enabled() and head_dim <= 128
        batching = _nfa_batch_enabled()
        groups: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
        for q_start, q_stop, k_start, k_stop in bounds:
            seg_q = q_stop - q_start
            seg_k = k_stop - k_start
            if laser_eligible and seg_q == seg_k and seg_q >= 4000:
                seg_out, seg_lse = _laser_segment_attention(
                    q[q_start:q_stop], k[k_start:k_stop], v[k_start:k_stop], heads, scale
                )
                out[q_start:q_stop] = seg_out
                lse[q_start:q_stop] = seg_lse
                continue
            if batching:
                groups.setdefault((seg_q, seg_k), []).append((q_start, q_stop, k_start, k_stop))
                continue
            queries = q[q_start:q_stop].unsqueeze(0)
            keys = k[k_start:k_stop].unsqueeze(0)
            values = v[k_start:k_stop].unsqueeze(0)
            result = torch_npu.npu_fusion_attention(
                queries,
                keys,
                values,
                head_num=heads,
                input_layout="BSND",
                atten_mask=None,
                scale=scale,
                keep_prob=1.0,
                sparse_mode=0,
            )
            out[q_start:q_stop] = result[0][0]
            lse[q_start:q_stop] = result[1][0, :, :, 0].float().transpose(0, 1) + torch.log(
                result[2][0, :, :, 0].float()
            ).transpose(0, 1)
        for (seg_q, seg_k), segs in groups.items():
            n = len(segs)
            if n == 1:
                q_start, q_stop, k_start, k_stop = segs[0]
                result = torch_npu.npu_fusion_attention(
                    q[q_start:q_stop].unsqueeze(0),
                    k[k_start:k_stop].unsqueeze(0),
                    v[k_start:k_stop].unsqueeze(0),
                    head_num=heads,
                    input_layout="BSND",
                    atten_mask=None,
                    scale=scale,
                    keep_prob=1.0,
                    sparse_mode=0,
                )
                out[q_start:q_stop] = result[0][0]
                lse[q_start:q_stop] = result[1][0, :, :, 0].float().transpose(0, 1) + torch.log(
                    result[2][0, :, :, 0].float()
                ).transpose(0, 1)
                continue
            kv_heads = k.shape[1]
            queries = torch.cat([q[a:b] for a, b, _, _ in segs], dim=0).view(n, seg_q, heads, head_dim)
            keys = torch.cat([k[c:d] for _, _, c, d in segs], dim=0).view(n, seg_k, kv_heads, head_dim)
            values = torch.cat([v[c:d] for _, _, c, d in segs], dim=0).view(n, seg_k, kv_heads, head_dim)
            result = torch_npu.npu_fusion_attention(
                queries,
                keys,
                values,
                head_num=heads,
                input_layout="BSND",
                atten_mask=None,
                scale=scale,
                keep_prob=1.0,
                sparse_mode=0,
            )
            lse_max = result[1][:, :, :, 0].float().transpose(1, 2)
            lse_sum = result[2][:, :, :, 0].float().transpose(1, 2)
            lse_all = lse_max + torch.log(lse_sum)
            out_all = result[0]
            for i, (q_start, q_stop, _, _) in enumerate(segs):
                out[q_start:q_stop] = out_all[i]
                lse[q_start:q_stop] = lse_all[i]
        return out, lse

    return kernel


for _version in (2, 3, 4):
    register_pass_kernel(f"fa{_version}", lambda version=_version: _make_vllm_flash_attn_kernel(version))
register_pass_kernel("torch", lambda: torch_reference_pass_kernel)
register_pass_kernel("fa3_single_split", lambda: _make_vllm_flash_attn_kernel(3, num_splits=1))
register_pass_kernel("npu", lambda: _make_npu_pass_kernel())


@cache
def resolve_maskless_kernel() -> str:
    """Pin the worker's vLLM-bundled FlashAttention once and log the choice."""
    if npu_available():
        logger.info(
            "Cosmos3 maskless: device=NPU kernel=npu_fusion_attention merge=streaming-fp32 PyTorch=%s",
            torch.__version__,
        )
        return "npu"
    from vllm_omni.diffusion.attention.backends.utils.fa import resolve_vllm_flash_attn_version

    fa_version = resolve_vllm_flash_attn_version()
    logger.info(
        "Cosmos3 maskless: GPU=%s FA=%s merge=streaming-fp32 PyTorch=%s CUDA=%s",
        torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
        fa_version,
        torch.__version__,
        torch.version.cuda,
    )
    return f"fa{fa_version}"


def merge_step(
    acc: torch.Tensor, acc_lse: torch.Tensor, out: torch.Tensor, lse: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold one branch into the FP32 accumulator.

    This is the sequential sigmoid/logsigmoid recurrence of NATTEN 0.21.6's
    ``merge_attentions``: ``acc`` becomes the softmax-weighted average over
    branches seen so far and ``acc_lse`` their ``logaddexp``.  LSE is natural
    log; both accumulators stay FP32 until the final cast.
    """
    weight = torch.sigmoid(lse.float() - acc_lse).unsqueeze(-1)
    acc = acc - weight * (acc - out.float())
    acc_lse = acc_lse - F.logsigmoid(acc_lse - lse.float())
    return acc, acc_lse


def _merge_attention_outputs(outputs: list[torch.Tensor], lse_tensors: list[torch.Tensor]) -> torch.Tensor:
    """All-branches reference merge with ``[..., tokens, heads]`` FP32 LSE (tests and oracles)."""
    if not outputs or len(outputs) != len(lse_tensors):
        raise ValueError("Maskless merge requires matching nonempty output and LSE lists.")
    acc, acc_lse = outputs[0].float(), lse_tensors[0].float()
    for out, lse in zip(outputs[1:], lse_tensors[1:], strict=True):
        acc, acc_lse = merge_step(acc, acc_lse, out, lse)
    return acc.to(outputs[0].dtype)


_compiled_merge_step: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None


def _merge_step_for(device: torch.device) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
    # Elementwise over chunk rows: one dynamic-shape graph serves every chunk
    # length and every geometry.  CPU (tests) runs eager.
    if device.type != "cuda":
        return merge_step
    global _compiled_merge_step
    if _compiled_merge_step is None:
        _compiled_merge_step = torch.compile(merge_step, fullgraph=True, dynamic=True)
    return _compiled_merge_step


_NPU_ROW_MAP_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = {}
_NPU_ROW_MAP_CACHE_MAX = 16

_NPU_TOLIST_CACHE: dict[int, tuple[torch.Tensor, list]] = {}
_NPU_TOLIST_CACHE_MAX = 128


def _cached_tolist(t: torch.Tensor) -> list:
    """Plan tensors are stable within a request; cache their host copies.

    ``tensor.tolist()`` forces a device-to-host sync on the dispatch stream.
    Plan meta/cu_seqlens tensors never change after the plan is built, so one
    sync per unique tensor replaces thousands of per-pass syncs per step.
    """
    key = id(t)
    hit = _NPU_TOLIST_CACHE.get(key)
    if hit is not None and hit[0] is t:
        return hit[1]
    values = t.tolist()
    if len(_NPU_TOLIST_CACHE) >= _NPU_TOLIST_CACHE_MAX:
        _NPU_TOLIST_CACHE.clear()
    _NPU_TOLIST_CACHE[key] = (t, values)
    return values


@cache
def _merge_fast_enabled() -> bool:
    """Whether NPU merges reorder into GEN order and use two fused kernels."""
    return os.environ.get("COSMOS3_MERGE_FAST", "1") != "0"


def _npu_row_perm(q_index: torch.Tensor, planned_tokens: int) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Inverse permutation of a pass's ``q_index``, cached per plan tensor.

    Returns ``(inv, mask)`` where ``inv[gen_row]`` is the pass position of that row
    (0 for rows the pass does not cover) and ``mask`` marks covered rows (``None``
    when the pass covers every row).  Reordering a pass's output into GEN order is
    then one bf16 ``index_select`` (a fast gather) instead of an fp32 chunked
    ``index_copy_`` scatter, and every later merge touches contiguous rows.
    """
    key = id(q_index)
    hit = _NPU_ROW_MAP_CACHE.get(key)
    if hit is not None and hit[0] is q_index:
        return hit[1], hit[2]
    rows = q_index.numel()
    if rows == planned_tokens:
        inv = torch.empty(planned_tokens, dtype=torch.int64, device=q_index.device)
        inv[q_index] = torch.arange(rows, dtype=torch.int64, device=q_index.device)
        mask = None
    else:
        inv = torch.zeros(planned_tokens, dtype=torch.int64, device=q_index.device)
        mask = torch.zeros(planned_tokens, dtype=torch.bool, device=q_index.device)
        mask[q_index] = True
        inv[q_index] = torch.arange(rows, dtype=torch.int64, device=q_index.device)
    if len(_NPU_ROW_MAP_CACHE) >= _NPU_ROW_MAP_CACHE_MAX:
        _NPU_ROW_MAP_CACHE.clear()
    _NPU_ROW_MAP_CACHE[key] = (q_index, inv, mask)
    return inv, mask


def _merge_fused_inplace(
    acc: torch.Tensor, acc_lse: torch.Tensor, out: torch.Tensor, lse: torch.Tensor
) -> None:
    """In-place NATTEN merge with two fused kernels instead of ~8 elementwise passes.

    ``acc <- lerp(acc, out, sigmoid(lse - acc_lse))`` and
    ``acc_lse <- logaddexp(acc_lse, lse)`` is algebraically identical to
    :func:`merge_step` (``acc_lse - logsigmoid(acc_lse - lse)``).  Rows with
    ``lse == -inf`` (not covered by this pass) keep their accumulator.
    """
    weight = torch.sigmoid(lse - acc_lse).unsqueeze(-1)
    acc.copy_(torch.lerp(acc.float(), out.float(), weight))
    acc_lse.copy_(torch.logaddexp(acc_lse, lse))


def _npu_merge_pass(
    acc: torch.Tensor,
    acc_lse: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    q_index: torch.Tensor,
    identity_q: bool,
    first_pass: bool,
) -> bool:
    """GEN-order merge for NPU; returns False to fall back to the generic loop.

    Every pass output is reordered into GEN row order once, so the merge below
    is contiguous and the final assembly is a plain copy (no second scatter).
    """
    if acc.device.type != "npu" or not _merge_fast_enabled():
        return False
    if acc.dtype != torch.float32:
        # num_passes <= 2 keeps a bf16 accumulator: the fp32 temporaries this path
        # needs cost more than the scatter it replaces, so keep the generic merge.
        return False
    rows = acc.shape[0]
    if identity_q:
        if first_pass:
            # Chunked so the bf16 -> fp32 cast never materializes a full-tensor
            # temporary (2.1 GiB at 278460 x 16 x 128, which OOMed in practice).
            for start in range(0, rows, MERGE_CHUNK_SIZE):
                chunk = slice(start, start + MERGE_CHUNK_SIZE)
                acc[chunk].copy_(out[chunk])
            acc_lse.copy_(lse)
        else:
            for start in range(0, rows, MERGE_CHUNK_SIZE):
                chunk = slice(start, start + MERGE_CHUNK_SIZE)
                _merge_fused_inplace(acc[chunk], acc_lse[chunk], out[chunk], lse[chunk])
        return True
    inv, covered = _npu_row_perm(q_index, rows)
    if first_pass and covered is not None:
        # A partial seed must leave non-covered rows untouched: keep the scatter.
        return False
    out_gen = out.index_select(0, inv)
    lse_gen = lse.index_select(0, inv)
    if covered is not None:
        lse_gen = lse_gen.masked_fill(~covered.unsqueeze(1), float("-inf"))
    if first_pass:
        # Chunked cast for the same reason as the identity branch above.
        for start in range(0, rows, MERGE_CHUNK_SIZE):
            chunk = slice(start, start + MERGE_CHUNK_SIZE)
            acc[chunk].copy_(out_gen[chunk])
        acc_lse.copy_(lse_gen)
    else:
        for start in range(0, rows, MERGE_CHUNK_SIZE):
            chunk = slice(start, start + MERGE_CHUNK_SIZE)
            _merge_fused_inplace(acc[chunk], acc_lse[chunk], out_gen[chunk], lse_gen[chunk])
    del out_gen, lse_gen
    return True


def _merge_pass(
    acc: torch.Tensor,
    acc_lse: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    q_index: torch.Tensor,
    identity_q: bool,
    first_pass: bool,
    result: torch.Tensor | None = None,
) -> None:
    """Fuse one pass's FP32 recurrence and indexed writes, in plan order."""
    if first_pass:
        merged, merged_lse = out.float(), lse.float()
    elif identity_q:
        merged, merged_lse = merge_step(acc, acc_lse, out, lse)
    else:
        merged, merged_lse = merge_step(acc.index_select(0, q_index), acc_lse.index_select(0, q_index), out, lse)
    if identity_q:
        acc.copy_(merged)
        acc_lse.copy_(merged_lse)
    else:
        acc.index_copy_(0, q_index, merged)
        acc_lse.index_copy_(0, q_index, merged_lse)
    if result is not None:
        # Partial final passes must preserve rows last touched by earlier passes.
        result.copy_(acc)


_compiled_merge_pass = torch.compile(_merge_pass, fullgraph=True, dynamic=True)


def _maskless_attention_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_und: torch.Tensor,
    v_und: torch.Tensor,
    plan: list[torch.Tensor],
    num_passes: int,
    kernel_name: str,
) -> torch.Tensor:
    if q.ndim != 4 or q.shape[0] != 1:
        raise ValueError("Maskless multiview attention requires B == 1.")
    if num_passes <= 0 or len(plan) != num_passes * TENSORS_PER_PASS:
        raise ValueError(f"Maskless plan carries {len(plan)} tensors for {num_passes} passes.")
    first_meta = plan[TENSORS_PER_PASS - 1]
    planned_tokens = int(first_meta[META_GEN_TOKENS])
    if q.shape[1] != planned_tokens or plan[0].numel() > planned_tokens:
        raise ValueError(
            "Cosmos3 maskless packed GEN length does not match the request plan: "
            f"attention={q.shape[1]}, plan={planned_tokens}."
        )
    if k.shape != v.shape or k_und.shape != v_und.shape or k.shape[:2] != q.shape[:2]:
        raise ValueError("Maskless Q/K/V geometry mismatch.")
    if k_und.shape[0] != 1 or k_und.shape[2:] != k.shape[2:] or q.shape[-1] != k.shape[-1]:
        raise ValueError("Maskless GEN/UND head geometry mismatch.")
    if q.shape[2] % k.shape[2]:
        raise ValueError("Maskless attention requires an integral GQA ratio.")
    heads, head_dim = q.shape[2], q.shape[3]
    kernel = get_pass_kernel(kernel_name)
    same_view_kernel = get_pass_kernel("fa3_single_split") if kernel_name == "fa3" else kernel
    fused_merge = kernel_name == "fa3" and q.device.type == "cuda"
    direct_merge = None
    if fused_merge:
        from .multiview_lse_store import direct_store

        direct_merge = direct_store
    trimmed_queries = plan[0].numel() < planned_tokens
    if trimmed_queries and not (fused_merge and head_dim == 128 and q.dtype == torch.bfloat16):
        raise ValueError("Trimmed same-view queries require BF16 FA3 with head_dim=128 on CUDA.")
    merge = _merge_step_for(q.device)
    # Preserve the caller's tensor mode: HSDP/offload use no_grad() and need
    # outputs with version counters.  Only the passes and the accumulators are
    # inference-mode temporaries.
    result = torch.empty_like(q)
    with torch.inference_mode():
        acc: torch.Tensor | None = None
        acc_lse: torch.Tensor | None = None
        for index in range(num_passes):
            q_index, k_index, cu_seqlens_q, cu_seqlens_k, meta = plan[
                index * TENSORS_PER_PASS : (index + 1) * TENSORS_PER_PASS
            ]
            meta_values = _cached_tolist(meta)
            max_seqlen_q, max_seqlen_k = int(meta_values[META_MAX_SEQLEN_Q]), int(meta_values[META_MAX_SEQLEN_K])
            keys_from_und = bool(meta_values[META_KEYS_FROM_UND])
            identity_q, identity_k = bool(meta_values[META_IDENTITY_Q]), bool(meta_values[META_IDENTITY_K])
            # Actual heads here are already partitioned by TP and Ulysses.
            validate_indexing([max_seqlen_q], heads, head_dim)
            validate_indexing([max_seqlen_k], k.shape[2], head_dim)
            keys, values = (k_und[0], v_und[0]) if keys_from_und else (k[0], v[0])
            queries = q[0] if identity_q else q[0].index_select(0, q_index)
            if not identity_k:
                keys, values = keys.index_select(0, k_index), values.index_select(0, k_index)
            pass_kernel = same_view_kernel if index == 0 else kernel
            out, lse = pass_kernel(
                queries,
                keys,
                values,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
            )
            del queries, keys, values
            rows = q_index.numel()
            if out.shape != (rows, heads, head_dim) or lse.shape != (rows, heads):
                raise ValueError(
                    f"Maskless pass kernel returned output {tuple(out.shape)} and LSE {tuple(lse.shape)} "
                    f"for {rows} rows × {heads} heads × {head_dim}."
                )
            if acc is None:
                # The same-view pass seeds all live rows.
                acc = torch.empty((planned_tokens, heads, head_dim), dtype=torch.float32, device=q.device)
                acc_lse = torch.empty((planned_tokens, heads), dtype=torch.float32, device=q.device)
                if trimmed_queries:
                    # Dead terminal control rows need finite seeds for later passes.
                    acc.zero_()
                    acc_lse.zero_()
            assert acc_lse is not None
            if direct_merge is not None and direct_merge(
                acc,
                acc_lse,
                out,
                lse,
                q_index,
                start=0 if identity_q else -1,
                seed=index == 0,
                result=result[0] if index == num_passes - 1 else None,
            ):
                del out, lse
                continue
            if _npu_merge_pass(acc, acc_lse, out, lse, q_index, identity_q, index == 0):
                del out, lse
                continue
            if fused_merge:
                _compiled_merge_pass(
                    acc,
                    acc_lse,
                    out,
                    lse,
                    q_index,
                    identity_q,
                    index == 0,
                    result[0] if index == num_passes - 1 else None,
                )
                del out, lse
                continue
            if index == 0:
                for start in range(0, rows, MERGE_CHUNK_SIZE):
                    chunk = slice(start, start + MERGE_CHUNK_SIZE)
                    if identity_q:
                        acc[chunk].copy_(out[chunk])
                        acc_lse[chunk].copy_(lse[chunk])
                    else:
                        acc.index_copy_(0, q_index[chunk], out[chunk].float())
                        acc_lse.index_copy_(0, q_index[chunk], lse[chunk].float())
            else:
                for start in range(0, rows, MERGE_CHUNK_SIZE):
                    chunk = slice(start, start + MERGE_CHUNK_SIZE)
                    if identity_q:
                        merged, merged_lse = merge(acc[chunk], acc_lse[chunk], out[chunk], lse[chunk])
                        acc[chunk].copy_(merged)
                        acc_lse[chunk].copy_(merged_lse)
                    else:
                        gather = q_index[chunk]
                        merged, merged_lse = merge(
                            acc.index_select(0, gather), acc_lse.index_select(0, gather), out[chunk], lse[chunk]
                        )
                        acc.index_copy_(0, gather, merged)
                        acc_lse.index_copy_(0, gather, merged_lse)
            del out, lse
        assert acc is not None
        if not fused_merge:
            for start in range(0, planned_tokens, MERGE_CHUNK_SIZE):
                chunk = slice(start, start + MERGE_CHUNK_SIZE)
                result[0, chunk].copy_(acc[chunk])
    return result


# Dynamo sees one opaque call per layer; the guard preserves registration
# across module re-imports in tests.
if not hasattr(torch.ops.vllm_omni, "cosmos3_maskless_attention"):

    @torch.library.custom_op("vllm_omni::cosmos3_maskless_attention", mutates_args=())
    def _cosmos3_maskless_attention_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        k_und: torch.Tensor,
        v_und: torch.Tensor,
        plan: list[torch.Tensor],
        num_passes: int,
        kernel: str,
    ) -> torch.Tensor:
        return _maskless_attention_impl(q, k, v, k_und, v_und, plan, num_passes, kernel)

    @_cosmos3_maskless_attention_op.register_fake
    def _(q, k, v, k_und, v_und, plan, num_passes, kernel):
        return torch.empty_like(q)


_cosmos3_maskless_attention_op = torch.ops.vllm_omni.cosmos3_maskless_attention


@dataclass(frozen=True, eq=False)
class MasklessRuntime:
    """Flattened plan plus the worker's pinned kernel, carried on the attention context."""

    plan: list[torch.Tensor]
    num_passes: int
    kernel: str


def get_maskless_plan(
    context: MultiviewAttentionContext, *, num_und_tokens: int, device: torch.device | str
) -> MultiviewMasklessPlan:
    """Build or retrieve the request-local plan for one CFG text length."""
    device = torch.device(device)
    key = ("maskless", context.layout, num_und_tokens, device)
    plan = context.mask_cache.get(key)
    if plan is None:
        plan = build_multiview_maskless_plan(context.layout, num_und_tokens, device)
        context.mask_cache[key] = plan
    return plan


def prepare_maskless_context(
    context: MultiviewAttentionContext,
    *,
    num_und_tokens: int,
    device: torch.device | str,
    kernel: str | None = None,
) -> MultiviewAttentionContext:
    """Attach the plan and kernel before the compiled GEN layers run."""
    plan = get_maskless_plan(context, num_und_tokens=num_und_tokens, device=device)
    runtime = MasklessRuntime(plan.flatten(), len(plan.passes), kernel or resolve_maskless_kernel())
    return replace(context, maskless=runtime)


def prepare_long_first_same_view_context(
    context: MultiviewAttentionContext, *, head_dim: int, dtype: torch.dtype
) -> MultiviewAttentionContext:
    """Schedule longer independent same-view sequences first, preserving KV order."""
    runtime = context.maskless
    if runtime is None or runtime.kernel != "fa3" or head_dim != 128 or dtype != torch.bfloat16:
        return context
    if runtime.plan[0].device.type != "cuda":
        return context
    key = ("same_view_long_first", context.layout, runtime.plan[0].data_ptr())
    cached = context.mask_cache.get(key)
    if cached is None:
        cached = _sort_same_view_sequences(runtime)
        context.mask_cache[key] = cached
    return replace(context, maskless=cached)


def _sort_same_view_sequences(runtime: MasklessRuntime) -> MasklessRuntime:
    """Reorder complete descriptors; never reorder a sequence's key/value rows."""
    q_index, k_index = (tensor.cpu() for tensor in runtime.plan[:2])
    cu_q, cu_k = (tensor.cpu().tolist() for tensor in runtime.plan[2:4])
    order = sorted(range(len(cu_k) - 1), key=lambda i: cu_k[i + 1] - cu_k[i], reverse=True)
    if order == list(range(len(order))):
        return runtime
    device = runtime.plan[0].device
    plan = list(runtime.plan)
    for slot, indices, offsets, identity_meta in (
        (0, q_index, cu_q, META_IDENTITY_Q),
        (1, k_index, cu_k, META_IDENTITY_K),
    ):
        selected = torch.cat([indices[offsets[i] : offsets[i + 1]] for i in order])
        lengths = [offsets[i + 1] - offsets[i] for i in order]
        plan[slot] = selected.to(device)
        plan[slot + 2] = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device=device)
        if slot == 0:
            plan[4] = plan[4].clone()
        plan[4][identity_meta] = int(torch.equal(selected, torch.arange(selected.numel())))
    return MasklessRuntime(plan, runtime.num_passes, runtime.kernel)


def prepare_last_layer_same_view_context(
    context: MultiviewAttentionContext, *, head_dim: int, dtype: torch.dtype
) -> MultiviewAttentionContext | None:
    """Omit whole control query tiles only in the terminal GEN layer.

    The 128-row alignment preserves FA3 d128 query MMA positions, including
    mixed boundary tiles. K/V and subsequent pass ordering stay unchanged.
    """
    runtime = context.maskless
    if runtime is None or runtime.kernel != "fa3" or head_dim != 128 or dtype != torch.bfloat16:
        return None
    if runtime.plan[0].device.type != "cuda":
        return None
    key = ("last_layer_same_view_trim", context.layout, runtime.plan[0].data_ptr())
    cached = context.mask_cache.get(key)
    if cached is None:
        cached = _trim_same_view_queries(runtime, context.layout)
        context.mask_cache[key] = cached
    return replace(context, maskless=cached)


def _trim_same_view_queries(runtime: MasklessRuntime, layout: MultiviewLayout) -> MasklessRuntime:
    """Host planner; its CPU form also validates arbitrary layout geometry."""
    device = runtime.plan[0].device
    target = torch.empty(layout.gen_tokens, dtype=torch.bool)
    start = 0
    for item in layout.items:
        target[start : start + item.num_tokens] = not item.is_control
        start += item.num_tokens
    q_index = runtime.plan[0].cpu()
    offsets = runtime.plan[2].cpu().tolist()
    selected, lengths = [], []
    for lo, hi in zip(offsets, offsets[1:]):
        segment = q_index[lo:hi]
        keep = []
        for begin in range(0, hi - lo, 128):
            tile = segment[begin : begin + 128]
            if target[tile].any():
                keep.append(tile)
        # Control-only view: preserve it to keep the varlen KV pairing valid.
        retained = torch.cat(keep) if keep else segment
        selected.append(retained)
        lengths.append(retained.numel())
    if sum(lengths) == q_index.numel() or max(lengths) <= 64:
        return runtime
    plan = list(runtime.plan)
    selected_index = torch.cat(selected)
    plan[0] = selected_index.to(device)
    plan[2] = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device=device)
    plan[4] = plan[4].clone()
    plan[4][META_MAX_SEQLEN_Q] = max(lengths)
    plan[4][META_IDENTITY_Q] = 0
    cached = MasklessRuntime(plan, runtime.num_passes, runtime.kernel)
    return cached


def maskless_multiview_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_und: torch.Tensor,
    v_und: torch.Tensor,
    context: MultiviewAttentionContext,
) -> torch.Tensor:
    runtime: Any = context.maskless
    if runtime is None:
        raise RuntimeError(
            "Cosmos3 maskless attention needs a prepared plan; call prepare_maskless_context before the GEN layers."
        )
    return _cosmos3_maskless_attention_op(q, k, v, k_und, v_und, runtime.plan, runtime.num_passes, runtime.kernel)

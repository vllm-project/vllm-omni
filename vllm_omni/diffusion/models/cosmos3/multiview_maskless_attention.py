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

from .multiview_flex_attention import MultiviewAttentionContext
from .multiview_maskless_merge import try_fused_indexed_merge_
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
#: FA3's split heuristic picks the slower split-capable kernel once one K/V
#: sequence passes its L2 threshold (LiDAR); 0 restores automatic selection.
FA3_NUM_SPLITS = int(os.environ.get("VLLM_OMNI_COSMOS3_FA3_NUM_SPLITS", "1"))
#: Run the passes over this many KV-head groups; the FP32 accumulator and the
#: per-pass gathers shrink by the same factor. 1 keeps all heads in one sweep.
HEAD_GROUPS = int(os.environ.get("VLLM_OMNI_COSMOS3_MASKLESS_HEAD_GROUPS", "1"))
FUSED_INDEXED_MERGE = os.getenv("VLLM_OMNI_COSMOS3_FUSED_INDEXED_MERGE", "0") == "1"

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
    """View native FlashAttention ``[heads, total_q]`` LSE as row-major axes.

    The transpose intentionally remains noncontiguous. The fused merge consumes
    its strides directly; the baseline path materializes it before merging.
    """
    if lse.ndim != 2 or lse.shape != (query_heads, tokens):
        raise ValueError(f"Expected FlashAttention LSE [heads,tokens]={query_heads, tokens}, got {tuple(lse.shape)}.")
    return lse.transpose(0, 1).float()


def _make_vllm_flash_attn_kernel(fa_version: int) -> PassKernel:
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
            num_splits=FA3_NUM_SPLITS if fa_version == 3 else 0,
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


def _batched_segments(packed: torch.Tensor, starts: list[int], length: int) -> torch.Tensor:
    """``[segments, length, H, D]``: a view when segments are adjacent, else a copy."""
    first = starts[0]
    if starts == list(range(first, first + len(starts) * length, length)):
        return packed[first : first + len(starts) * length].view(len(starts), length, *packed.shape[1:])
    return torch.stack([packed[start : start + length] for start in starts])


#: Passes with shorter keys (captions) stay on FlashAttention, where SageAttention's quantization does not pay off.
SAGE_MIN_KEYS = int(os.environ.get("VLLM_OMNI_COSMOS3_SAGE_MIN_KEYS", "4096"))


def _ordered_sageattn(
    sageattn: Callable[..., Any], q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """SageAttention launches on the default stream, not the current one: order it with the caller's stream."""
    caller, default = torch.cuda.current_stream(q.device), torch.cuda.default_stream(q.device)
    if caller == default:
        return sageattn(q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=scale, return_lse=True)
    default.wait_stream(caller)
    with torch.cuda.stream(default):
        out, lse = sageattn(q, k, v, tensor_layout="NHD", is_causal=False, sm_scale=scale, return_lse=True)
    caller.wait_stream(default)
    for tensor in (q, k, v):
        tensor.record_stream(default)
    for tensor in (out, lse):
        tensor.record_stream(caller)
    return out, lse


def _make_sage_kernel() -> PassKernel:
    from sageattention import sageattn

    from vllm_omni.diffusion.attention.backends.utils.fa import resolve_vllm_flash_attn_version

    short_keys_kernel = _make_vllm_flash_attn_kernel(resolve_vllm_flash_attn_version())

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
        if max_seqlen_k < SAGE_MIN_KEYS:
            return short_keys_kernel(
                q,
                k,
                v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=softmax_scale,
            )
        # SageAttention has no varlen LSE kernel: run equal-shape segments as one batch.
        scale = softmax_scale if softmax_scale is not None else 1.0 / math.sqrt(q.shape[-1])
        q_bounds, k_bounds = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for index in range(len(q_bounds) - 1):
            q_len, k_len = q_bounds[index + 1] - q_bounds[index], k_bounds[index + 1] - k_bounds[index]
            groups.setdefault((q_len, k_len), []).append((q_bounds[index], k_bounds[index]))
        out = torch.empty_like(q)
        lse = torch.empty(q.shape[0], q.shape[1], dtype=torch.float32, device=q.device)
        for (q_len, k_len), starts in groups.items():
            if q_len == 0:
                continue
            # SageAttention indexes with int32: keep each call under 2**31 elements.
            per_segment = max(q_len * q.shape[1], k_len * k.shape[1]) * q.shape[2]
            batch = max(1, (_INT32_LIMIT - 1) // per_segment)
            for first in range(0, len(starts), batch):
                chunk = starts[first : first + batch]
                queries = _batched_segments(q, [qa for qa, _ in chunk], q_len)
                keys = _batched_segments(k, [ka for _, ka in chunk], k_len)
                values = _batched_segments(v, [ka for _, ka in chunk], k_len)
                part, part_lse = _ordered_sageattn(sageattn, queries, keys, values, scale)
                for row, (qa, _) in enumerate(chunk):
                    out[qa : qa + q_len].copy_(part[row])
                    lse[qa : qa + q_len].copy_(part_lse[row].transpose(0, 1))
        return out, lse

    return kernel


for _version in (2, 3, 4):
    register_pass_kernel(f"fa{_version}", lambda version=_version: _make_vllm_flash_attn_kernel(version))
register_pass_kernel("sage", _make_sage_kernel)
register_pass_kernel("torch", lambda: torch_reference_pass_kernel)

#: ``sage`` runs the passes on SageAttention 2.2; unset keeps bundled FlashAttention.
MASKLESS_KERNEL_ENV = "VLLM_OMNI_COSMOS3_MASKLESS_KERNEL"


@cache
def resolve_maskless_kernel() -> str:
    """Pin the worker's pass kernel once and log the choice."""
    from vllm_omni.diffusion.attention.backends.utils.fa import resolve_vllm_flash_attn_version

    override = os.environ.get(MASKLESS_KERNEL_ENV, "").strip().lower()
    if override not in ("", "fa", "sage"):
        raise ValueError(f"{MASKLESS_KERNEL_ENV} must be unset, 'fa' or 'sage'; received {override!r}.")
    fa_version = resolve_vllm_flash_attn_version()
    kernel = "sage" if override == "sage" else f"fa{fa_version}"
    if kernel == "sage":
        get_pass_kernel(kernel)  # Fail at startup, not mid-request, if SageAttention is missing.
    logger.info(
        "Cosmos3 maskless: GPU=%s kernel=%s fa3_num_splits=%s merge=streaming-fp32 PyTorch=%s CUDA=%s",
        torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
        kernel,
        FA3_NUM_SPLITS,
        torch.__version__,
        torch.version.cuda,
    )
    return kernel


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


def _grouped_maskless_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_und: torch.Tensor,
    v_und: torch.Tensor,
    plan: list[torch.Tensor],
    num_passes: int,
    kernel_name: str,
    head_groups: int | None = None,
) -> torch.Tensor:
    """Split the passes by KV-head group; each group keeps its query heads (GQA)."""
    groups = HEAD_GROUPS if head_groups is None else head_groups
    kv_heads = k.shape[2]
    if groups <= 1 or q.ndim != 4 or kv_heads % groups or q.shape[2] % kv_heads:
        return _maskless_attention_impl(q, k, v, k_und, v_und, plan, num_passes, kernel_name)
    kv_step = kv_heads // groups
    q_step = kv_step * (q.shape[2] // kv_heads)
    result = torch.empty_like(q)
    for group in range(groups):
        kv = slice(group * kv_step, (group + 1) * kv_step)
        heads = slice(group * q_step, (group + 1) * q_step)
        # Group-sized contiguous copies; FlashAttention needs dense heads.
        part = _maskless_attention_impl(
            q[:, :, heads].contiguous(),
            k[:, :, kv].contiguous(),
            v[:, :, kv].contiguous(),
            k_und[:, :, kv].contiguous(),
            v_und[:, :, kv].contiguous(),
            plan,
            num_passes,
            kernel_name,
        )
        result[:, :, heads].copy_(part)
        del part
    return result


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
    if q.shape[1] != planned_tokens or plan[0].numel() != planned_tokens:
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
    merge = _merge_step_for(q.device)
    use_fused_merge = FUSED_INDEXED_MERGE and q.device.type == "cuda"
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
            meta_values = meta.tolist()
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
            out, lse = kernel(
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
                # The same-view pass covers every row and seeds the accumulators.
                acc = torch.empty((planned_tokens, heads, head_dim), dtype=torch.float32, device=q.device)
                acc_lse = torch.empty((planned_tokens, heads), dtype=torch.float32, device=q.device)
                if use_fused_merge and try_fused_indexed_merge_(
                    acc, acc_lse, out, lse, q_index, initialize=True, identity=identity_q
                ):
                    del out, lse
                    continue
                use_fused_merge = False
                lse = lse.float().contiguous()
                for start in range(0, rows, MERGE_CHUNK_SIZE):
                    chunk = slice(start, start + MERGE_CHUNK_SIZE)
                    if identity_q:
                        acc[chunk].copy_(out[chunk])
                        acc_lse[chunk].copy_(lse[chunk])
                    else:
                        acc.index_copy_(0, q_index[chunk], out[chunk].float())
                        acc_lse.index_copy_(0, q_index[chunk], lse[chunk].float())
            else:
                if use_fused_merge and try_fused_indexed_merge_(
                    acc, acc_lse, out, lse, q_index, initialize=False, identity=identity_q
                ):
                    del out, lse
                    continue
                use_fused_merge = False
                lse = lse.float().contiguous()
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
        return _grouped_maskless_attention(q, k, v, k_und, v_und, plan, num_passes, kernel)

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

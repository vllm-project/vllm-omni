# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2025-2026 SandAI. All Rights Reserved.

"CUDA MAGI-2 routing and BF16 grouped-expert dispatch."

from __future__ import annotations

import math
import os

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms import current_omni_platform

from ...parallel import Magi2ParallelGroup
from ..native.mh_moe import Magi2MultiHeadMoE as NativeMagi2MultiHeadMoE
from ..native.mh_moe import (
    Magi2MultiHeadMoEConfig,
    RoutingScore,
    _reference_topk_probs_and_indices,
    torch_mh_moe_forward,
)
from .fused_moe_kernels import (
    global_sort_routes,
    invoke_fused_moe_bf16,
    invoke_fused_moe_bf16_sorted,
    invoke_reduce_bf16_routes,
    triton_mh_moe_forward,
)

try:  # Triton's precise exp; ``tl.exp`` lowers to the 29-ULP ex2 approximation.
    from triton.language.extra import libdevice as _tl_libdevice
except ImportError:  # pragma: no cover - non-CUDA Triton builds
    _tl_libdevice = None

_HAS_PRECISE_EXP = _tl_libdevice is not None and hasattr(_tl_libdevice, "exp")

logger = init_logger(__name__)

_BF16_MOE_CUDA_MIN_TOKENS = 64

_BF16_MOE_CONFIG = {
    "BLOCK_SIZE_M": 128,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 32,
    "GROUP_SIZE_M": 16,
    "num_warps": 4,
    "num_stages": 3,
}

_V3_ROUTE_CHUNK = 1024
_MAX_V3_FLAT_EXPERTS_PAD = 4096
_MAX_V3_CHUNKS_PAD = 4096


# Selection-score bounds: the finite fp32 range, so that -inf is reserved for
# lanes the top-k loop has already consumed and +inf for NaN lanes, which
# torch.topk ranks above everything.  Guarded like the SwiGLU7 constants in
# ``fused_moe_kernels``, since the placeholder's ``tl.constexpr`` is ``None``.
_MIN_FINITE_FP32 = tl.constexpr(-3.4028234663852886e38) if HAS_TRITON else -3.4028234663852886e38
_MAX_FINITE_FP32 = tl.constexpr(3.4028234663852886e38) if HAS_TRITON else 3.4028234663852886e38


@triton.jit
def _routing_topk_kernel(
    logits_ptr,
    bias_ptr,
    probs_ptr,
    indices_ptr,
    num_tokens,
    stride_logits_h,
    stride_logits_s,
    tiles_per_head,
    top_k: tl.constexpr,
    top_k_pad: tl.constexpr,
    num_experts: tl.constexpr,
    experts_pad: tl.constexpr,
    block_t: tl.constexpr,
    has_bias: tl.constexpr,
    route_norm: tl.constexpr,
    norm_eps: tl.constexpr,
    precise_exp: tl.constexpr,
):
    """Sigmoid, selection bias, top-k, probability gather and L1 norm in one pass.

    One program owns ``block_t`` ``[head, token]`` rows and keeps the whole
    expert bank in registers, so the ``[heads,tokens,experts]`` logits are read
    exactly once instead of once per routing stage.
    """

    tile = tl.program_id(0)
    head = tile // tiles_per_head
    token_tile = tile % tiles_per_head
    token_offsets = token_tile * block_t + tl.arange(0, block_t)
    expert_offsets = tl.arange(0, experts_pad)
    token_mask = token_offsets < num_tokens
    expert_mask = expert_offsets < num_experts
    live = token_mask[:, None] & expert_mask[None, :]

    # Head and token indices fit in int32, but scaling them by the per-head
    # logit stride does not once the packed sequence gets long.  Promote before
    # computing element offsets, as the expert kernel does.
    logits_base = head.to(tl.int64) * stride_logits_h + token_offsets.to(tl.int64) * stride_logits_s
    logits = tl.load(
        logits_ptr + logits_base[:, None] + expert_offsets[None, :],
        mask=live,
        other=0.0,
    )
    # tl.sigmoid and tl.exp lower to the ex2 approximation, which drifts up to
    # 29 ULP from torch.sigmoid and can reorder near-equal selection scores.
    # libdevice's exp keeps the fused route within one ULP of the reference.
    if precise_exp:
        router_scores = 1.0 / (1.0 + _tl_libdevice.exp(-logits))
    else:
        router_scores = 1.0 / (1.0 + tl.exp(-logits))
    if has_bias:
        bias = tl.load(bias_ptr + head * num_experts + expert_offsets, mask=expert_mask, other=0.0)
        # The loop below retires a winner by marking it -inf, and NaN lanes are
        # folded to +inf, so both infinities must stay out of reach for a
        # finite score.  A sigmoid is inside [0, 1], so the bias is the only way
        # in: clamp it to the finite range, over the [experts] bank rather than
        # the whole score tile.  The clamp would swallow a NaN bias, which the
        # reference ranks first, so that passes through untouched.
        clamped_bias = tl.minimum(tl.maximum(bias, _MIN_FINITE_FP32), _MAX_FINITE_FP32)
        selection_scores = router_scores + tl.where(bias == bias, clamped_bias, bias)[None, :]
    else:
        selection_scores = router_scores
    # tl.max does not propagate NaN, so a NaN row would match no live lane and
    # hand the padded sentinel id out of the kernel.  torch.topk ranks NaN above
    # every number; +inf is otherwise unreachable, so folding NaN onto it keeps
    # that order and the ids in range.  The route weight is still read from
    # ``router_scores``, so a NaN logit reaches the output as NaN, as it does in
    # the reference.  Dead and padded lanes keep -inf and stay unreachable for
    # good, which is sound because ``top_k <= num_experts`` leaves an unretired
    # live lane in every round.
    selection_scores = tl.where(selection_scores == selection_scores, selection_scores, float("inf"))
    selection_scores = tl.where(live, selection_scores, float("-inf"))

    route_offsets = tl.arange(0, top_k_pad)
    topk_probs = tl.zeros([block_t, top_k_pad], dtype=tl.float32)
    topk_indices = tl.zeros([block_t, top_k_pad], dtype=tl.int32)
    l1_norm = tl.zeros([block_t], dtype=tl.float32)
    for route in tl.static_range(top_k):
        best_score = tl.max(selection_scores, axis=1)
        # tl.argmax is several times more expensive than a plain max on this
        # shape, so recover the winner with a second reduction.  Ties resolve to
        # the lowest expert id, which torch.topk leaves unspecified.  A retired
        # expert sits at -inf, strictly below the clamp above, so it can never
        # match ``best_score`` and be routed to twice.  Scores are NaN-free here,
        # so ``best_score`` always matches a live lane.
        best_expert = tl.min(tl.where(selection_scores == best_score[:, None], expert_offsets, experts_pad), axis=1)
        selected = expert_offsets[None, :] == best_expert[:, None]
        # The bias steers selection only; the route weight is the unbiased score.
        probability = tl.sum(tl.where(selected, router_scores, 0.0), axis=1)
        is_route = route_offsets == route
        topk_probs += tl.where(is_route[None, :], probability[:, None], 0.0)
        topk_indices += tl.where(is_route[None, :], best_expert[:, None].to(tl.int32), 0)
        selection_scores = tl.where(selected, float("-inf"), selection_scores)
        l1_norm += tl.abs(probability)
    if route_norm:
        # F.normalize clamps with clamp_min, which propagates a NaN norm; the
        # default tl.maximum would replace it with eps and blow the finite
        # weights of a partly NaN row up to ~1e12 instead.
        topk_probs = topk_probs / tl.maximum(l1_norm, norm_eps, propagate_nan=tl.PropagateNan.ALL)[:, None]

    store_mask = token_mask[:, None] & (route_offsets[None, :] < top_k)
    store_base = (head.to(tl.int64) * num_tokens + token_offsets.to(tl.int64)) * top_k
    store_offsets = store_base[:, None] + route_offsets[None, :]
    tl.store(probs_ptr + store_offsets, topk_probs, mask=store_mask)
    tl.store(indices_ptr + store_offsets, topk_indices.to(tl.int64), mask=store_mask)


# Above this the [block_t, experts_pad] score tiles no longer fit in registers
# and the fused kernel loses to the unfused reference.
_MAX_FUSED_EXPERTS_PAD = 1024


def _fused_routing_config(experts_pad: int) -> tuple[int, int]:
    """Return ``(block_t, num_warps)`` for a padded expert-bank width."""

    # Two fp32 [block_t, experts_pad] tiles per program; one warp per 256-wide
    # slice keeps the six top-k reductions inside warp shuffles.
    num_warps = max(1, min(8, experts_pad // 256))
    block_t = max(1, 256 // experts_pad)
    return block_t, num_warps


def _fused_routing_supported(
    router_logits: torch.Tensor,
    score_func: RoutingScore,
    expert_bias: torch.Tensor | None,
) -> bool:
    if not (router_logits.is_cuda and current_omni_platform.is_cuda()) or score_func != "sigmoid":
        return False
    # fp32 only: the reference evaluates sigmoid and the L1 norm in the logit
    # dtype, and reproducing narrow-dtype rounding is not worth a second kernel.
    if router_logits.dtype != torch.float32:
        return False
    if router_logits.stride(-1) != 1 or router_logits.shape[1] == 0:
        return False
    if triton.next_power_of_2(router_logits.shape[-1]) > _MAX_FUSED_EXPERTS_PAD:
        return False
    # Only contiguity is load bearing: the reference reshapes the bias with
    # ``view``, and so does :func:`_dense_expert_bias`.  Narrow dtypes and the
    # broadcast shapes the reference accepts are normalized there instead of
    # costing the whole fused path.
    if expert_bias is not None and not expert_bias.is_contiguous():
        return False
    return True


def _dense_expert_bias(expert_bias: torch.Tensor, heads: int, num_experts: int) -> torch.Tensor:
    """Return the dense fp32 ``[heads, num_experts]`` bank the kernel indexes.

    The reference broadcasts the bias with ``expert_bias.view(heads, 1, -1)``, so
    a per-head scalar is legal input, while the kernel reads ``heads *
    num_experts`` elements.  Materialize that broadcast rather than drop to the
    reference for a bank this small, and upcast narrow dtypes, which is exactly
    the promotion the reference gets from adding the bias to fp32 scores.

    ``view`` and ``expand`` reject the shapes the reference's own broadcast
    rejects, ``contiguous`` is what actually retires the zero stride ``expand``
    leaves behind, and every step is a no-op for a dense fp32 bias.
    """

    dense = expert_bias.view(heads, -1).expand(heads, num_experts)
    return dense.to(torch.float32).contiguous()


def compute_topk_probs_and_indices(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    score_func: RoutingScore = "sigmoid",
    expert_bias: torch.Tensor | None = None,
    route_norm: bool = True,
    norm_eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Route independently for every ``[head, token]`` pair.

    The auxiliary-free bias affects expert selection but deliberately does not
    affect the returned routing probability, matching the training recipe.

    Supported CUDA inputs run as a single fused kernel; other devices, logit
    dtypes, score functions and shapes fall back to
    :func:`_reference_topk_probs_and_indices`.  The two pick the same experts in
    the same order whenever the top ``top_k + 1`` selection scores of a row are
    separated by more than a few ULP, and the returned weights then agree to
    about 1e-6 relative: the fused sigmoid is within one ULP of
    ``torch.sigmoid`` and the folded L1 normalization sums in a different order.
    Under an exact tie the fused kernel selects the lowest expert id, an order
    ``torch.topk`` leaves unspecified.  NaN selection scores rank first, as in
    ``torch.topk``, and a NaN logit makes its row's weights NaN in both paths.
    """

    if router_logits.ndim != 3:
        raise ValueError("router_logits must be [heads,tokens,experts]")
    if not 0 < top_k <= router_logits.shape[-1]:
        raise ValueError("top_k must be in [1, num_experts]")
    if not _fused_routing_supported(router_logits, score_func, expert_bias):
        return _reference_topk_probs_and_indices(
            router_logits,
            top_k,
            score_func=score_func,
            expert_bias=expert_bias,
            route_norm=route_norm,
            norm_eps=norm_eps,
        )

    heads, num_tokens, num_experts = router_logits.shape
    if expert_bias is not None:
        expert_bias = _dense_expert_bias(expert_bias, heads, num_experts)
    experts_pad = triton.next_power_of_2(num_experts)
    block_t, num_warps = _fused_routing_config(experts_pad)
    tiles_per_head = triton.cdiv(num_tokens, block_t)
    topk_probs = torch.empty((heads, num_tokens, top_k), device=router_logits.device, dtype=torch.float32)
    topk_indices = torch.empty((heads, num_tokens, top_k), device=router_logits.device, dtype=torch.int64)
    _routing_topk_kernel[(heads * tiles_per_head,)](
        router_logits,
        expert_bias,
        topk_probs,
        topk_indices,
        num_tokens,
        router_logits.stride(0),
        router_logits.stride(1),
        tiles_per_head,
        top_k,
        triton.next_power_of_2(top_k),
        num_experts,
        experts_pad,
        block_t,
        expert_bias is not None,
        route_norm,
        norm_eps,
        _HAS_PRECISE_EXP,
        num_warps=num_warps,
        num_stages=1,
    )
    return topk_probs, topk_indices


def _align_bf16_routes(
    route_ids: torch.Tensor,
    num_experts: int,
    block_size: int,
    buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build route metadata without reading the padded count back to the CPU."""

    flat_ids = route_ids.reshape(-1).to(torch.int32)
    route_count = flat_ids.numel()
    # One sort yields both the route order and the sorted expert ids.
    sorted_experts, order = torch.sort(flat_ids)
    sorted_experts = sorted_experts.long()
    # Expert e owns sorted positions [begins[e], begins[e + 1]), found without atomics.
    expert_bounds = torch.arange(num_experts + 1, device=flat_ids.device, dtype=torch.int64)
    begins = torch.searchsorted(sorted_experts, expert_bounds)
    counts = begins[1:] - begins[:-1]
    padded_counts = ((counts + block_size - 1) // block_size) * block_size
    padded_ends = torch.cumsum(padded_counts, 0)
    positions = torch.arange(route_count, device=flat_ids.device, dtype=torch.int64)
    destinations = (padded_ends - padded_counts - begins[:-1])[sorted_experts] + positions
    if buffers is None:
        buffers = _allocate_bf16_route_buffers(route_count, num_experts, block_size, flat_ids.device)
    sorted_ids, expert_ids, num_padded = buffers
    sorted_ids.fill_(route_count)
    sorted_ids[destinations] = order.to(torch.int32)
    block_starts = torch.arange(0, expert_ids.numel() * block_size, block_size, device=flat_ids.device)
    expert_ids.copy_(torch.searchsorted(padded_ends, block_starts, right=True))
    num_padded.copy_(padded_ends[-1:])
    return sorted_ids, expert_ids, num_padded


def _allocate_bf16_route_buffers(
    route_count: int, num_experts: int, block_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Each expert adds at most block_size - 1 padding rows. The kernel uses
    # the device-side padded count to skip programs beyond the live prefix.
    capacity = math.ceil((route_count + num_experts * (block_size - 1)) / block_size) * block_size
    return (
        torch.empty(capacity, device=device, dtype=torch.int32),
        torch.empty(capacity // block_size, device=device, dtype=torch.int32),
        torch.empty(1, device=device, dtype=torch.int32),
    )


def _pack_bf16_w13(w_gate: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    """Pack gate/up weights into adjacent rows for the grouped W13 GEMM."""

    num_experts, hidden_size, intermediate_size = w_gate.shape
    return torch.stack((w_gate.transpose(1, 2), w_up.transpose(1, 2)), dim=2).reshape(
        num_experts, 2 * intermediate_size, hidden_size
    )


def _can_own_fused_w13(weight: torch.Tensor) -> bool:
    """Whether this residency can hold the owned fused weight layout.

    Only BF16 accelerator weights pay for it.  Host and meta parameters never
    reach the fused grouped GEMM, and owning a bank there would spend host
    memory on a layout nothing reads.
    """

    return weight.dtype == torch.bfloat16 and weight.device.type not in ("cpu", "meta")


def _bf16_fused_moe_forward(
    x_heads: torch.Tensor,
    probabilities: torch.Tensor,
    indices: torch.Tensor,
    packed_w13: torch.Tensor,
    w_down: torch.Tensor,
    route_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    *,
    config: dict[str, int],
) -> torch.Tensor:
    """Run the BF16 grouped GEMM path with head-local routing."""

    num_tokens, num_heads, hidden_size = x_heads.shape
    top_k = probabilities.shape[-1]
    num_experts = packed_w13.shape[0]
    if num_experts % num_heads:
        raise ValueError("expert bank must be divisible by local MoE heads")
    experts_per_head = num_experts // num_heads
    if num_tokens == 0:
        return torch.zeros_like(x_heads)
    # Routes are token-major (token * heads + head), so the GEMMs read x_heads
    # and write the output in its [tokens, heads] layout without permute copies.
    head_offsets = torch.arange(0, num_experts, experts_per_head, device=x_heads.device, dtype=torch.int32)
    token_major_ids = indices.transpose(0, 1).to(torch.int32, memory_format=torch.contiguous_format)
    route_ids = (token_major_ids + head_offsets.view(1, num_heads, 1)).view(num_tokens * num_heads, top_k)
    route_weights = probabilities.transpose(0, 1).reshape(num_tokens * num_heads, top_k).contiguous()
    sorted_ids, expert_ids, num_padded = _align_bf16_routes(route_ids, num_experts, 128, route_buffers)

    hidden = x_heads.reshape(num_tokens * num_heads, hidden_size)
    intermediate_size = packed_w13.shape[1] // 2
    intermediate = torch.empty(
        (num_tokens * num_heads * top_k, intermediate_size), device=x_heads.device, dtype=x_heads.dtype
    )
    invoke_fused_moe_bf16(
        hidden,
        packed_w13,
        intermediate,
        route_weights,
        sorted_ids,
        expert_ids,
        num_padded,
        top_k=top_k,
        config=config,
        fuse_swiglu=True,
    )
    route_output = torch.empty((num_tokens * num_heads, top_k, hidden_size), device=x_heads.device, dtype=x_heads.dtype)
    invoke_fused_moe_bf16(
        intermediate,
        w_down.transpose(1, 2),
        route_output,
        route_weights,
        sorted_ids,
        expert_ids,
        num_padded,
        top_k=1,
        config=config,
        fuse_swiglu=False,
    )
    return route_output.sum(dim=1).view(num_tokens, num_heads, hidden_size)


@triton.jit
def _histogram_v3_kernel(
    indices_ptr,
    hist_ptr,
    num_tokens: tl.constexpr,
    num_experts: tl.constexpr,
    top_k: tl.constexpr,
    num_chunks: tl.constexpr,
    stride_h: tl.constexpr,
    stride_s: tl.constexpr,
    stride_k: tl.constexpr,
    chunk_size: tl.constexpr,
    experts_pad: tl.constexpr,
):
    head = tl.program_id(0)
    chunk = tl.program_id(1)
    r = chunk * chunk_size + tl.arange(0, chunk_size)
    token = (r // top_k).to(tl.int64)
    choice = (r % top_k).to(tl.int64)
    expert = tl.load(
        indices_ptr + head.to(tl.int64) * stride_h + token * stride_s + choice * stride_k,
        mask=r < num_tokens * top_k,
        other=num_experts,
    ).to(tl.int32)
    counts = tl.histogram(expert, experts_pad)
    es = tl.arange(0, experts_pad)
    tl.store(hist_ptr + (head * num_experts + es) * num_chunks + chunk, counts, mask=es < num_experts)


@triton.jit
def _chunk_prefix_v3_kernel(hist_ptr, prefix_ptr, counts_ptr, num_chunks: tl.constexpr, chunks_pad: tl.constexpr):
    flat_expert = tl.program_id(0)
    chunks = tl.arange(0, chunks_pad)
    n = tl.load(hist_ptr + flat_expert * num_chunks + chunks, mask=chunks < num_chunks, other=0)
    end = tl.cumsum(n)
    tl.store(prefix_ptr + flat_expert * num_chunks + chunks, end - n, mask=chunks < num_chunks)
    tl.store(counts_ptr + flat_expert, tl.sum(n))


@triton.jit
def _padded_schedule_v3_kernel(
    counts_ptr,
    bases_ptr,
    total_ptr,
    num_flat_experts: tl.constexpr,
    flat_experts_pad: tl.constexpr,
    block_m: tl.constexpr,
    use_lpt: tl.constexpr,
):
    e = tl.arange(0, flat_experts_pad)
    n = tl.load(counts_ptr + e, mask=e < num_flat_experts, other=-1)
    if use_lpt:
        key = n.to(tl.int64) * (flat_experts_pad + 1) + (flat_experts_pad - e)
        key = tl.sort(key, descending=True)
        n = ((key - 1) // (flat_experts_pad + 1)).to(tl.int32)
        es = (flat_experts_pad - (key - n.to(tl.int64) * (flat_experts_pad + 1))).to(tl.int32)
    else:
        es = e
    padded = tl.cdiv(tl.maximum(n, 0), block_m) * block_m
    ends = tl.cumsum(padded)
    tl.store(bases_ptr + es, ends - padded, mask=e < num_flat_experts)
    tl.store(total_ptr, tl.sum(padded))


@triton.jit
def _block_metadata_v3_kernel(
    counts_ptr,
    bases_ptr,
    routes_ptr,
    experts_ptr,
    num_routes: tl.constexpr,
    block_m: tl.constexpr,
):
    flat_expert = tl.program_id(0)
    n = tl.load(counts_ptr + flat_expert)
    base = tl.load(bases_ptr + flat_expert)
    tiles = tl.cdiv(n, block_m)
    for t in range(0, tiles, 128):
        j = t + tl.arange(0, 128)
        tl.store(experts_ptr + base // block_m + j, flat_expert, mask=j < tiles)
    j = tl.arange(0, block_m)
    tl.store(routes_ptr + base + n + j, num_routes, mask=n + j < tiles * block_m)


@triton.jit
def _segment_start_combine(left, right):
    return tl.where((left >> 16) == (right >> 16), left, right)


@triton.jit
def _scatter_routes_v3_kernel(
    indices_ptr,
    prefix_ptr,
    bases_ptr,
    routes_ptr,
    num_tokens: tl.constexpr,
    num_experts: tl.constexpr,
    top_k: tl.constexpr,
    num_chunks: tl.constexpr,
    stride_h: tl.constexpr,
    stride_s: tl.constexpr,
    stride_k: tl.constexpr,
    chunk_size: tl.constexpr,
):
    head = tl.program_id(0)
    chunk = tl.program_id(1)
    j = tl.arange(0, chunk_size)
    r = chunk * chunk_size + j
    token = (r // top_k).to(tl.int64)
    choice = (r % top_k).to(tl.int64)
    e = tl.load(
        indices_ptr + head.to(tl.int64) * stride_h + token * stride_s + choice * stride_k,
        mask=r < num_tokens * top_k,
        other=num_experts,
    ).to(tl.int32)
    key = tl.sort(e * chunk_size + j, descending=False)
    es, source = key // chunk_size, key % chunk_size
    packed = (es.to(tl.int64) << 16) | j.to(tl.int64)
    first_idx = (tl.associative_scan(packed, 0, _segment_start_combine) & 0xFFFF).to(tl.int32)
    rank = j - first_idx
    valid = es < num_experts
    flat_expert = head * num_experts + es
    base = tl.load(bases_ptr + flat_expert, mask=valid, other=0)
    prefix = tl.load(prefix_ptr + flat_expert * num_chunks + chunk, mask=valid, other=0)
    tl.store(routes_ptr + base + prefix + rank, head * num_tokens * top_k + chunk * chunk_size + source, mask=valid)


def _bf16_v3_configuration(
    num_tokens: int,
    d_expert: int,
) -> tuple[int, tuple[int, int, int, int, int], tuple[int, int, int, int, int]]:
    if num_tokens <= 256:
        return 16, (128, 32, 4, 3, 16), (128, 64, 4, 2, 16)
    if num_tokens <= 1024:
        return 32, (128, 64, 4, 2, 16), (128, 64, 4, 2, 8)
    if num_tokens <= 4096:
        return 64, (128, 32, 4, 3, 16), (256, 64, 8, 3, 8)
    gate = (128, 32, 4, 4 if d_expert >= 2048 else 3, 16)
    down = (256, 64, 8, 3, 8 if d_expert >= 2048 else 16)
    return 128, gate, down


def _bf16_v3_reduction_configuration(num_tokens: int) -> tuple[int, int]:
    return (256 if num_tokens <= 1024 else 2048), 4


def _bf16_twopass_v3_supported(
    num_tokens: int,
    num_heads: int,
    num_experts: int,
    top_k: int,
) -> bool:
    if not (HAS_TRITON and hasattr(tl, "histogram") and hasattr(tl, "sort") and hasattr(tl, "associative_scan")):
        return False
    if num_tokens <= 0 or num_heads <= 0 or num_experts <= 0 or top_k <= 0 or top_k > num_experts:
        return False
    flat_experts = num_heads * num_experts
    if num_tokens * num_heads * top_k > torch.iinfo(torch.int32).max:
        return False
    if triton.next_power_of_2(flat_experts) > _MAX_V3_FLAT_EXPERTS_PAD:
        return False
    num_chunks = triton.cdiv(num_tokens * top_k, _V3_ROUTE_CHUNK)
    if triton.next_power_of_2(num_chunks) > _MAX_V3_CHUNKS_PAD:
        return False
    return True


def _allocate_bf16_v3_route_buffers(
    num_tokens: int,
    num_heads: int,
    num_experts: int,
    top_k: int,
    block_m: int,
    device: torch.device,
) -> tuple[torch.Tensor, ...]:
    flat_experts = num_heads * num_experts
    num_chunks = triton.cdiv(num_tokens * top_k, _V3_ROUTE_CHUNK)
    capacity = triton.cdiv(num_tokens * num_heads * top_k + flat_experts * (block_m - 1), block_m) * block_m
    align = 32
    specs: tuple[tuple[int, ...], ...] = (
        (flat_experts, num_chunks),
        (flat_experts, num_chunks),
        (flat_experts,),
        (flat_experts,),
        (capacity,),
        (capacity // block_m,),
        (1,),
    )
    offsets: list[int] = []
    cursor = 0
    for shape in specs:
        offsets.append(cursor)
        numel = math.prod(shape)
        cursor += ((numel + align - 1) // align) * align
    workspace = torch.empty((cursor,), dtype=torch.int32, device=device)
    return tuple(workspace.narrow(0, off, math.prod(shape)).view(shape) for off, shape in zip(offsets, specs))


def _align_bf16_routes_v3(
    indices: torch.Tensor,
    num_tokens: int,
    num_heads: int,
    num_experts: int,
    top_k: int,
    block_m: int,
    *,
    use_lpt: bool,
    buffers: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hist, prefix, counts, bases, routes, experts, total = buffers
    flat_experts = num_heads * num_experts
    num_chunks = triton.cdiv(num_tokens * top_k, _V3_ROUTE_CHUNK)
    experts_pad = max(2, triton.next_power_of_2(num_experts))
    chunks_pad = max(2, triton.next_power_of_2(num_chunks))
    flat_experts_pad = max(2, triton.next_power_of_2(flat_experts))

    _histogram_v3_kernel[(num_heads, num_chunks)](
        indices,
        hist,
        num_tokens,
        num_experts,
        top_k,
        num_chunks,
        *indices.stride(),
        _V3_ROUTE_CHUNK,
        experts_pad,
        num_warps=4,
    )
    _chunk_prefix_v3_kernel[(flat_experts,)](
        hist,
        prefix,
        counts,
        num_chunks,
        chunks_pad,
        num_warps=4,
    )
    _padded_schedule_v3_kernel[(1,)](
        counts,
        bases,
        total,
        flat_experts,
        flat_experts_pad,
        block_m,
        use_lpt,
        num_warps=4,
    )
    _block_metadata_v3_kernel[(flat_experts,)](
        counts,
        bases,
        routes,
        experts,
        num_tokens * num_heads * top_k,
        block_m,
        num_warps=4,
    )
    _scatter_routes_v3_kernel[(num_heads, num_chunks)](
        indices,
        prefix,
        bases,
        routes,
        num_tokens,
        num_experts,
        top_k,
        num_chunks,
        *indices.stride(),
        _V3_ROUTE_CHUNK,
        num_warps=4,
    )
    return routes, experts, total


def _bf16_twopass_v3_forward(
    x_heads: torch.Tensor,
    probabilities: torch.Tensor,
    indices: torch.Tensor,
    packed_w13: torch.Tensor,
    w_down: torch.Tensor,
    route_buffers: tuple[torch.Tensor, ...] | None = None,
) -> torch.Tensor:
    num_tokens, num_heads, d_head = x_heads.shape
    top_k = probabilities.shape[-1]
    flat_experts = packed_w13.shape[0]
    if flat_experts % num_heads:
        raise ValueError("expert bank must be divisible by local MoE heads")
    num_experts = flat_experts // num_heads
    if num_tokens == 0:
        return torch.zeros_like(x_heads)
    d_expert = packed_w13.shape[1] // 2
    block_m, gate_cfg, down_cfg = _bf16_v3_configuration(num_tokens, d_expert)
    if route_buffers is None:
        route_buffers = _allocate_bf16_v3_route_buffers(
            num_tokens, num_heads, num_experts, top_k, block_m, x_heads.device
        )
    routes, experts, total_padded = _align_bf16_routes_v3(
        indices,
        num_tokens,
        num_heads,
        num_experts,
        top_k,
        block_m,
        use_lpt=num_tokens > 4096 and d_expert >= 2048,
        buffers=route_buffers,
    )
    capacity = routes.numel()
    z = torch.empty((capacity, d_expert), device=x_heads.device, dtype=x_heads.dtype)
    routed = torch.empty((num_tokens * num_heads * top_k, d_head), device=x_heads.device, dtype=x_heads.dtype)
    w_down_t = w_down.transpose(1, 2)
    for fuse_swiglu, w, (bn, bk, warps, stages, gm) in (
        (True, packed_w13, gate_cfg),
        (False, w_down_t, down_cfg),
    ):
        invoke_fused_moe_bf16_sorted(
            x_heads,
            w,
            z,
            probabilities,
            routes,
            experts,
            total_padded,
            routed,
            num_tokens=num_tokens,
            num_heads=num_heads,
            num_experts=num_experts,
            top_k=top_k,
            d_head=d_head,
            d_expert=d_expert,
            capacity=capacity,
            bm=block_m,
            bn=bn,
            bk=bk,
            gm=gm,
            num_warps=warps,
            num_stages=stages,
            fuse_swiglu=fuse_swiglu,
        )
    output = torch.empty((num_tokens, num_heads, d_head), device=x_heads.device, dtype=x_heads.dtype)
    red_block, red_warps = _bf16_v3_reduction_configuration(num_tokens)
    invoke_reduce_bf16_routes(
        routed,
        output,
        num_tokens=num_tokens,
        num_heads=num_heads,
        top_k=top_k,
        d_head=d_head,
        block_size=red_block,
        num_warps=red_warps,
    )
    return output


_DEFAULT_BF16_FUSED_MOE_FORWARD = _bf16_fused_moe_forward


class BF16Magi2MultiHeadMoE(NativeMagi2MultiHeadMoE):
    """Shared fused-weight ownership; backend subclasses select execution."""

    def __init__(
        self,
        config: Magi2MultiHeadMoEConfig,
        *,
        ep_group: Magi2ParallelGroup | None = None,
    ) -> None:
        super().__init__(config, ep_group=ep_group)
        # Copy-packed W13 fallback, used only when the owned bank below is
        # absent (direct layer construction, host-loaded weights, foreign
        # ``.data`` rebinding).  Non-persistent; built lazily on first use.
        self.register_buffer("_bf16_packed_w13", None, persistent=False)
        self._bf16_packed_w13_key: tuple | None = None
        self._bf16_route_buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        # Owned fused W13 bank.  It stays a plain attribute rather than a
        # buffer: gate/up are views into it, and a buffer would be migrated on
        # its own by ``.to()`` and pin a second full-size bank.
        # ``_owns_fused_layout`` is the sticky request; it outlives the drop
        # ``_apply`` performs, so a device move can rebuild the bank.
        self._owned_w13: torch.Tensor | None = None
        self._owns_fused_layout = False

    def _apply(self, fn, recurse: bool = True):
        # Do not migrate an extra full-size derived weight bank on .to().
        self._bf16_packed_w13 = None
        self._bf16_packed_w13_key = None
        self._bf16_route_buffers = None
        # Detach the bank while the parameters move, then re-attach it and let
        # ``_get_owned_w13`` decide: it survives a move that leaves the aliases
        # alone, and is rebuilt below for modules that own the layout.
        owned_w13 = self._owned_w13
        self._owned_w13 = None
        applied = super()._apply(fn, recurse=recurse)
        self._owned_w13 = owned_w13
        if self._owns_fused_layout and self._get_owned_w13() is None:
            # Giving the layout up here would put a second full-size W13 copy
            # back beside gate/up for every later forward.  The resident
            # pipeline stages the transformer to the host and back around
            # prompt encoding, so this is the routine path, not an edge case.
            self.prepare_owned_layout()
        return applied

    def _get_bf16_packed_w13(self) -> torch.Tensor:
        # When gate/up already live inside one packed bank, that bank *is* the
        # fused layout: return it and never allocate a derived copy beside it.
        owned = self._get_owned_w13()
        if owned is not None:
            return owned
        # In-place loading increments _version; mmap/.data replacement may
        # not. Include object/storage identity and handle inference tensors,
        # which intentionally do not expose a version counter.
        key = tuple(
            (id(weight), weight.data_ptr(), None if weight.is_inference() else weight._version)
            for weight in (self.W_gate, self.W_up)
        )
        packed = self._bf16_packed_w13
        if (
            packed is None
            or self._bf16_packed_w13_key != key
            or packed.device != self.W_gate.device
            or packed.dtype != self.W_gate.dtype
        ):
            # [E, I, 2, D] -> [E, 2I, D]: adjacent rows are gate/up pairs.
            with torch.no_grad():
                packed = _pack_bf16_w13(self.W_gate, self.W_up)
            self._bf16_packed_w13 = packed
            self._bf16_packed_w13_key = key
        return packed

    def _rebind_w13_to_owned_bank(self) -> None:
        """Rebind gate/up into one interleaved packed bank.

        ``_pack_bf16_w13`` produces the fused layout by copying, so a module
        that only uses the packed form still carries the original two banks as
        well.  Allocating one ``[E, 2I, D]`` bank and pointing gate/up at strided
        views inside it makes the fused layout the *only* copy, which is what
        the grouped GEMM wants.  Values, dtypes and state_dict keys are
        unchanged; only the storages differ.
        """

        if self.W_gate.dtype != torch.bfloat16 or self.W_up.dtype != torch.bfloat16:
            raise ValueError("Owned W13 requires BF16 gate and up weights")
        if self._get_owned_w13() is not None:
            return
        packed = torch.empty(
            (self.local_flatten_num_experts, 2 * self.d_expert, self.d_head),
            dtype=self.W_gate.dtype,
            device=self.W_gate.device,
        )
        views = packed.view(self.local_flatten_num_experts, self.d_expert, 2, self.d_head)
        gate = views[:, :, 0, :].transpose(1, 2)
        up = views[:, :, 1, :].transpose(1, 2)
        # Storage surgery on parameters that require grad: copy under no_grad so
        # autograd does not try to track a write into a fresh plain tensor.
        with torch.no_grad():
            gate.copy_(self.W_gate)
            up.copy_(self.W_up)
        self.W_gate.data = gate
        self.W_up.data = up
        self._owned_w13 = packed

    def _get_owned_w13(self) -> torch.Tensor | None:
        """Return the owned W13 bank, or ``None`` once it stops matching."""

        packed = self._owned_w13
        if packed is None:
            return None
        # ``.data = ...`` replacement and dtype or device moves rebind the
        # parameters without touching ``_owned_w13``, so verify device, dtype,
        # pointers and strides.
        expected_stride = (2 * self.d_expert * self.d_head, 1, 2 * self.d_head)
        if (
            packed.device != self.W_gate.device
            or packed.dtype != self.W_gate.dtype
            or self.W_up.device != packed.device
            or self.W_up.dtype != packed.dtype
            or self.W_gate.data_ptr() != packed.data_ptr()
            or self.W_up.data_ptr() != packed.data_ptr() + self.d_head * packed.element_size()
            or self.W_gate.stride() != expected_stride
            or self.W_up.stride() != expected_stride
        ):
            self._owned_w13 = None
            return None
        return packed

    def prepare_owned_layout(self) -> None:
        """Own the fused W13 bank and keep owning it across device moves.

        A no-op on host and meta weights, where the fused path never runs.
        """

        if not _can_own_fused_w13(self.W_gate):
            return
        self._rebind_w13_to_owned_bank()
        self._owns_fused_layout = True

    def prepare_bf16_weights(self) -> None:
        """Materialize derived BF16 weights outside the inference hot path."""

        # Reload may mutate inference tensors without a version counter.
        self._bf16_packed_w13 = None
        self._bf16_packed_w13_key = None
        # Owning the bank *is* the materialization: it already holds the fused
        # layout the grouped GEMM reads, so it replaces the copying pack as well
        # as the separate gate and up banks.
        self.prepare_owned_layout()

    def _get_bf16_route_buffers(self, route_count: int, device: torch.device):
        buffers = self._bf16_route_buffers
        capacity = math.ceil((route_count + self.local_flatten_num_experts * 127) / 128) * 128
        if buffers is None or buffers[0].numel() != capacity or buffers[0].device != device:
            buffers = _allocate_bf16_route_buffers(route_count, self.local_flatten_num_experts, 128, device)
            self._bf16_route_buffers = buffers
        return buffers


_BF16_MOE_LEGACY_MIN_TOKENS = 4096
_Bf16V3SpecKey = tuple[
    torch.device,
    int,
    int,
    int,
    int,
    int,
    int,
    int,
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
]
_FAILED_BF16_V3_SPECS: set[_Bf16V3SpecKey] = set()


def _is_deterministic_bf16_v3_failure(exc: BaseException) -> bool:
    if isinstance(exc, NotImplementedError):
        return True
    if not HAS_TRITON:
        return False
    triton_err_types: list[type[BaseException]] = []
    runtime_errors = getattr(getattr(triton, "runtime", None), "errors", None)
    for name in ("OutOfResources", "PTXASError", "InterpreterError"):
        err_cls = getattr(runtime_errors, name, None)
        if isinstance(err_cls, type) and issubclass(err_cls, BaseException):
            triton_err_types.append(err_cls)
    compiler_errors = getattr(getattr(triton, "compiler", None), "errors", None)
    comp_err = getattr(compiler_errors, "CompilationError", None)
    if isinstance(comp_err, type) and issubclass(comp_err, BaseException):
        triton_err_types.append(comp_err)
    return bool(triton_err_types) and isinstance(exc, tuple(triton_err_types))


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


class Magi2MultiHeadMoE(BF16Magi2MultiHeadMoE):
    """CUDA experts with the upstream fused BF16 and routing paths."""

    _compute_topk_probs_and_indices = staticmethod(compute_topk_probs_and_indices)

    def _local_forward(self, x_heads: torch.Tensor) -> torch.Tensor:
        if (
            x_heads.device.type == "cuda"
            and x_heads.dtype == torch.bfloat16
            and os.environ.get("MAGI2_DETERMINISTIC", "0") != "1"
            and x_heads.shape[0] >= _BF16_MOE_CUDA_MIN_TOKENS
            and not torch.compiler.is_compiling()
        ):
            probabilities, indices = self._route(x_heads)
            if (
                isinstance(x_heads, torch.Tensor)
                and x_heads.is_cuda
                and _bf16_fused_moe_forward is _DEFAULT_BF16_FUSED_MOE_FORWARD
            ):
                packed_w13 = self._get_bf16_packed_w13()
                num_heads = int(x_heads.shape[1])
                if num_heads > 0 and packed_w13.shape[0] % num_heads == 0:
                    num_experts = int(packed_w13.shape[0]) // num_heads
                    if _bf16_twopass_v3_supported(x_heads.shape[0], num_heads, num_experts, self.top_k):
                        block_m, _, _ = _bf16_v3_configuration(x_heads.shape[0], self.d_expert)
                        v3_spec_key: _Bf16V3SpecKey = (
                            x_heads.device,
                            int(x_heads.shape[0]),
                            num_heads,
                            num_experts,
                            self.top_k,
                            self.d_head,
                            self.d_expert,
                            block_m,
                            tuple(x_heads.stride()),
                            tuple(packed_w13.stride()),
                            tuple(self.W_down.stride()),
                            tuple(probabilities.stride()),
                            tuple(indices.stride()),
                        )
                        if v3_spec_key not in _FAILED_BF16_V3_SPECS:
                            try:
                                return _bf16_twopass_v3_forward(
                                    x_heads,
                                    probabilities,
                                    indices,
                                    packed_w13,
                                    self.W_down,
                                )
                            except Exception as exc:
                                if torch.cuda.is_current_stream_capturing():
                                    raise
                                if _is_deterministic_bf16_v3_failure(exc):
                                    _FAILED_BF16_V3_SPECS.add(v3_spec_key)
                                logger.warning_once(
                                    "MAGI-2 BF16 v3 two-pass MoE kernel failed; falling back to default MoE path.",
                                )
            if x_heads.shape[0] >= _BF16_MOE_LEGACY_MIN_TOKENS or not _is_power_of_two(self.d_head):
                return _bf16_fused_moe_forward(
                    x_heads,
                    probabilities,
                    indices,
                    self._get_bf16_packed_w13(),
                    self.W_down,
                    self._get_bf16_route_buffers(x_heads.shape[0] * self.local_num_heads * self.top_k, x_heads.device),
                    config=_BF16_MOE_CONFIG,
                )
            gather_ids, sorted_probs, offsets = global_sort_routes(probabilities, indices, self.num_experts)
            return triton_mh_moe_forward(
                x_heads,
                gather_ids,
                sorted_probs,
                offsets,
                self.W_gate,
                self.W_up,
                self.W_down,
                deterministic=False,
            )
        probabilities, indices = self._route(x_heads)
        gather_ids, sorted_probs, offsets = global_sort_routes(probabilities, indices, self.num_experts)
        if x_heads.device.type == "cuda":
            return triton_mh_moe_forward(
                x_heads,
                gather_ids,
                sorted_probs,
                offsets,
                self.W_gate,
                self.W_up,
                self.W_down,
                deterministic=os.environ.get("MAGI2_DETERMINISTIC", "0") == "1",
            )
        return torch_mh_moe_forward(x_heads, gather_ids, sorted_probs, offsets, self.W_gate, self.W_up, self.W_down)


__all__ = [
    "Magi2MultiHeadMoE",
    "Magi2MultiHeadMoEConfig",
    "compute_topk_probs_and_indices",
    "global_sort_routes",
    "torch_mh_moe_forward",
    "triton_mh_moe_forward",
]

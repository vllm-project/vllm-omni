# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""BF16 paths from MAGI-2 MUSA bf79dd1a7, using token-major expert ids."""

import functools
from pathlib import Path

import torch

from vllm_omni.platforms import current_omni_platform

try:
    import tilelang
    import tilelang.language as T

    _HAS_TILELANG = True
except Exception:  # pragma: no cover
    tilelang = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _HAS_TILELANG = False

ROUTING_PAD = 32
_HELPER_H = str((Path(__file__).resolve().parent / "tl_atomic_helper.h").resolve())
_MUSA_MP31_CACHE: dict[int, bool] = {}
_COMPILED_KEYS: set[tuple[object, ...]] = set()


def _is_musa_mp31_or_newer(device: torch.device) -> bool:
    if device.type != "musa" or not current_omni_platform.is_musa():
        return False
    idx = 0 if device.index is None else int(device.index)
    cached = _MUSA_MP31_CACHE.get(idx)
    if cached is None:
        capability = current_omni_platform.get_device_capability(idx)
        cached = capability is not None and (capability.major, capability.minor) >= (3, 1)
        _MUSA_MP31_CACHE[idx] = cached
    return cached


def _is_stream_capturing() -> bool:
    return current_omni_platform.is_graph_capturing()


def is_magi2_tilelang_enabled(device: torch.device) -> bool:
    return _HAS_TILELANG and _is_musa_mp31_or_newer(device)


def _check_aligned_last_contig(tensor: torch.Tensor, align_elems: int) -> bool:
    if tensor.ndim < 2 or tensor.stride(-1) != 1:
        return False
    if tensor.storage_offset() % align_elems != 0:
        return False
    return all((s % align_elems) == 0 for s in tensor.stride()[:-1])


def _tl_float_dtype(dtype: torch.dtype):
    if dtype == torch.float32:
        return T.float32
    if dtype == torch.bfloat16:
        return T.bfloat16
    if dtype == torch.float16:
        return T.float16
    return None


def _tl_index_dtype(dtype: torch.dtype):
    if dtype == torch.int32:
        return T.int32
    if dtype == torch.int64:
        return T.int64
    return None


def _tl_jit_kwargs(*, fast_math: bool = False, include_helper: bool = False) -> dict:
    pass_configs = {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    }
    for key, val in (
        ("TL_ENABLE_FAST_MATH", fast_math),
        ("TL_ENABLE_LOWER_LDGSTG", True),
        ("TL_DISABLE_THREAD_STORAGE_SYNC", True),
        ("TL_ENABLE_MUSA_BURST", True),
        ("TL_ENABLE_REDUCE_BURST", True),
        ("TL_DISABLE_SAFE_MEMORY_ACCESS", True),
        ("TL_DISABLE_INDEX_TYPE_PROMOTION", True),
        ("TL_DISABLE_DATA_RACE_CHECK", True),
    ):
        if hasattr(tilelang.PassConfigKey, key):
            pass_configs[getattr(tilelang.PassConfigKey, key)] = val
    compile_flags = [
        "-O3",
        "-fno-signed-zeros",
        "-mllvm",
        "-mtgpu-if-convert=1",
        "-mllvm",
        "-misched=mtgpu-max-ilp",
        "-mllvm",
        "-mtgpu-tiny-offset-hint=1",
        "-mllvm",
        "-misched-recompute-slotindex=1",
    ]
    if include_helper:
        compile_flags.extend(["-include", _HELPER_H])
    return {"pass_configs": pass_configs, "compile_flags": compile_flags}


# ---------------------------------------------------------------------------
# 1. Fused sigmoid Top-K token-major routing + optional expert histogram
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=64)
def _build_tl_routing_topk_token_major(
    num_heads: int,
    num_experts: int,
    top_k: int,
    has_bias: bool,
    route_norm: bool,
    fuse_counts: bool,
    counts_stride: int = ROUTING_PAD,
    rows_per_cta: int = 8,
):
    elems_per_lane = num_experts // 32
    vec = 4 if (elems_per_lane % 4 == 0) else (2 if (elems_per_lane % 2 == 0) else 1)
    num_vecs = elems_per_lane // vec
    threads = rows_per_cta * 32
    num_tokens = T.dynamic("num_tokens")
    counts_numel = T.dynamic("counts_numel")

    @T.macro
    def _topk_body(logits, bias, weights, route_ids, counts, route_scale, norm_eps, blk_t, head):
        tid = T.get_thread_binding()
        warp_id = tid // 32
        lane = tid % 32
        tok = blk_t * rows_per_cta + warp_id

        bias_sh = T.alloc_shared((num_experts,), T.float32)
        if has_bias:
            for i in T.serial(T.ceildiv(num_experts, threads)):
                e_idx = i * threads + tid
                if e_idx < num_experts:
                    bias_sh[e_idx] = bias[head, e_idx]
            T.sync_threads()

        if tok < num_tokens:
            lg_vec = T.alloc_local((vec,), T.float32)
            sc_loc = T.alloc_local((elems_per_lane,), T.float32)
            cur_loc = T.alloc_local((elems_per_lane,), T.float32)
            sel_p = T.alloc_local((top_k,), T.float32)
            sel_i = T.alloc_local((top_k,), T.int32)

            col_base = lane * elems_per_lane
            for g in T.unroll(num_vecs):
                if vec > 1:
                    for v in T.vectorized(vec):
                        lg_vec[v] = logits[head, tok, col_base + g * vec + v]
                else:
                    lg_vec[0] = logits[head, tok, col_base + g]
                for v in T.unroll(vec):
                    idx_l = g * vec + v
                    sc = 1.0 / (1.0 + T.exp(-lg_vec[v]))
                    sc_loc[idx_l] = sc
                    bv = bias_sh[col_base + idx_l] if has_bias else 0.0
                    sv = sc + bv
                    cur_loc[idx_l] = T.if_then_else(sv == sv, sv, 3.4028234663852886e38)

            l1 = T.alloc_local((1,), T.float32)
            l1[0] = 0.0
            hbase = head * num_experts

            best_val = T.alloc_local((1,), T.float32)
            best_e = T.alloc_local((1,), T.int32)
            lane_p = T.alloc_local((1,), T.float32)

            for k in T.unroll(top_k):
                best_val[0] = cur_loc[0]
                best_e[0] = col_base
                for i in T.unroll(elems_per_lane - 1):
                    cand_v = cur_loc[i + 1]
                    is_better = cand_v > best_val[0]
                    best_val[0] = T.if_then_else(is_better, cand_v, best_val[0])
                    best_e[0] = T.if_then_else(is_better, col_base + i + 1, best_e[0])

                my_key = T.call_extern(
                    "uint64",
                    "magi2_tl_pack_f32_idx",
                    best_val[0],
                    best_e[0],
                    num_experts,
                )
                win_key = T.call_extern("uint64", "magi2_tl_warp_argmax_key", my_key)
                win_e = T.call_extern("int32", "magi2_tl_unpack_idx", win_key, num_experts)
                win_lane = win_e // elems_per_lane

                lane_p[0] = 0.0
                for i in T.unroll(elems_per_lane):
                    is_win = (col_base + i) == win_e
                    lane_p[0] = T.if_then_else(is_win, sc_loc[i], lane_p[0])
                    cur_loc[i] = T.if_then_else(is_win, -3.4028234663852886e38, cur_loc[i])
                win_p = T.shfl_sync(lane_p[0], win_lane, 32)
                sel_p[k] = win_p
                sel_i[k] = win_e + hbase
                l1[0] += T.abs(win_p)

            inv_denom = T.alloc_local((1,), T.float32)
            if route_norm:
                inv_denom[0] = route_scale / T.max(l1[0], norm_eps)
            else:
                inv_denom[0] = route_scale

            for k in T.unroll(top_k):
                if lane == k:
                    ind_k = sel_i[k]
                    weights[tok, head, k] = sel_p[k] * inv_denom[0]
                    route_ids[tok, head, k] = ind_k
                    if fuse_counts:
                        T.atomic_add(counts[ind_k * counts_stride], T.int32(1))

    if has_bias:

        @tilelang.jit(**_tl_jit_kwargs(include_helper=True))
        def routing_topk_bias_tl_kernel(
            logits: T.Tensor((num_heads, num_tokens, num_experts), T.float32),
            bias: T.Tensor((num_heads, num_experts), T.float32),
            weights: T.Tensor((num_tokens, num_heads, top_k), T.float32),
            route_ids: T.Tensor((num_tokens, num_heads, top_k), T.int32),
            counts: T.Tensor((counts_numel,), T.int32),
            route_scale: T.float32,
            norm_eps: T.float32,
        ):
            with T.Kernel(T.ceildiv(num_tokens, rows_per_cta), num_heads, threads=threads) as (blk_t, head):
                _topk_body(logits, bias, weights, route_ids, counts, route_scale, norm_eps, blk_t, head)

        return routing_topk_bias_tl_kernel

    @tilelang.jit(**_tl_jit_kwargs(include_helper=True))
    def routing_topk_nobias_tl_kernel(
        logits: T.Tensor((num_heads, num_tokens, num_experts), T.float32),
        weights: T.Tensor((num_tokens, num_heads, top_k), T.float32),
        route_ids: T.Tensor((num_tokens, num_heads, top_k), T.int32),
        counts: T.Tensor((counts_numel,), T.int32),
        route_scale: T.float32,
        norm_eps: T.float32,
    ):
        with T.Kernel(T.ceildiv(num_tokens, rows_per_cta), num_heads, threads=threads) as (blk_t, head):
            _topk_body(logits, logits, weights, route_ids, counts, route_scale, norm_eps, blk_t, head)

    return routing_topk_nobias_tl_kernel


def tl_route_topk_token_major_fused(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    dense_bias: torch.Tensor | None,
    weights_out: torch.Tensor,
    route_ids_out: torch.Tensor,
    hist_buf: torch.Tensor | None,
    route_norm: bool,
    norm_eps: float,
    route_scale: float,
) -> bool:
    if not is_magi2_tilelang_enabled(router_logits.device):
        return False
    heads, num_tokens, num_experts = router_logits.shape
    if (
        num_tokens <= 0
        or num_experts < 32
        or num_experts > 512
        or num_experts % 32 != 0
        or not (1 <= top_k <= 32)
        or router_logits.dtype != torch.float32
        or not router_logits.is_contiguous()
    ):
        return False
    has_bias = dense_bias is not None
    if has_bias and (
        dense_bias.dtype != torch.float32  # type: ignore[union-attr]
        or not dense_bias.is_contiguous()  # type: ignore[union-attr]
        or dense_bias.shape != (heads, num_experts)  # type: ignore[union-attr]
    ):
        return False
    fuse_counts = hist_buf is not None
    if fuse_counts and (
        hist_buf.dtype != torch.int32  # type: ignore[union-attr]
        or not hist_buf.is_contiguous()  # type: ignore[union-attr]
    ):
        return False

    key = ("route_topk", heads, num_experts, top_k, has_bias, bool(route_norm), fuse_counts)
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False

    counts_arg = hist_buf.view(-1) if fuse_counts else route_ids_out.view(-1)  # type: ignore[union-attr]
    kern = _build_tl_routing_topk_token_major(
        num_heads=heads,
        num_experts=num_experts,
        top_k=top_k,
        has_bias=has_bias,
        route_norm=bool(route_norm),
        fuse_counts=fuse_counts,
    )
    if has_bias:
        kern(
            router_logits,
            dense_bias,
            weights_out.view(num_tokens, heads, top_k),
            route_ids_out.view(num_tokens, heads, top_k),
            counts_arg,
            float(route_scale),
            float(norm_eps),
        )
    else:
        kern(
            router_logits,
            weights_out.view(num_tokens, heads, top_k),
            route_ids_out.view(num_tokens, heads, top_k),
            counts_arg,
            float(route_scale),
            float(norm_eps),
        )
    _COMPILED_KEYS.add(key)
    return True


@functools.lru_cache(maxsize=64)
def _build_tl_qkv_norm_rope_ulysses_pack_bf16(
    world_size: int,
    hq_local: int,
    hkv_local: int,
    num_modality: int,
    rope_half: int,
    norm_w_dtype: torch.dtype,
    inv_dtype: torch.dtype,
    mod_dtype: torch.dtype,
    rows_per_cta: int = 16,
):
    hq_total = world_size * hq_local
    hkv_total = world_size * hkv_local
    fused_local = hq_local + 2 * hkv_local
    total_qkv_cols = (hq_total + 2 * hkv_total) * 128
    rope_dim = max(2 * rope_half, 2)
    multi_mod = num_modality > 1
    w_rows = max(num_modality, 1)
    nw_ty = _tl_float_dtype(norm_w_dtype)
    nw_vec = 4 if norm_w_dtype == torch.float32 else 8
    nw_groups = 8 // nw_vec
    inv_ty = _tl_index_dtype(inv_dtype)
    mod_ty = _tl_index_dtype(mod_dtype)

    lanes_per_row = 16
    vec = 8
    threads = rows_per_cta * lanes_per_row

    num_tokens = T.dynamic("num_tokens")
    stride_qkv_t = T.dynamic("stride_qkv_t")
    stride_rope_t = T.dynamic("stride_rope_t")

    @tilelang.jit(**_tl_jit_kwargs())
    def qkv_norm_rope_pack_tl_kernel(
        qkv: T.StridedTensor((num_tokens, total_qkv_cols), (stride_qkv_t, 1), T.bfloat16),
        q_norm_w: T.Tensor((w_rows, 128), nw_ty),
        k_norm_w: T.Tensor((w_rows, 128), nw_ty),
        inv_perm: T.Tensor((num_tokens,), inv_ty),
        perm_mod: T.Tensor((num_tokens,), mod_ty),
        rope: T.StridedTensor((num_tokens, rope_dim), (stride_rope_t, 1), T.float32),
        packed_out: T.Tensor((world_size, num_tokens, fused_local, 128), T.bfloat16),
        eps: T.float32,
    ):
        with T.Kernel(T.ceildiv(num_tokens, rows_per_cta), world_size, fused_local, threads=threads) as (
            pid_b,
            pid_r,
            pid_wh,
        ):
            T.assume(stride_qkv_t % vec == 0)
            tid = T.get_thread_binding()
            r_in_blk = tid // lanes_per_row
            lane = tid % lanes_per_row
            warp_lane = tid % 32
            col_base = lane * vec
            tok_u = pid_b * rows_per_cta + r_in_blk

            x_loc = T.alloc_local((vec,), T.bfloat16)
            w_loc = T.alloc_local((vec,), nw_ty)
            o_loc = T.alloc_local((vec,), T.bfloat16)
            xf_loc = T.alloc_local((vec,), T.float32)
            pf_loc = T.alloc_local((vec,), T.float32)

            if pid_wh >= hq_local + hkv_local:
                if tok_u < num_tokens:
                    src_tok_v = T.alloc_var(T.int32, T.cast(inv_perm[tok_u], T.int32))
                    vh = pid_wh - hq_local - hkv_local
                    head_col_v = T.alloc_var(T.int32, (hq_total + hkv_total + pid_r * hkv_local + vh) * 128 + col_base)
                    for vi in T.vectorized(vec):
                        x_loc[vi] = qkv[src_tok_v, head_col_v + vi]
                    for vi in T.vectorized(vec):
                        packed_out[pid_r, tok_u, pid_wh, col_base + vi] = x_loc[vi]
            else:
                for vi in T.unroll(vec):
                    xf_loc[vi] = 0.0
                if tok_u < num_tokens:
                    src_tok = T.alloc_var(T.int32, T.cast(inv_perm[tok_u], T.int32))
                    head_off = T.alloc_var(
                        T.int32,
                        T.if_then_else(
                            pid_wh < hq_local,
                            pid_r * hq_local + pid_wh,
                            hq_total + pid_r * hkv_local + (pid_wh - hq_local),
                        ),
                    )
                    head_col = T.alloc_var(T.int32, head_off * 128 + col_base)
                    for vi in T.vectorized(vec):
                        x_loc[vi] = qkv[src_tok, head_col + vi]

                    sq = T.alloc_local((1,), T.float32)
                    sq[0] = 0.0
                    for vi in T.unroll(vec):
                        fv = T.cast(x_loc[vi], T.float32)
                        xf_loc[vi] = fv
                        sq[0] += fv * fv
                    for offset in T.unroll(4):
                        sq[0] += T.shfl_xor(sq[0], 8 >> offset)
                    inv_rms = T.rsqrt(sq[0] * (1.0 / 128.0) + eps)

                    mod_id = T.alloc_var(T.int32, T.cast(perm_mod[src_tok], T.int32) if multi_mod else 0)
                    if pid_wh < hq_local:
                        for g in T.unroll(nw_groups):
                            for vi in T.vectorized(nw_vec):
                                w_loc[g * nw_vec + vi] = q_norm_w[mod_id, col_base + g * nw_vec + vi]
                    else:
                        for g in T.unroll(nw_groups):
                            for vi in T.vectorized(nw_vec):
                                w_loc[g * nw_vec + vi] = k_norm_w[mod_id, col_base + g * nw_vec + vi]

                    for vi in T.unroll(vec):
                        xf_loc[vi] = xf_loc[vi] * inv_rms * T.cast(w_loc[vi], T.float32)

                if rope_half == 0:
                    if tok_u < num_tokens:
                        for vi in T.unroll(vec):
                            o_loc[vi] = T.cast(xf_loc[vi], T.bfloat16)
                        for vi in T.vectorized(vec):
                            packed_out[pid_r, tok_u, pid_wh, col_base + vi] = o_loc[vi]
                elif rope_half % vec == 0:
                    delta_lane = rope_half // vec
                    partner_sub = T.if_then_else(
                        lane < delta_lane,
                        lane + delta_lane,
                        T.if_then_else(lane < 2 * delta_lane, lane - delta_lane, lane),
                    )
                    partner_wlane = (warp_lane // 16) * 16 + partner_sub
                    for vi in T.unroll(vec):
                        pf_loc[vi] = T.shfl_sync(xf_loc[vi], partner_wlane, 32)
                    if tok_u < num_tokens:
                        if lane < delta_lane:
                            for vi in T.unroll(vec):
                                c = col_base + vi
                                s_v = rope[tok_u, c]
                                c_v = rope[tok_u, rope_half + c]
                                o_loc[vi] = T.cast(xf_loc[vi] * c_v - pf_loc[vi] * s_v, T.bfloat16)
                        elif lane < 2 * delta_lane:
                            for vi in T.unroll(vec):
                                j = col_base + vi - rope_half
                                s_v = rope[tok_u, j]
                                c_v = rope[tok_u, rope_half + j]
                                o_loc[vi] = T.cast(xf_loc[vi] * c_v + pf_loc[vi] * s_v, T.bfloat16)
                        else:
                            for vi in T.unroll(vec):
                                o_loc[vi] = T.cast(xf_loc[vi], T.bfloat16)
                        for vi in T.vectorized(vec):
                            packed_out[pid_r, tok_u, pid_wh, col_base + vi] = o_loc[vi]
                else:
                    x_sh = T.alloc_shared((rows_per_cta, 128), T.float32)
                    if tok_u < num_tokens:
                        for vi in T.vectorized(vec):
                            x_sh[r_in_blk, col_base + vi] = xf_loc[vi]
                    T.sync_threads()
                    if tok_u < num_tokens:
                        for vi in T.unroll(vec):
                            c = col_base + vi
                            if c < rope_half:
                                o_loc[vi] = T.cast(
                                    xf_loc[vi] * rope[tok_u, rope_half + c]
                                    - x_sh[r_in_blk, c + rope_half] * rope[tok_u, c],
                                    T.bfloat16,
                                )
                            elif c < 2 * rope_half:
                                j = c - rope_half
                                o_loc[vi] = T.cast(
                                    xf_loc[vi] * rope[tok_u, rope_half + j] + x_sh[r_in_blk, j] * rope[tok_u, j],
                                    T.bfloat16,
                                )
                            else:
                                o_loc[vi] = T.cast(xf_loc[vi], T.bfloat16)
                        for vi in T.vectorized(vec):
                            packed_out[pid_r, tok_u, pid_wh, col_base + vi] = o_loc[vi]

    return qkv_norm_rope_pack_tl_kernel


def tl_qkv_norm_rope_ulysses_pack(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    inv_permute_mapping: torch.Tensor,
    permuted_modality_mapping: torch.Tensor,
    rope: torch.Tensor,
    packed_out: torch.Tensor,
    *,
    world_size: int,
    hq_local: int,
    hkv_local: int,
    num_modality: int,
    eps: float,
) -> bool:
    if not is_magi2_tilelang_enabled(qkv.device):
        return False
    rope_dim = int(rope.shape[-1])
    w_rows = max(num_modality, 1)
    if (
        qkv.dtype != torch.bfloat16
        or packed_out.dtype != torch.bfloat16
        or q_norm_w.dtype != k_norm_w.dtype
        or _tl_float_dtype(q_norm_w.dtype) is None
        or _tl_index_dtype(inv_permute_mapping.dtype) is None
        or _tl_index_dtype(permuted_modality_mapping.dtype) is None
        or rope.dtype != torch.float32
        or rope_dim <= 0
        or rope_dim > 128
        or rope_dim % 2 != 0
        or q_norm_w.numel() != w_rows * 128
        or k_norm_w.numel() != w_rows * 128
        or not _check_aligned_last_contig(qkv, 8)
        or rope.stride(-1) != 1
        or not (
            q_norm_w.is_contiguous()
            and k_norm_w.is_contiguous()
            and inv_permute_mapping.is_contiguous()
            and permuted_modality_mapping.is_contiguous()
            and packed_out.is_contiguous()
        )
    ):
        return False

    rope_half = rope_dim // 2
    key = (
        "qkv_norm_rope_pack",
        world_size,
        hq_local,
        hkv_local,
        num_modality,
        rope_half,
        q_norm_w.dtype,
        inv_permute_mapping.dtype,
        permuted_modality_mapping.dtype,
    )
    if key not in _COMPILED_KEYS and _is_stream_capturing():
        return False

    kern = _build_tl_qkv_norm_rope_ulysses_pack_bf16(
        world_size=world_size,
        hq_local=hq_local,
        hkv_local=hkv_local,
        num_modality=num_modality,
        rope_half=rope_half,
        norm_w_dtype=q_norm_w.dtype,
        inv_dtype=inv_permute_mapping.dtype,
        mod_dtype=permuted_modality_mapping.dtype,
    )
    kern(
        qkv,
        q_norm_w.view(w_rows, 128),
        k_norm_w.view(w_rows, 128),
        inv_permute_mapping,
        permuted_modality_mapping,
        rope,
        packed_out,
        float(eps),
    )
    _COMPILED_KEYS.add(key)
    return True

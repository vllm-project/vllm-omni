# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU QKV post-processing for MAGI-2 and MAGI-2 Preview."""

import math
from functools import cache
from typing import TYPE_CHECKING

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms.npu import is_a5

from ...common_layers import ModalityDispatcher
from .normalization import MultiModalityRMSNorm

if TYPE_CHECKING:
    from ...modeling import ForwardContext, Magi2Attention, Magi2RMSNorm

_MAX_GRID = 65535
_cann = getattr(getattr(tl, "extra", None), "cann", None) if HAS_TRITON else None
_extension = getattr(_cann, "extension", None)
extract_slice = getattr(_extension, "extract_slice", None)
insert_slice = getattr(_extension, "insert_slice", None)


def _has_ascend_triton() -> bool:
    return extract_slice is not None and insert_slice is not None and "ascend" in triton.backends.backends


@triton.jit
def _residual(a, b, c):
    """Compute a*b-c with a Dekker split to retain low-order product bits."""
    ah = ((a.to(tl.int32, bitcast=True) + 2048) & -4096).to(tl.float32, bitcast=True)
    bh = ((b.to(tl.int32, bitcast=True) + 2048) & -4096).to(tl.float32, bitcast=True)
    al = a - ah
    bl = b - bh
    return (((ah * bh - c) + ah * bl) + al * bh) + al * bl


@triton.jit
def _norm_rotate(x_ptr, w_ptr, y_ptr, sin, cos, eps: tl.constexpr):
    """Compensate FP32 RMS scale rounding, then rotate channels 0:48 against 48:96."""
    d = tl.arange(0, 128)
    offsets = tl.arange(0, 24)[:, None] * 128 + d[None, :]
    x = tl.load(x_ptr + offsets).to(tl.float32)
    gamma = tl.load(w_ptr + d).to(tl.float32) + 1.0
    s = tl.sum(x * x, axis=1) / 128.0 + eps
    r = 1.0 / s
    y0 = tl.sqrt(r)
    sigma = -0.5 * _residual(s, r, tl.full((24,), 1.0, tl.float32))
    tau = _residual(y0, y0, r)
    correction = sigma - 0.5 * s * tau
    inv = y0 + y0 * correction
    z = (x * inv[:, None]) * gamma[None, :]
    a = extract_slice(z, offsets=(0, 0), sizes=(24, 48), strides=(1, 1))
    b = extract_slice(z, offsets=(0, 48), sizes=(24, 48), strides=(1, 1))
    lo = a * cos[None, :] - b * sin[None, :]
    hi = b * cos[None, :] + a * sin[None, :]
    y = insert_slice(z, lo, offsets=(0, 0), sizes=(24, 48), strides=(1, 1))
    y = insert_slice(y, hi, offsets=(0, 48), sizes=(24, 48), strides=(1, 1))
    tl.store(y_ptr + offsets, y.to(tl.bfloat16))


@triton.jit
def _magi2_norm_rope(
    x_ptr,
    wq_ptr,
    wk_ptr,
    rope_ptr,
    inv_ptr,
    mods_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    num_tokens,
    token_offset,
    multi: tl.constexpr,
    eps: tl.constexpr,
):
    """Read grouped row inv[t] using the angle and modality at original row t.

    Check indices on device to keep indirect reads in bounds without a host sync.
    """
    t = tl.program_id(0) + token_offset
    src = tl.load(inv_ptr + t).to(tl.int32)
    src = tl.where((src >= 0) & (src < num_tokens), src, 0)
    m = 0
    if multi:
        m = tl.load(mods_ptr + t).to(tl.int32)
        m = tl.where((m >= 0) & (m < 3), m, 0)
    j = tl.arange(0, 48)
    sin = tl.load(rope_ptr + t * 96 + j)
    cos = tl.load(rope_ptr + t * 96 + 48 + j)
    x = x_ptr + src * 9216
    _norm_rotate(x, wq_ptr + m * 128, q_ptr + t * 3072, sin, cos, eps)
    _norm_rotate(x + 3072, wk_ptr + m * 128, k_ptr + t * 3072, sin, cos, eps)
    i = tl.arange(0, 3072)
    tl.store(v_ptr + t * 3072 + i, tl.load(x + 6144 + i))


def try_fused_qkv(
    qkv: torch.Tensor,
    rope: torch.Tensor,
    dispatcher: ModalityDispatcher,
    q_norm: MultiModalityRMSNorm,
    k_norm: MultiModalityRMSNorm,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Read grouped QKV and emit original-order THD tensors, or defer to the existing path.

    Only output rows are split across launches because the inverse permutation can
    read any input row.
    """
    if (
        not _has_ascend_triton()
        or qkv.ndim != 2
        or torch.is_grad_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or not is_a5(qkv.device)
    ):
        return None

    import torch_npu

    inv, mods = dispatcher.inv_permute_mapping, dispatcher.modality_mapping
    wq, wk = q_norm.weight, k_norm.weight
    n = qkv.size(0)
    max_rows_int32 = (2**31 - 1) // 9216
    if not (
        0 < n <= max_rows_int32
        and qkv.shape == (n, 9216)
        and qkv.dtype == dtype == torch.bfloat16
        and rope.shape == (n, 96)
        and rope.dtype == wq.dtype == wk.dtype == torch.float32
        and inv.shape == mods.shape == (n,)
        and inv.dtype in (torch.int32, torch.int64)
        and mods.dtype in (torch.int32, torch.int64)
        and dispatcher.num_modalities == len(dispatcher.group_size_cpu) == 3
        and q_norm.num_patterns == k_norm.num_patterns == 1
        and q_norm.dim == k_norm.dim == 128
        and q_norm.out_dtype == k_norm.out_dtype == torch.float32
        and q_norm.num_modality == k_norm.num_modality in (1, 3)
        and wq.shape == wk.shape == (q_norm.num_modality * 128,)
        and q_norm.eps == k_norm.eps
        and math.isfinite(q_norm.eps)
        and q_norm.eps > 0
        and all(
            t.device == qkv.device
            and t.layout == torch.strided
            and t.is_contiguous()
            and torch_npu.get_npu_format(t) == 2
            for t in (qkv, rope, inv, mods, wq, wk)
        )
    ):
        return None

    q, k, v = (qkv.new_empty((n, 24, 128)) for _ in range(3))
    with torch.npu.device(qkv.device):
        for offset in range(0, n, _MAX_GRID):
            grid = (min(n - offset, _MAX_GRID),)
            _magi2_norm_rope[grid](
                qkv, wq, wk, rope, inv, mods, q, k, v, n, offset, q_norm.num_modality == 3, q_norm.eps
            )
    return q, k, v


@cache
def _npu_fused_norm_rope_supports_fp32_gamma(heads: int, groups: int, dim: int, rotary_dim: int) -> bool:
    """Older SDKs export the same V2 API but reject FP32 gamma on the packed path."""
    qkv = torch.empty(1, heads + 2 * groups, dim, device="meta", dtype=torch.bfloat16)
    gamma = torch.empty(dim, device="meta", dtype=torch.float32)
    phase = torch.empty(1, rotary_dim // 2, device="meta", dtype=torch.float32)
    try:
        from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

        eagle_split_norm_rope_concat_v2(
            qkv,
            gamma,
            gamma,
            phase,
            phase,
            split_sizes=[heads, groups, groups],
            norm_type=3,
            rope_mode=1,
            rotary_dim=[rotary_dim],
            output_bnsd=False,
            norm_out_fp32=True,
        )
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return False
    return True


def npu_fused_norm_rope_supported(attention: "Magi2Attention", qkv: torch.Tensor, rope: torch.Tensor) -> bool:
    """Check hardware, local tensor layout and the installed MindIE-SD operator contract."""
    if torch.is_grad_enabled() or not is_a5(qkv.device):
        return False

    heads, groups, dim = attention.num_heads_q, attention.num_heads_kv, attention.head_dim
    q_norm, k_norm = attention.q_norm, attention.k_norm
    return (
        qkv.ndim == 3
        and qkv.shape[0] > 0
        and qkv.shape[1:] == (heads + 2 * groups, dim)
        and qkv.numel() <= torch.iinfo(torch.int32).max
        and rope.ndim == 2
        and rope.shape[0] == qkv.shape[0]
        and rope.dtype == q_norm.weight.dtype == k_norm.weight.dtype == torch.float32
        and q_norm.eps == k_norm.eps
        and _npu_fused_norm_rope_supports_fp32_gamma(heads, groups, dim, rope.shape[-1])
    )


def npu_fused_norm_rope(
    attention: "Magi2Attention", qkv: torch.Tensor, rope: torch.Tensor, ctx: "ForwardContext"
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run MindIE-SD Eagle V2 on sequence-ordered MAGI-2 QKV when supported."""
    from mindiesd.fused_ops import eagle_split_norm_rope_concat_v2

    q_norm, k_norm = attention.q_norm, attention.k_norm
    dim = attention.head_dim
    if ctx.freqs_cache is None or ctx.freqs_cache[0] is not rope:
        sin, cos = rope.chunk(2, dim=-1)
        ctx.freqs_cache = (rope, cos.contiguous(), sin.contiguous())
    _, cos, sin = ctx.freqs_cache

    gq = q_norm.weight.view(-1, dim)
    gk = k_norm.weight.view(-1, dim)
    if q_norm.num_modality == 1:
        return eagle_split_norm_rope_concat_v2(
            qkv,
            gq[0],
            gk[0],
            cos,
            sin,
            split_sizes=[attention.num_heads_q, attention.num_heads_kv, attention.num_heads_kv],
            norm_type=3,
            rope_mode=1,
            rotary_dim=[rope.shape[-1]],
            epsilon=q_norm.eps,
            output_bnsd=False,
            norm_out_fp32=True,
        )

    outputs = []
    start = 0
    for kind, length in ctx.seq_runs:
        part = slice(start, start + length)
        outputs.append(
            eagle_split_norm_rope_concat_v2(
                qkv[part],
                gq[kind],
                gk[kind],
                cos[part],
                sin[part],
                split_sizes=[attention.num_heads_q, attention.num_heads_kv, attention.num_heads_kv],
                norm_type=3,
                rope_mode=1,
                rotary_dim=[rope.shape[-1]],
                epsilon=q_norm.eps,
                output_bnsd=False,
                norm_out_fp32=True,
            )
        )
        start += length
    if len(outputs) == 1:
        return outputs[0]
    q, k, v = zip(*outputs, strict=True)
    return torch.cat(q), torch.cat(k), torch.cat(v)


def npu_qk_norm_in_sequence_order(x: torch.Tensor, norm: "Magi2RMSNorm", ctx: "ForwardContext") -> torch.Tensor:
    """Apply NPU RMSNorm with shared gamma or the original gamma for each modality run."""
    weight, sizes = norm.weight, ctx.sizes
    if norm.num_modality > 1 and x.shape[0]:
        gamma = weight.view(norm.num_modality, -1)
        weight = torch.stack([gamma[kind] for kind, _ in ctx.seq_runs])
        sizes = [length for _, length in ctx.seq_runs]
    return MultiModalityRMSNorm.forward_sorted(x, weight, sizes, norm.eps, norm.out_dtype)

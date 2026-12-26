# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from functools import cache

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


@cache
def _device_name(device_index: int) -> str:
    return torch.npu.get_device_name(device_index)


def is_atlas_a2(device_index: int | None = None) -> bool:
    npu = getattr(torch, "npu", None)
    if npu is None:
        return False
    try:
        if not npu.is_available():
            return False
        name = _device_name(npu.current_device() if device_index is None else device_index)
    except (RuntimeError, OSError):
        return False
    return isinstance(name, str) and name.startswith("Ascend910B")


def _available(device_index: int | None) -> bool:
    return HAS_TRITON and "ascend" in getattr(triton.backends, "backends", {}) and is_atlas_a2(device_index)


def can_fuse_swiglu(hidden_states: torch.Tensor) -> bool:
    return (
        hidden_states.device.type == "npu"
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.ndim == 3
        and hidden_states.shape[0] == 1
        and hidden_states.shape[1] >= 2048
        and hidden_states.shape[2] == 4096
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and _available(hidden_states.device.index)
    )


@triton.jit
def _swiglu_kernel(gate, up, output, block: tl.constexpr):
    offsets = tl.program_id(0) * block + tl.arange(0, block)
    g = tl.load(gate + offsets).to(tl.float32)
    u = tl.load(up + offsets).to(tl.float32)
    # Preserve the rounding at the original SiLU output before multiplying.
    activated = (g / (1 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    tl.store(output + offsets, activated * u)


def swiglu_inplace(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Consume a fresh gate projection; leave the independent up projection intact."""
    import torch_npu

    if (
        gate.numel() == 0
        or gate.ndim == 0
        or gate.device.type != "npu"
        or gate.shape != up.shape
        or gate.dtype != torch.bfloat16
        or up.dtype != torch.bfloat16
        or gate.device != up.device
        or not gate.is_contiguous()
        or not up.is_contiguous()
        or gate.shape[-1] != 12288
        or torch_npu.get_npu_format(gate) != 2
        or torch_npu.get_npu_format(up) != 2
    ):
        return torch.nn.functional.silu(gate, inplace=True).mul_(up)
    # Width 12288 guarantees full 4096-element tiles. Omitting a length
    # argument lets all eligible sequence lengths share one compiled kernel.
    _swiglu_kernel[(gate.numel() // 4096,)](gate, up, gate, 4096)
    return gate


_QK_ROPE_HEAD_DIM = 128
_QK_ROPE_MIN_TOKENS = 256


def _can_view_as_pairs(tensor: torch.Tensor) -> bool:
    """Check the alignment and strides required by BF16 view(torch.int32)."""
    return (
        tensor.is_contiguous()
        and tensor.storage_offset() % 2 == 0
        and tensor.stride(-1) == 1
        and all(stride % 2 == 0 for stride in tensor.stride()[:-1])
    )


@triton.jit
def _unpack_bf16_pair(packed):
    even = (packed << 16).to(tl.float32, bitcast=True)
    odd = (packed & -65536).to(tl.float32, bitcast=True)
    return even, odd


@triton.jit
def _pack_bf16_pair(even, odd):
    e_bits = (even.to(tl.bfloat16).to(tl.float32).to(tl.int32, bitcast=True) >> 16) & 0xFFFF
    o_bits = odd.to(tl.bfloat16).to(tl.float32).to(tl.int32, bitcast=True) & -65536
    return e_bits | o_bits


@triton.jit
def _qk_norm_rope_packed_kernel(
    qkv_ptr,
    wq_ptr,
    wk_ptr,
    freqs_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    seq_len,
    heads: tl.constexpr,
    half_dim: tl.constexpr,
    eps: tl.constexpr,
    freq_batched: tl.constexpr,
):
    """RMSNorm + interleaved RoPE straight from packed BF16 QKV.

    QKV and weight pointers address pairs of BF16 values as int32. Each
    lane holds one ``(even, odd)`` BF16 pair and rotates it in FP32 without
    any cross-lane shuffle. ``q_out``/``k_out``/``v_out`` are contiguous
    ``[B, S, heads, 2 * half_dim]`` BF16 outputs.
    Match the A2 RMSNorm reduction by pairing lanes 64 elements apart,
    then combining adjacent pairs before reducing the final 32 values.
    """
    token = tl.program_id(0).to(tl.int64)
    heads_idx = tl.arange(0, heads)
    pairs = tl.arange(0, half_dim)
    head_dim: tl.constexpr = half_dim * 2
    qkv_size: tl.constexpr = heads * half_dim
    offsets = heads_idx[:, None] * half_dim + pairs[None, :]
    qkv_base = token * (3 * qkv_size)
    out_offsets = token * qkv_size + offsets

    if freq_batched:
        freq_token = token
    else:
        freq_token = token % seq_len
    freq_offsets = freq_token * head_dim + 2 * pairs
    cos = tl.load(freqs_ptr + freq_offsets)
    sin = tl.load(freqs_ptr + freq_offsets + 1)

    for part in tl.static_range(2):
        weight = wq_ptr if part == 0 else wk_ptr
        output = q_out_ptr if part == 0 else k_out_ptr
        w_e, w_o = _unpack_bf16_pair(tl.load(weight + pairs))
        x_e, x_o = _unpack_bf16_pair(tl.load(qkv_ptr + qkv_base + part * qkv_size + offsets))
        x_ss = tl.sum(
            tl.sum(tl.reshape(x_e * x_e, (heads, 2, half_dim // 2)), 1)
            + tl.sum(tl.reshape(x_o * x_o, (heads, 2, half_dim // 2)), 1),
            1,
        )
        x_inv = tl.rsqrt(x_ss / head_dim + eps)
        x_ne = (x_e * x_inv[:, None] * w_e[None, :]).to(tl.bfloat16).to(tl.float32)
        x_no = (x_o * x_inv[:, None] * w_o[None, :]).to(tl.bfloat16).to(tl.float32)
        x_re = x_ne * cos[None, :] - x_no * sin[None, :]
        x_ro = x_ne * sin[None, :] + x_no * cos[None, :]
        tl.store(output + out_offsets, _pack_bf16_pair(x_re, x_ro))

    tl.store(v_out_ptr + out_offsets, tl.load(qkv_ptr + qkv_base + 2 * qkv_size + offsets))


def can_fuse_qk_norm_rope(
    qkv: torch.Tensor,
    weight_q: torch.Tensor | None,
    weight_k: torch.Tensor | None,
    freqs: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> bool:
    if (
        qkv.device.type != "npu"
        or qkv.dtype != torch.bfloat16
        or qkv.ndim != 3
        or not _can_view_as_pairs(qkv)
        or qkv.numel() == 0
        or head_dim != _QK_ROPE_HEAD_DIM
        or num_kv_heads != num_heads
        or not 1 <= num_heads <= 32
        or (num_heads & (num_heads - 1)) != 0
        or qkv.shape[-1] != 3 * num_heads * head_dim
        or qkv.shape[0] * qkv.shape[1] < _QK_ROPE_MIN_TOKENS
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not _available(qkv.device.index)
    ):
        return False
    for weight in (weight_q, weight_k):
        if (
            weight is None
            or weight.device != qkv.device
            or weight.dtype != qkv.dtype
            or weight.shape != (head_dim,)
            or not _can_view_as_pairs(weight)
        ):
            return False
    batch, seq, _ = qkv.shape
    pair_dim = head_dim // 2
    if (
        freqs.device != qkv.device
        or freqs.dtype != torch.complex64
        or not freqs.is_contiguous()
        or freqs.is_conj()
        or freqs.is_neg()
        or freqs.ndim not in (2, 3)
        or (freqs.ndim == 2 and freqs.shape != (seq, pair_dim))
        or (freqs.ndim == 3 and freqs.shape != (batch, seq, pair_dim))
    ):
        return False
    import torch_npu

    return (
        torch_npu.get_npu_format(qkv) == 2
        and torch_npu.get_npu_format(weight_q) == 2
        and torch_npu.get_npu_format(weight_k) == 2
    )


def fused_qk_norm_rope(
    qkv: torch.Tensor,
    weight_q: torch.Tensor,
    weight_k: torch.Tensor,
    freqs: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Fuse Q/K RMSNorm, BF16 rounding and interleaved FP32 RoPE on packed QKV.

    Returns contiguous ``(query, key, value)`` in ``[B, S, heads, head_dim]``
    or ``None`` when the inputs must take the reference path.
    """
    if not can_fuse_qk_norm_rope(qkv, weight_q, weight_k, freqs, num_heads, num_kv_heads, head_dim):
        return None
    batch, seq, _ = qkv.shape
    query = torch.empty((batch, seq, num_heads, head_dim), dtype=qkv.dtype, device=qkv.device)
    key = torch.empty_like(query)
    value = torch.empty_like(query)
    _qk_norm_rope_packed_kernel[(batch * seq,)](
        qkv.view(torch.int32),
        weight_q.view(torch.int32),
        weight_k.view(torch.int32),
        torch.view_as_real(freqs),
        query.view(torch.int32),
        key.view(torch.int32),
        value.view(torch.int32),
        seq,
        heads=num_heads,
        half_dim=head_dim // 2,
        eps=eps,
        freq_batched=freqs.ndim == 3,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return query, key, value

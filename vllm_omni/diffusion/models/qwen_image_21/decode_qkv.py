# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen-Image 2.1 compiled BF16 decode for a single unpadded target on SM90."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

if HAS_TRITON:

    @triton.jit
    def _decode_qkv_kernel(
        qkv,
        q_weight,
        k_weight,
        freqs,
        prefix_k,
        prefix_v,
        query,
        key,
        value,
        length,
        prefix_len,
        eps: tl.constexpr,
    ):
        # Each program handles all 32 heads of one token. Programs in the
        # first group normalize Q or K and write directly into the final
        # attention layout, leaving space for the cached rows of K.
        pid = tl.program_id(0)
        if pid < 2 * length:
            token = pid // 2
            head = tl.arange(0, 32)
            col = tl.arange(0, 128)
            offset = head[:, None] * 128 + col[None, :]
            plane = pid % 2
            x = tl.load(qkv + (token * 3 + plane) * 4096 + offset).to(tl.float32)
            if plane == 0:
                weight = tl.load(q_weight + col).to(tl.float32)
                dest = query + token * 4096
            else:
                weight = tl.load(k_weight + col).to(tl.float32)
                dest = key + (token + prefix_len) * 4096

            # Match the compiled RMSNorm + real RoPE expression, including
            # its FP32 intermediates and the contraction order of each pair.
            inv_rms = tl.extra.cuda.libdevice.rsqrt(tl.sum(x * x, 1) * (1.0 / 128) + eps)
            normalized = x * inv_rms[:, None] * weight[None, :]
            frequency = tl.load(freqs + token * 128 + col)
            x0, x1 = tl.split(tl.reshape(normalized, (32, 64, 2)))
            cos, sin = tl.split(tl.reshape(frequency, (64, 2)))
            real = tl.fma(x0, cos[None, :], -x1 * sin[None, :])
            imag = tl.fma(x0, sin[None, :], x1 * cos[None, :])
            tl.store(dest + offset, tl.reshape(tl.join(real, imag), (32, 128)))
        else:
            # The other programs copy unmodified target V and cached K/V.
            row = pid - 2 * length
            i = tl.arange(0, 4096)
            if row < length:
                v = tl.load(qkv + (3 * row + 2) * 4096 + i)
                tl.store(value + (row + prefix_len) * 4096 + i, v)
            elif row < length + prefix_len:
                j = (row - length) * 4096 + i
                tl.store(key + j, tl.load(prefix_k + j))
            else:
                j = (row - length - prefix_len) * 4096 + i
                tl.store(value + j, tl.load(prefix_v + j))


def _outputs(qkv: torch.Tensor, prefix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query = qkv.new_empty((1, qkv.shape[1], 32, 128))
    key = qkv.new_empty((1, qkv.shape[1] + prefix.shape[1], 32, 128))
    return query, key, torch.empty_like(key)


def _decode_qkv(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    freqs: torch.Tensor,
    prefix_k: torch.Tensor,
    prefix_v: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query, key, value = _outputs(qkv, prefix_k)
    length, prefix_len = qkv.shape[1], prefix_k.shape[1]
    _decode_qkv_kernel[(3 * length + 2 * prefix_len,)](
        qkv,
        q_weight,
        k_weight,
        torch.view_as_real(freqs.resolve_conj()),
        prefix_k,
        prefix_v,
        query,
        key,
        value,
        length,
        prefix_len,
        eps,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return query, key, value


def maybe_decode_qkv(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    freqs: torch.Tensor,
    prefix_k: torch.Tensor,
    prefix_v: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Keep eager rounding and all layouts outside the qualified compiled case unchanged."""
    if (
        not HAS_TRITON
        or not torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or qkv.device.type != "cuda"
        or torch.version.hip is not None
        or not str(torch.__version__).startswith("2.14.")
        or torch.get_device_module(qkv.device).get_device_capability(qkv.device) != (9, 0)
        or qkv.ndim != 3
        or qkv.shape[0] != 1
        or qkv.shape[2] != 3 * 4096
        or qkv.shape[1] == 0
        or prefix_k.ndim != 4
        or prefix_k.shape[0] != 1
        or prefix_k.shape[2:] != (32, 128)
        or prefix_v.shape != prefix_k.shape
        or qkv.numel() + prefix_k.numel() >= 2**31
        or q_weight.shape != (128,)
        or k_weight.shape != (128,)
        # Per-request frequency tables can change the compiled K reduction
        # even for a singleton batch. Keep that layout on the original graph.
        or freqs.shape != (qkv.shape[1], 64)
        or freqs.dtype != torch.complex64
        or freqs.device != qkv.device
        or not freqs.is_contiguous()
        or any(
            t.dtype != torch.bfloat16 or t.device != qkv.device or not t.is_contiguous()
            for t in (qkv, prefix_k, prefix_v, q_weight, k_weight)
        )
    ):
        return None
    return _decode_qkv(qkv, q_weight, k_weight, freqs, prefix_k, prefix_v, eps)

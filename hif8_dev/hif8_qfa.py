#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hif8_qfa — quant_flash_attn (CANN 9.2 cann_ops_transformer) HiF8-QKV attention
fallback, used IN PLACE OF bf16 FA when the v9 all-hiF8 kernel is unavailable/fails.

Requires CANN 9.2 runtime (ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.0) and the
transformer opapi library on LD_LIBRARY_PATH (…/cann-9.2.0/aarch64-linux/lib64).

Validated numerics (H3 DiT config: BSND, MHA, head_dim=128, non-causal):
  - QKV HiF8 encode: x/(amax/15) -> cast_to_fp8(hifloat8) ; descale = amax/15
  - round-trip encode rel ~0.02 (matches vendor hif8 codec)
  - full attention: cosine sim ~0.9985 vs bf16 reference (P quantized to FP8 E4M3)
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import torch

ANCHOR = 15.0

_QFA = None
_QFA_META = None
_CAUSAL_MASK_CACHE: dict = {}


def _get_qfa():
    """Lazy-load the CANN 9.2 cann_ops_transformer quant_flash_attn ops."""
    global _QFA, _QFA_META
    if _QFA is None:
        from cann_ops_transformer.ops.attention.quant_flash_attn import (
            quant_flash_attn,
        )
        from cann_ops_transformer.ops.attention.quant_flash_attn import (
            quant_flash_attn_metadata,
        )
        _QFA = quant_flash_attn
        _QFA_META = quant_flash_attn_metadata
    return _QFA, _QFA_META


# fused encode 开关：npu_dynamic_quant(dst_type=290, dst_type_max=15) 首次失败后粘性回退
_FUSED_ENCODE_OK = True


def _hif8_encode_per_tensor(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """per-tensor HiF8 encode: code = x/(amax/15); descale = amax/15.

    Fused npu_dynamic_quant first (dst_type=290=hifloat8, dst_type_max=15;
    bit-exact vs the 3-pass reference, ~6.5x faster); sticky fallback to the
    3-pass reference on first failure.

    Returns (hif8_uint8, descale_fp32_1D). The op multiplies the decoded HiF8
    code by the descale to recover the original magnitude.
    """
    global _FUSED_ENCODE_OK
    if _FUSED_ENCODE_OK and x.dim() >= 2:
        try:
            import torch_npu
            y, scale = torch_npu.npu_dynamic_quant(
                x, smooth_scales=None, group_index=None,
                dst_type=290, quant_mode="pertensor", dst_type_max=ANCHOR)
            return y.view(torch.uint8).contiguous(), scale.view(1).contiguous()
        except Exception:
            _FUSED_ENCODE_OK = False
    from torch_npu._C import _cd

    amax = x.float().abs().amax()
    amax = torch.where(torch.isfinite(amax) & (amax > 0), amax, torch.ones_like(amax))
    scale = (amax / ANCHOR).float()
    h = _cd.cast_to_fp8(x.float() / scale, _cd.DType.hifloat8)
    return h.view(torch.uint8).contiguous(), scale.view(1).contiguous()


def _causal_mask(device: torch.device) -> torch.Tensor:
    """Fixed [2048, 2048] int8 compressed right-down causal mask (1 = masked)."""
    m = _CAUSAL_MASK_CACHE.get(device)
    if m is None:
        m = torch.triu(torch.ones(2048, 2048, dtype=torch.int8, device=device), diagonal=1)
        _CAUSAL_MASK_CACHE[device] = m
    return m


def _quant_fa_forward_impl(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    softmax_scale: float = 1.0,
    causal: bool = False,
) -> torch.Tensor:
    """HiF8-QKV quant_flash_attn attention. query/key/value: BSND bf16.

    Returns attention output BSND bf16 (same layout/dtype as bf16 FA).
    """
    B, S, N, D = query.shape
    Nkv = key.shape[2]
    kv_len = key.shape[1]

    qh, qs = _hif8_encode_per_tensor(query)
    kh, ks = _hif8_encode_per_tensor(key)
    vh, vs = _hif8_encode_per_tensor(value)

    qfa, qfa_meta = _get_qfa()
    mask_mode = qfa.MaskMode.CAUSAL if causal else qfa.MaskMode.NO_MASK
    attn_mask = _causal_mask(query.device) if causal else None

    seqused_q = torch.full((B,), S, dtype=torch.int32, device=query.device)
    seqused_kv = torch.full((B,), kv_len, dtype=torch.int32, device=query.device)

    meta = qfa_meta(
        num_heads_q=N, num_heads_kv=Nkv, head_dim=D, quant_mode=0,
        batch_size=B, max_seqlen_q=S, max_seqlen_kv=kv_len,
        mask_mode=mask_mode,
        layout_q="BSND", layout_q_descale="BSND",
        layout_kv="BSND", layout_out="BSND",
    )
    out, _lse = qfa(
        qh, kh, vh, qs, ks, vs, quant_mode=0,
        metadata=meta, seqused_q=seqused_q, seqused_kv=seqused_kv,
        attn_mask=attn_mask, softmax_scale=softmax_scale,
        mask_mode=mask_mode,
        layout_q="BSND", layout_q_descale="BSND",
        layout_kv="BSND", layout_out="BSND",
    )
    return out.to(torch.bfloat16).contiguous()

_OPP_KEY = "ASCEND_CUSTOM_OPP_PATH"
_ENV_WARMED = False


def quant_fa_forward(*args, **kwargs):
    """Env-guarded public entry: the first QFA call in a process must resolve
    aclnn ops with a clean ASCEND_CUSTOM_OPP_PATH. The vllm-omni serve parent
    and mindiesd prepend their vendor OPP packages to that var before spawning
    workers, and the quant_flash_attn op lookup SIGSEGVs while scanning them.
    Resolution is cached per process, so only the first call needs the guard;
    afterwards the var is restored so mindie/vllm custom ops behave normally.
    """
    global _ENV_WARMED
    if _ENV_WARMED:
        return _quant_fa_forward_impl(*args, **kwargs)
    saved = os.environ.get(_OPP_KEY)
    try:
        if saved is not None:
            del os.environ[_OPP_KEY]
        out = _quant_fa_forward_impl(*args, **kwargs)
        _ENV_WARMED = True
        return out
    finally:
        if saved is not None:
            os.environ[_OPP_KEY] = saved


def is_available() -> bool:
    """Whether quant_flash_attn can be imported in this runtime (CANN 9.2)."""
    try:
        _get_qfa()
        return True
    except Exception:
        return False

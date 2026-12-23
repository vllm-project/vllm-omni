# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Wan full-row Q/K RMSNorm + interleaved RoPE in one pass, feeding the DeepSymm MXFP4 ring on Intel XPU.

Wan2.2 self-attention runs ``to_qkv -> RMSNorm(q), RMSNorm(k) -> RoPE(q), RoPE(k)`` and then,
under ring sequence parallelism on Xe3P with ``SAGE_ATTN_PRECISION=mxfp4``, the DeepSymm ring
quantizes Q/K/V to MXFP4 itself. deepklox ``fused_norm_rope_quant(..., ring_precision="bf16")``
(intel/DeepKLOX) reads the packed ``[S, 3, H, 128]`` QKV projection once and writes the normed,
rotated BF16 Q/K and V, which the DeepSymm ring then takes like the unfused path's Q/K/V.

Wan normalizes Q and K over the whole ``H * 128`` row (weights of ``H * 128`` elements), so the
per-head contract of ``fused_qk_norm_rope.py`` does not apply.

``fused_qk_norm_rope_route`` decides per attention layer, eagerly, whether the layer takes the
fused feed: only when the layer's ring call reaches the DeepSymm ring (``sycl_tla``) at MXFP4
precision, under pure ring SP (Ulysses degree 1), outside ``SAGE_ATTN_FORCE_SDPA_BLOCKS``. Every
other layer, device and configuration keeps the unfused path. ``OmniDiffusionConfig.xpu_deepsymm_fused_qk_norm_rope``
(``--no-xpu-deepsymm-fused-qk-norm-rope``) turns it off. ``SAGE_ATTN_FORCE_SDPA_BLOCKS`` layers run the BF16 / Sage V2
MXFP8 ring and keep the unfused path.
"""

from __future__ import annotations

import torch
from vllm.logger import init_logger

from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

RING_BF16 = "ring_bf16"
_HEAD_DIM = 128


def _load_kernel():
    if not current_omni_platform.is_xpu():
        return None
    try:
        from deepklox import _C as _DK
        from deepklox import fused_norm_rope_quant
    except (ImportError, OSError):
        return None
    if not hasattr(_DK, "fused_norm_rope_quant"):
        return None
    return fused_norm_rope_quant


_KERNEL = _load_kernel()

if _KERNEL is not None:

    @torch.library.custom_op("vllm_omni::wan_fused_qk_norm_rope_bf16", mutates_args=(), device_types="xpu")
    def _wan_fused_qk_norm_rope_bf16(
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, k, v, _, _, _ = _KERNEL(qkv, q_weight, k_weight, cos_sin, eps, None, "bf16")
        return q, k, v

    @_wan_fused_qk_norm_rope_bf16.register_fake
    def _(qkv, q_weight, k_weight, cos_sin, eps):
        tokens, heads = qkv.shape[0], qkv.shape[2]
        return tuple(qkv.new_empty((tokens, heads, _HEAD_DIM)) for _ in range(3))


def _ring_reaches_deepsymm_mxfp4(layer_idx: int) -> bool:
    """Whether this layer's ring call runs the DeepSymm MXFP4 ring. Mirrors ``select_xpu_ring_attn_kwargs``."""
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
    from vllm_omni.platforms.xpu import utils as xpu_utils
    from vllm_omni.platforms.xpu.attention.precision import forced_blocks, sage_attn_precision
    from vllm_omni.platforms.xpu.attention.ring.ring_attn import XPURingAttnType
    from vllm_omni.platforms.xpu.attention.ring.select import resolve_ring_attn_type

    if layer_idx in forced_blocks():
        return False
    if not xpu_utils.is_xe3p() or get_sp_group().ulysses_world_size != 1:
        return False
    precision = sage_attn_precision()
    return (
        resolve_ring_attn_type(precision) == XPURingAttnType.SYCL_TLA and precision.deepsymm_ring_precision == "mxfp4"
    )


def fused_qk_norm_rope_route(attn_layer: torch.nn.Module, enabled: bool = True) -> str | None:
    """``"ring_bf16"`` when ``attn_layer`` takes the fused Q/K norm + RoPE feed, else None.

    Static per layer (configuration, parallel state, installed kernels): resolve it eagerly and pin
    the result on the module, so regionally compiled blocks branch on a constant.
    """
    if not enabled or _KERNEL is None or not getattr(attn_layer, "use_ring", False):
        return None
    layer_idx = getattr(attn_layer, "layer_idx", None)
    if layer_idx is None or not _ring_reaches_deepsymm_mxfp4(layer_idx):
        return None
    logger.info_once(
        "Fused Q/K RMSNorm + RoPE (deepklox fused_norm_rope_quant, BF16 out) feeds the DeepSymm MXFP4 ring."
    )
    return RING_BF16


def fused_qk_norm_rope_bf16(
    qkv: torch.Tensor,
    heads: int,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Norm and rotate Q/K of the packed ``qkv`` [1, S, 3 * H * 128] in one pass; BF16 [1, S, H, 128] Q, K, V.

    ``cos``/``sin`` are the model's half-dim interleaved tables ([..., S, ..., 64]). Sequence-parallel
    padding needs no special handling: the DeepSymm ring masks it by ``valid_kv_lens``.
    """
    tokens = qkv.shape[1]
    qkv4 = qkv.view(tokens, 3, heads, _HEAD_DIM)
    if not qkv4.is_contiguous():
        qkv4 = qkv4.contiguous()
    cos_sin = torch.cat((cos.reshape(tokens, -1).float(), sin.reshape(tokens, -1).float()), dim=-1)
    q, k, v = torch.ops.vllm_omni.wan_fused_qk_norm_rope_bf16(
        qkv4, q_weight.contiguous(), k_weight.contiguous(), cos_sin, float(eps)
    )
    return q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)

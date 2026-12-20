# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in HiFloat8 attention backend for diffusion models on Ascend NPU.

Select it with ``--diffusion-attention-backend HIF8_ATTN``. Q, K and V are
encoded as HiFloat8 and attention runs in CANN's ``quant_flash_attn``; the
numerics are documented in
``vllm_omni/platforms/npu/attention/hif8_quant_fa.py``.

The backend implements dense, non-causal, multi-head attention over one packed
document, which is what MiniMax-H3 produces outside ring sequence parallelism:
``[1, T, N, D]`` tensors whose ``cu_seqlens`` describe a ``[real, pad]``
packing. Anything else falls back to the parent bf16 path with a warning, so
a caller never silently gets a different attention than it asked for. Set
``HIF8_ATTN_STRICT=1`` to turn every fallback into an error while validating.

The operator must be warmed once per process before MindIE-SD loads, because
MindIE-SD's vendor library exports the same aclnn entry points with a different
ABI (see ``hif8_quant_fa``). Deployments call ``hif8_quant_fa.warm_up()`` from
a ``sitecustomize`` that runs in spawned workers; without it the backend raises
instead of segfaulting on the first attention call.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata

logger = init_logger(__name__)

_SUPPORTED_HEAD_DIMS = (64, 72, 128, 256)

_NON_DEFAULT_MODE_KEYS = (
    "vsa_h3_sparsity",
    "gate_compress",
    "vdn_window",
    "minimax_h3_reference_kv_post_parallel",
    "minimax_h3_compact_reference_rows",
)

_FALLBACK_LOGGED: set[str] = set()


class Hif8AttnBackend(FlashAttentionBackend):
    """HiFloat8 Q/K/V attention through CANN's ``quant_flash_attn``."""

    supported_platforms = ("npu",)

    @staticmethod
    def get_name() -> str:
        return "HIF8_ATTN"

    @staticmethod
    def get_impl_cls() -> type:
        return Hif8AttnImpl

    @classmethod
    def validate_available(cls) -> None:
        """Reject the backend while the model is being built when the operator cannot be used."""
        from vllm_omni.platforms.npu.attention import hif8_quant_fa

        if not hif8_quant_fa.is_available():
            raise ImportError(
                "HIF8_ATTN needs torch_npu and cann_ops_transformer (CANN 9.2 or newer) on an Ascend NPU host"
            )
        hif8_quant_fa.check_device_supported()
        hif8_quant_fa.check_can_warm()


class Hif8AttnImpl(FlashAttentionImpl):
    """``FlashAttentionImpl`` whose NPU forward runs HiFloat8 Q/K/V attention."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            num_heads,
            head_size,
            softmax_scale,
            causal=causal,
            num_kv_heads=num_kv_heads,
            **kwargs,
        )
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads

        from vllm_omni.platforms.npu.attention import hif8_quant_fa

        hif8_quant_fa.warm_up()

    def _unsupported_reason(self, query: torch.Tensor, attn_metadata: AttentionMetadata | None) -> str | None:
        """Why this call cannot use the HiFloat8 path, or ``None`` if it can.

        Reads host-side metadata only (shapes and Python ints): under serve the
        cumulative sequence lengths live on the device, so reading their values
        would force a device sync on the hot path.
        """
        if self.causal:
            return "causal attention"
        if self.num_kv_heads != self.num_heads:
            return f"GQA (num_kv_heads={self.num_kv_heads} != num_heads={self.num_heads})"
        if self.head_size not in _SUPPORTED_HEAD_DIMS:
            return f"head_size={self.head_size}"
        if query.dtype != torch.bfloat16:
            return f"dtype={query.dtype}"
        if attn_metadata is None:
            return "no attention metadata"

        extra = attn_metadata.extra or {}
        if attn_metadata.attn_mask is not None:
            return "caller-provided attention mask"
        kv_cache_dtype = extra.get("kv_cache_dtype")
        if kv_cache_dtype not in (None, "float", "auto"):
            return f"kv_cache_dtype={kv_cache_dtype}"
        modes = sorted(key for key in _NON_DEFAULT_MODE_KEYS if key in extra)
        if modes:
            return "non-default attention mode: " + ",".join(modes)
        if attn_metadata.full_attn_spans:
            return "piecewise attention (full_attn_spans)"
        if extra.get("npu_attn_varlen") is not True:
            return "ring sequence parallelism or non-H3 caller (npu_attn_varlen is not set)"
        if attn_metadata.packed_padding is not None and not _is_single_doc_packed_padding(attn_metadata.packed_padding):
            return "multi-document packed_padding"
        return None

    def _fallback(
        self,
        reason: str,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
    ) -> torch.Tensor:
        if os.environ.get("HIF8_ATTN_STRICT") == "1":
            raise RuntimeError(f"HIF8_ATTN strict mode: {reason}")
        if reason not in _FALLBACK_LOGGED:
            _FALLBACK_LOGGED.add(reason)
            logger.warning("[HIF8_ATTN] fallback (%s); using the parent bf16 path", reason)
        return super().forward_npu(query, key, value, attn_metadata)

    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        """HiFloat8 attention when the call matches the supported contract."""
        reason = self._unsupported_reason(query, attn_metadata)
        if reason is not None:
            return self._fallback(reason, query, key, value, attn_metadata)

        assert attn_metadata is not None
        packed = self._resolve_packed_seq_npu(query, key, attn_metadata.extra)
        if packed is None:
            return self._fallback(
                "packed metadata is not a single [real, pad] document", query, key, value, attn_metadata
            )
        used_q, used_k = packed[0][0], packed[1][0]

        from vllm_omni.platforms.npu.attention import hif8_quant_fa

        try:
            out = hif8_quant_fa.quant_fa_forward(
                query[:, :used_q],
                key[:, :used_k],
                value[:, :used_k],
                softmax_scale=self.softmax_scale,
            )
        except Exception as exc:
            return self._fallback(f"quant_flash_attn failed: {type(exc).__name__}", query, key, value, attn_metadata)

        if used_q != query.shape[1]:
            full = torch.zeros_like(query)
            full[:, :used_q] = out.to(query.dtype)
            return full
        return out.to(query.dtype)


def _is_single_doc_packed_padding(packed_padding) -> bool:
    """Whether ``packed_padding`` describes one real document plus padding.

    Only shapes and Python ints are read. The canonical two-element
    ``[0, length]`` cumulative lengths may live on the device.
    """
    try:
        if not isinstance(packed_padding.q_length, int) or not isinstance(packed_padding.kv_length, int):
            return False
        if packed_padding.q_length != packed_padding.kv_length:
            return False
        cu_q, cu_k = packed_padding.cu_seqlens_q, packed_padding.cu_seqlens_k
    except AttributeError:
        return False
    return cu_q is not None and cu_k is not None and cu_q.numel() == 2 and cu_k.numel() == 2

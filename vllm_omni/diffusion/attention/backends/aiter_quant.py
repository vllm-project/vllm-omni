# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""AITER MHA v4 quantized diffusion attention backend."""

import torch
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
)
from vllm_omni.diffusion.attention.backends.utils.aiter_mha_v4 import (
    check_aiter_mha_v4_available,
    get_forward_fn,
)
from vllm_omni.diffusion.attention.backends.utils.piecewise_attn import piecewise_attn
from vllm_omni.diffusion.config import get_current_diffusion_config_or_none
from vllm_omni.platforms import current_omni_platform

_REQUIRED_HEAD_DIM = 128
_DEFAULT_FORMAT = "fp8"
_FORMATS_BY_ARCH = {
    "gfx942": frozenset({"fp8", "i8fp8"}),
    "gfx950": frozenset({"bf16", "f6f4", "fp8", "f8f6", "i8fp8", "mxfp4", "mxfp6", "mxfp8"}),
}
_ALL_FORMATS = frozenset(
    format_name for supported_formats in _FORMATS_BY_ARCH.values() for format_name in supported_formats
)
_SUPPORTED_LAYOUTS = frozenset({"BSND", "BSHD"})


class AiterQuantBackend(AttentionBackend):
    supported_platforms = ("rocm",)
    supports_piecewise_spans: bool = True
    supports_prefix_kv_slicing: bool = True

    @classmethod
    def validate_available(cls) -> None:
        """Raise if the installed AITER lacks the ``mha_v4`` API this backend calls."""
        check_aiter_mha_v4_available()

    @classmethod
    def supports_attention_mask(cls, attention_spec: object | None = None) -> bool:
        # Key-padding masks become compacted keys plus seqlens_k; other masks take an SDPA reference path.
        del attention_spec
        return True

    @classmethod
    def supports_dense_4d_mask(cls, attention_spec: object | None = None) -> bool:
        del attention_spec
        return True

    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [_REQUIRED_HEAD_DIM]

    @staticmethod
    def get_name() -> str:
        return "AITER_QUANT_ATTN"

    @staticmethod
    def get_impl_cls() -> type["AiterQuantImpl"]:
        return AiterQuantImpl

    @staticmethod
    def get_metadata_cls() -> type[AttentionMetadata]:
        return AttentionMetadata

    @staticmethod
    def get_builder_cls():
        raise NotImplementedError("AITER_QUANT_ATTN does not use a metadata builder.")


class AiterQuantImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        qkv_layout: str | None = None,
        backend_kwargs: dict | None = None,
        **extra_impl_args,
    ) -> None:
        options = backend_kwargs or {}
        format_name = str(options.get("format", _DEFAULT_FORMAT)).lower()
        self._validate_config(
            format_name=format_name,
            num_heads=num_heads,
            head_size=head_size,
            causal=causal,
            num_kv_heads=num_kv_heads,
            qkv_layout=qkv_layout,
        )

        AiterQuantBackend.validate_available()

        self.format = format_name
        self.qkv_layout = qkv_layout
        self.softmax_scale = softmax_scale
        self.causal = causal
        self._forward = get_forward_fn(format_name)
        self.kv_splits = options.get("kv_splits")

    @staticmethod
    def _validate_config(
        *,
        format_name: str,
        num_heads: int,
        head_size: int,
        causal: bool,
        num_kv_heads: int | None,
        qkv_layout: str | None,
    ) -> None:
        """Reject configurations that AITER MHA v4 cannot run, before any layer state is built."""
        if format_name not in _ALL_FORMATS:
            raise ValueError(f"Unknown AITER quant format {format_name!r}; expected one of {sorted(_ALL_FORMATS)}.")
        gfx_arch = current_omni_platform.get_gfx_arch()
        supported_formats = _FORMATS_BY_ARCH.get(gfx_arch) if gfx_arch is not None else None
        if supported_formats is None:
            raise RuntimeError(
                f"AITER_QUANT_ATTN requires a gfx942 or gfx950 ROCm GPU; detected {gfx_arch or 'unknown'}."
            )
        if format_name not in supported_formats:
            raise RuntimeError(
                f"AITER_QUANT_ATTN format={format_name!r} is not available on {gfx_arch}; "
                f"use one of {sorted(supported_formats)}."
            )
        if head_size != _REQUIRED_HEAD_DIM:
            raise NotImplementedError(f"AITER_QUANT_ATTN requires head_dim={_REQUIRED_HEAD_DIM}; got {head_size}.")
        kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        if num_heads % kv_heads != 0:
            raise ValueError(
                "AITER_QUANT_ATTN requires query heads to be divisible by KV heads; "
                f"got num_heads={num_heads}, num_kv_heads={kv_heads}."
            )
        gqa_ratio = num_heads // kv_heads
        if gqa_ratio not in (1, 2, 4, 8, 16):
            raise ValueError(f"AITER_QUANT_ATTN supports GQA ratios 1, 2, 4, 8, and 16; got ratio={gqa_ratio}.")
        if qkv_layout is not None and qkv_layout.upper() not in _SUPPORTED_LAYOUTS:
            raise ValueError(
                f"AITER_QUANT_ATTN expects [B, S, H, D] tensors (BSND/BSHD), not qkv_layout={qkv_layout!r}."
            )
        config = get_current_diffusion_config_or_none()
        if config is not None and config.dtype is not torch.bfloat16:
            raise TypeError(f"AITER_QUANT_ATTN requires bfloat16 model inputs; got dtype={config.dtype}.")

    def forward_hip(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if attn_metadata is not None and attn_metadata.full_attn_spans is not None:
            return piecewise_attn(
                query,
                key,
                value,
                attn_metadata.full_attn_spans,
                self.softmax_scale,
                self._attend,
                query_ranges=attn_metadata.query_ranges,
            )

        extra = attn_metadata.extra if attn_metadata is not None else {}
        valid_kv_length = extra.get("valid_kv_length")
        if isinstance(valid_kv_length, int) and 0 < valid_kv_length < key.shape[1]:
            key = key[:, :valid_kv_length]
            value = value[:, :valid_kv_length]

        attn_mask = attn_metadata.attn_mask if attn_metadata is not None else None
        if attn_mask is None:
            return self._attend(query, key, value, causal=self.causal)
        key_valid = _key_padding_mask(attn_mask, key.shape[0], key.shape[1])
        if key_valid is None:
            return self._masked_reference(query, key, value, attn_mask)
        key, value, seqlens_k = _compact_valid_keys(key, value, key_valid)
        return self._attend(query, key, value, causal=self.causal, seqlens_k=seqlens_k)

    def _attend(self, query, key, value, causal=False, softmax_scale=None, seqlens_k=None) -> torch.Tensor:
        if causal:
            return self._causal(query, key, value, self.softmax_scale if softmax_scale is None else softmax_scale)
        return self._forward(
            query,
            key,
            value,
            softmax_scale=self.softmax_scale if softmax_scale is None else softmax_scale,
            kv_splits=self.kv_splits,
            causal=causal,
            seqlens_k=seqlens_k,
        )

    def _causal(self, query, key, value, softmax_scale) -> torch.Tensor:
        """Causal attention, bottom-right aligned. MHA v4 ships no BF16 causal kernel, so use AITER FA."""
        from vllm_omni.diffusion.attention.backends.utils.fa import IS_AITER, flash_attn_func

        if IS_AITER and flash_attn_func is not None:
            out = flash_attn_func(query, key, value, softmax_scale=softmax_scale, causal=True)
            return out[0] if isinstance(out, tuple) else out
        return self._masked_reference(query, key, value, _bottom_right_causal_mask(query, key))

    def _masked_reference(self, query, key, value, attn_mask) -> torch.Tensor:
        """Run a general (not key-padding) mask with PyTorch SDPA; MHA v4 has no dense-mask input."""
        heads, kv_heads = query.shape[2], key.shape[2]
        if kv_heads != heads:
            key = key.repeat_interleave(heads // kv_heads, dim=2)
            value = value.repeat_interleave(heads // kv_heads, dim=2)
        out = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=attn_mask,
            is_causal=self.causal and attn_mask is None,
            scale=self.softmax_scale,
        )
        return out.transpose(1, 2)


def _bottom_right_causal_mask(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """Causal mask for a query block that ends where the keys end."""
    q_len, kv_len = query.shape[1], key.shape[1]
    rows = torch.arange(q_len, device=query.device)[:, None] + (kv_len - q_len)
    cols = torch.arange(kv_len, device=query.device)[None, :]
    return cols <= rows


def _key_padding_mask(attn_mask: torch.Tensor, batch: int, kv_len: int) -> torch.Tensor | None:
    """The ``[B, S_k]`` key-validity view of a mask that only pads keys, else None."""
    if attn_mask.dtype is not torch.bool:
        return None
    if attn_mask.dim() == 2 and attn_mask.shape == (batch, kv_len):
        return attn_mask
    if attn_mask.dim() == 4 and attn_mask.shape[1] == 1 and attn_mask.shape[2] == 1 and attn_mask.shape[3] == kv_len:
        return attn_mask[:, 0, 0, :].expand(batch, kv_len)
    return None


def _compact_valid_keys(
    key: torch.Tensor, value: torch.Tensor, key_valid: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Move each row's valid keys to the front; the kernel reads only the first seqlens_k of them."""
    order = torch.argsort((~key_valid).to(torch.int8), dim=1, stable=True)
    index = order[:, :, None, None].expand(-1, -1, key.shape[2], key.shape[3])
    key = torch.gather(key, 1, index)
    value = torch.gather(value, 1, index.expand(-1, -1, value.shape[2], value.shape[3]))
    seqlens_k = key_valid.sum(dim=1, dtype=torch.int32)
    return key, value, seqlens_k

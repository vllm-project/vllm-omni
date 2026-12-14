# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""AITER MHA v4 diffusion attention backend for gfx942 and gfx950 GPUs."""

import torch
import torch.nn.functional as F
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
)
from vllm_omni.diffusion.attention.backends.utils.aiter_mha_v4 import (
    check_aiter_mha_v4_available,
    get_forward_fn,
    mha_v4_accepts,
)
from vllm_omni.diffusion.attention.backends.utils.piecewise_attn import piecewise_attn
from vllm_omni.diffusion.config import get_current_diffusion_config_or_none
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

_REQUIRED_HEAD_DIM = 128
_DEFAULT_FORMAT = "bf16"
_FORMATS_BY_ARCH = {
    "gfx942": frozenset({"fp8", "i8fp8"}),
    "gfx950": frozenset({"bf16", "f6f4", "fp8", "f8f6", "i8fp8", "mxfp4", "mxfp6", "mxfp8"}),
}
_ALL_FORMATS = frozenset(
    format_name for supported_formats in _FORMATS_BY_ARCH.values() for format_name in supported_formats
)
_SUPPORTED_LAYOUTS = frozenset({"BSND", "BSHD"})


class AiterMhaV4Backend(AttentionBackend):
    """Diffusion attention on AITER's MHA v4 kernels with BF16 or quantized operands."""

    supported_platforms = ("rocm",)
    supports_piecewise_spans: bool = True
    supports_prefix_kv_slicing: bool = True

    @classmethod
    def validate_available(cls) -> None:
        """Raise if the installed AITER lacks the ``mha_v4`` API this backend calls."""
        check_aiter_mha_v4_available()

    @classmethod
    def supports_attention_mask(cls, attention_spec: object | None = None) -> bool:
        """Accept attention masks; ``AiterMhaV4Impl.forward_hip`` decides where each one runs."""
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
        return "AITER_MHA_V4"

    @staticmethod
    def get_impl_cls() -> type["AiterMhaV4Impl"]:
        return AiterMhaV4Impl

    @staticmethod
    def get_metadata_cls() -> type[AttentionMetadata]:
        return AttentionMetadata

    @staticmethod
    def get_builder_cls():
        raise NotImplementedError("AITER_MHA_V4 does not use a metadata builder.")


class AiterMhaV4Impl(AttentionImpl):
    """Run attention in MHA v4, or in BF16 for the calls that MHA v4 does not cover.

    MHA v4 runs non-causal attention without a mask. On gfx950 it also runs key-padding masks:
    the valid keys move to the front and the kernel reads per-batch key lengths. A ``[B, S_k]``
    mask of any dtype is a key-padding mask, as in the SDPA backend, and a ``[B, 1, 1, S_k]`` mask
    is one when it is boolean. Other masks, and key-padding masks on gfx942, run through PyTorch
    SDPA in BF16. Causal attention runs through AITER flash attention in BF16.
    """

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
        kv_splits = options.get("kv_splits")
        self._validate_config(
            format_name=format_name,
            kv_splits=kv_splits,
            num_heads=num_heads,
            head_size=head_size,
            causal=causal,
            num_kv_heads=num_kv_heads,
            qkv_layout=qkv_layout,
        )

        AiterMhaV4Backend.validate_available()

        self.format = format_name
        self.qkv_layout = qkv_layout
        self.softmax_scale = softmax_scale
        self.causal = causal
        self._forward = get_forward_fn(format_name)
        self.kv_splits = kv_splits if mha_v4_accepts("kv_splits") else None
        self._key_lengths = current_omni_platform.get_gfx_arch() == "gfx950" and mha_v4_accepts("seqlens_k")

    @staticmethod
    def _validate_config(
        *,
        format_name: str,
        kv_splits: str | None,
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
            raise RuntimeError("AITER_MHA_V4 requires a gfx942 or gfx950 ROCm GPU.")
        if format_name not in supported_formats:
            raise RuntimeError(
                f"AITER_MHA_V4 format={format_name!r} is not available on {gfx_arch}; "
                f"use one of {sorted(supported_formats)}."
            )
        if kv_splits not in (None, "auto"):
            raise ValueError(f"AITER_MHA_V4 kv_splits must be 'auto' or unset; got {kv_splits!r}.")
        if head_size != _REQUIRED_HEAD_DIM:
            raise NotImplementedError(f"AITER_MHA_V4 requires head_dim={_REQUIRED_HEAD_DIM}; got {head_size}.")
        kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        if num_heads % kv_heads != 0:
            raise ValueError(
                "AITER_MHA_V4 requires query heads to be divisible by KV heads; "
                f"got num_heads={num_heads}, num_kv_heads={kv_heads}."
            )
        gqa_ratio = num_heads // kv_heads
        if gqa_ratio not in (1, 2, 4, 8, 16):
            raise ValueError(f"AITER_MHA_V4 supports GQA ratios 1, 2, 4, 8, and 16; got ratio={gqa_ratio}.")
        if qkv_layout is not None and qkv_layout.upper() not in _SUPPORTED_LAYOUTS:
            raise ValueError(f"AITER_MHA_V4 expects [B, S, H, D] tensors (BSND/BSHD), not qkv_layout={qkv_layout!r}.")
        config = get_current_diffusion_config_or_none()
        if config is not None and config.dtype is not torch.bfloat16:
            raise TypeError(f"AITER_MHA_V4 requires bfloat16 model inputs; got dtype={config.dtype}.")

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
        if self.causal:
            raise NotImplementedError("AITER_MHA_V4 does not take attention masks on causal layers.")
        key_valid = _key_padding_mask(attn_mask, key.shape[0], key.shape[1])
        if key_valid is None:
            return self._masked_reference(
                query, key, value, attn_mask, "attention masks that are not key-padding masks"
            )
        if not self._key_lengths:
            return self._masked_reference(
                query,
                key,
                value,
                key_valid[:, None, None, :],
                "key-padding masks on this GPU or AITER build (no per-batch key lengths)",
            )
        key, value, seqlens_k = _compact_valid_keys(key, value, key_valid)
        return self._forward(query, key, value, softmax_scale=self.softmax_scale, seqlens_k=seqlens_k)

    def _attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        causal: bool = False,
        softmax_scale: float | None = None,
    ) -> torch.Tensor:
        """Run unmasked attention: MHA v4 when non-causal, AITER flash attention when causal."""
        scale = self.softmax_scale if softmax_scale is None else softmax_scale
        if causal:
            return self._causal(query, key, value, scale)
        return self._forward(query, key, value, softmax_scale=scale, kv_splits=self.kv_splits)

    def _causal(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, softmax_scale: float
    ) -> torch.Tensor:
        """Run causal attention, bottom-right aligned, in BF16; MHA v4 has no causal kernel for every format."""
        from vllm_omni.diffusion.attention.backends.utils.fa import IS_AITER, flash_attn_func

        logger.warning_once("AITER_MHA_V4 runs causal attention with AITER flash attention in BF16.")
        if IS_AITER and flash_attn_func is not None:
            out = flash_attn_func(query, key, value, softmax_scale=softmax_scale, causal=True)
            return out[0] if isinstance(out, tuple) else out
        return self._masked_reference(query, key, value, _bottom_right_causal_mask(query, key), "causal attention")

    def _masked_reference(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attn_mask: torch.Tensor, reason: str
    ) -> torch.Tensor:
        """Run attention with ``attn_mask`` through PyTorch SDPA in the input precision."""
        logger.warning_once("AITER_MHA_V4 runs %s through PyTorch SDPA in BF16.", reason)
        heads, kv_heads = query.shape[2], key.shape[2]
        if kv_heads != heads:
            key = key.repeat_interleave(heads // kv_heads, dim=2)
            value = value.repeat_interleave(heads // kv_heads, dim=2)
        out = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            attn_mask=attn_mask,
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
    """The boolean ``[B, S_k]`` key-validity view of a mask that only pads keys, else None.

    A ``[B, S_k]`` mask of any dtype counts as key validity, as in the SDPA backend.
    """
    if attn_mask.dim() == 2 and attn_mask.shape == (batch, kv_len):
        return attn_mask.to(torch.bool)
    if attn_mask.dtype is not torch.bool:
        return None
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

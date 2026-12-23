# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Channels-last fast path for the MiniMax H3 video VAE encoder (``EncoderFCN3D``); see the user guide."""

from __future__ import annotations

from collections.abc import Callable
from types import MethodType
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.logger import init_logger

from . import vae_encoder_gn_triton as _gn_triton

logger = init_logger(__name__)

_INSTALLED_ATTR = "_omni_h3_encoder_fastpath"
_SUPPORTED_SPATIAL_MODES = ("reflect", "constant")
_ISOLATED_GN = "TemporalIsolatedSpatialParallelGroupNorm"
_PLAIN_GN = "SpatialParallelGroupNorm"


def _causal_front_frames(conv: nn.Conv3d, depth: int) -> int:
    """Zero frames ``BaseConv3d._apply_temporal_padding`` prepends."""
    if sum(conv.padding) == 0:
        return 0
    if depth > 1:
        return int(conv.padding[0]) * 2
    return int(conv.kernel_size[0]) - 1


def _conv_ok(conv: nn.Conv3d) -> bool:
    return (
        not getattr(conv, "spatial_parallel", False)
        and getattr(conv, "causal", False)
        and getattr(conv, "pad_mode_t", None) == "constant"
        and getattr(conv, "pad_mode", None) in _SUPPORTED_SPATIAL_MODES
    )


def _spatial_pads(conv: nn.Conv3d, extra: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    """(left, right, top, bottom) of one equivalent pad, or None if not one pad."""
    conv_h = conv_w = 0
    if sum(conv.padding) != 0:
        conv_h, conv_w = int(conv.padding[1]), int(conv.padding[2])
    if any(extra) and (conv_h or conv_w):
        return None
    left, right, top, bottom = extra
    return left + conv_w, right + conv_w, top + conv_h, bottom + conv_h


def _fill_spatial_border(body: torch.Tensor, h: int, w: int, pads: tuple[int, int, int, int], mode: str) -> None:
    """Fill the H/W border of ``body`` around its already-written interior."""
    left, right, top, bottom = pads
    if mode == "constant":
        if top:
            body[..., :top, :].zero_()
        if bottom:
            body[..., top + h :, :].zero_()
        if left:
            body[..., :, :left].zero_()
        if right:
            body[..., :, left + w :].zero_()
        return
    cols = slice(left, left + w)
    for i in range(1, top + 1):
        body[..., top - i, cols].copy_(body[..., top + i, cols])
    for i in range(1, bottom + 1):
        body[..., top + h - 1 + i, cols].copy_(body[..., top + h - 1 - i, cols])
    for j in range(1, left + 1):
        body[..., :, left - j].copy_(body[..., :, left + j])
    for j in range(1, right + 1):
        body[..., :, left + w - 1 + j].copy_(body[..., :, left + w - 1 - j])


def build_padded_input(
    src: torch.Tensor,
    conv: nn.Conv3d,
    *,
    extra: tuple[int, int, int, int] = (0, 0, 0, 0),
    dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """One-allocation equivalent of ``conv._apply_padding(F.pad(src, extra))``."""
    if src.dim() != 5 or not _conv_ok(conv):
        return None
    pads = _spatial_pads(conv, extra)
    if pads is None:
        return None
    alloc = _alloc_padded(src, conv, pads, src.dtype if dtype is None else dtype)
    if alloc is None:
        return None
    out, interior = alloc
    interior.copy_(src)
    finish_padded(out, conv, src.shape, pads)
    return out


def _memory_format() -> torch.memory_format:
    return torch.channels_last_3d


def _alloc_padded(
    src: torch.Tensor, conv: nn.Conv3d, pads: tuple[int, int, int, int], dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(padded buffer, its interior view) for ``src``'s shape; the interior is unwritten."""
    batch, channels, depth, height, width = src.shape
    left, right, top, bottom = pads
    if conv.pad_mode == "reflect" and (max(top, bottom) >= height or max(left, right) >= width):
        return None
    front = _causal_front_frames(conv, depth)
    if depth == 1 and front == conv.kernel_size[0] - 1:
        front = 0
    out = torch.empty(
        (batch, channels, depth + front, height + top + bottom, width + left + right),
        dtype=dtype,
        device=src.device,
        memory_format=_memory_format(),
    )
    return out, out[:, :, front:, top : top + height, left : left + width]


def finish_padded(out: torch.Tensor, conv: nn.Conv3d, shape: torch.Size, pads: tuple[int, int, int, int]) -> None:
    """Zero the causal frames and fill the spatial border around the written interior."""
    depth, height, width = shape[2:]
    front = out.shape[2] - depth
    if front:
        out[:, :, :front].zero_()
    _fill_spatial_border(out[:, :, front:], height, width, pads, conv.pad_mode)


def _input_dtype(x: torch.Tensor) -> torch.dtype:
    device_type = x.device.type
    if torch.is_autocast_enabled(device_type):
        return torch.get_autocast_dtype(device_type)
    return x.dtype


_FP32_SINGLE_ATTR = "_omni_h3_enc_fp32_single_w"
_BF16_CACHE_ATTR = "_omni_h3_enc_bf16_weights"


def _single_frame(conv: nn.Conv3d, padded: torch.Tensor) -> bool:
    """A temporal-3 conv on a buffer built without its causal zero frames (see ``_alloc_padded``)."""
    return padded.shape[2] == 1 and conv.kernel_size[0] > 1


def _bf16_weights(conv: nn.Conv3d, single: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(bf16 weight, bf16 bias), cached on the conv."""
    w = conv.weight
    key = (w.data_ptr(), None if w.is_inference() else w._version)
    cache = getattr(conv, _BF16_CACHE_ATTR, None)
    if cache is None or cache["key"] != key:
        cache = {"key": key}
        setattr(conv, _BF16_CACHE_ATTR, cache)
    hit = cache.get(single)
    if hit is None:
        w16 = w.detach().to(torch.bfloat16)
        if single:
            w16 = w16[:, :, -1:].contiguous(memory_format=_memory_format())
        b16 = None if conv.bias is None else conv.bias.detach().to(torch.bfloat16)
        hit = cache[single] = (w16, b16)
    return hit


def _fp32_single_weight(conv: nn.Conv3d) -> torch.Tensor:
    w = conv.weight
    key = (w.data_ptr(), None if w.is_inference() else w._version)
    hit = getattr(conv, _FP32_SINGLE_ATTR, None)
    if hit is None or hit[0] != key:
        hit = (key, w.detach()[:, :, -1:].contiguous(memory_format=_memory_format()))
        setattr(conv, _FP32_SINGLE_ATTR, hit)
    return hit[1]


def clear_h3_vae_encoder_fastpath_cache(encoder: nn.Module | None) -> None:
    """Drop the derived conv weights cached by the fast path."""
    if not isinstance(encoder, nn.Module):
        return
    for module in encoder.modules():
        module.__dict__.pop(_FP32_SINGLE_ATTR, None)
        module.__dict__.pop(_BF16_CACHE_ATTR, None)


def _conv_weights(conv: nn.Conv3d, x: torch.Tensor, single: bool) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(weight, bias) for a conv call: cached bf16 under bf16 autocast, the last temporal tap if ``single``."""
    if (
        x.dtype == torch.bfloat16
        and conv.weight.dtype == torch.float32
        and torch.is_autocast_enabled(x.device.type)
        and torch.get_autocast_dtype(x.device.type) == torch.bfloat16
    ):
        return _bf16_weights(conv, single)
    if single:
        return _fp32_single_weight(conv), conv.bias
    return conv.weight, conv.bias


def _conv_padded(conv: nn.Conv3d, padded: torch.Tensor) -> torch.Tensor:
    single = _single_frame(conv, padded)
    weight, bias = _conv_weights(conv, padded, single)
    return F.conv3d(padded, weight, bias, stride=conv.stride, padding=0, dilation=conv.dilation)


class _Stats:
    def __init__(self) -> None:
        self.fast = 0
        self.fallback = 0
        self._reasons: set[str] = set()

    def fall(self, reason: str) -> None:
        self.fallback += 1
        if reason not in self._reasons:
            self._reasons.add(reason)
            logger.info("[H3_VAE_ENC_FAST] falling back to the checkpoint forward: %s", reason)


def _fast_conv_forward(stats: _Stats, original: Callable[..., torch.Tensor]):
    def forward(self: nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
        if not _conv_ok(self) or x.dim() != 5:
            stats.fall("conv outside the single-rank causal envelope")
            return original(x)
        if sum(self.padding) == 0:
            stats.fast += 1
            if not x.is_contiguous(memory_format=_memory_format()):
                x = x.contiguous(memory_format=_memory_format())
            weight, bias = _conv_weights(self, x, False)
            return F.conv3d(x, weight, bias, self.stride, 0, self.dilation, self.groups)
        padded = build_padded_input(x, self, dtype=_input_dtype(x))
        if padded is None:
            stats.fall("padding outside the supported envelope")
            return original(x)
        stats.fast += 1
        return _conv_padded(self, padded)

    return forward


def _norm_kind(norm: nn.Module) -> str | None:
    name = type(norm).__name__
    if name not in (_ISOLATED_GN, _PLAIN_GN) or not isinstance(norm, nn.GroupNorm):
        return None
    if getattr(norm, "spatial_parallel", False):
        return None
    return name


def _norm_silu_padded(norm: nn.Module, conv: nn.Conv3d, x: torch.Tensor) -> torch.Tensor | None:
    """``conv._apply_padding(F.silu(norm(x)))`` as one padded conv input."""
    kind = _norm_kind(norm)
    if kind is None or x.dim() != 5 or not _conv_ok(conv) or sum(conv.padding) == 0:
        return None
    if x.device.type in ("cuda", "xpu") and _gn_triton.supports(x, norm):
        pads = _spatial_pads(conv, (0, 0, 0, 0))
        alloc = None if pads is None else _alloc_padded(x, conv, pads, _input_dtype(x))
        if alloc is None:
            return None
        out, _ = alloc
        front = out.shape[2] - x.shape[2]
        _gn_triton.fused_group_norm_silu(
            x, norm, out[:, :, front:], per_frame=kind == _ISOLATED_GN, pads=pads, reflect=conv.pad_mode == "reflect"
        )
        if front:
            out[:, :, :front].zero_()
        return out
    if kind == _ISOLATED_GN:
        batch, channels, depth, height, width = x.shape
        merged = x.permute(0, 2, 1, 3, 4).contiguous().view(batch * depth, channels, 1, height, width)
        y = nn.GroupNorm.forward(norm, merged)
        del merged
        src = y.view(batch, depth, channels, height, width).permute(0, 2, 1, 3, 4)
        src = F.silu(src.contiguous(), inplace=True)
    else:
        src = F.silu(nn.GroupNorm.forward(norm, x), inplace=True)
    return build_padded_input(src, conv, dtype=_input_dtype(x))


def _fast_resnet_forward(stats: _Stats, original: Callable[..., torch.Tensor]):
    def forward(self: nn.Module, x: torch.Tensor, zq: torch.Tensor | None = None) -> torch.Tensor:
        if zq is not None or self.use_fused_norm:
            stats.fall("conditioned or fused-norm resnet block")
            return original(x, zq)
        padded = _norm_silu_padded(self.norm1, self.conv1, x)
        if padded is None:
            stats.fall("resnet norm1/conv1 outside the envelope")
            return original(x, zq)
        h = _conv_padded(self.conv1, padded)
        del padded
        padded = _norm_silu_padded(self.norm2, self.conv2, h)
        if padded is None:
            stats.fall("resnet norm2/conv2 outside the envelope")
            return original(x, zq)
        del h
        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        stats.fast += 1
        h = _conv_padded(self.conv2, padded)
        del padded
        return h.add_(x)

    return forward


def _fast_downsample_forward(stats: _Stats, original: Callable[..., torch.Tensor]):
    def forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        conv = self.conv
        extra = (0, 1, 0, 1) if self.space_stride == 2 else (0, 0, 0, 0)
        padded = None
        if self.pad_mode == conv.pad_mode and sum(conv.padding) != 0:
            padded = build_padded_input(x, conv, extra=extra, dtype=_input_dtype(x))
        if padded is None:
            stats.fall("downsample outside the envelope")
            return original(x)
        stats.fast += 1
        return _conv_padded(conv, padded)

    return forward


def _fast_encoder_forward(stats: _Stats, original: Callable[..., torch.Tensor]):
    def forward(self: nn.Module, x: torch.Tensor, zq: torch.Tensor | None = None) -> torch.Tensor:
        if zq is not None or self.use_fused_norm or getattr(self, "gradient_checkpointing", False):
            stats.fall("conditioned, fused-norm or checkpointed encoder")
            return original(x, zq)
        h = self.conv_in(x)
        for i_level in range(self.num_levels):
            level = self.down[i_level]
            for i_block in range(self.num_res_blocks[i_level]):
                h = level.block[i_block](h)
            if hasattr(level, "downsample"):
                h = level.downsample(h)
        padded = _norm_silu_padded(self.norm_out, self.conv_out, h)
        if padded is None:
            stats.fall("norm_out/conv_out outside the envelope")
            return self.conv_out(F.silu(self.norm_out(h)))
        del h
        return _conv_padded(self.conv_out, padded).contiguous()

    return forward


def _is_causal_conv(module: Any) -> bool:
    return (
        isinstance(module, nn.Conv3d)
        and callable(getattr(module, "_apply_padding", None))
        and all(hasattr(module, attr) for attr in ("pad_mode", "pad_mode_t", "causal", "spatial_parallel"))
    )


def _validate_encoder(encoder: nn.Module) -> str | None:
    """Return why the structure does not match the released encoder, or None."""
    if type(encoder).__name__ != "EncoderFCN3D":
        return f"unexpected encoder class {type(encoder).__name__}"
    for attr in ("conv_in", "down", "norm_out", "conv_out", "num_levels", "num_res_blocks", "use_fused_norm"):
        if not hasattr(encoder, attr):
            return f"encoder lacks {attr}"
    if encoder.use_fused_norm:
        return "MINIMAX_H3_USE_FUSED_NORM is on"
    if not _is_causal_conv(encoder.conv_in) or not _is_causal_conv(encoder.conv_out):
        return "conv_in/conv_out are not the checkpoint's causal convs"
    if _norm_kind(encoder.norm_out) is None:
        return f"unsupported norm_out {type(encoder.norm_out).__name__}"
    for level in encoder.down:
        for block in level.block:
            if type(block).__name__ != "ResnetBlock3D" or block.use_fused_norm:
                return f"unsupported resnet block {type(block).__name__}"
            if _norm_kind(block.norm1) is None or _norm_kind(block.norm2) is None:
                return "unsupported resnet block norm"
            if not (_is_causal_conv(block.conv1) and _is_causal_conv(block.conv2)):
                return "resnet convs are not the checkpoint's causal convs"
            shortcut = getattr(block, "nin_shortcut", None)
            if block.in_channels != block.out_channels and not _is_causal_conv(shortcut):
                return "resnet shortcut is not a causal conv"
        downsample = getattr(level, "downsample", None)
        if downsample is not None:
            if type(downsample).__name__ == "Downsample3D":
                if not _is_causal_conv(downsample.conv) or not hasattr(downsample, "space_stride"):
                    return "unsupported Downsample3D"
            elif not _is_causal_conv(downsample):
                return f"unsupported downsample {type(downsample).__name__}"
    return None


def install_h3_vae_encoder_fastpath(encoder: nn.Module | None) -> bool:
    """Rebind the checkpoint encoder's forwards to the fast path."""
    if encoder is None:
        return False
    if getattr(encoder, _INSTALLED_ATTR, None) is not None:
        return True
    reason = _validate_encoder(encoder)
    if reason is not None:
        logger.warning("[H3_VAE_ENC_FAST] not installed: %s", reason)
        return False
    stats = _Stats()
    convs = 0
    for module in encoder.modules():
        if _is_causal_conv(module):
            module.weight.data = module.weight.data.contiguous(memory_format=torch.channels_last_3d)
            module.forward = MethodType(_fast_conv_forward(stats, module.forward), module)
            convs += 1
    blocks = 0
    for level in encoder.down:
        for block in level.block:
            block.forward = MethodType(_fast_resnet_forward(stats, block.forward), block)
            blocks += 1
        downsample = getattr(level, "downsample", None)
        if downsample is not None and type(downsample).__name__ == "Downsample3D":
            downsample.forward = MethodType(_fast_downsample_forward(stats, downsample.forward), downsample)
    encoder.forward = MethodType(_fast_encoder_forward(stats, encoder.forward), encoder)
    setattr(encoder, _INSTALLED_ATTR, stats)
    logger.info(
        "[H3_VAE_ENC_FAST] installed: %d causal convs, %d resnet blocks, triton=%s",
        convs,
        blocks,
        _gn_triton.available(),
    )
    return True


__all__ = ["build_padded_input", "clear_h3_vae_encoder_fastpath_cache", "install_h3_vae_encoder_fastpath"]

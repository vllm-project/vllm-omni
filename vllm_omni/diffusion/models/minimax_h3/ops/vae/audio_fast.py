# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused Triton activations and weight-norm folding for MiniMax-H3 Audio VAE.

MiniMax-H3's BigVGAN audio decoder runs 127 ``Activation1d(SnakeBeta)`` modules
per decode, each issuing replicate padding, depthwise ``conv_transpose1d``,
TorchScript ``SnakeBeta``, replicate padding, and depthwise ``conv1d``, alongside
per-call ``weight_norm`` recomputations on every convolutional layer.

This module replaces those paths on the SM90 operator set below with the same
fp32 arithmetic; only the order in which the filter taps are summed differs
from the eager modules:

- Folds ``weight_norm`` parametrizations into plain ``weight`` parameters once
  at load time.
- Replaces matching ``ratio=2, kernel_size=12`` ``Activation1d(SnakeBeta)``
  layers with two Triton kernels: fused polyphase upsample + ``SnakeBeta`` and
  fused replicate-pad + low-pass downsample.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import MethodType
from typing import Any

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import _WeightNorm
from torch.nn.utils.weight_norm import WeightNorm
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.diffusion.config import get_current_diffusion_config_or_none

from . import _is_boolean_flag
from .dispatch import _supports_cuda_capability

logger = init_logger(__name__)

AUDIO_VAE_FAST_OPS_CONFIG = "minimax_h3_audio_vae_fast_ops"


def _parse_bool_option(additional_config: dict[str, Any] | None, key: str, default: bool) -> bool:
    value = (additional_config or {}).get(key, default)
    if not _is_boolean_flag(value):
        raise ValueError(f"MiniMax H3 additional_config.{key} must be a boolean")
    return bool(value)


def resolve_audio_vae_fast_options(
    device: torch.device,
    *,
    additional_config: dict[str, Any] | None = None,
) -> bool:
    """Return whether the fused fast path is enabled for the audio decoder.

    The path is enabled by default wherever an operator set exists; set
    ``additional_config.minimax_h3_audio_vae_fast_ops`` to ``false`` to keep
    the eager decode. A device without an operator set resolves to the
    reference path without reading the option.
    """
    if resolve_audio_vae_operators(device) is None:
        return False
    if additional_config is None:
        config = get_current_diffusion_config_or_none()
        additional_config = config.additional_config if config is not None else None
    return _parse_bool_option(additional_config, AUDIO_VAE_FAST_OPS_CONFIG, True)


if HAS_TRITON:

    @triton.jit
    def _audio_fused_upsample2_snake_kernel(
        x_ptr,
        y_ptr,
        w_even_ptr,
        w_odd_ptr,
        alpha_ptr,
        inv_beta_ptr,
        channels,
        length,
        s_even: tl.constexpr,
        s_odd: tl.constexpr,
        pad: tl.constexpr,
        block_t: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        bc = tl.program_id(1)
        c = bc % channels
        base_x = x_ptr + bc.to(tl.int64) * length
        base_y = y_ptr + bc.to(tl.int64) * (2 * length)

        alpha = tl.load(alpha_ptr + c)
        inv_b = tl.load(inv_beta_ptr + c)

        offs = pid_t * block_t + tl.arange(0, block_t)
        mask = offs < length

        acc_e = tl.zeros([block_t], dtype=tl.float32)
        acc_o = tl.zeros([block_t], dtype=tl.float32)
        for u in tl.static_range(6):
            we = tl.load(w_even_ptr + u)
            wo = tl.load(w_odd_ptr + u)
            ie = tl.minimum(tl.maximum(offs + s_even + u - pad, 0), length - 1)
            io = tl.minimum(tl.maximum(offs + s_odd + u - pad, 0), length - 1)
            acc_e += tl.load(base_x + ie, mask=mask, other=0.0) * we
            acc_o += tl.load(base_x + io, mask=mask, other=0.0) * wo

        se = tl.sin(alpha * acc_e)
        so = tl.sin(alpha * acc_o)
        ye = acc_e + inv_b * (se * se)
        yo = acc_o + inv_b * (so * so)

        tl.store(base_y + 2 * offs, ye, mask=mask)
        tl.store(base_y + 2 * offs + 1, yo, mask=mask)

    @triton.jit
    def _audio_fused_downsample2_kernel(
        x_ptr,
        y_ptr,
        f_ptr,
        t_in,
        t_out,
        pad_l: tl.constexpr,
        kernel_size: tl.constexpr,
        block_t: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        bc = tl.program_id(1)
        base_x = x_ptr + bc.to(tl.int64) * t_in
        base_y = y_ptr + bc.to(tl.int64) * t_out

        offs = pid_t * block_t + tl.arange(0, block_t)
        mask = offs < t_out
        acc = tl.zeros([block_t], dtype=tl.float32)
        for u in tl.static_range(kernel_size):
            w = tl.load(f_ptr + u)
            idx = tl.minimum(tl.maximum(2 * offs + u - pad_l, 0), t_in - 1)
            acc += tl.load(base_x + idx, mask=mask, other=0.0) * w
        tl.store(base_y + offs, acc, mask=mask)


def _has_weight_norm_parametrization(module: nn.Module) -> bool:
    parametrizations = getattr(module, "parametrizations", None)
    if parametrizations is None or "weight" not in parametrizations:
        return False
    return any(isinstance(entry, _WeightNorm) for entry in parametrizations["weight"])


def _has_legacy_weight_norm(module: nn.Module) -> bool:
    return any(isinstance(hook, WeightNorm) for hook in module._forward_pre_hooks.values())


def _fold_weight_norms(root: nn.Module, *, live_weights: bool) -> int:
    folded = 0
    for name, module in root.named_modules():
        try:
            if _has_weight_norm_parametrization(module):
                if live_weights:
                    params = module.parametrizations.weight
                    if len(params) != 1:
                        continue
                    spec = (params.original0.shape, params.original1.shape, params[0].dim)
                nn.utils.parametrize.remove_parametrizations(module, "weight")
                if live_weights:
                    module._omni_weight_norm = spec
            elif not live_weights and _has_legacy_weight_norm(module):
                nn.utils.remove_weight_norm(module)
            else:
                continue
        except Exception:
            logger.warning("MiniMax-H3 audio VAE weight_norm folding failed for %s", name, exc_info=True)
            continue
        folded += 1
    return folded


def _polyphase_taps(filt: torch.Tensor, pad_left: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Reverse the six tap pairs and select the even phase from the left padding."""
    taps = filt.detach().float().view(6, 2).T.flip(1).contiguous() * 2
    even = pad_left % 2
    return taps[even], taps[1 - even]


def _extract_polyphase_upsample(up: nn.Module) -> tuple[torch.Tensor, torch.Tensor, int, int, int] | None:
    """Validate an ``UpSample1d(ratio=2, kernel_size=12)`` and build polyphase taps."""
    if not (
        getattr(up, "ratio", None) == 2 and getattr(up, "stride", None) == 2 and getattr(up, "kernel_size", None) == 12
    ):
        return None
    filt = getattr(up, "filter", None)
    if not isinstance(filt, torch.Tensor) or filt.numel() != 12:
        return None
    pad = getattr(up, "pad", None)
    pad_left = getattr(up, "pad_left", None)
    pad_right = getattr(up, "pad_right", None)
    if not all(isinstance(v, int) for v in (pad, pad_left, pad_right)):
        return None
    if pad < 0 or pad_left < 11 or pad_right < 1 or pad_left != pad_right:
        return None
    if pad_left + pad_right != 4 * pad + 10:
        return None

    half_k = 6
    w_even, w_odd = _polyphase_taps(filt, pad_left)
    j0_even = pad_left // 2
    j0_odd = (pad_left + 1) // 2
    s_even = int(j0_even - (half_k - 1))
    s_odd = int(j0_odd - (half_k - 1))
    return w_even, w_odd, s_even, s_odd, int(pad)


def _extract_lowpass_downsample(dn_wrap: nn.Module) -> tuple[torch.Tensor, int] | None:
    """Validate a ``DownSample1d(ratio=2, kernel_size=12)`` with replicate padding."""
    dn = getattr(dn_wrap, "lowpass", None)
    if dn is None:
        return None
    if not (
        getattr(dn, "stride", None) == 2
        and getattr(dn, "kernel_size", None) == 12
        and getattr(dn, "padding", False) is True
        and getattr(dn, "padding_mode", None) == "replicate"
    ):
        return None
    filt = getattr(dn, "filter", None)
    pad_left = getattr(dn, "pad_left", None)
    pad_right = getattr(dn, "pad_right", None)
    if (
        not isinstance(filt, torch.Tensor)
        or filt.numel() != 12
        or not isinstance(pad_left, int)
        or not isinstance(pad_right, int)
    ):
        return None
    if pad_left < 0 or pad_right < 0 or pad_left + pad_right not in (10, 11):
        return None
    return filt.detach().float().view(12).contiguous(), int(pad_left)


def _snake_coefficient(act: nn.Module, value: torch.Tensor, *, inverse: bool) -> torch.Tensor:
    value = value.detach().float()
    if getattr(act, "alpha_logscale", False):
        value = torch.exp(value)
    if inverse:
        value = (value + float(getattr(act, "no_div_by_zero", 1e-9))).reciprocal()
    return value.view(-1).contiguous()


def _extract_snake_beta(act: nn.Module) -> tuple[torch.Tensor, torch.Tensor] | None:
    if type(act).__name__ != "SnakeBeta":
        return None
    alpha = getattr(act, "alpha", None)
    beta = getattr(act, "beta", None)
    if not isinstance(alpha, torch.Tensor) or not isinstance(beta, torch.Tensor):
        return None
    return _snake_coefficient(act, alpha, inverse=False), _snake_coefficient(act, beta, inverse=True)


def _fast_activation1d_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if torch.compiler.is_compiling() or not x.is_cuda or x.dtype != torch.float32 or x.ndim != 3:
        return self._omni_orig_forward(x)
    batch_size, channels, length = x.shape
    if length == 0 or batch_size == 0 or channels == 0:
        return self._omni_orig_forward(x)
    if self._omni_live_weights:
        w_even, w_odd = _polyphase_taps(self.upsample.filter, self.upsample.pad_left)
        dn_filter = self.downsample.lowpass.filter.view(12)
    else:
        w_even, w_odd = self._omni_w_even, self._omni_w_odd
        dn_filter = self._omni_dn_filter
    alpha, inv_beta = self._omni_sn_alpha, self._omni_sn_inv_beta
    xc = x.contiguous()
    mid = torch.empty((batch_size, channels, 2 * length), device=xc.device, dtype=xc.dtype)
    out = torch.empty_like(xc)
    block_t = 256
    grid = (triton.cdiv(length, block_t), batch_size * channels)
    _audio_fused_upsample2_snake_kernel[grid](
        xc,
        mid,
        w_even,
        w_odd,
        alpha,
        inv_beta,
        channels,
        length,
        s_even=self._omni_s_even,
        s_odd=self._omni_s_odd,
        pad=self._omni_up_pad,
        block_t=block_t,
        num_warps=4,
    )
    _audio_fused_downsample2_kernel[grid](
        mid,
        out,
        dn_filter,
        2 * length,
        length,
        pad_l=self._omni_dn_pad_left,
        kernel_size=12,
        block_t=block_t,
        num_warps=4,
    )
    return out


@dataclass(frozen=True)
class AudioVAEOperatorSet:
    """One validated hardware implementation of the H3 audio VAE operations."""

    supports: Callable[[torch.device], bool]
    fused_activation: Callable[[nn.Module, torch.Tensor], torch.Tensor]


def _supports_cuda_sm90(device: torch.device) -> bool:
    return _supports_cuda_capability(device, 90)


AUDIO_VAE_OPERATOR_TABLE: tuple[AudioVAEOperatorSet, ...] = (
    AudioVAEOperatorSet(supports=_supports_cuda_sm90, fused_activation=_fast_activation1d_forward),
)


def resolve_audio_vae_operators(device: torch.device) -> AudioVAEOperatorSet | None:
    for operators in AUDIO_VAE_OPERATOR_TABLE:
        if operators.supports(device):
            return operators
    return None


def install_audio_vae_fast_ops(root: nn.Module, *, device: torch.device, live_weights: bool = False) -> tuple[int, int]:
    """Fold ``weight_norm`` and install the fused Triton ``Activation1d`` on ``root``.

    Returns ``(weight_norms_folded, activations_patched)``. A device without an
    operator set keeps the reference implementation. Safe to call more than
    once on the same module. With live weights the native writer fills the
    folded weights and registered coefficients before the component is staged.
    """
    if getattr(root, "_omni_audio_vae_fast_installed", False):
        return 0, 0
    operators = resolve_audio_vae_operators(device)
    if operators is None:
        return 0, 0

    wn_folded = _fold_weight_norms(root, live_weights=live_weights)
    act_patched = 0
    for name, module in root.named_modules():
        if type(module).__name__ != "Activation1d":
            continue
        up_spec = _extract_polyphase_upsample(getattr(module, "upsample", None))
        dn_spec = _extract_lowpass_downsample(getattr(module, "downsample", None))
        snake_spec = _extract_snake_beta(getattr(module, "act", None))
        if up_spec is None or dn_spec is None or snake_spec is None:
            logger.debug(
                "MiniMax-H3 audio VAE Activation1d %s kept the reference path: upsample=%s downsample=%s act=%s",
                name,
                up_spec is not None,
                dn_spec is not None,
                snake_spec is not None,
            )
            continue
        w_even, w_odd, s_even, s_odd, up_pad = up_spec
        dn_filter, dn_pad_left = dn_spec
        sn_alpha, sn_inv_beta = snake_spec
        module._omni_live_weights = live_weights
        module._omni_s_even = s_even
        module._omni_s_odd = s_odd
        module._omni_up_pad = up_pad
        module._omni_dn_pad_left = dn_pad_left
        if live_weights:
            module._omni_sn_alpha = nn.Parameter(torch.empty_like(sn_alpha), requires_grad=False)
            module._omni_sn_inv_beta = nn.Parameter(torch.empty_like(sn_inv_beta), requires_grad=False)
        else:
            module.register_buffer("_omni_w_even", w_even, persistent=False)
            module.register_buffer("_omni_w_odd", w_odd, persistent=False)
            module.register_buffer("_omni_dn_filter", dn_filter, persistent=False)
            module.register_buffer("_omni_sn_alpha", sn_alpha, persistent=False)
            module.register_buffer("_omni_sn_inv_beta", sn_inv_beta, persistent=False)
        module._omni_orig_forward = module.forward
        module.forward = MethodType(operators.fused_activation, module)
        act_patched += 1

    root._omni_audio_vae_fast_installed = True
    if not act_patched:
        logger.warning(
            "MiniMax-H3 audio VAE fast ops matched no Activation1d layer under %s",
            type(root).__name__,
        )
    return wn_folded, act_patched


__all__ = [
    "AUDIO_VAE_FAST_OPS_CONFIG",
    "AUDIO_VAE_OPERATOR_TABLE",
    "AudioVAEOperatorSet",
    "install_audio_vae_fast_ops",
    "resolve_audio_vae_fast_options",
    "resolve_audio_vae_operators",
]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused Triton activations, weight-norm folding, and CUDAGraph decode for MiniMax-H3 Audio VAE.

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
- Replays per-shape CUDA graphs when the audio VAE stays resident on CUDA.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from types import MethodType
from typing import Any, NamedTuple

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
AUDIO_VAE_CUDAGRAPH_CONFIG = "minimax_h3_audio_vae_cudagraph"
AUDIO_VAE_CUDAGRAPH_MAX_SHAPES_CONFIG = "minimax_h3_audio_vae_cudagraph_max_shapes"
_MAX_CUDAGRAPH_SHAPES = 8
_MIN_REPLAYS_PER_CAPTURE = 64
_FINGERPRINT_TENSORS = 64


class AudioVAEFastOptions(NamedTuple):
    """Resolved fast-path switches for one audio decoder instance."""

    enable_fast_ops: bool
    enable_cudagraph: bool
    max_cudagraph_shapes: int


def _parse_bool_option(additional_config: dict[str, Any] | None, key: str) -> bool:
    value = (additional_config or {}).get(key, False)
    if not _is_boolean_flag(value):
        raise ValueError(f"MiniMax H3 additional_config.{key} must be a boolean")
    return bool(value)


def _parse_max_shapes(additional_config: dict[str, Any] | None) -> int:
    key = AUDIO_VAE_CUDAGRAPH_MAX_SHAPES_CONFIG
    value = (additional_config or {}).get(key, _MAX_CUDAGRAPH_SHAPES)
    if type(value) is not int or value < 1:
        raise ValueError(f"MiniMax H3 additional_config.{key} must be a positive integer")
    return value


def resolve_audio_vae_fast_options(
    device: torch.device,
    *,
    additional_config: dict[str, Any] | None = None,
) -> AudioVAEFastOptions:
    """Return the resolved fast-path switches for the audio decoder.

    Both flags are opt-in: they default to ``False`` so existing decodes keep
    their eager path until real-model GPU parity is proven for a deployment.
    A device without an operator set resolves to the reference path without
    reading the options.
    """
    if resolve_audio_vae_operators(device) is None:
        return AudioVAEFastOptions(False, False, _MAX_CUDAGRAPH_SHAPES)
    if additional_config is None:
        config = get_current_diffusion_config_or_none()
        additional_config = config.additional_config if config is not None else None
    return AudioVAEFastOptions(
        _parse_bool_option(additional_config, AUDIO_VAE_FAST_OPS_CONFIG),
        _parse_bool_option(additional_config, AUDIO_VAE_CUDAGRAPH_CONFIG),
        _parse_max_shapes(additional_config),
    )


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


def _fold_weight_norms(root: nn.Module) -> int:
    folded = 0
    for name, module in root.named_modules():
        try:
            if _has_weight_norm_parametrization(module):
                nn.utils.parametrize.remove_parametrizations(module, "weight")
            elif _has_legacy_weight_norm(module):
                nn.utils.remove_weight_norm(module)
            else:
                continue
        except Exception:
            logger.warning("MiniMax-H3 audio VAE weight_norm folding failed for %s", name, exc_info=True)
            continue
        folded += 1
    return folded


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
    scaled = filt.detach().float().view(12) * float(up.ratio)
    p_even = pad_left % 2
    j0_even = pad_left // 2
    p_odd = (pad_left + 1) % 2
    j0_odd = (pad_left + 1) // 2
    w_even = torch.stack([scaled[2 * (half_k - 1 - u) + p_even] for u in range(half_k)]).contiguous()
    w_odd = torch.stack([scaled[2 * (half_k - 1 - u) + p_odd] for u in range(half_k)]).contiguous()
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


def _extract_snake_beta(act: nn.Module) -> tuple[torch.Tensor, torch.Tensor] | None:
    if type(act).__name__ != "SnakeBeta":
        return None
    alpha = getattr(act, "alpha", None)
    beta = getattr(act, "beta", None)
    if not isinstance(alpha, torch.Tensor) or not isinstance(beta, torch.Tensor):
        return None
    alpha_f = alpha.detach().float()
    beta_f = beta.detach().float()
    if getattr(act, "alpha_logscale", False):
        alpha_f = torch.exp(alpha_f)
        beta_f = torch.exp(beta_f)
    eps = float(getattr(act, "no_div_by_zero", 1e-9))
    return alpha_f.view(-1).contiguous(), (beta_f.view(-1) + eps).reciprocal().contiguous()


def _fast_activation1d_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if torch.compiler.is_compiling() or not x.is_cuda or x.dtype != torch.float32 or x.ndim != 3:
        return self._omni_orig_forward(x)
    batch_size, channels, length = x.shape
    if length == 0 or batch_size == 0 or channels == 0:
        return self._omni_orig_forward(x)
    xc = x.contiguous()
    mid = torch.empty((batch_size, channels, 2 * length), device=xc.device, dtype=xc.dtype)
    out = torch.empty_like(xc)
    block_t = 256
    grid = (triton.cdiv(length, block_t), batch_size * channels)
    _audio_fused_upsample2_snake_kernel[grid](
        xc,
        mid,
        self._omni_w_even,
        self._omni_w_odd,
        self._omni_sn_alpha,
        self._omni_sn_inv_beta,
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
        self._omni_dn_filter,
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


def install_audio_vae_fast_ops(root: nn.Module, *, device: torch.device) -> tuple[int, int]:
    """Fold ``weight_norm`` and install the fused Triton ``Activation1d`` on ``root``.

    Returns ``(weight_norms_folded, activations_patched)``. A device without an
    operator set keeps the reference implementation. Safe to call more than
    once on the same module.
    """
    if getattr(root, "_omni_audio_vae_fast_installed", False):
        return 0, 0
    operators = resolve_audio_vae_operators(device)
    if operators is None:
        return 0, 0

    wn_folded = _fold_weight_norms(root)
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
        module.register_buffer("_omni_w_even", w_even, persistent=False)
        module.register_buffer("_omni_w_odd", w_odd, persistent=False)
        module._omni_s_even = s_even
        module._omni_s_odd = s_odd
        module._omni_up_pad = up_pad
        module.register_buffer("_omni_dn_filter", dn_filter, persistent=False)
        module._omni_dn_pad_left = dn_pad_left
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


@dataclass
class _AudioVAEGraph:
    graph: Any
    static_z: torch.Tensor
    static_y: torch.Tensor
    sentinels: tuple[tuple[nn.Module, str], ...]
    fingerprint: tuple[tuple[int, torch.device], ...] | None


def _storage_sentinels(module: nn.Module, limit: int = _FINGERPRINT_TENSORS) -> tuple[tuple[nn.Module, str], ...]:
    owners: list[tuple[nn.Module, str]] = []
    for owner in module.modules():
        owners.extend((owner, name) for name, _ in owner.named_parameters(recurse=False))
        owners.extend((owner, name) for name, _ in owner.named_buffers(recurse=False))
    return tuple(owners[:: max(1, len(owners) // limit)])


def _storage_fingerprint(sentinels: tuple[tuple[nn.Module, str], ...]) -> tuple[tuple[int, torch.device], ...] | None:
    fingerprint = []
    for owner, name in sentinels:
        tensor = getattr(owner, name, None)
        if tensor is None:
            return None
        fingerprint.append((tensor.data_ptr(), tensor.device))
    return tuple(fingerprint)


class AudioVAECUDAGraphRunner:
    """Per-shape CUDA graph cache for MiniMax-H3 audio decoding.

    A graph reads the decoder's weights at the storage addresses they had when
    it was captured, so the cache samples those addresses and drops a graph as
    soon as they change. A topology that moves the weights between decodes can
    never replay a graph; the runner then stops capturing and says so instead
    of paying a capture per decode. Capturing stops the same way when a full
    cache has not served ``_MIN_REPLAYS_PER_CAPTURE`` replays per captured
    graph, and graphs of one generation share a single memory pool.
    """

    def __init__(self, module: nn.Module, *, max_shapes: int = _MAX_CUDAGRAPH_SHAPES) -> None:
        self._module = module
        self._max_shapes = max(1, int(max_shapes))
        self._graphs: dict[
            tuple[tuple[int, ...], torch.dtype, torch.device],
            _AudioVAEGraph,
        ] = {}
        self._pool: Any | None = None
        self._disabled = False
        self._invalidated = False
        self._captures = 0
        self._replays = 0
        self._failed: set[tuple[tuple[int, ...], torch.dtype, torch.device]] = set()

    @property
    def cached_shapes(self) -> int:
        return len(self._graphs)

    @property
    def disabled(self) -> bool:
        return self._disabled

    def clear(self) -> None:
        if self._graphs:
            self._invalidated = True
        self._drop_generation()

    def _drop_generation(self) -> None:
        self._graphs.clear()
        self._pool = None

    def _stop_capturing(self, reason: str) -> None:
        self._disabled = True
        logger.warning("MiniMax-H3 audio VAE CUDA graphs: %s; no further graph is captured", reason)

    def run(
        self,
        latent: torch.Tensor,
        eager_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if (
            not latent.is_cuda
            or torch.version.hip is not None
            or torch.compiler.is_compiling()
            or torch.cuda.is_current_stream_capturing()
        ):
            return eager_fn(latent)

        key = (tuple(latent.shape), latent.dtype, latent.device)
        entry = self._graphs.get(key)
        if entry is not None:
            if entry.fingerprint is not None and entry.fingerprint == _storage_fingerprint(entry.sentinels):
                entry.static_z.copy_(latent)
                entry.graph.replay()
                self._replays += 1
                return entry.static_y.clone()
            self.clear()

        if self._disabled or key in self._failed:
            return eager_fn(latent)
        if self._invalidated and self._captures:
            self._stop_capturing("the decoder weights moved between decodes, so no captured graph survives")
            return eager_fn(latent)
        if len(self._graphs) >= self._max_shapes:
            if self._replays < _MIN_REPLAYS_PER_CAPTURE * self._captures:
                self._stop_capturing(
                    f"the cache is full at {len(self._graphs)} shapes after {self._replays} replays "
                    f"for {self._captures} captures"
                )
                return eager_fn(latent)
            logger.info("MiniMax-H3 audio VAE CUDA graph cache full; retiring %d graphs", len(self._graphs))
            self._drop_generation()

        try:
            with torch.inference_mode(False):
                static_z = torch.empty(latent.shape, device=latent.device, dtype=latent.dtype)
            static_z.copy_(latent)
            capture_stream = torch.cuda.Stream(device=latent.device)
            capture_stream.wait_stream(torch.cuda.current_stream(latent.device))
            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    eager_fn(static_z)
            torch.cuda.current_stream(latent.device).wait_stream(capture_stream)
            torch.accelerator.synchronize(latent.device)
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self._pool, stream=capture_stream, capture_error_mode="thread_local"):
                static_y = eager_fn(static_z)
            torch.accelerator.synchronize(latent.device)
            sentinels = _storage_sentinels(self._module)
        except Exception:
            self._failed.add(key)
            self._drop_generation()
            logger.warning(
                "MiniMax-H3 audio VAE CUDA graph capture failed for %s; decoding eagerly",
                key,
                exc_info=True,
            )
            return eager_fn(latent)

        self._graphs[key] = _AudioVAEGraph(
            graph=graph,
            static_z=static_z,
            static_y=static_y,
            sentinels=sentinels,
            fingerprint=_storage_fingerprint(sentinels),
        )
        self._captures += 1
        self._invalidated = False
        static_z.copy_(latent)
        graph.replay()
        return static_y.clone()


__all__ = [
    "AUDIO_VAE_CUDAGRAPH_CONFIG",
    "AUDIO_VAE_CUDAGRAPH_MAX_SHAPES_CONFIG",
    "AUDIO_VAE_FAST_OPS_CONFIG",
    "AUDIO_VAE_OPERATOR_TABLE",
    "AudioVAECUDAGraphRunner",
    "AudioVAEFastOptions",
    "AudioVAEOperatorSet",
    "install_audio_vae_fast_ops",
    "resolve_audio_vae_fast_options",
    "resolve_audio_vae_operators",
]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replacement forwards for the diffusers Wan VAE decoder and encoder modules.

Each function below is bound per module instance (``types.MethodType``) by
:mod:`.install`; the diffusers classes themselves are never modified. Every
function at the ``lossless`` level reproduces the diffusers 0.40 operation
order exactly and only differs in how the bytes move:

* ``WanRMS_norm``: fp32 ``vector_norm`` straight from the low-precision tensor
  plus one fused Triton epilogue (see :mod:`vllm_omni.diffusion.layers.vae_norm_epilogue`), optionally with
  the following SiLU folded in. At the ``channels_last`` level the single-pass
  kernel also absorbs the bias of the ``conv1`` that feeds ``norm2``.
* ``WanCausalConv3d`` and every cached call site: the ``clone`` + ``cat`` +
  ``F.pad`` triple becomes one layout-preserving kernel that also writes the
  next cache frames; all-zero paddings skip ``F.pad`` entirely.
  Eligible encoder norm/SiLU consumers write directly into that temporal input
  and cache, avoiding a separate normalized activation (:mod:`.triton_norm_cache`).
* ``WanResidualUpBlock``: ``x + DupUp3D(x)`` becomes one gather + add that
  also applies the bias of the upsampler's ``Conv2d`` (which feeds nothing else).
* ``WanResample``: the ``upsample3d`` time interleave becomes one strided copy.
* ``WanUpsample``: the nearest-exact 2x upsample becomes one gather kernel
  that reads the strided frame-major input in place (see
  :mod:`.triton_upsample`); it only replicates values, so the upstream fp32
  round trip is the identity and is skipped.

The opt-in ``channels_last`` level also changes convolution and normalization
arithmetic. Its first-frame causal Conv3d uses the mathematically equivalent
Conv2d when there is no history; floating-point outputs need not be bit-exact.
Whenever a kernel declines an input, the reference expression is used.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from weakref import WeakKeyDictionary

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.autoencoders.autoencoder_kl_wan import (
    CACHE_T,
    WanCausalConv3d,
    WanDecoder3d,
    WanResample,
    WanResidualBlock,
    WanResidualUpBlock,
    WanUpsample,
)
from vllm.logger import init_logger

from vllm_omni.diffusion.layers.vae_rms_norm import kernels_allowed as _kernels_allowed
from vllm_omni.diffusion.layers.vae_rms_norm import rms_norm_fastpath as shared_rms_norm_fastpath

from . import families as fam
from . import triton_data_movement as dm
from . import triton_norm_cache as nc
from . import triton_rms_norm_cl as cl
from . import triton_upsample as up
from . import xpu_conv as _xconv
from ._utils import suggests_channels_last

logger = init_logger(__name__)

CFG_ATTR = "_vllm_omni_wan_fastpath_cfg"
_NORM_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class _ProbeScope:
    """Identity shared by the layers of one installation, not its device-specific probe results."""


@dataclass(frozen=True)
class FastPathConfig:
    """Per-installation switches read by the bound forwards.

    ``channels_first_tail`` (decoder only, see ``families.WanVaeFamily.xpu_channels_first_tail``) converts the
    activation to channels-first before the last up block, whose modules are bound with a channels-first
    configuration. That configuration keeps the channels_last level (its tolerance and fusions) and sets
    ``channels_first_activations``, which only changes the activation layout (``channels_last_activations``).
    ``fuse_conv_residual`` (XPU channels_last decoder) runs ``conv2 + residual`` as one oneDNN convolution, see
    :func:`_conv_add_residual`.
    """

    fused_silu_dtypes: frozenset[torch.dtype] = frozenset()
    channels_last: bool = False
    clone_encoder_shortcuts: bool = False
    fuse_norm_cache: bool = False
    # Keep the reference BF16 roundings in the channels-last norm (encoder only).
    exact_bf16_norm: bool = False
    # Lossless paths and the decoder output projection retain bitwise probes.
    verify_spatial_padding: bool = True
    # The decoder passes ``first_chunk`` to its up blocks (Wan); Qwen-Image's up blocks take no such argument.
    up_blocks_take_first_chunk: bool = True
    # Probe the norm reduction (see vae_rms_norm.fp32_channel_norm): only for families whose reference norm
    # normalizes an fp32 copy. A family whose reference reads the low-precision tensor keeps that reduction.
    probe_norm_reduction: bool = True
    # Single-frame ``Conv2d`` causal convs under channels_last: keep the output channels-last for the next consumer
    # (decoder), or return it contiguous (encoder, whose strided downsample convs are slower on channels-last input).
    keep_channels_last: bool = True
    single_frame_conv2d: bool = False
    implicit_spatial_padding: bool = False
    channels_first_tail: bool = False
    fuse_conv_residual: bool = False
    channels_first_activations: bool = False
    probe_scope: _ProbeScope = field(default_factory=_ProbeScope, init=False, compare=False, repr=False)

    @property
    def channels_last_activations(self) -> bool:
        """Whether the bound forwards produce channels-last activations (``channels_last`` sets the tolerance level)."""
        return self.channels_last and not self.channels_first_activations


def is_diffusers_rms_norm(module: Any) -> bool:
    """True for a diffusers ``WanRMS_norm`` instance or a registered family's RMS norm with the same numerics.

    ``WanRMS_norm`` is identified by name because the Wan 2.2 NPU patch rebinds
    ``WanRMS_norm`` to ``RMSNormVAE`` in diffusers' module namespace; instances
    created before that patch keep the original class.
    ``RMSNormVAE`` has different numerics (eps 1e-6, no fp32 upcast) and is
    deliberately not matched. Other families' norms (``families.WanVaeFamily.rms_norm``)
    match by exact type.
    """
    cls = type(module)
    return (
        ((cls.__name__ == "WanRMS_norm" and cls.__module__.startswith("diffusers.")) or cls in fam.rms_norm_types())
        and isinstance(getattr(module, "gamma", None), torch.Tensor)
        and hasattr(module, "scale")
        and hasattr(module, "channel_first")
    )


def _has_standard_forward(module: nn.Module, *installed: Callable) -> bool:
    forward = module.forward
    return getattr(forward, "__self__", None) is module and getattr(forward, "__func__", None) in (
        type(module).forward,
        *installed,
    )


def _has_forward_hooks(*modules: nn.Module | None) -> bool:
    """Whether calling any of ``modules`` would run forward hooks, so the call cannot be inlined.

    Global module hooks count for every module. Checked on every call, so hooks
    registered after installation are honored. Optimizations inside a module's
    own forward stay active: its hooks still see the real arguments and output.
    """
    if nn.modules.module._global_forward_pre_hooks or nn.modules.module._global_forward_hooks:
        return True
    return any(m is not None and (m._forward_pre_hooks or m._forward_hooks) for m in modules)


# --------------------------------------------------------------------------- #
# WanRMS_norm
# --------------------------------------------------------------------------- #


def _add_channel_bias(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Out-of-place ``x + bias`` per channel; rounds exactly like ATen's in-place conv bias ``add_``."""
    return x + bias.view(1, -1, *([1] * (x.dim() - 2)))


def rms_norm_fastpath(
    norm: nn.Module, x: torch.Tensor, *, silu: bool = False, bias: torch.Tensor | None = None
) -> torch.Tensor | None:
    """``WanRMS_norm(x + bias)`` (optionally followed by SiLU) with fewer passes, or ``None``.

    ``bias`` is the un-added per-channel bias of the convolution that produced
    ``x``; only the channels-last kernel absorbs it, every other path adds it
    first with ATen's rounding. ``None`` means the caller must run the reference
    forward (autograd, tensor bias, channel-last norm, unsupported dtype,
    gamma/activation dtype mismatch) and is responsible for adding ``bias`` itself.
    """
    if torch.is_grad_enabled():
        return None
    if not getattr(norm, "channel_first", False):
        return None
    norm_bias = norm.bias
    if not (isinstance(norm_bias, float) and norm_bias == 0.0):
        return None
    gamma = norm.gamma
    if x.dtype not in _NORM_DTYPES or gamma.dtype is not x.dtype:
        return None
    if x.dim() not in (4, 5) or gamma.dim() != x.dim() - 1 or x.numel() == 0:
        return None

    cfg = getattr(norm, CFG_ATTR, None)
    if cfg is not None and cfg.channels_last and _kernels_allowed(x):
        # Tier 2: one read, one write; not bit-exact (different reduction order).
        out = cl.rms_norm_channels_last(x, gamma, norm.scale, silu=silu, bias=bias, exact_bf16=cfg.exact_bf16_norm)
        if out is not None:
            return out
    # A fast-path binding: its output must be bitwise ``off``, which for most families means the reduction over
    # an fp32 copy (probed); for a family whose reference reads the low-precision tensor it means that instead.
    probe_reduction = cfg.probe_norm_reduction if cfg is not None else True
    return shared_rms_norm_fastpath(norm, x, silu=silu, bias=bias, probe_reduction=probe_reduction)


def rms_norm_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    out = rms_norm_fastpath(self, x)
    if out is not None:
        return out
    return type(self).forward(self, x)


def _norm_act(
    norm: nn.Module, act: nn.Module, x: torch.Tensor, *, pending_bias: torch.Tensor | None = None
) -> torch.Tensor:
    """``act(norm(x + pending_bias))`` with the SiLU (and the bias) folded into the norm kernel when possible.

    ``pending_bias`` is the per-channel bias the producing convolution left
    un-added (see :func:`_run_cached_causal_conv` with ``return_bias=True``).
    """
    cfg = getattr(norm, CFG_ATTR, None)
    if cfg is not None and is_diffusers_rms_norm(norm) and not _has_forward_hooks(norm):
        # SiLU is folded into the norm kernel when the epilogue was proven exact
        # for this dtype, or always under the (tolerance-based) channels_last level.
        fuse = (
            type(act) is nn.SiLU
            and not act.inplace
            and not _has_forward_hooks(act)
            and (x.dtype in cfg.fused_silu_dtypes or cfg.channels_last)
        )
        out = rms_norm_fastpath(norm, x, silu=fuse, bias=pending_bias)
        if out is not None:
            return out if fuse else act(out)
    if pending_bias is not None:
        x = _add_channel_bias(x, pending_bias)
    return act(norm(x))


# --------------------------------------------------------------------------- #
# WanCausalConv3d and its cached call sites
# --------------------------------------------------------------------------- #


def causal_conv_forward(self: WanCausalConv3d, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
    padding = self._padding
    cfg = getattr(self, CFG_ATTR, None)
    if (
        cfg is not None
        and (cfg.single_frame_conv2d or cfg.implicit_spatial_padding)
        and x.ndim == 5
        and x.dtype in _NORM_DTYPES
        and self.padding_mode == "zeros"
        and self.padding == (0, 0, 0)
    ):
        left, right, top, bottom, history, end = padding
        if (
            cfg.single_frame_conv2d
            and cache_x is None
            and x.shape[2] == 1
            and self.stride[0] == self.dilation[0] == 1
            and (history, end) == (self.kernel_size[0] - 1, 0)
        ):
            return _current_frame_conv2d(self, x, self.bias, channels_last=False)
        if (
            cfg.implicit_spatial_padding
            and left == right
            and top == bottom
            and (left or top)
            and not end
            and self.stride == self.dilation == (1, 1, 1)
            and (cache_x is None or cache_x.shape[2] <= history)
        ):
            if cache_x is not None and history:
                x = torch.cat((cache_x.to(x.device), x), dim=2)
                history -= cache_x.shape[2]
            if history:
                x = F.pad(x, (0, 0, 0, 0, history, 0))
            candidate, _, _ = _spatial_padding_forms(self, self.bias)
            return candidate(x, self.weight)
    if not any(padding):
        # 1x1x1 convolutions: upstream still runs ``F.pad(x, [0] * 6)``, a full
        # fill + copy. Skipping it is the identity.
        return _xconv.module_conv3d(self, x)
    if _kernels_allowed(x) and (cache_x is None or (cache_x.device == x.device and cache_x.dtype == x.dtype)):
        history = cache_x if padding[4] > 0 else None
        # Preferred: temporal concat only + cuDNN spatial padding, sharing the
        # cached call sites' verdicts, so hooked convolutions keep it too.
        verdicts = _SPATIAL_PAD_VERDICTS.setdefault(self, {})
        key = _conv_verdict_key(self, x, 0 if history is None else history.shape[2])
        if _time_assembly_allowed(self, x, history, self.bias, verdicts, key):
            assembled = dm.cat_time_5d(x, history, padding[4])
            if assembled is not None:
                return _conv_with_spatial_padding(self, assembled, self.bias, verdicts, key)
        assembled = dm.cat_pad_5d(x, history, padding)
        if assembled is not None:
            return _xconv.module_conv3d(self, assembled)
    # Bound only to exact family types, so this is the module's own reference forward.
    return type(self).forward(self, x, cache_x)


def _conv_without_bias(conv: nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
    """The cuDNN call ``nn.Conv3d.forward`` makes, minus ATen's separate ``add_(bias)``."""
    return _xconv.conv3d(x, conv.weight, None, conv.stride, conv.padding, conv.dilation, conv.groups)


def _may_defer_conv_bias(owner: nn.Module, x: torch.Tensor) -> bool:
    """Whether the bias of a convolution in ``owner`` may be left for a later kernel to add.

    ATen's CUDA convolution adds the bias in a separate pass after cuDNN rounds
    the output, so adding it later (inside the norm or residual kernel) gives
    the same bits. oneDNN on XPU and muDNN on MUSA add it inside the fp32
    accumulator before the one rounding; deferring it changes ~27% of bf16/fp16
    outputs by an ulp, so the lossless level keeps the bias in the convolution
    there. The ``channels_last`` level is tolerance-based and defers everywhere.
    """
    if x.device.type not in ("xpu", "musa"):
        return True
    cfg = getattr(owner, CFG_ATTR, None)
    return cfg is not None and cfg.channels_last


def _deferred_conv_bias(conv: nn.Module, output: torch.Tensor) -> torch.Tensor | None:
    """Round a deferred bias as autocast would inside the producing convolution.

    Use the output dtype: autocast can change it even when the input and
    parameters are fp32. Matching dtypes keep the original parameter without
    allocating a copy.
    """
    return None if conv.bias is None else conv.bias.to(dtype=output.dtype)


# Each cache retains at most this many verdicts per live convolution module.
_MAX_VERDICTS_PER_CONV = 128
# Per conv module: {(x.shape, cache_frames, dtype, layout): cuDNN padding is bitwise
# identical to a pre-padded input}. ``False`` routes that shape to the padded path.
_SPATIAL_PAD_VERDICTS: WeakKeyDictionary[nn.Module, dict[tuple, bool]] = WeakKeyDictionary()
# Per conv module: {(x.shape, cache_frames, dtype): the convolution of the channels-last
# assembled input is bitwise identical to the channels-first one}.
_CONV_OUT_LAYOUT_VERDICTS: WeakKeyDictionary[nn.Module, dict[tuple, bool]] = WeakKeyDictionary()
# Keep device verdicts out of serialized/deep-copied VAEs and release them on uninstall.
_SHARED_SPATIAL_VERDICTS: WeakKeyDictionary[_ProbeScope, dict[tuple, bool]] = WeakKeyDictionary()


def _record_verdict(verdicts: dict[tuple, bool], key: tuple, verdict: bool) -> None:
    """Remember a verdict, evicting the oldest entry when the cache is full."""
    verdicts[key] = verdict
    if len(verdicts) > _MAX_VERDICTS_PER_CONV:
        del verdicts[next(iter(verdicts))]


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    int_dtype = torch.int16 if a.element_size() == 2 else torch.int32
    # A same-size dtype view works for any strides, so no contiguous copies are made.
    return bool(torch.equal(a.view(int_dtype), b.view(int_dtype)))


_PROBE_SEED = 0
# On SM90 with cuDNN 9.24, implicit and explicit spatial padding can agree on
# eight Gaussian draws but differ by an ulp on a later BF16 or FP16 frame.
_PROBE_TRIALS = 8


def _random_like(t: torch.Tensor, generator: torch.Generator, std: float = 1.0) -> torch.Tensor:
    """Gaussian tensor with ``t``'s shape, dtype and strides on the generator's device (``t`` may be on ``meta``)."""
    out = torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=generator.device)
    return out.normal_(0.0, std, generator=generator)


def _probe_input(x: torch.Tensor, generator: torch.Generator, cancel: bool) -> torch.Tensor:
    if not cancel:
        return _random_like(x, generator)
    # Scale the cancelling products by a power of two so the convolution bias
    # does not round away small differences in the accumulator.
    probe = _random_like(x, generator, std=4096.0)
    first, second = probe.chunk(2, dim=1)
    second.copy_(first)
    return probe


# Process-global and written without a lock, like the verdict caches below: a VAE is driven by one thread per
# process, and a race would at worst miscount or repeat a probe, never change a convolution's result.
# First-use probe outcomes since the last reset_probe_stats(): "equal" / "not_equal" verdicts recorded,
# "declined_memory" (not run: too little free memory) and "declined_oom" (ran out of memory while probing).
_PROBE_STATS: Counter[str] = Counter()
# A probe runs only if its scratch needs at most 1 / _PROBE_HEADROOM of the free memory: a verdict is cached for
# the process, so none is taken near the limit, where backends may pick lower-workspace algorithms.
_PROBE_HEADROOM = 2.0


def is_device_oom(exc: BaseException) -> bool:
    """Whether ``exc`` means the device ran out of memory.

    Besides ``torch.OutOfMemoryError`` from the caching allocator, XPU raises a
    plain ``RuntimeError`` from Level Zero when an allocation made outside the
    allocator (e.g. by a reduction) fails because the allocator holds the rest.
    """
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    message = str(exc) if isinstance(exc, RuntimeError) else ""
    return "UR_RESULT_ERROR_OUT_OF_RESOURCES" in message or "UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY" in message


def probe_stats() -> dict[str, int]:
    """Counts of first-use probe outcomes (see ``_PROBE_STATS``), e.g. to check how often probes were declined."""
    return {key: _PROBE_STATS[key] for key in ("equal", "not_equal", "declined_memory", "declined_oom")}


def reset_probe_stats() -> None:
    _PROBE_STATS.clear()


def _log_probe_skipped(conv: nn.Module, x: torch.Tensor) -> None:
    logger.info_once(
        "Not enough free device memory to verify the fast path for %s %s; using the reference formulation for "
        "this call (verified once memory allows)",
        type(conv).__name__,
        tuple(x.shape),
    )


def _probe_fits(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether a probe's scratch tensors fit, with headroom, in the device memory that is free now.

    A probe holds a random weight, a random input shaped like ``x`` (which may
    be a ``meta`` template of an input not built yet), the reference's prepared
    copy of it (at most a padded copy) and both outputs, on top of the live
    decode state. Counts memory the caching allocator has reserved but not
    handed out; 10% covers the padding and allocator rounding, and the probe
    must fit ``_PROBE_HEADROOM`` times over.
    """
    out_bytes = x.nbytes * weight.shape[0] // x.shape[1]  # same spatial size, at most as many frames
    need = weight.nbytes + int(1.1 * (2 * x.nbytes + 2 * out_bytes))
    device = weight.device
    try:
        device_module = torch.get_device_module(device)
        free, _ = device_module.mem_get_info(device)
        free += device_module.memory_reserved(device) - device_module.memory_allocated(device)
    except Exception:  # backend without memory queries: rely on the out-of-memory fallback
        return True
    return need * _PROBE_HEADROOM <= free


def _assembly_template(
    x: torch.Tensor, history: torch.Tensor | None, frames: int, spatial: tuple[int, int] = (0, 0), channels_last=None
) -> torch.Tensor:
    """A ``meta`` tensor with the shape and layout ``dm.cat_time_5d`` / ``dm.cat_pad_5d`` would assemble."""
    batch, channels, _, height, width = x.shape
    if channels_last is None:  # the layout upstream's torch.cat would pick
        channels_last = suggests_channels_last(x) and (history is None or suggests_channels_last(history))
    return torch.empty(
        (batch, channels, frames, height + 2 * spatial[0], width + 2 * spatial[1]),
        dtype=x.dtype,
        device="meta",
        memory_format=torch.channels_last_3d if channels_last else torch.contiguous_format,
    )


def _spatial_padding_forms(conv: nn.Module, bias: torch.Tensor | None):
    """``(candidate, pad, padded)``: the conv with the spatial padding inside it, and the pre-padded reference."""
    pad_height, pad_width = conv._padding[2], conv._padding[0]
    pads = (pad_width, pad_width, pad_height, pad_height, 0, 0)

    def candidate(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _xconv.conv3d(x, weight, bias, conv.stride, (0, pad_height, pad_width), conv.dilation, conv.groups)

    def pad(x: torch.Tensor) -> torch.Tensor:
        return F.pad(x, pads)

    def padded(x_padded: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _xconv.conv3d(x_padded, weight, bias, conv.stride, 0, conv.dilation, conv.groups)

    return candidate, pad, padded


def _probe_spatial_padding(
    conv: nn.Module, template: torch.Tensor, bias: torch.Tensor | None, key: tuple
) -> bool | None:
    """Reuse identical seeded Conv3d comparisons on the cold path only.

    The probe draws its own input and weight. A bias, in contrast, comes from
    the real layer and can hide differences through rounding. Only a call
    without a bias (including a deferred bias) can reuse another layer's work.
    """
    cfg = getattr(conv, CFG_ATTR, None)
    shared = None
    if (
        cfg is not None
        and bias is None
        and conv.weight.device.type == "cuda"
        and torch.backends.cudnn.is_available()
        and torch.backends.cudnn.enabled
        and not torch.backends.cudnn.benchmark
    ):
        # The template fully describes the input after temporal assembly,
        # including the layout chosen from both the current and cached frames.
        # Keep dtype, weight stride, device, autocast and backend settings.
        signature = (
            type(conv),
            tuple(conv.weight.shape),
            conv.stride,
            tuple(conv._padding),
            conv.dilation,
            conv.groups,
            tuple(template.shape),
            template.stride(),
            key[2:],
        )
        shared = _SHARED_SPATIAL_VERDICTS.setdefault(cfg.probe_scope, {})
        cached = shared.get(signature)
        if cached is not None:
            # The next layer can have less workspace available. Retain
            # the per-layer memory fallback even on a shared hit.
            if not _probe_fits(template, conv.weight):
                _PROBE_STATS["declined_memory"] += 1
                return None
            return cached
    candidate, pad, padded = _spatial_padding_forms(conv, bias)
    verdict = _equal_on_random_operands(template, conv.weight, candidate, padded, pad)
    if shared is not None and verdict is not None:
        _record_verdict(shared, signature, verdict)
    return verdict


def _time_assembly_allowed(
    conv: nn.Module,
    x: torch.Tensor,
    history: torch.Tensor | None,
    bias: torch.Tensor | None,
    verdicts: dict[tuple, bool],
    key: tuple,
    channels_last: bool | None = None,
) -> bool:
    """Whether to assemble ``conv``'s input in time only (spatial padding inside the conv) for ``key``.

    An unverified shape is probed here, before anything is assembled, on a
    template of the time-assembled input. A shape whose probe is declined
    (memory) or fails takes the pre-padded assembly instead: one tensor, the
    reference's conv input, so the call never holds more memory than ``off``.
    """
    cfg = getattr(conv, CFG_ATTR, None)
    if key in verdicts or (cfg is not None and cfg.channels_last and not cfg.verify_spatial_padding):
        return verdicts.get(key, True)
    template = _assembly_template(x, history, conv._padding[4] + x.shape[2], channels_last=channels_last)
    verdict = _probe_spatial_padding(conv, template, bias, key)
    if verdict is None:
        _log_probe_skipped(conv, x)
        return False
    _record_verdict(verdicts, key, verdict)
    if not verdict:
        logger.info(
            "cuDNN spatial padding is not bitwise identical to pre-padded input for %s %s; "
            "using the pre-padded path for this shape",
            type(conv).__name__,
            tuple(template.shape),
        )
    return verdict


def _equal_on_random_operands(
    x: torch.Tensor,
    weight: torch.Tensor,
    candidate: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    reference: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    reference_input: Callable[[torch.Tensor], torch.Tensor],
) -> bool | None:
    """Compare two convolution formulations on several seeded stand-ins for ``x`` and ``weight``.

    Agreement on the real operands proves little: all-zero activations or
    weights give the same bytes under any kernel. cuDNN picks the kernel from
    the verdict key's metadata, but two deterministic low-precision kernels
    can still disagree by an ulp on some inputs, so every one of
    ``_PROBE_TRIALS`` probes has to match before the verdict is reused for a
    later input or weight update. A private generator leaves the global RNG
    streams untouched.

    ``reference`` convolves ``reference_input(x)`` (the pre-padded or
    channels-first copy). Each probe input is drawn twice from the same
    generator state, so each formulation's input is freed before the other's
    is created; callers probe before running the real convolution. Trials are
    sequential, so the first call for a shape holds at most one probe input,
    the reference copy and the two probe outputs.

    Returns ``None`` when the probe does not fit in free device memory (see
    :func:`_probe_fits`) or runs out of it: the caller then runs the reference
    formulation for this call and records nothing, so the shape is probed
    again once memory allows. The first call therefore never needs more
    memory than the reference path, and devices with room keep the fast path.
    ``x`` only provides the shape, dtype and layout, so callers pass a ``meta``
    template of an input they have not assembled yet.
    """
    if not _probe_fits(x, weight):
        _PROBE_STATS["declined_memory"] += 1
        return None
    fan_in_std = weight[0].numel() ** -0.5
    # For ungrouped low-precision Conv3d, use the last trial to expose
    # different accumulation orders. Equal input halves and opposite weight
    # halves sum to zero in exact arithmetic, even at the padded edges.
    can_cancel = (
        x.ndim == 5
        and x.shape[1] == weight.shape[1]
        and x.shape[1] % 2 == 0
        and (x.dtype in (torch.float16, torch.bfloat16) or torch.is_autocast_enabled(weight.device.type))
    )
    try:
        equal = True
        for trial in range(_PROBE_TRIALS):
            # ``x`` may be a ``meta`` template: the probe operands live on the weight's device.
            generator = torch.Generator(device=weight.device).manual_seed(_PROBE_SEED + trial)
            probe_weight = _random_like(weight, generator, std=fan_in_std)
            cancel = can_cancel and trial == _PROBE_TRIALS - 1
            if cancel:
                first, second = probe_weight.chunk(2, dim=1)
                second.copy_(first).neg_()
            state = generator.get_state()
            reference_out = reference(reference_input(_probe_input(x, generator, cancel)), probe_weight)
            generator.set_state(state)
            if not _bitwise_equal(candidate(_probe_input(x, generator, cancel), probe_weight), reference_out):
                equal = False  # one mismatch rejects the shape
                break
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        if not is_device_oom(exc):
            raise
        _PROBE_STATS["declined_oom"] += 1
        return None
    _PROBE_STATS["equal" if equal else "not_equal"] += 1
    return equal


def _conv_with_spatial_padding(
    conv: nn.Conv3d,
    assembled: torch.Tensor,
    bias: torch.Tensor | None,
    verdicts: dict[tuple, bool],
    key: tuple,
) -> torch.Tensor:
    """Convolve the time-assembled input, letting cuDNN apply the spatial zero padding.

    Upstream pads the input tensor explicitly and convolves with ``padding=0``.
    Handing the spatial padding to cuDNN avoids materializing the padded copy,
    but is only bit-identical when the two formulations agree on every probe in
    :func:`_equal_on_random_operands`. The first call for each (conv, shape)
    compares both before running the real convolution once with the selected
    formulation; later calls reuse the verdict until it is evicted.
    Internal channels-last decoder convolutions skip this bitwise check under
    their tolerance-based contract.
    """
    candidate, pad, padded = _spatial_padding_forms(conv, bias)
    cfg = getattr(conv, CFG_ATTR, None)
    if cfg is not None and cfg.channels_last and not cfg.verify_spatial_padding:
        # Internal channels-last decoder convolutions already allow rounding
        # differences. Avoid allocating full-size random inputs and outputs
        # for an unnecessary bitwise probe while decode caches are live.
        return candidate(assembled, conv.weight)

    verdict = verdicts.get(key)
    if verdict is None:
        # The decoder's callers probe before assembling (``_time_assembly_allowed``); this is for direct use.
        verdict = _probe_spatial_padding(conv, assembled, bias, key)
        if verdict is None:
            _log_probe_skipped(conv, assembled)
            return padded(pad(assembled), conv.weight)
        _record_verdict(verdicts, key, verdict)
        if not verdict:
            logger.info(
                "cuDNN spatial padding is not bitwise identical to pre-padded input for %s %s; "
                "using the pre-padded path for this shape",
                type(conv).__name__,
                tuple(assembled.shape),
            )
    return candidate(assembled, conv.weight) if verdict else padded(pad(assembled), conv.weight)


def _layout_tag(x: torch.Tensor) -> str:
    # The input assemblies choose their layout the way ATen would, so key on the same test.
    return "channels_last" if suggests_channels_last(x) else "channels_first"


def _conv_verdict_key(conv: nn.Module, x: torch.Tensor, cache_frames: int) -> tuple:
    """Do not reuse numerical probes across devices, autocast or backend settings."""
    autocast = torch.is_autocast_enabled(x.device.type)
    return (
        tuple(x.shape),
        cache_frames,
        x.dtype,
        _layout_tag(x),
        x.device,
        conv.weight.dtype,
        conv.weight.stride(),
        torch.get_autocast_dtype(x.device.type) if autocast else None,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.enabled,
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.are_deterministic_algorithms_enabled(),
    )


def _current_frame_conv2d(
    conv: WanCausalConv3d, x: torch.Tensor, bias: torch.Tensor | None, *, channels_last: bool
) -> torch.Tensor:
    weight = conv.weight[:, :, -1]
    image = x[:, :, 0]
    if channels_last:
        weight = weight.contiguous(memory_format=torch.channels_last)
        image = image.contiguous(memory_format=torch.channels_last)
        padding = (conv._padding[2], conv._padding[0])
    else:
        image = F.pad(image, conv._padding[:4])
        padding = (0, 0)
    return _xconv.conv2d(image, weight, bias, conv.stride[1:], padding, conv.dilation[1:], conv.groups).unsqueeze(2)


def _first_frame_conv2d(
    conv: WanCausalConv3d,
    x: torch.Tensor,
    bias: torch.Tensor | None,
    next_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Convolve ``[0, 0, x]`` with the last temporal weight slice, retaining the cache.

    Called only for CUDA/XPU inference without history. The identity holds for
    finite operands, but Conv2d may round differently, so only the tolerance-
    based channels_last level uses it.

    ``next_cache`` is the already-assembled history when the caller fused the
    temporal assembly into an earlier kernel (``x`` is then the last frame of
    that assembly); the fused and unfused encoders must pick the same kernel,
    or fp16 posteriors differ by an ulp.
    """
    cfg = getattr(conv, CFG_ATTR, None)
    if (
        cfg is None
        or not cfg.channels_last
        or x.shape[2] != 1
        or x.dtype not in _NORM_DTYPES
        or conv.kernel_size not in ((3, 3, 3), (3, 1, 1))
        or conv.stride != (1, 1, 1)
        or conv.dilation != (1, 1, 1)
        or conv.groups != 1
        or conv.padding != (0, 0, 0)
        or conv.padding_mode != "zeros"
        or tuple(conv._padding) != ((1, 1, 1, 1, 2, 0) if conv.kernel_size == (3, 3, 3) else (0, 0, 0, 0, 2, 0))
    ):
        return None
    if next_cache is None:
        pair = dm.cat_time_5d(x, None, conv._padding[4], keep_cache_frames=CACHE_T)
        if pair is None:
            return None
        _, next_cache = pair
    # Materialize only the current weight slice; retaining a packed copy could
    # become stale after weight loading or keep offloaded weights on the GPU.
    return _current_frame_conv2d(conv, x, bias, channels_last=True), next_cache


def _run_cached_causal_conv(
    conv: nn.Module,
    x: torch.Tensor,
    cache_list: list[Any],
    index: int,
    *,
    return_bias: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """Run a causal conv against ``cache_list[index]`` and refresh that slot.

    Reproduces the upstream call-site pattern::

        cache_x = x[:, :, -CACHE_T:].clone()
        if cache_x.shape[2] < CACHE_T and feat_cache[idx] is not None:
            cache_x = cat([feat_cache[idx][:, :, -1:], cache_x], dim=2)   # or zeros for "Rep"
        x = conv(x, feat_cache[idx])
        feat_cache[idx] = cache_x

    The fused path stores the last ``CACHE_T`` cache/``x`` frames of the
    assembled conv input instead, never its zero front padding, so the cache
    holds what upstream's holds.

    With ``return_bias=True`` the fused path leaves the convolution bias unadded
    and returns it alongside the output so the consumer can fold it into its own
    kernel; the reference path returns ``(output, None)``.
    """
    from ..wan_spatial_shard import WanDistCausalConv3d

    cache = cache_list[index]
    is_repeat_marker = isinstance(cache, str)
    payload = cache if isinstance(cache, torch.Tensor) else None
    if (
        fam.is_role(conv, "causal_conv3d")
        and not _has_forward_hooks(conv)
        and _kernels_allowed(x)
        and x.dim() == 5
        and (payload is None or (payload.device == x.device and payload.dtype == x.dtype))
    ):
        fold_bias = return_bias and conv.bias is not None and _may_defer_conv_bias(conv, x)
        bias = None if fold_bias else conv.bias

        def with_bias(out: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
            if not return_bias:
                return out
            return out, _deferred_conv_bias(conv, out) if fold_bias else None

        if payload is None:
            first_frame = _first_frame_conv2d(conv, x, bias)
            if first_frame is not None:
                out, cache_list[index] = first_frame
                return with_bias(out)

        # deepklox: the conv reads [zeros | cache | x] in place, no temporal assembly.
        fused = _xconv.causal_conv3d(conv, x, payload, bias, CACHE_T)
        if fused is not None:
            out, cache_list[index] = fused
            del cache, payload
            return with_bias(out)

        # Prefer temporal concat with cuDNN spatial padding. Exact paths verify
        # this formulation for each (conv, shape); channels-last hidden layers
        # use the tolerance-based policy in _conv_with_spatial_padding.
        verdicts = _SPATIAL_PAD_VERDICTS.setdefault(conv, {})
        key = _conv_verdict_key(conv, x, 0 if payload is None else payload.shape[2])
        if _time_assembly_allowed(conv, x, payload, bias, verdicts, key):
            pair = dm.cat_time_5d(x, payload, conv._padding[4], keep_cache_frames=CACHE_T)
            if pair is not None:
                assembled, cache_list[index] = pair
                # Assembly has consumed the old cache on the current stream.
                # Keep only its replacement alive during the convolution.
                del cache, payload
                out = _conv_with_spatial_padding(conv, assembled, bias, verdicts, key)
                return with_bias(out)

        pair = dm.cat_pad_5d(x, payload, conv._padding, keep_cache_frames=CACHE_T)
        if pair is not None:
            conv_input, cache_list[index] = pair
            del cache, payload
            out = _xconv.conv3d(conv_input, conv.weight, bias, conv.stride, conv.padding, conv.dilation, conv.groups)
            return with_bias(out)

    cache_x = x[:, :, -CACHE_T:, :, :].clone()
    if cache_x.shape[2] < CACHE_T and payload is not None:
        cache_x = torch.cat([payload[:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x], dim=2)
    elif cache_x.shape[2] < CACHE_T and is_repeat_marker:
        cache_x = torch.cat([torch.zeros_like(cache_x), cache_x], dim=2)

    if return_bias and isinstance(conv, WanDistCausalConv3d) and _kernels_allowed(x) and not _has_forward_hooks(conv):
        # Keep halo exchange and masking inside the distributed convolution;
        # consume its bias in the existing local norm/residual fusion kernels.
        out, bias = conv(x, payload, return_bias=True)
    else:
        out = conv(x) if payload is None else conv(x, payload)
        bias = None
    cache_list[index] = cache_x
    return (out, bias) if return_bias else out


def _residual_cached_conv(
    conv: nn.Module,
    x: torch.Tensor,
    cache_list: list[Any],
    index: int,
    residual: torch.Tensor,
    residual_bias: torch.Tensor | None,
) -> torch.Tensor | None:
    """``conv(x) + conv.bias + residual + residual_bias`` in one deepklox conv, refreshing ``cache_list[index]``.

    Channels-last level only (tolerance-based: one rounding instead of ATen's three). None to decline.
    """
    cfg = getattr(conv, CFG_ATTR, None)
    cache = cache_list[index]
    payload = cache if isinstance(cache, torch.Tensor) else None
    if (
        cfg is None
        or not cfg.channels_last
        or not fam.is_role(conv, "causal_conv3d")
        or _has_forward_hooks(conv)
        or not _kernels_allowed(x)
        or (cache is not None and payload is None)
        or residual.dim() != 5
        or residual.shape[1] != conv.weight.shape[0]
        or residual.shape[2:] != x.shape[2:]
    ):
        return None
    fused = _xconv.causal_conv3d(conv, x, payload, conv.bias, CACHE_T, residual, residual_bias)
    if fused is None:
        return None
    out, cache_list[index] = fused
    return out


def _can_bypass_dropout(module: nn.Module | None) -> bool:
    """Only skip an unmodified, inactive Dropout, including its hook dispatch."""
    return module is None or (
        type(module) is nn.Dropout
        and (not module.training or module.p == 0)
        and getattr(module.forward, "__func__", None) is nn.Dropout.forward
        and not _has_forward_hooks(module)
    )


def _run_norm_act_cached_conv(
    norm: nn.Module,
    act: nn.Module,
    conv: nn.Module,
    x: torch.Tensor,
    cache_list: list[Any],
    index: int,
    *,
    pending_bias: torch.Tensor | None = None,
    return_bias: bool = False,
    after_norm: nn.Module | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """Encoder norm/SiLU -> temporal assembly, without a normalized temporary.

    Keep the existing math and spatial-padding verifier. A rejected input or
    non-identity dropout uses the previous norm -> assembly path unchanged.
    """
    cfg = getattr(norm, CFG_ATTR, None)
    if (
        cfg is not None
        and cfg.fuse_norm_cache
        and _kernels_allowed(x)
        and x.ndim == 5
        and is_diffusers_rms_norm(norm)
        and norm.channel_first
        and isinstance(norm.bias, float)
        and norm.bias == 0.0
        and norm.gamma.ndim == 4
        and type(act) is nn.SiLU
        and not act.inplace
        and (x.dtype in cfg.fused_silu_dtypes or cfg.channels_last)
        and fam.is_role(conv, "causal_conv3d")
        and not _has_forward_hooks(norm, act, conv)
        and _can_bypass_dropout(after_norm)
        and conv._padding[0] == conv._padding[1]
        and conv._padding[2] == conv._padding[3]
        and conv._padding[5] == 0
    ):
        cache = cache_list[index]
        payload = cache if isinstance(cache, torch.Tensor) else None
        if payload is None or payload.ndim == 5:
            verdicts = _SPATIAL_PAD_VERDICTS.setdefault(conv, {})
            key = _conv_verdict_key(conv, x, 0 if payload is None else payload.shape[2])
            fold_bias = return_bias and _may_defer_conv_bias(norm, x)
            conv_bias = None if fold_bias else conv.bias
            # The fused kernel's output layout follows cfg.channels_last.
            if _time_assembly_allowed(conv, x, payload, conv_bias, verdicts, key, channels_last=cfg.channels_last):
                pair = nc.norm_act_cat_time(
                    x,
                    norm.gamma,
                    norm.scale,
                    payload,
                    conv._padding[4],
                    channels_last=cfg.channels_last,
                    silu=True,
                    bias=pending_bias,
                    probe_reduction=cfg.probe_norm_reduction,
                )
                if pair is not None:
                    assembled, cache_list[index] = pair
                    no_history = payload is None
                    del cache, payload
                    first_frame = None
                    # The unfused path declines this shortcut when ``cat_time_5d`` would not
                    # allocate a channels-last assembly, so mirror that layout test on the norm input.
                    if no_history and assembled.shape[2] == conv._padding[4] + 1 and suggests_channels_last(x):
                        first_frame = _first_frame_conv2d(conv, assembled[:, :, -1:], conv_bias, cache_list[index])
                    if first_frame is not None:
                        out = first_frame[0]
                    else:
                        out = _conv_with_spatial_padding(conv, assembled, conv_bias, verdicts, key)
                    if not return_bias:
                        return out
                    return out, _deferred_conv_bias(conv, out) if fold_bias else None

        # A declined fused assembly falls through to the ordinary cache path;
        # do not retain the old history while that helper replaces its slot.
        del cache, payload

    x = _norm_act(norm, act, x, pending_bias=pending_bias)
    if after_norm is not None:
        x = after_norm(x)
    return _run_cached_causal_conv(conv, x, cache_list, index, return_bias=return_bias)


def _run_conv_out_channels_last(
    conv: nn.Module, x: torch.Tensor, cache_list: list[Any], index: int
) -> torch.Tensor | None:
    """``conv_out`` on a channels-last copy of its padded input, once verified bitwise; ``None`` to decline.

    In the lossless level the decoder runs channels-first and cuDNN transposes
    every convolution input to NDHWC internally. ``conv_out`` is the one
    convolution whose spatial padding cuDNN does not reproduce bitwise, so its
    input is assembled pre-padded anyway; assembling it channels-last directly
    (one fused transpose in the pixels kernel) saves the separate channels-first
    assembly and cuDNN's transpose. The output is made contiguous, so nothing
    downstream sees a layout change. The first call per (conv, shape) compares
    it bitwise with the channels-first formulation on seeded random operands
    (see :func:`_equal_on_random_operands`) before running the real
    convolution once; a mismatch routes that shape back to the standard path
    while its verdict is cached. Evicted shapes are checked again on their
    next use.
    """
    cache = cache_list[index]
    payload = cache if isinstance(cache, torch.Tensor) else None
    if (
        not fam.is_role(conv, "causal_conv3d")
        or _has_forward_hooks(conv)
        or not _kernels_allowed(x)
        or x.dim() != 5
        or x.stride(1) == 1
    ):
        return None
    if payload is not None and (payload.device != x.device or payload.dtype != x.dtype):
        return None
    verdicts = _CONV_OUT_LAYOUT_VERDICTS.setdefault(conv, {})
    key = _conv_verdict_key(conv, x, 0 if payload is None else payload.shape[2])
    if not verdicts.get(key, True):
        return None

    def candidate(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _xconv.conv3d(x, weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups).contiguous()

    def channels_first(x_contiguous: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        # The channels-first path convolves exactly this tensor in NCDHW layout.
        return _xconv.conv3d(x_contiguous, weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)

    if key not in verdicts:
        # Probe on a template before assembling: a declined or failed probe leaves nothing to free and takes
        # the standard path, which never holds more memory than ``off``.
        template = _assembly_template(
            x, payload, conv._padding[4] + x.shape[2], (conv._padding[2], conv._padding[0]), channels_last=True
        )
        verdict = _equal_on_random_operands(template, conv.weight, candidate, channels_first, lambda t: t.contiguous())
        if verdict is None:
            _log_probe_skipped(conv, x)
            return None
        _record_verdict(verdicts, key, verdict)
        if not verdict:
            logger.info(
                "channels-last conv_out input is not bitwise identical to the channels-first one for %s; "
                "using the channels-first path for this shape",
                tuple(template.shape),
            )
            return None
    pair = dm.cat_pad_5d(x, payload, conv._padding, keep_cache_frames=CACHE_T, channels_last_output=True)
    if pair is None:
        return None
    assembled, cache_list[index] = pair
    del cache, payload
    return candidate(assembled, conv.weight)


def _residual_add(
    x: torch.Tensor,
    bias_x: torch.Tensor | None,
    h: torch.Tensor,
    bias_h: torch.Tensor | None,
) -> torch.Tensor:
    """``(x + bias_x) + (h + bias_h)`` where the biases are the un-added conv biases."""
    if bias_x is None and bias_h is None:
        return x + h
    if _kernels_allowed(x):
        out = dm.add_bias_residual(x, bias_x, h, bias_h)
        if out is not None:
            return out
    # Out-of-place ``x + bias`` rounds exactly like ATen's in-place ``add_``.
    if bias_x is not None:
        x = x + bias_x.view(1, -1, 1, 1, 1)
    if bias_h is not None:
        h = h + bias_h.view(1, -1, 1, 1, 1)
    return x + h


# --------------------------------------------------------------------------- #
# WanResample / WanUpsample
# --------------------------------------------------------------------------- #


def _interleave_time(
    x: torch.Tensor,
    batch: int,
    channels: int,
    frames: int,
    height: int,
    width: int,
    *,
    channels_last: bool = False,
) -> torch.Tensor:
    """Upstream ``reshape(b, 2, c, t, h, w)`` + ``stack(..., 3)`` + ``reshape`` as one strided copy.

    ``out[:, :, 2i] = x[:, :c, i]`` and ``out[:, :, 2i + 1] = x[:, c:, i]``; pure
    data movement. Upstream's ``torch.stack`` concatenates the two halves, so
    its result is channels_last_3d exactly when ATen treats both halves as
    channels-last; the ``reshape`` can prevent that for a size-1 batch. The
    ``channels_last`` level keeps any channels_last_3d input's layout instead.
    """
    if channels_last:
        keep_channels_last = channels > 1 and x.is_contiguous(memory_format=torch.channels_last_3d)
    else:
        halves = x.reshape(batch, 2, channels, frames, height, width)
        keep_channels_last = suggests_channels_last(halves[:, 0]) and suggests_channels_last(halves[:, 1])
    memory_format = torch.channels_last_3d if keep_channels_last else torch.contiguous_format
    out = torch.empty(
        (batch, channels, frames * 2, height, width),
        dtype=x.dtype,
        device=x.device,
        memory_format=memory_format,
    )
    out[:, :, 0::2].copy_(x[:, :channels])
    out[:, :, 1::2].copy_(x[:, channels:])
    return out


def _merge_batch_and_frames(x: torch.Tensor, *, channels_last: bool = False) -> torch.Tensor:
    """``(b, c, t, h, w)`` -> ``(b * t, c, h, w)``: upstream's ``permute().reshape()``.

    At the ``channels_last`` level a channels-last layout is kept recognizable:
    for a channels_last_3d tensor with ``b * t == 1``, ``permute().reshape()``
    hands the size-1 batch dimension an arbitrary stride that PyTorch's layout
    heuristic (``suggest_memory_format``) does not accept as channels_last, so ops
    without a weight to vote for the layout, such as the nearest upsample, would
    allocate NCHW output and force the next convolution to transpose it. Building
    the same view with canonical strides avoids that; the values are untouched.

    The lossless level keeps upstream's strides: the following convolution and
    normalization pick their kernels from the layout, and a contiguous tensor
    whose only non-unit dimension is ``c`` also looks channels-last.
    """
    b, c, t, h, w = x.shape
    if channels_last and c > 1 and x.is_contiguous(memory_format=torch.channels_last_3d):
        return x.as_strided((b * t, c, h, w), (h * w * c, 1, w * c, c))
    return x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)


def _split_batch_and_frames(x: torch.Tensor, batch: int, frames: int, *, channels_last: bool = False) -> torch.Tensor:
    """``(b * t, c, h, w)`` -> ``(b, c, t, h, w)`` view; see :func:`_merge_batch_and_frames`."""
    _, c, h, w = x.shape
    if channels_last and c > 1 and x.is_contiguous(memory_format=torch.channels_last):
        return x.as_strided((batch, c, frames, h, w), (frames * h * w * c, 1, h * w * c, w * c, c))
    return x.view(batch, frames, c, h, w).permute(0, 2, 1, 3, 4)


def _is_upsample_conv_pair(resample: nn.Module) -> bool:
    """``nn.Sequential(WanUpsample, Conv2d)`` with a bias and zero padding, as the up-samplers are built."""
    if type(resample) is not nn.Sequential or len(resample) != 2:
        return False
    upsample, conv = resample[0], resample[1]
    return (
        isinstance(upsample, nn.Upsample)
        and type(conv) is nn.Conv2d
        and conv.bias is not None
        and conv.padding_mode == "zeros"
    )


def resample_forward(
    self: WanResample,
    x: torch.Tensor,
    feat_cache: list[Any] | None = None,
    feat_idx: list[int] | None = None,
    *,
    return_bias: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """``WanResample.forward``; with ``return_bias=True`` the upsampler's ``Conv2d`` bias may be left un-added.

    The caller then receives ``(output, bias)`` and must fold ``bias`` into its
    consumer (or add it); ``(output, None)`` means the bias is already applied.
    """
    from ..wan_spatial_shard import WanDistConv2d

    if feat_idx is None:
        feat_idx = [0]
    cfg = getattr(self, CFG_ATTR, None)
    channels_last = cfg is not None and cfg.channels_last_activations
    batch, channels, frames, height, width = x.size()
    if self.mode == "upsample3d" and feat_cache is not None:
        index = feat_idx[0]
        if feat_cache[index] is None:
            feat_cache[index] = "Rep"
            feat_idx[0] += 1
        else:
            x = _run_cached_causal_conv(self.time_conv, x, feat_cache, index)
            feat_idx[0] += 1
            x = _interleave_time(x, batch, channels, frames, height, width, channels_last=channels_last)

    frames = x.shape[2]
    x = _merge_batch_and_frames(x, channels_last=channels_last)
    pending_bias = None
    fused = None
    if (
        channels_last
        and _kernels_allowed(x)
        and type(self.resample) is nn.Sequential
        and len(self.resample) == 2
        and type(self.resample[0]) in (nn.Upsample, WanUpsample)
        and _is_nearest_2x(self.resample[0])
        and type(self.resample[1]) is WanDistConv2d
        and _has_standard_forward(self.resample)
        and _has_standard_forward(self.resample[0], upsample_forward)
        and _has_standard_forward(self.resample[1])
        and not _has_forward_hooks(self.resample, *self.resample)
    ):
        fused = self.resample[1].forward_upsampled(x, return_bias=return_bias)
    if fused is not None:
        x, pending_bias = fused if return_bias else (fused, None)
    elif (
        return_bias
        and _is_upsample_conv_pair(self.resample)
        and not _has_forward_hooks(self.resample, self.resample[1])
        and _kernels_allowed(x)
        and _may_defer_conv_bias(self, x)
    ):
        upsample, conv = self.resample[0], self.resample[1]
        x = _xconv.conv2d(upsample(x), conv.weight, None, conv.stride, conv.padding, conv.dilation, conv.groups)
        pending_bias = _deferred_conv_bias(conv, x)
    elif (
        return_bias
        and _kernels_allowed(x)
        and type(self.resample) is nn.Sequential
        and len(self.resample) == 2
        and isinstance(self.resample[0], nn.Upsample)
        and isinstance(self.resample[1], WanDistConv2d)
        and not self.resample._forward_hooks
        and not self.resample._forward_pre_hooks
        and not self.resample[1]._forward_hooks
        and not self.resample[1]._forward_pre_hooks
    ):
        # Unlike F.conv2d, the wrapper retains the required spatial halo exchange.
        x, pending_bias = self.resample[1](self.resample[0](x), return_bias=True)
    elif (
        _xconv.enabled()
        and _is_upsample_conv_pair(self.resample)
        and not _has_forward_hooks(self.resample, *self.resample)
        and _kernels_allowed(x)
    ):
        # ``nn.Sequential(upsample, conv)`` with the conv routed through the deepklox dispatcher (bias included, as
        # ``nn.Conv2d.forward`` passes it).
        upsample, conv = self.resample[0], self.resample[1]
        x = _xconv.conv2d(upsample(x), conv.weight, conv.bias, conv.stride, conv.padding, conv.dilation, conv.groups)
    else:
        x = self.resample(x)
    x = _split_batch_and_frames(x, batch, frames, channels_last=channels_last)

    if self.mode == "downsample3d" and feat_cache is not None:
        index = feat_idx[0]
        if feat_cache[index] is None:
            feat_cache[index] = x.clone()
            feat_idx[0] += 1
        else:
            cache_x = x[:, :, -1:, :, :].clone()
            x = self.time_conv(torch.cat([feat_cache[index][:, :, -1:, :, :], x], dim=2))
            feat_cache[index] = cache_x
            feat_idx[0] += 1
    return (x, pending_bias) if return_bias else x


def _is_nearest_2x(upsample: nn.Upsample) -> bool:
    """True when ``upsample`` doubles height and width by nearest-neighbour selection."""
    if upsample.size is not None or upsample.mode not in ("nearest", "nearest-exact"):
        return False
    scale = upsample.scale_factor
    if isinstance(scale, (tuple, list)):
        return len(scale) == 2 and all(float(factor) == 2.0 for factor in scale)
    return scale is not None and float(scale) == 2.0


def upsample_forward(self: WanUpsample, x: torch.Tensor) -> torch.Tensor:
    # nearest-exact only replicates input values, so ``x.float()`` + ``type_as``
    # is the identity; run the interpolation in the activation dtype.
    if x.dtype in _NORM_DTYPES:
        if _kernels_allowed(x) and _is_nearest_2x(self):
            out = up.upsample_nearest_2x(x)
            if out is not None:
                return out
        return nn.Upsample.forward(self, x)
    return type(self).forward(self, x)


# --------------------------------------------------------------------------- #
# Blocks and decoder
# --------------------------------------------------------------------------- #


_CONV_ADD_OK: dict[tuple[torch.device, torch.dtype], bool] = {}
_CONV_ADD_PROBE_ATOL = {torch.float32: 1e-3, torch.float16: 5e-2, torch.bfloat16: 1e-1}


def _conv_add_op() -> Any:
    """oneDNN's convolution with a binary post-op (``mkldnn._convolution_pointwise.binary``), resolved per call."""
    return torch.ops.mkldnn._convolution_pointwise.binary


def _onednn_conv_add_available(device: torch.device, dtype: torch.dtype) -> bool:
    """Whether ``mkldnn._convolution_pointwise.binary`` with ``"add"`` runs and matches ``conv2d + other``.

    The op is PyTorch-internal (Inductor's XPU/CPU convolution fusion), so it is probed once per device and dtype
    instead of assumed: in both memory formats, on 64-channel 32x32 operands so that oneDNN picks the same kind of
    implementation as for the decoder's shapes. ``_CONV_ADD_PROBE_ATOL``: a broken post-op is off by O(1), a correct
    one by a few output ulps. ``"sum"`` is deliberately not used: on XPU (torch 2.15) the out-of-place ``"sum"``
    variant returns values unrelated to ``conv2d + other``. A failed probe is logged once at info level and leaves
    the separate residual add in place.
    """
    key = (device, dtype)
    ok = _CONV_ADD_OK.get(key)
    if ok is not None:
        return ok
    ok = False
    atol = _CONV_ADD_PROBE_ATOL.get(dtype)
    try:
        if atol is not None:
            op = _conv_add_op()
            gen = torch.Generator(device="cpu").manual_seed(0)
            x, other = (torch.randn(1, 64, 32, 32, generator=gen).to(device, dtype) for _ in range(2))
            w = (torch.randn(64, 64, 3, 3, generator=gen) / 24).to(device, dtype)
            b = torch.randn(64, generator=gen).to(device, dtype)
            ref = F.conv2d(x.float(), w.float(), b.float(), padding=1) + other.float()
            ok = True
            for memory_format in (torch.contiguous_format, torch.channels_last):
                xs, ws, os_ = (t.contiguous(memory_format=memory_format) for t in (x, w, other))
                out = op(xs, os_, ws, b, [1, 1], [1, 1], [1, 1], 1, "add", None, None, [], None)
                ok = ok and bool(torch.allclose(out.float(), ref, rtol=0.0, atol=atol))
    except Exception:
        logger.debug("oneDNN convolution + add post-op probe raised on %s %s", device, dtype, exc_info=True)
        ok = False
    if not ok:
        logger.info(
            "oneDNN convolution + add post-op unavailable on %s for %s; keeping the separate add", device, dtype
        )
    _CONV_ADD_OK[key] = ok
    return ok


def _conv_add_residual(
    conv: nn.Module, x: torch.Tensor, residual: torch.Tensor, residual_bias: torch.Tensor | None
) -> torch.Tensor | None:
    """``conv(x) + residual`` for a single-frame causal conv as one oneDNN call, or ``None`` to decline.

    Only on the XPU channels_last decoder (``FastPathConfig.fuse_conv_residual``), and like every fused kernel
    only eagerly on a kernel device without autograd. The convolution accumulates in fp32 and adds ``residual``
    before its single rounding, instead of rounding the convolution and the sum separately.

    oneDNN infers each operand's layout from all of its strides, including those of size-1 dimensions, and the
    ``add`` post-op is only correct when ``residual`` has the output's layout. The output follows the configured
    layout (the weights are converted with it), so both operands are viewed in that layout with canonical strides,
    and a residual in another layout is declined. An op error on a production shape (other than out-of-memory,
    which propagates) also declines and disables the fusion for that device and dtype. The caller then runs the
    reference expression; it does the same for hooks, multi-frame inputs, strided or asymmetrically padded
    convolutions, mixed dtypes, and a pending residual bias.
    """
    cfg = getattr(conv, CFG_ATTR, None)
    if cfg is None or not cfg.fuse_conv_residual or residual_bias is not None or not _kernels_allowed(x):
        return None
    if getattr(conv.forward, "__func__", None) is not single_frame_conv_forward or _has_forward_hooks(conv):
        return None
    if x.dim() != 5 or x.shape[2] != 1 or residual.dim() != 5 or conv.padding_mode != "zeros":
        return None
    left, right, top, bottom = conv._padding
    if left != right or top != bottom or tuple(conv.stride) != (1, 1):
        return None
    weight = conv.weight
    if residual.dtype != x.dtype or residual.device != x.device or weight.dtype != x.dtype:
        return None
    if conv.bias is not None and conv.bias.dtype != x.dtype:
        return None
    memory_format = torch.channels_last if cfg.channels_last_activations else torch.contiguous_format
    other = residual.squeeze(2)
    if tuple(other.shape) != (x.shape[0], weight.shape[0], x.shape[3], x.shape[4]):
        return None
    if not other.is_contiguous(memory_format=memory_format) or not weight.is_contiguous(memory_format=memory_format):
        return None
    if not _onednn_conv_add_available(x.device, x.dtype):
        return None
    frame = _dense_view(x.squeeze(2).contiguous(memory_format=memory_format), memory_format)
    try:
        out = _conv_add_op()(
            frame,
            _dense_view(other, memory_format),
            weight,
            conv.bias,
            [top, left],
            [1, 1],
            list(conv.dilation),
            conv.groups,
            "add",
            None,
            None,
            [],
            None,
        )
    except torch.OutOfMemoryError:
        raise
    except RuntimeError:
        _CONV_ADD_OK[(x.device, x.dtype)] = False
        logger.info("oneDNN convolution + add post-op failed for %s; keeping the add", tuple(x.shape), exc_info=True)
        return None
    return out.unsqueeze(2)


def _dense_view(t: torch.Tensor, memory_format: torch.memory_format) -> torch.Tensor:
    """``t`` (contiguous in ``memory_format``) as a view with that format's canonical strides, size-1 dims included."""
    n, c, h, w = t.shape
    strides = (c * h * w, 1, w * c, c) if memory_format == torch.channels_last else (c * h * w, h * w, w, 1)
    return t if t.stride() == strides else t.as_strided(t.shape, strides, t.storage_offset())


def residual_block_forward(
    self: WanResidualBlock,
    x: torch.Tensor,
    feat_cache: list[Any] | None = None,
    feat_idx: list[int] | None = None,
) -> torch.Tensor:
    from ..wan_spatial_shard import WanDistCausalConv3d

    if feat_idx is None:
        feat_idx = [0]
    shortcut = self.conv_shortcut
    residual_bias = None
    if (
        fam.is_role(shortcut, "causal_conv3d")
        and shortcut.bias is not None
        and not any(shortcut._padding)
        and not _has_forward_hooks(shortcut)
        and _kernels_allowed(x)
        and _may_defer_conv_bias(shortcut, x)
    ):
        residual = _conv_without_bias(shortcut, x)
        residual_bias = _deferred_conv_bias(shortcut, residual)
    elif (
        type(shortcut) is WanDistCausalConv3d
        and shortcut.kernel_size == (1, 1, 1)
        and not any(shortcut._source_padding)
        and shortcut.bias is not None
        and not _has_forward_hooks(shortcut)
        and _kernels_allowed(x)
    ):
        # The wrapper applies bias before masking invalid shard tails.
        residual, residual_bias = shortcut(x, return_bias=True)
    else:
        residual = shortcut(x)
    cfg = getattr(self, CFG_ATTR, None)
    if cfg is not None and cfg.fuse_norm_cache and feat_cache is not None:
        conv1 = _run_norm_act_cached_conv(
            self.norm1, self.nonlinearity, self.conv1, x, feat_cache, feat_idx[0], return_bias=cfg.channels_last
        )
        x, conv1_bias = conv1 if cfg.channels_last else (conv1, None)
        feat_idx[0] += 1
        x, conv2_bias = _run_norm_act_cached_conv(
            self.norm2,
            self.nonlinearity,
            self.conv2,
            x,
            feat_cache,
            feat_idx[0],
            pending_bias=conv1_bias,
            return_bias=True,
            after_norm=self.dropout,
        )
        feat_idx[0] += 1
        return _residual_add(x, conv2_bias, residual, residual_bias)
    x = _norm_act(self.norm1, self.nonlinearity, x)
    # conv1 feeds only norm2. At the channels_last level the single-pass norm
    # kernel adds the conv bias itself (rounded like ATen's ``add_``), so the
    # convolution runs without it; the lossless level keeps the separate add
    # because ``vector_norm`` must see the same bytes as upstream.
    conv1_bias = None
    if feat_cache is not None:
        index = feat_idx[0]
        if cfg is not None and cfg.channels_last:
            x, conv1_bias = _run_cached_causal_conv(self.conv1, x, feat_cache, index, return_bias=True)
        else:
            x = _run_cached_causal_conv(self.conv1, x, feat_cache, index)
        feat_idx[0] += 1
    else:
        x = self.conv1(x)

    x = self.dropout(_norm_act(self.norm2, self.nonlinearity, x, pending_bias=conv1_bias))
    conv2_bias = None
    if feat_cache is not None:
        index = feat_idx[0]
        fused = _residual_cached_conv(self.conv2, x, feat_cache, index, residual, residual_bias)
        if fused is not None:
            feat_idx[0] += 1
            return fused
        x, conv2_bias = _run_cached_causal_conv(self.conv2, x, feat_cache, index, return_bias=True)
        feat_idx[0] += 1
    else:
        fused = _conv_add_residual(self.conv2, x, residual, residual_bias)
        if fused is not None:
            return fused
        x = self.conv2(x)
    return _residual_add(x, conv2_bias, residual, residual_bias)


def residual_up_block_forward(
    self: WanResidualUpBlock,
    x: torch.Tensor,
    feat_cache: list[Any] | None = None,
    feat_idx: list[int] | None = None,
    first_chunk: bool = False,
) -> torch.Tensor:
    if feat_idx is None:
        feat_idx = [0]
    # Upstream clones ``x`` for the shortcut. Nothing below mutates it in place
    # unless a hook does, so the copy is only needed while one is registered.
    shortcut_source = x.clone() if _has_forward_hooks(*self.resnets.modules()) else x
    for resnet in self.resnets:
        if feat_cache is None:
            x = resnet(x)
        else:
            x = resnet(x, feat_cache=feat_cache, feat_idx=feat_idx)

    shortcut = self.avg_shortcut
    # The upsampler's Conv2d output feeds only ``x + DupUp3D(...)``, so its bias
    # is folded into that kernel (exact: rounded like ATen's ``add_`` first).
    fuse_shortcut = (
        fam.is_role(shortcut, "dup_up")
        and not _has_forward_hooks(shortcut)
        and _kernels_allowed(x)
        and x.dtype == shortcut_source.dtype
    )
    conv_bias = None
    if self.upsampler is not None:
        if feat_cache is None:
            x = self.upsampler(x)
        elif (
            fuse_shortcut
            and fam.is_role(self.upsampler, "resample")
            and hasattr(self.upsampler, CFG_ATTR)
            and not _has_forward_hooks(self.upsampler)
        ):
            x, conv_bias = resample_forward(self.upsampler, x, feat_cache, feat_idx, return_bias=True)
        else:
            x = self.upsampler(x, feat_cache=feat_cache, feat_idx=feat_idx)

    if shortcut is None:
        return x
    if fuse_shortcut:
        fused = dm.dup_up3d_add(
            x,
            shortcut_source,
            shortcut.factor_t,
            shortcut.factor_s,
            shortcut.repeats,
            first_chunk,
            main_bias=conv_bias,
        )
        if fused is not None:
            return fused
    if conv_bias is not None:
        x = _add_channel_bias(x, conv_bias)
    return x + shortcut(shortcut_source, first_chunk=first_chunk)


def decoder_forward(
    self: WanDecoder3d,
    x: torch.Tensor,
    feat_cache: list[Any] | None = None,
    feat_idx: list[int] | None = None,
    first_chunk: bool = False,
) -> torch.Tensor:
    if feat_idx is None:
        feat_idx = [0]
    if feat_cache is not None:
        index = feat_idx[0]
        x = _run_cached_causal_conv(self.conv_in, x, feat_cache, index)
        feat_idx[0] += 1
    else:
        x = self.conv_in(x)

    x = self.mid_block(x, feat_cache=feat_cache, feat_idx=feat_idx)
    cfg = getattr(self, CFG_ATTR, None)
    chunk_kwargs = {} if cfg is not None and not cfg.up_blocks_take_first_chunk else {"first_chunk": first_chunk}
    last_up_block = len(self.up_blocks) - 1
    for index, up_block in enumerate(self.up_blocks):
        if index == last_up_block and cfg is not None and cfg.channels_first_tail:
            x = x.contiguous()
        x = up_block(x, feat_cache=feat_cache, feat_idx=feat_idx, **chunk_kwargs)

    x = _norm_act(self.norm_out, self.nonlinearity, x)
    if feat_cache is not None:
        index = feat_idx[0]
        # Channels-first (lossless) only: channels-last activations already take
        # the pixels kernel and transpose-free cuDNN path inside the standard call.
        out = _run_conv_out_channels_last(self.conv_out, x, feat_cache, index)
        if out is None:
            out = _run_cached_causal_conv(self.conv_out, x, feat_cache, index)
        x = out
        feat_idx[0] += 1
    else:
        x = self.conv_out(x)
    return x


# --------------------------------------------------------------------------- #
# Single-frame Conv2d causal convs (families.WanVaeFamily.causal_conv_kind == "conv2d_single_frame")
# --------------------------------------------------------------------------- #


def _conv2d_with_padding(conv: nn.Conv2d, frame: torch.Tensor, pad: tuple[int, int], *, verify: bool) -> torch.Tensor:
    """``conv(F.pad(frame))`` with the zero padding inside the convolution.

    With ``verify``, the first call per (conv, shape) compares both formulations
    on seeded random operands (see :func:`_equal_on_random_operands`) and keeps
    the pre-padded input for shapes where the backend's bits differ.
    """
    top, left = pad

    def candidate(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _xconv.conv2d(x, weight, conv.bias, conv.stride, (top, left), conv.dilation, conv.groups)

    def pre_pad(x: torch.Tensor) -> torch.Tensor:
        return F.pad(x, (left, left, top, top))

    def padded(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return _xconv.conv2d(x, weight, conv.bias, conv.stride, 0, conv.dilation, conv.groups)

    if not verify:
        return candidate(frame, conv.weight)
    verdicts = _SPATIAL_PAD_VERDICTS.setdefault(conv, {})
    key = _conv_verdict_key(conv, frame, 0)
    verdict = verdicts.get(key)
    if verdict is None:
        # Probe a template, like the Conv3d paths: the probe never holds scratch sized from a live input, and a
        # declined probe falls back to the reference formulation (``frame`` plus one padded copy, as ``off`` does).
        template = torch.empty_strided(frame.shape, frame.stride(), dtype=frame.dtype, device="meta")
        verdict = _equal_on_random_operands(template, conv.weight, candidate, padded, pre_pad)
        if verdict is None:
            _log_probe_skipped(conv, frame)
            return padded(pre_pad(frame), conv.weight)
        _record_verdict(verdicts, key, verdict)
        if not verdict:
            logger.info(
                "Conv2d spatial padding is not bitwise identical to pre-padded input for %s %s; "
                "using the pre-padded path for this shape",
                type(conv).__name__,
                tuple(frame.shape),
            )
    return candidate(frame, conv.weight) if verdict else padded(pre_pad(frame), conv.weight)


def single_frame_conv_forward(self: nn.Conv2d, x: torch.Tensor, cache_x: torch.Tensor | None = None) -> torch.Tensor:
    """A causal conv that is a ``Conv2d`` on the squeezed frame (``[B, C, 1, H, W]`` in and out), never cached.

    The reference pads the frame with ``F.pad`` and convolves with ``padding=0``; here the zero padding moves into
    the convolution (probed bit-exact per shape at the lossless level), and all-zero paddings skip ``F.pad``.
    """
    left, right, top, bottom = self._padding
    if cache_x is not None or not _kernels_allowed(x) or self.padding_mode != "zeros" or x.dim() != 5:
        return type(self).forward(self, x, cache_x)
    cfg = getattr(self, CFG_ATTR, None)
    channels_last = cfg is not None and cfg.channels_last_activations
    frame = x.squeeze(2)
    if channels_last:
        frame = frame.contiguous(memory_format=torch.channels_last)
    if not (left or right or top or bottom):
        # ``F.pad`` with all-zero padding only copies.
        out = _xconv.conv2d(frame, self.weight, self.bias, self.stride, 0, self.dilation, self.groups)
    elif left == right and top == bottom:
        verify = cfg is None or cfg.verify_spatial_padding
        out = _conv2d_with_padding(self, frame, (top, left), verify=verify)
    else:
        return type(self).forward(self, x, cache_x)
    if channels_last and cfg is not None and not cfg.keep_channels_last:
        out = out.contiguous()
    return out.unsqueeze(2)


# --------------------------------------------------------------------------- #
# Single-head attention block (channels_last level, families with chunked_attention)
# --------------------------------------------------------------------------- #

# Query rows per chunk: a 2048 x 16384 fp32 score block is 128 MiB.
ATTENTION_CHUNK_ROWS = 2048


def _chunked_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, rows: int) -> torch.Tensor:
    """Single-head attention as low-precision matmuls (fp32 accumulation) with an fp32 softmax, ``rows`` at a time.

    The score matmul rounds its output to ``q.dtype`` before the softmax upcasts it, which is where most of the
    difference from fp32 attention comes from.

    ``q`` is scaled before the score matmul, as SDPA's math path does: the matmul writes its output in ``q.dtype``,
    and unscaled fp16 scores overflow for a head dim of 384+ (e.g. 384 * 20 * 20 > 65504).
    """
    q = q * q.shape[-1] ** -0.5
    out = torch.empty_like(q)
    kt = k.transpose(-1, -2)
    for i in range(0, q.shape[-2], rows):
        scores = torch.matmul(q[..., i : i + rows, :], kt).float()
        out[..., i : i + rows, :] = torch.matmul(scores.softmax(dim=-1).to(q.dtype), v)
    return out


def attention_block_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The VAE's single-head attention block as chunked low-precision matmuls instead of SDPA.

    Its head dim is the channel count (384-1152). On XPU, SDPA runs these head
    dims in fp32 math; on CUDA (SM120) it takes the memory-efficient kernel.
    The chunked matmuls are faster on both, but the scores are rounded to
    ``q.dtype`` before the fp32 softmax, so the error against fp32 is a few
    times SDPA's. Bound at the channels_last level only (not bit-exact).
    """
    if (
        not _kernels_allowed(x)
        or x.dtype not in (torch.float16, torch.bfloat16)
        or _has_forward_hooks(self.norm, self.to_qkv, self.proj)
    ):
        return type(self).forward(self, x)
    identity = x
    batch, channels, frames, height, width = x.size()
    x = self.norm(x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width))
    qkv = self.to_qkv(x).reshape(batch * frames, 1, channels * 3, -1).permute(0, 1, 3, 2).contiguous()
    q, k, v = qkv.chunk(3, dim=-1)
    x = _chunked_attention(q, k, v, ATTENTION_CHUNK_ROWS)
    x = x.squeeze(1).permute(0, 2, 1).reshape(batch * frames, channels, height, width)
    x = self.proj(x)
    x = x.view(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4)
    return x + identity


__all__ = [
    "CFG_ATTR",
    "FastPathConfig",
    "attention_block_forward",
    "causal_conv_forward",
    "single_frame_conv_forward",
    "decoder_forward",
    "is_diffusers_rms_norm",
    "resample_forward",
    "residual_block_forward",
    "residual_up_block_forward",
    "rms_norm_fastpath",
    "rms_norm_forward",
    "upsample_forward",
]

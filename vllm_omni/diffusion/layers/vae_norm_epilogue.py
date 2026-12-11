# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Bit-exact fused RMSNorm epilogue for channel-first diffusion VAE normalization.

``WanRMS_norm.forward`` evaluates, for fp16/bf16 activations::

    normalized = F.normalize(x.float(), dim=1).to(x.dtype)
    out = normalized * scale * gamma + 0.0

That is an fp32 copy of the activation, an fp32 reduction, an fp32 divide, a
narrowing cast and three low-precision elementwise kernels: six or seven full
passes over an activation that reaches 472 MB in the Cosmos3 720p decoder.

The fast path keeps the reduction in ATen (``torch.linalg.vector_norm`` with
``dtype=torch.float32`` reads the low-precision tensor once and runs the same
reduction kernel ``F.normalize(x.float())`` runs, so the fp32 denominators are
identical) and folds everything after it into one Triton kernel that reads
``x`` once and writes the result once. The kernel is bit-exact with ATen
rather than merely close:

* :func:`div_rn` is IEEE round-to-nearest fp32 division, the operation
  ATen's ``div`` performs in fp32 opmath. Triton's ``/`` lowers to an
  approximate reciprocal-multiply and is not usable here.
* Every value ATen materializes in ``x.dtype`` is rounded here at the same
  point with ``.to(dtype).to(tl.float32)``, including the final ``+ 0.0``
  (which turns ``-0.0`` into ``+0.0`` exactly like upstream's ``+ self.bias``).
* ``enable_fp_fusion=False`` stops LLVM from contracting a multiply and its
  neighbour into an FMA, which would skip one of those roundings.

The optional SiLU epilogue reproduces ATen's ``x / (1 + expf(-x))`` with the
libdevice ``expf`` and an IEEE divide. Whether that is bit-identical depends
on the toolkit, so :func:`silu_epilogue_is_exact` verifies it exhaustively
over all 65,536 bf16/fp16 values before callers enable it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from vllm.triton_utils import HAS_TRITON, tl, tldevice, triton

from vllm_omni.diffusion.distributed.autoencoders.wan_spatial_context import in_multi_gpu_spatial_decode
from vllm_omni.platforms import current_omni_platform

KERNEL_DEVICE_TYPES = frozenset({"cuda", "xpu", "musa"})


def on_kernel_device(x: torch.Tensor) -> bool:
    """Whether ``x`` lives on a device the fused Triton kernels can run on."""
    return x.device.type in KERNEL_DEVICE_TYPES


_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
# These kernels are HBM bound; a wide block gives every thread more independent
# loads to overlap. 2048/4 measured ~6% faster than 1024/4 on the decoder's
# real shapes and is bit-identical (the kernel is elementwise).
_BLOCK = 2048
_NUM_WARPS = 4
_MAX_GRID_Y = 65535

_FUSED_NORM_DTYPES = (torch.float16, torch.bfloat16)
_FUSED_MIN_CHANNELS = 64
_FUSED_MAX_CHANNELS = 256
_FUSED_CHANNEL_STEP = 16
_FUSED_PROBE_SPATIAL = 4096
_FUSED_NUM_WARPS = 4
_FUSED_DEFAULT_L2_BYTES = 64 * 1024 * 1024
_FUSED_PROBE_SEED = 0

_DEVICE_L2_BYTES_CACHE: dict[str, int] = {}
_FUSED_NORM_EXACT_CACHE: dict[tuple[str, torch.dtype, int, bool, bool, bool], bool] = {}


def _device_l2_bytes(device: torch.device) -> int:
    """Return the GPU L2 cache size in bytes, falling back to a conservative default."""
    key = str(device)
    cached = _DEVICE_L2_BYTES_CACHE.get(key)
    if cached is not None:
        return cached
    l2_bytes = _FUSED_DEFAULT_L2_BYTES
    try:
        props = torch.get_device_module(device).get_device_properties(device)
        reported = int(getattr(props, "L2_cache_size", 0))
        if reported > 0:
            l2_bytes = reported
    except Exception:
        pass
    _DEVICE_L2_BYTES_CACHE[key] = l2_bytes
    return l2_bytes


if HAS_TRITON:
    if current_omni_platform.is_xpu():

        @tl.core.extern
        def div_rn(x, y, _semantic=None):
            """IEEE round-to-nearest fp32 ``x / y`` via OpenCL's correctly rounded ``divide_cr``.

            triton-xpu 3.8 lowers ``tl.math.div_rn`` to a plain ``fdiv``, which IGC
            compiles to its approximate divide (~29% of quotients off by an ulp).
            3.7 called ``divide_cr`` itself; libdevice ``div_rn`` is exact but a
            software routine that made the RMSNorm epilogue ~30x slower.
            """
            return tl.core.extern_elementwise(
                "",
                "",
                [x, y],
                {(tl.float32, tl.float32): ("_Z9divide_crff", tl.float32)},
                is_pure=True,
                _semantic=_semantic,
            )

    else:
        div_rn = tl.math.div_rn

    @triton.jit
    def _rms_norm_scale_kernel(
        X,
        DENOM,
        GAMMA,
        OUT,
        spatial,
        channels,
        scale,
        SILU: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """``out = ((x / denom) * scale * gamma + 0.0)`` [then SiLU] with ATen's rounding points.

        ``X``/``OUT`` are dense ``(rows, spatial)`` with ``rows = batch * channels``;
        ``DENOM`` is fp32 ``(batch, spatial)``; ``GAMMA`` is ``(channels,)``.
        """
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = col < spatial

        channel = row % channels
        batch = row // channels
        base = row.to(tl.int64) * spatial + col
        denom_base = batch.to(tl.int64) * spatial + col

        dtype = X.dtype.element_ty
        x = tl.load(X + base, mask=mask, other=0).to(tl.float32)
        d = tl.load(DENOM + denom_base, mask=mask, other=1.0)
        g = tl.load(GAMMA + channel).to(tl.float32)

        v = div_rn(x, d).to(dtype).to(tl.float32)
        v = (v * scale).to(dtype).to(tl.float32)
        v = (v * g).to(dtype).to(tl.float32)
        v = (v + 0.0).to(dtype)
        if SILU:
            v32 = v.to(tl.float32)
            v = div_rn(v32, 1.0 + tldevice.exp(-v32)).to(dtype)
        tl.store(OUT + base, v, mask=mask)

    _spatial_rms_norm_scale_kernel = triton.jit(_rms_norm_scale_kernel.fn, do_not_specialize=["spatial", "channels"])

    @triton.jit
    def _aten_reduce_l2_4x4(
        x_ptr,
        base_b,
        s,
        mask,
        stride_c,
        channels: tl.constexpr,
    ):
        """Match ATen CUDA ``Reduce.cuh`` (BH=4, VT0=4) strided L2 reduction along ``channels``.

        ATen maps contiguous ``(N, C, S)`` channel reductions with ``output_vec_size=4``
        to 4 threads along ``C`` each holding 4 strided fp32 accumulators (step 16),
        combining per-thread as ``((v0 + v1) + v2) + v3`` and across threads as
        ``(t0 + t2) + (t1 + t3)`` before ``sqrt_rn``.
        """
        block_s: tl.constexpr = s.shape[0]
        acc00 = tl.zeros((block_s,), dtype=tl.float32)
        acc01 = tl.zeros((block_s,), dtype=tl.float32)
        acc02 = tl.zeros((block_s,), dtype=tl.float32)
        acc03 = tl.zeros((block_s,), dtype=tl.float32)
        acc10 = tl.zeros((block_s,), dtype=tl.float32)
        acc11 = tl.zeros((block_s,), dtype=tl.float32)
        acc12 = tl.zeros((block_s,), dtype=tl.float32)
        acc13 = tl.zeros((block_s,), dtype=tl.float32)
        acc20 = tl.zeros((block_s,), dtype=tl.float32)
        acc21 = tl.zeros((block_s,), dtype=tl.float32)
        acc22 = tl.zeros((block_s,), dtype=tl.float32)
        acc23 = tl.zeros((block_s,), dtype=tl.float32)
        acc30 = tl.zeros((block_s,), dtype=tl.float32)
        acc31 = tl.zeros((block_s,), dtype=tl.float32)
        acc32 = tl.zeros((block_s,), dtype=tl.float32)
        acc33 = tl.zeros((block_s,), dtype=tl.float32)

        c = 0
        while c + 15 < channels:
            v = tl.load(x_ptr + base_b + (c + 0) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc00 = tl.fma(v, v, acc00)
            v = tl.load(x_ptr + base_b + (c + 1) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc10 = tl.fma(v, v, acc10)
            v = tl.load(x_ptr + base_b + (c + 2) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc20 = tl.fma(v, v, acc20)
            v = tl.load(x_ptr + base_b + (c + 3) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc30 = tl.fma(v, v, acc30)

            v = tl.load(x_ptr + base_b + (c + 4) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc01 = tl.fma(v, v, acc01)
            v = tl.load(x_ptr + base_b + (c + 5) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc11 = tl.fma(v, v, acc11)
            v = tl.load(x_ptr + base_b + (c + 6) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc21 = tl.fma(v, v, acc21)
            v = tl.load(x_ptr + base_b + (c + 7) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc31 = tl.fma(v, v, acc31)

            v = tl.load(x_ptr + base_b + (c + 8) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc02 = tl.fma(v, v, acc02)
            v = tl.load(x_ptr + base_b + (c + 9) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc12 = tl.fma(v, v, acc12)
            v = tl.load(x_ptr + base_b + (c + 10) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc22 = tl.fma(v, v, acc22)
            v = tl.load(x_ptr + base_b + (c + 11) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc32 = tl.fma(v, v, acc32)

            v = tl.load(x_ptr + base_b + (c + 12) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc03 = tl.fma(v, v, acc03)
            v = tl.load(x_ptr + base_b + (c + 13) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc13 = tl.fma(v, v, acc13)
            v = tl.load(x_ptr + base_b + (c + 14) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc23 = tl.fma(v, v, acc23)
            v = tl.load(x_ptr + base_b + (c + 15) * stride_c + s, mask=mask, other=0.0).to(tl.float32)
            acc33 = tl.fma(v, v, acc33)
            c += 16

        t0 = ((acc00 + acc01) + acc02) + acc03
        t1 = ((acc10 + acc11) + acc12) + acc13
        t2 = ((acc20 + acc21) + acc22) + acc23
        t3 = ((acc30 + acc31) + acc32) + acc33
        return tl.sqrt_rn((t0 + t2) + (t1 + t3))

    @triton.jit
    def _rms_norm_fused_kernel(
        x_ptr,
        gamma_ptr,
        out_ptr,
        spatial,
        scale,
        channels: tl.constexpr,
        silu: tl.constexpr,
        block_s: tl.constexpr,
    ):
        """Single-pass L1-resident bitwise RMSNorm(+SiLU) for contiguous ``(N, C, S)``.

        Pass 1 computes the exact ATen L2 norm along ``C``, bringing the ``(C, block_s)``
        tile into L1/L2. Pass 2 normalizes and runs the exact ATen-rounded epilogue
        directly from cache, avoiding a second HBM read and the ``denom`` buffer.
        """
        pid_s = tl.program_id(0).to(tl.int64)
        batch_idx = tl.program_id(1).to(tl.int64)
        s = pid_s * block_s + tl.arange(0, block_s)
        mask = s < spatial
        stride_c = tl.cast(spatial, tl.int64)
        base_b = batch_idx * channels * stride_c

        raw_denom = _aten_reduce_l2_4x4(x_ptr, base_b, s, mask, stride_c, channels)
        # Preserve NaN propagation identically to ATen's ``clamp_min_(1e-12)``.
        denom = tl.where(raw_denom < 1e-12, 1e-12, raw_denom)

        dtype = x_ptr.dtype.element_ty
        for c in range(channels):
            off = base_b + c * stride_c + s
            x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(gamma_ptr + c).to(tl.float32)

            v = div_rn(x, denom).to(dtype).to(tl.float32)
            v = (v * scale).to(dtype).to(tl.float32)
            v = (v * g).to(dtype).to(tl.float32)
            v = (v + 0.0).to(dtype)
            if silu:
                v32 = v.to(tl.float32)
                v = div_rn(v32, 1.0 + tldevice.exp(-v32)).to(dtype)
            tl.store(out_ptr + off, v, mask=mask)

    _spatial_rms_norm_fused_kernel = triton.jit(_rms_norm_fused_kernel.fn, do_not_specialize=["spatial"])


def rms_norm_scale(
    x: torch.Tensor,
    denom: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    *,
    silu: bool = False,
    spatial_shard: bool | None = None,
) -> torch.Tensor | None:
    """``(x / denom) * scale * gamma + 0.0`` (optionally followed by SiLU), or ``None`` to decline.

    ``x`` must be a contiguous ``(N, C, S)`` tensor, ``denom`` a contiguous fp32
    ``(N, 1, S)`` tensor and ``gamma`` a contiguous ``(C,)`` tensor of ``x``'s dtype.
    """
    if x.device.type == "musa":
        # MUSA runs the epilogue without SiLU, which is not bit-exact there.
        if not HAS_TRITON or silu:
            return None
    elif not HAS_TRITON or not on_kernel_device(x):
        return None
    if x.dim() != 3 or x.dtype not in _SUPPORTED_DTYPES:
        return None
    if denom.dtype is not torch.float32 or gamma.dtype is not x.dtype:
        return None
    # Raw pointers go to one kernel, which does no cross-device checking.
    if denom.device != x.device or gamma.device != x.device:
        return None
    if not (x.is_contiguous() and denom.is_contiguous() and gamma.is_contiguous()):
        return None
    batch, channels, spatial = x.shape
    if denom.shape != (batch, 1, spatial) or gamma.shape != (channels,):
        return None
    if spatial == 0 or batch * channels == 0:
        return None
    spatial_blocks = triton.cdiv(spatial, _BLOCK)
    if spatial_blocks > _MAX_GRID_Y:
        return None

    out = torch.empty_like(x)
    grid = (batch * channels, spatial_blocks)
    with torch.get_device_module().device(x.device):
        if spatial_shard is None:
            spatial_shard = in_multi_gpu_spatial_decode()
        kernel = _spatial_rms_norm_scale_kernel if spatial_shard else _rms_norm_scale_kernel
        kernel[grid](
            x,
            denom,
            gamma,
            out,
            spatial,
            channels,
            float(scale),
            SILU=silu,
            BLOCK=_BLOCK,
            num_warps=_NUM_WARPS,
            # FMA contraction would swallow one of the low-precision roundings.
            enable_fp_fusion=False,
        )
    return out


def _bitwise_equal_allow_nan(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    int_dtype = torch.int16 if a.element_size() == 2 else torch.int32
    same_bits = a.view(int_dtype) == b.view(int_dtype)
    both_nan = torch.isnan(a) & torch.isnan(b)
    return bool((same_bits | both_nan).all().item())


_SILU_EXACT_CACHE: dict[tuple[str, torch.dtype, bool], bool] = {}


def silu_epilogue_is_exact(device: torch.device, dtype: torch.dtype, *, spatial_shard: bool = False) -> bool:
    """Exhaustively verify the fused SiLU epilogue against ``F.silu`` for one dtype.

    bf16 and fp16 have 65,536 values each, so the check is complete and costs
    about a millisecond. The result is cached per device and kernel variant. fp32 cannot be
    checked exhaustively and always returns ``False``.
    """
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    key = (str(device), dtype, spatial_shard)
    cached = _SILU_EXACT_CACHE.get(key)
    if cached is not None:
        return cached
    result = False
    if HAS_TRITON and device.type in KERNEL_DEVICE_TYPES:
        try:
            bits = torch.arange(0, 65536, dtype=torch.int32, device=device).to(torch.int16)
            x = bits.view(dtype).reshape(1, 1, -1)
            denom = torch.ones((1, 1, x.shape[-1]), dtype=torch.float32, device=device)
            gamma = torch.ones((1,), dtype=dtype, device=device)
            out = rms_norm_scale(x, denom, gamma, 1.0, silu=True, spatial_shard=spatial_shard)
            if out is not None:
                # The reference epilogue also ends with ``+ 0.0`` before SiLU.
                reference = F.silu(x + 0.0)
                result = _bitwise_equal_allow_nan(out, reference)
        except Exception:  # pragma: no cover - depends on the installed toolkit
            result = False
    _SILU_EXACT_CACHE[key] = result
    return result


def _launch_rms_norm_fused(
    x: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    *,
    silu: bool,
    spatial_shard: bool,
) -> torch.Tensor:
    batch, channels, spatial = x.shape
    block_s = 128 if channels <= 160 else 64
    out = torch.empty_like(x)
    grid = (triton.cdiv(spatial, block_s), batch)
    with torch.get_device_module().device(x.device):
        kernel = _spatial_rms_norm_fused_kernel if spatial_shard else _rms_norm_fused_kernel
        kernel[grid](
            x,
            gamma,
            out,
            spatial,
            float(scale),
            channels=channels,
            silu=silu,
            block_s=block_s,
            num_warps=_FUSED_NUM_WARPS,
            # FMA contraction in Pass 2 would swallow one of the low-precision roundings.
            enable_fp_fusion=False,
        )
    return out


def fused_rms_norm_is_exact(
    device: torch.device,
    dtype: torch.dtype,
    channels: int,
    *,
    silu: bool = False,
    probe_upcast: bool = False,
    spatial_shard: bool = False,
) -> bool:
    """Verify the single-pass fused RMSNorm(+SiLU) kernel is bitwise ATen on ``device``.

    Runs once on a small ``(1, channels, 4096)`` seeded tensor (including signed zeros
    and an all-zero column) and caches the verdict. Declines without caching during
    CUDA graph capture so a probe never triggers a host sync inside capture.
    """
    if not HAS_TRITON or device.type != "cuda" or dtype not in _FUSED_NORM_DTYPES:
        return False
    if channels < _FUSED_MIN_CHANNELS or channels > _FUSED_MAX_CHANNELS or channels % _FUSED_CHANNEL_STEP != 0:
        return False
    key = (str(device), dtype, channels, silu, probe_upcast, spatial_shard)
    cached = _FUSED_NORM_EXACT_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        device_module = torch.get_device_module(device)
        if getattr(device_module, "is_current_stream_capturing", lambda: False)():
            return False
    except Exception:
        return False

    result = False
    try:
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            generator = torch.Generator(device=device).manual_seed(_FUSED_PROBE_SEED)
            probe = torch.empty((1, channels, _FUSED_PROBE_SPATIAL), dtype=dtype, device=device).normal_(
                generator=generator
            )
            probe[:, :, 0] = 0.0
            probe[:, :, 1] = -0.0
            gamma = torch.empty((channels,), dtype=dtype, device=device).normal_(generator=generator)
            scale = float(channels**0.5)

            if probe_upcast:
                denom = probe.float().norm(2, 1, keepdim=True).clamp_min_(1e-12)
            else:
                denom = torch.linalg.vector_norm(probe, dim=1, keepdim=True, dtype=torch.float32).clamp_min_(1e-12)
            reference = (probe.float() / denom).to(dtype) * scale * gamma.view(1, channels, 1) + 0.0
            if silu:
                reference = F.silu(reference)

            actual = _launch_rms_norm_fused(probe, gamma, scale, silu=silu, spatial_shard=spatial_shard)
            result = _bitwise_equal_allow_nan(actual, reference)
    except (torch.OutOfMemoryError, RuntimeError):
        return False
    _FUSED_NORM_EXACT_CACHE[key] = result
    return result


def rms_norm_fused(
    x: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    *,
    silu: bool = False,
    probe_upcast: bool = False,
    spatial_shard: bool | None = None,
    check_l2_threshold: bool = True,
) -> torch.Tensor | None:
    """Single-pass bitwise ``WanRMS_norm`` (optionally + SiLU) for contiguous ``(N, C, S)``, or ``None``.

    Activates on CUDA when input+output spills L2 cache so eliminating the second HBM
    pass and ``denom`` materialization wins strictly, and only after
    :func:`fused_rms_norm_is_exact` proves 0-ULP parity on the active device/toolkit.
    """
    if not HAS_TRITON or x.device.type != "cuda" or torch.compiler.is_compiling():
        return None
    if x.dim() != 3 or x.dtype not in _FUSED_NORM_DTYPES or gamma.dtype is not x.dtype:
        return None
    if gamma.device != x.device or not (x.is_contiguous() and gamma.is_contiguous()):
        return None
    batch, channels, spatial = x.shape
    if gamma.shape != (channels,) or batch == 0 or spatial == 0 or batch > _MAX_GRID_Y:
        return None
    if channels < _FUSED_MIN_CHANNELS or channels > _FUSED_MAX_CHANNELS or channels % _FUSED_CHANNEL_STEP != 0:
        return None
    # ATen's vectorized BH=4 x VT0=4 reduction requires output_vec_size=4 alignment.
    if spatial % 4 != 0 or x.data_ptr() % (4 * x.element_size()) != 0:
        return None
    if check_l2_threshold and 2 * x.nbytes <= _device_l2_bytes(x.device):
        return None
    if spatial_shard is None:
        spatial_shard = in_multi_gpu_spatial_decode()
    if not fused_rms_norm_is_exact(
        x.device,
        x.dtype,
        channels,
        silu=silu,
        probe_upcast=probe_upcast,
        spatial_shard=spatial_shard,
    ):
        return None
    return _launch_rms_norm_fused(x, gamma, scale, silu=silu, spatial_shard=spatial_shard)


__all__ = ["fused_rms_norm_is_exact", "rms_norm_fused", "rms_norm_scale", "silu_epilogue_is_exact"]

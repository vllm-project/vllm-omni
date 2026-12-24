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
        fix_in0,
        fix_out0,
        fix_in1,
        fix_out1,
        fix_in2,
        fix_out2,
        fix_in3,
        fix_out3,
        SILU: tl.constexpr,
        NFIX: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """``out = ((x / denom) * scale * gamma + 0.0)`` [then SiLU] with ATen's rounding points.

        ``SILU``: 0 none, 1 with an IEEE divide, 2 with Triton's fast divide, where the first ``NFIX`` (input bits,
        output bits) pairs replace the outputs of the inputs it rounds differently. Mode 2 is used only with the
        pairs :func:`silu_epilogue_is_exact` found by checking every input value.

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
        if SILU == 1:
            v32 = v.to(tl.float32)
            v = div_rn(v32, 1.0 + tldevice.exp(-v32)).to(dtype)
        elif SILU == 2:
            v32 = v.to(tl.float32)
            s = (v32 / (1.0 + tldevice.exp(-v32))).to(dtype)
            if NFIX > 0:
                ib = v.to(tl.int16, bitcast=True)
                sb = s.to(tl.int16, bitcast=True)
                sb = tl.where(ib == fix_in0, fix_out0, sb)
                if NFIX > 1:
                    sb = tl.where(ib == fix_in1, fix_out1, sb)
                if NFIX > 2:
                    sb = tl.where(ib == fix_in2, fix_out2, sb)
                if NFIX > 3:
                    sb = tl.where(ib == fix_in3, fix_out3, sb)
                s = sb.to(tl.int16).to(dtype, bitcast=True)
            v = s
        tl.store(OUT + base, v, mask=mask)

    _spatial_rms_norm_scale_kernel = triton.jit(_rms_norm_scale_kernel.fn, do_not_specialize=["spatial", "channels"])


def rms_norm_scale(
    x: torch.Tensor,
    denom: torch.Tensor,
    gamma: torch.Tensor,
    scale: float,
    *,
    silu: bool = False,
    spatial_shard: bool | None = None,
    _silu_mode: int | None = None,
    _silu_fix: tuple[tuple[int, int], ...] | None = None,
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

    if spatial_shard is None:
        spatial_shard = in_multi_gpu_spatial_decode()
    key = (_device_key(x.device), x.dtype, spatial_shard)
    mode = (_silu_mode if _silu_mode is not None else _SILU_MODE.get(key, 1)) if silu else 0
    fixes = list(_silu_fix if _silu_fix is not None else _SILU_FIX.get(key, ())) if mode == 2 else []
    fix_args = [v for pair in fixes for v in pair] + [0] * (8 - 2 * len(fixes))
    out = torch.empty_like(x)
    grid = (batch * channels, spatial_blocks)
    kernel = _spatial_rms_norm_scale_kernel if spatial_shard else _rms_norm_scale_kernel
    with torch.get_device_module().device(x.device):
        kernel[grid](
            x,
            denom,
            gamma,
            out,
            spatial,
            channels,
            float(scale),
            *fix_args,
            SILU=mode,
            NFIX=len(fixes),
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


def _device_key(device: torch.device) -> str:
    """``xpu`` and ``xpu:0`` name the same device; key the SiLU verdicts by the indexed form."""
    device = torch.device(device)
    if device.index is None and device.type != "cpu":
        device = torch.device(device.type, torch.get_device_module(device.type).current_device())
    return str(device)


_SILU_EXACT_CACHE: dict[tuple[str, torch.dtype, bool], bool] = {}
# Kernel SiLU mode per (device, dtype, kernel variant) proven exact by silu_epilogue_is_exact;
# 1 (IEEE divide) until then.
_SILU_MODE: dict[tuple[str, torch.dtype, bool], int] = {}
# Mode 2 corrections: (input bits, output bits) for the inputs the fast divide rounds differently from F.silu.
_SILU_FIX: dict[tuple[str, torch.dtype, bool], tuple[tuple[int, int], ...]] = {}
_MAX_SILU_FIX = 4


def silu_epilogue_is_exact(device: torch.device, dtype: torch.dtype, *, spatial_shard: bool = False) -> bool:
    """Exhaustively verify the fused SiLU epilogue against ``F.silu`` for one dtype.

    bf16 and fp16 have 65,536 values each, so the check is complete and costs
    about a millisecond. The verdict is the IEEE-divide epilogue's; when it holds,
    :func:`rms_norm_scale` switches to the fast divide if that (with at most four
    patched inputs) is also bit-identical for every value. The result is
    cached per device and kernel variant. fp32 cannot be checked exhaustively and always returns ``False``.
    """
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    key = (_device_key(device), dtype, spatial_shard)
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
            # The reference epilogue also ends with ``+ 0.0`` before SiLU.
            reference = F.silu(x + 0.0)
            # The verdict is the IEEE-divide epilogue's: other fused kernels that read it (encoder norm + cache)
            # use that divide, so a dtype only it rounds wrongly (fp16 on CRI) must stay unfused.
            exact = rms_norm_scale(x, denom, gamma, 1.0, silu=True, spatial_shard=spatial_shard, _silu_mode=1)
            result = exact is not None and _bitwise_equal_allow_nan(exact, reference)
            if result:
                # rms_norm_scale itself may then use the fast divide where it is proven equal for every value.
                fast = rms_norm_scale(
                    x, denom, gamma, 1.0, silu=True, spatial_shard=spatial_shard, _silu_mode=2, _silu_fix=()
                )
                if fast is not None:
                    bad = (
                        (
                            (fast.view(torch.int16) != reference.view(torch.int16))
                            & ~(torch.isnan(fast) & torch.isnan(reference))
                        )
                        .flatten()
                        .nonzero()
                        .flatten()
                    )
                    fixes = tuple((int(bits[i]), int(reference.view(torch.int16).flatten()[i])) for i in bad.tolist())
                    if len(fixes) <= _MAX_SILU_FIX and (
                        not fixes
                        or _bitwise_equal_allow_nan(
                            rms_norm_scale(
                                x,
                                denom,
                                gamma,
                                1.0,
                                silu=True,
                                spatial_shard=spatial_shard,
                                _silu_mode=2,
                                _silu_fix=fixes,
                            ),
                            reference,
                        )
                    ):
                        _SILU_MODE[key], _SILU_FIX[key] = 2, fixes
        except Exception:  # pragma: no cover - depends on the installed toolkit
            result = False
    _SILU_EXACT_CACHE[key] = result
    return result


__all__ = ["rms_norm_scale", "silu_epilogue_is_exact"]

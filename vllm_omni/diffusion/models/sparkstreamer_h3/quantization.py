# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# ruff: noqa: N803

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import regex as re
import torch
from torch import nn
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.model_executor.utils import set_weight_attrs
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

if TYPE_CHECKING:
    from torch.nn import Module

logger = init_logger(__name__)


@triton.jit
def _floor_log2(v):
    bits = v.to(tl.int32, bitcast=True)
    return ((bits >> 23) & 0xFF) - 127


@triton.jit
def _pow2(e):
    normal = ((e + 127) << 23).to(tl.float32, bitcast=True)
    return tl.where(e >= -126, normal, tl.full(e.shape, 1 << 22, tl.int32).to(tl.float32, bitcast=True))


@triton.jit
def _round_e4m3(s):
    magnitude = tl.abs(s)
    exponent = tl.maximum(_floor_log2(tl.maximum(magnitude, 2.0**-6)), -6)
    return libdevice.rint(s * _pow2(3 - exponent)) * _pow2(exponent - 3)


@triton.jit
def _mxfp8_kernel(x_ptr, out_ptr, K, BLOCKS: tl.constexpr):
    row = tl.program_id(0)
    first = tl.program_id(1) * BLOCKS
    blocks = first + tl.arange(0, BLOCKS)[:, None]
    lanes = tl.arange(0, 32)[None, :]
    mask = blocks < K // 32
    offsets = row.to(tl.int64) * K + blocks * 32 + lanes
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)[:, None]
    ratio = libdevice.div_rn(tl.where(amax > 0, amax, 1.0), 448.0)
    bits = ratio.to(tl.int32, bitcast=True)
    field = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    exponent = tl.where(
        field > 0, field - 127 + (mantissa != 0).to(tl.int32), tl.where(mantissa > (1 << 22), -126, -127)
    )
    exponent = tl.minimum(tl.maximum(exponent, -127), 127)
    scale = _pow2(exponent)
    scaled = tl.minimum(tl.maximum(libdevice.div_rn(x, scale), -448.0), 448.0)
    quantized = _round_e4m3(scaled) * scale
    out = tl.where(amax > 0, quantized, 0.0)
    tl.store(out_ptr + offsets, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _round_e2m1(v):
    magnitude = tl.minimum(tl.abs(v), 6.0)
    rounded = tl.where(
        magnitude < 2.0,
        libdevice.rint(magnitude * 2.0) / 2.0,
        tl.where(magnitude < 4.0, libdevice.rint(magnitude), libdevice.rint(magnitude / 2.0) * 2.0),
    )
    return libdevice.copysign(rounded, v)


@triton.jit
def _nvfp4_kernel(x_ptr, amax_ptr, out_ptr, K, PER_ROW: tl.constexpr, BLOCKS: tl.constexpr):
    row = tl.program_id(0)
    first = tl.program_id(1) * BLOCKS
    blocks = first + tl.arange(0, BLOCKS)[:, None]
    lanes = tl.arange(0, 16)[None, :]
    mask = blocks < K // 16
    offsets = row.to(tl.int64) * K + blocks * 16 + lanes
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    amax = tl.load(amax_ptr + row) if PER_ROW else tl.load(amax_ptr)
    outer = libdevice.div_rn(amax, 448.0 * 6.0)
    outer = tl.where(outer > 0, outer, 1.0)
    block_amax = tl.max(tl.abs(x), axis=1)[:, None]
    block_scale = tl.minimum(libdevice.div_rn(libdevice.div_rn(block_amax, 6.0), outer), 448.0)
    block_scale = _round_e4m3(block_scale) * outer
    safe = tl.where(block_scale > 0, block_scale, 1.0)
    quantized = _round_e2m1(libdevice.div_rn(x, safe)) * safe
    out = tl.where(block_scale > 0, quantized, 0.0)
    tl.store(out_ptr + offsets, out.to(tl.bfloat16), mask=mask)


_BLOCKS_PER_PROGRAM = 16


def mxfp8_rows(x):
    import torch

    rows = x.reshape(-1, x.shape[-1])
    out = torch.empty_like(rows)
    k = rows.shape[1]
    grid = (rows.shape[0], triton.cdiv(k // 32, _BLOCKS_PER_PROGRAM))
    _mxfp8_kernel[grid](rows, out, k, BLOCKS=_BLOCKS_PER_PROGRAM)
    return out.reshape(x.shape)


def nvfp4_rows(x, amax):
    import torch

    rows = x.reshape(-1, x.shape[-1])
    out = torch.empty_like(rows)
    k = rows.shape[1]
    amax = amax.reshape(-1).to(torch.float32).contiguous()
    per_row = amax.numel() != 1
    if per_row and amax.numel() != rows.shape[0]:
        raise ValueError("nvfp4_rows needs one amax or one per row")
    grid = (rows.shape[0], triton.cdiv(k // 16, _BLOCKS_PER_PROGRAM))
    _nvfp4_kernel[grid](rows, amax, out, k, PER_ROW=per_row, BLOCKS=_BLOCKS_PER_PROGRAM)
    return out.reshape(x.shape)


_TRITON_E4M3_MAX = tl.constexpr(448.0)
_TRITON_E2M1_MAX = tl.constexpr(6.0)
_TRITON_OUTER_DENOM = tl.constexpr(448.0 * 6.0)
TWO_POW_64 = tl.constexpr(18446744073709551616.0)


@triton.jit
def _e8m0_f32(s):
    s = s.to(tl.int32)
    bits = tl.where(s == 0, 0x00400000, s << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e8m0_inv_f32(s):
    s = s.to(tl.int32)
    bits = tl.where(s == 254, 0x00400000, (254 - s) << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e4m3_f32(b):
    b = b.to(tl.int32)
    sign = (b & 0x80) << 24
    e = (b >> 3) & 0xF
    m = b & 0x7
    normal = (sign | ((e + 120) << 23) | (m << 20)).to(tl.float32, bitcast=True)
    sub = m.to(tl.float32) * 0.001953125
    sub = tl.where(sign != 0, -sub, sub)
    return tl.where(e == 0, sub, normal)


@triton.jit
def _e2m1_f32(n):
    n = n.to(tl.int32)
    sign = (n & 0x8) << 28
    e = (n >> 1) & 0x3
    m = n & 0x1
    normal = (sign | ((e + 126) << 23) | (m << 22)).to(tl.float32, bitcast=True)
    sub = tl.where(m != 0, 0.5, 0.0)
    sub = tl.where(sign != 0, -sub, sub)
    return tl.where(e == 0, sub, normal)


@triton.jit
def _e4m3_bits(a):
    bits = a.to(tl.int32, bitcast=True)
    e = ((bits >> 23) & 0xFF) - 127
    mn = bits & 0x7FFFFF
    keep = mn >> 20
    rem = mn & 0xFFFFF
    up = (rem > 0x80000) | ((rem == 0x80000) & ((keep & 1) == 1))
    keep = keep + up.to(tl.int32)
    en = e + (keep >> 3)
    normal = ((en + 7) << 3) | (keep & 7)
    t = a * 512.0
    fl = tl.floor(t)
    frac = t - fl
    fi = fl.to(tl.int32)
    sub = fi + ((frac > 0.5) | ((frac == 0.5) & ((fi & 1) == 1))).to(tl.int32)
    return tl.where(a == 0.0, 0, tl.where(en >= -6, normal, sub))


@triton.jit
def _e2m1_code(v):
    c = tl.where(
        v < 0.25,
        0,
        tl.where(
            v < 0.75,
            1,
            tl.where(
                v < 1.25, 2, tl.where(v < 1.75, 3, tl.where(v < 2.5, 4, tl.where(v < 3.5, 5, tl.where(v < 5.0, 6, 7))))
            ),
        ),
    )
    tie = (v == 0.25) | (v == 1.25) | (v == 2.5) | (v == 5.0)
    return tl.where(tie, c - 1, c)


@triton.jit
def _ceil_log2(t):
    bits = t.to(tl.int32, bitcast=True)
    ex = (bits >> 23) & 0xFF
    tb = (t * TWO_POW_64).to(tl.int32, bitcast=True)
    e = tl.where(ex == 0, ((tb >> 23) & 0xFF) - 127 - 64, ex - 127)
    mn = tl.where(ex == 0, tb, bits) & 0x7FFFFF
    return e + (mn != 0).to(tl.int32)


@triton.jit
def _scrub(x, bound):
    x = tl.where(x != x, 0.0, x)
    return tl.where(x == float("inf"), bound, tl.where(x == -float("inf"), -bound, x))


@triton.jit
def _mxfp8_tile(codes, scales, R: tl.constexpr, BK: tl.constexpr):
    v = tl.reshape(_e4m3_f32(codes), (R, BK // 32, 32)) * _e8m0_f32(scales)[:, :, None]
    return tl.reshape(v, (R, BK)).to(tl.bfloat16)


@triton.jit
def _nvfp4_tile(packed, scales, R: tl.constexpr, BK: tl.constexpr):
    v = tl.reshape(tl.join(_e2m1_f32(packed & 0xF), _e2m1_f32(packed >> 4)), (R, BK))
    v = tl.reshape(v, (R, BK // 16, 16)) * _e4m3_f32(scales)[:, :, None]
    return tl.reshape(v, (R, BK)).to(tl.bfloat16)


@triton.jit
def _tile_ids(M, N, BM: tl.constexpr, BN: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0)
    grid_n = tl.cdiv(N, BN)
    width = GROUP_M * grid_n
    first = (pid // width) * GROUP_M
    size = tl.minimum(tl.cdiv(M, BM) - first, GROUP_M)
    return first + (pid % width) % size, (pid % width) // size


@triton.jit(do_not_specialize=["M"])
def _mxfp8_gemm_kernel(
    A,
    AS,
    B,
    BS,
    C,
    M,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    NATIVE: tl.constexpr,
):
    pid_m, pid_n = _tile_ids(M, N, BM, BN, GROUP_M)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm, nm = rm < M, rn < N
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        rs = k0 // 32 + tl.arange(0, BK // 32)
        a = tl.load(A + rm[:, None] * K + rk[None, :], mask=mm[:, None], other=0)
        a_s = tl.load(AS + rm[:, None] * (K // 32) + rs[None, :], mask=mm[:, None], other=127)
        b = tl.load(B + rn[:, None] * K + rk[None, :], mask=nm[:, None], other=0)
        b_s = tl.load(BS + rn[:, None] * (K // 32) + rs[None, :], mask=nm[:, None], other=127)
        if NATIVE:
            acc = tl.dot_scaled(a, a_s, "e4m3", tl.trans(b), b_s, "e4m3", acc)
        else:
            acc = tl.dot(_mxfp8_tile(a, a_s, BM, BK), tl.trans(_mxfp8_tile(b, b_s, BN, BK)), acc)
    tl.store(C + rm[:, None] * N + rn[None, :], acc.to(C.dtype.element_ty), mask=mm[:, None] & nm[None, :])


@triton.jit(do_not_specialize=["M"])
def _nvfp4_gemm_kernel(
    A,
    AS,
    AG,
    B,
    BS,
    BG,
    C,
    M,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    NATIVE: tl.constexpr,
):
    pid_m, pid_n = _tile_ids(M, N, BM, BN, GROUP_M)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    mm, nm = rm < M, rn < N
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        rh = k0 // 2 + tl.arange(0, BK // 2)
        rs = k0 // 16 + tl.arange(0, BK // 16)
        a = tl.load(A + rm[:, None] * (K // 2) + rh[None, :], mask=mm[:, None], other=0)
        a_s = tl.load(AS + rm[:, None] * (K // 16) + rs[None, :], mask=mm[:, None], other=0)
        b = tl.load(B + rn[:, None] * (K // 2) + rh[None, :], mask=nm[:, None], other=0)
        b_s = tl.load(BS + rn[:, None] * (K // 16) + rs[None, :], mask=nm[:, None], other=0)
        if NATIVE:
            acc = tl.dot_scaled(
                a,
                a_s.to(tl.float8e4nv, bitcast=True),
                "e2m1",
                tl.trans(b),
                b_s.to(tl.float8e4nv, bitcast=True),
                "e2m1",
                acc,
            )
        else:
            acc = tl.dot(_nvfp4_tile(a, a_s, BM, BK), tl.trans(_nvfp4_tile(b, b_s, BN, BK)), acc)
    acc = acc * (tl.load(AG + rm, mask=mm, other=0.0) * tl.load(BG))[:, None]
    tl.store(C + rm[:, None] * N + rn[None, :], acc.to(C.dtype.element_ty), mask=mm[:, None] & nm[None, :])


@triton.jit(do_not_specialize=["M"])
def _mxfp8_quant_kernel(X, CODES, SCALES, M, K, BM: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rk = tl.program_id(1) * BK + tl.arange(0, BK)
    mm = rm < M
    x = _scrub(tl.load(X + rm[:, None] * K + rk[None, :], mask=mm[:, None], other=0.0).to(tl.float32), _TRITON_E4M3_MAX)
    blk = tl.reshape(x, (BM, BK // 32, 32))
    amax = tl.max(tl.abs(blk), axis=2)
    e = tl.minimum(tl.maximum(_ceil_log2(tl.math.div_rn(amax, _TRITON_E4M3_MAX)), -127), 127)
    sbyte = tl.where(amax == 0.0, 127, e + 127)
    q = blk * _e8m0_inv_f32(sbyte)[:, :, None]
    q = tl.minimum(tl.maximum(q, -_TRITON_E4M3_MAX), _TRITON_E4M3_MAX)
    neg = (q.to(tl.int32, bitcast=True) >> 31) & 1
    byte = _e4m3_bits(tl.abs(q)) | (neg << 7)
    tl.store(CODES + rm[:, None] * K + rk[None, :], tl.reshape(byte, (BM, BK)).to(tl.uint8), mask=mm[:, None])
    rs = tl.program_id(1) * (BK // 32) + tl.arange(0, BK // 32)
    tl.store(SCALES + rm[:, None] * (K // 32) + rs[None, :], sbyte.to(tl.uint8), mask=mm[:, None])


@triton.jit(do_not_specialize=["M"])
def _nvfp4_quant_kernel(X, AMAX, CODES, SCALES, GS, M, K, BM: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    k0 = tl.program_id(1) * BK
    mm = rm < M
    sg = tl.math.div_rn(tl.load(AMAX + rm, mask=mm, other=0.0), _TRITON_OUTER_DENOM)
    safe_g = tl.where(sg == 0.0, 1.0, sg)
    if tl.program_id(1) == 0:
        tl.store(GS + rm, sg, mask=mm)
    rk = k0 + tl.arange(0, BK)
    x = _scrub(tl.load(X + rm[:, None] * K + rk[None, :], mask=mm[:, None], other=0.0).to(tl.float32), _TRITON_E2M1_MAX)
    blk = tl.reshape(x, (BM, BK // 16, 16))
    bmax = tl.max(tl.abs(blk), axis=2)
    rel = tl.minimum(tl.math.div_rn(tl.math.div_rn(bmax, _TRITON_E2M1_MAX), safe_g[:, None]), _TRITON_E4M3_MAX)
    sb_byte = _e4m3_bits(rel)
    sb = _e4m3_f32(sb_byte) * sg[:, None]
    q = tl.math.div_rn(blk, tl.where(sb == 0.0, 1.0, sb)[:, :, None])
    mag = _e2m1_code(tl.minimum(tl.abs(q), _TRITON_E2M1_MAX))
    nib = tl.where((sb == 0.0)[:, :, None], 0, mag | (((q < 0.0) & (mag != 0)).to(tl.int32) << 3))
    lo, hi = tl.split(tl.reshape(nib, (BM, BK // 2, 2)))
    rh = k0 // 2 + tl.arange(0, BK // 2)
    tl.store(CODES + rm[:, None] * (K // 2) + rh[None, :], (lo | (hi << 4)).to(tl.uint8), mask=mm[:, None])
    rs = k0 // 16 + tl.arange(0, BK // 16)
    tl.store(SCALES + rm[:, None] * (K // 16) + rs[None, :], sb_byte.to(tl.uint8), mask=mm[:, None])


@triton.jit(do_not_specialize=["M"])
def _row_absmax_kernel(X, OUT, M, K, BOUND: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = rm < M
    amax = tl.zeros((BM,), tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        x = _scrub(tl.load(X + rm[:, None] * K + rk[None, :], mask=mm[:, None], other=0.0).to(tl.float32), BOUND)
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
    tl.store(OUT + rm, amax, mask=mm)


def native_supported(device: torch.device | None = None) -> bool:
    return torch.cuda.get_device_capability(device)[0] >= 10


def fp8_hopper_supported(device: torch.device | None = None) -> bool:
    if device is not None and device.type != "cuda":
        return False
    return (8, 9) <= torch.cuda.get_device_capability(device) < (10, 0)


GEMM_CONFIGS = {
    ("mxfp8", True): (128, 128, 128, 8, 2),
    ("nvfp4", True): (128, 128, 256, 8, 2),
    ("mxfp8", False): (128, 128, 64, 8, 2),
    ("nvfp4", False): (128, 128, 64, 8, 2),
}


def _pick_bk(k: int, choices=(256, 128, 64, 32)) -> int:
    for bk in choices:
        if k % bk == 0:
            return bk
    raise ValueError(f"K={k} is not a multiple of 32")


def mxfp8_codes_to_fp8(codes: torch.Tensor, scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    values = decode_mxfp8(codes, scales)
    scale = (values.abs().amax().clamp(min=1e-12) / 448.0).to(torch.float32)
    fp8 = (values / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return fp8, scale


def mxfp8_gemm_via_fp8(a_codes, a_scales, w_codes, w_scales, *, out_dtype=torch.bfloat16):
    a_fp8, scale_a = mxfp8_codes_to_fp8(a_codes, a_scales)
    w_fp8, scale_w = mxfp8_codes_to_fp8(w_codes, w_scales)

    k = a_fp8.shape[-1]
    if w_fp8.shape[-1] != k:
        raise ValueError("MXFP8->FP8 bridge operand shapes disagree")

    wt = w_fp8.t()

    try:
        out = torch._scaled_mm(a_fp8, wt, scale_a=scale_a, scale_b=scale_w, out_dtype=out_dtype)
        return out
    except Exception:
        pass

    from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm

    return flashinfer_scaled_fp8_mm(a_fp8, wt, scale_a, scale_w, out_dtype)


@triton.jit(do_not_specialize=["M"])
def _fp8_per_token_quant_1pass_kernel(X, OUT, SCALE, M, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    rk = tl.arange(0, BLOCK_K)
    mask = rk < K
    x = _scrub(tl.load(X + row * K + rk, mask=mask, other=0.0).to(tl.float32), _TRITON_E4M3_MAX)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax, 1e-12) * (1.0 / _TRITON_E4M3_MAX)
    inv = 1.0 / scale
    tl.store(SCALE + row, scale)
    q = tl.minimum(tl.maximum(x * inv, -_TRITON_E4M3_MAX), _TRITON_E4M3_MAX)
    tl.store(OUT + row * K + rk, q.to(tl.float8e4nv), mask=mask)


@triton.jit(do_not_specialize=["M"])
def _fp8_per_token_quant_kernel(X, OUT, SCALE, M, K, BM: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    mm = rm < M
    amax = tl.zeros((BM,), tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        x = _scrub(
            tl.load(X + rm[:, None] * K + rk[None, :], mask=mm[:, None], other=0.0).to(tl.float32), _TRITON_E4M3_MAX
        )
        amax = tl.maximum(amax, tl.max(tl.abs(x), axis=1))
    scale = tl.maximum(amax, 1e-12) * (1.0 / _TRITON_E4M3_MAX)
    inv = 1.0 / scale
    tl.store(SCALE + rm, scale, mask=mm)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        x = _scrub(
            tl.load(X + rm[:, None] * K + rk[None, :], mask=mm[:, None], other=0.0).to(tl.float32), _TRITON_E4M3_MAX
        )
        q = tl.minimum(tl.maximum(x * inv[:, None], -_TRITON_E4M3_MAX), _TRITON_E4M3_MAX)
        tl.store(OUT + rm[:, None] * K + rk[None, :], q.to(tl.float8e4nv), mask=mm[:, None])


def quantize_fp8_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    m, k = x.shape
    if x.is_cuda and torch.cuda.get_device_capability(x.device) >= (8, 9):
        out = torch.empty((m, k), device=x.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((m, 1), device=x.device, dtype=torch.float32)
        if k <= 8192:
            block_k = triton.next_power_of_2(max(k, 32))
            warps = 8 if block_k >= 4096 else 4
            _fp8_per_token_quant_1pass_kernel[(m,)](x, out, scale, m, k, BLOCK_K=block_k, num_warps=warps)
            return out, scale
        bk = _pick_bk(k, (1024, 512, 256, 128, 64, 32))
        _fp8_per_token_quant_kernel[(triton.cdiv(m, 8),)](x, out, scale, m, k, BM=8, BK=bk, num_warps=4)
        return out, scale
    xf = torch.nan_to_num(x.float(), nan=0.0, posinf=448.0, neginf=-448.0)
    scale = (xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0).to(torch.float32)
    out = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return out, scale


def prepare_fp8_weight(
    w_codes: torch.Tensor, w_scales: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    values = decode_mxfp8(w_codes, w_scales)
    row_scale = (values.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0).to(torch.float32)
    w_row_fp8 = (values / row_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    t_scale = (values.abs().amax().clamp(min=1e-12) / 448.0).to(torch.float32)
    w_t_fp8 = (values / t_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return w_row_fp8.t(), row_scale.reshape(1, -1).contiguous(), w_t_fp8.t(), t_scale


_FP8_MM_MODE: str | None = None


def fp8_linear_cached(
    x: torch.Tensor,
    w_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    global _FP8_MM_MODE
    out_dtype = x.dtype if out_dtype is None else out_dtype
    w_row_t, w_row_scale, w_t_t, w_t_scale = w_cache

    if _FP8_MM_MODE in (None, "rowwise"):
        a_fp8, a_scale = quantize_fp8_per_token(x)
        try:
            out = torch._scaled_mm(a_fp8, w_row_t, scale_a=a_scale, scale_b=w_row_scale, out_dtype=out_dtype)
            _FP8_MM_MODE = "rowwise"
            return out
        except Exception:
            if _FP8_MM_MODE == "rowwise":
                raise
            _FP8_MM_MODE = "tensor"

    xf = torch.nan_to_num(x.float(), nan=0.0, posinf=448.0, neginf=-448.0)
    a_scale = (xf.abs().amax().clamp(min=1e-12) / 448.0).to(torch.float32)
    a_fp8 = (xf / a_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    if _FP8_MM_MODE in ("tensor", None):
        try:
            out = torch._scaled_mm(a_fp8, w_t_t, scale_a=a_scale, scale_b=w_t_scale, out_dtype=out_dtype)
            _FP8_MM_MODE = "tensor"
            return out
        except Exception:
            _FP8_MM_MODE = "flashinfer"

    from vllm.utils.flashinfer import flashinfer_scaled_fp8_mm

    return flashinfer_scaled_fp8_mm(a_fp8, w_t_t, a_scale, w_t_scale, out_dtype)


def mxfp8_gemm(a_codes, a_scales, w_codes, w_scales, *, out_dtype=torch.bfloat16, native=None, config=None):
    native = native_supported(a_codes.device) if native is None else native
    bm, bn, bk, warps, stages = config or GEMM_CONFIGS[("mxfp8", native)]
    a_codes, a_scales, w_codes, w_scales = (t.contiguous() for t in (a_codes, a_scales, w_codes, w_scales))
    (M, K), N = a_codes.shape, w_codes.shape[0]
    if w_codes.shape[1] != K or a_scales.shape != (M, K // 32) or w_scales.shape != (N, K // 32):
        raise ValueError("MXFP8 GEMM operand shapes disagree")
    if K % bk:
        if config is not None:
            raise ValueError(f"MXFP8 GEMM needs K % {bk} == 0, got K={K}")
        bk = _pick_bk(K)
    c = torch.empty((M, N), device=a_codes.device, dtype=out_dtype)
    _mxfp8_gemm_kernel[(triton.cdiv(M, bm) * triton.cdiv(N, bn),)](
        a_codes,
        a_scales,
        w_codes,
        w_scales,
        c,
        M,
        N,
        K,
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_M=8,
        NATIVE=native,
        num_warps=warps,
        num_stages=stages,
    )
    return c


def nvfp4_gemm(a_codes, a_scales, a_gs, w_codes, w_scales, w_gs, *, out_dtype=torch.bfloat16, native=None, config=None):
    native = native_supported(a_codes.device) if native is None else native
    bm, bn, bk, warps, stages = config or GEMM_CONFIGS[("nvfp4", native)]
    a_codes, a_scales, w_codes, w_scales = (t.contiguous() for t in (a_codes, a_scales, w_codes, w_scales))
    a_gs, w_gs = a_gs.reshape(-1).float().contiguous(), w_gs.reshape(-1).float().contiguous()
    M, K, N = a_codes.shape[0], a_codes.shape[1] * 2, w_codes.shape[0]
    if (
        w_codes.shape[1] * 2 != K
        or a_scales.shape != (M, K // 16)
        or w_scales.shape != (N, K // 16)
        or a_gs.numel() != M
        or w_gs.numel() != 1
    ):
        raise ValueError("NVFP4 GEMM operand shapes disagree")
    if K % bk:
        if config is not None:
            raise ValueError(f"NVFP4 GEMM needs K % {bk} == 0, got K={K}")
        bk = _pick_bk(K)
    c = torch.empty((M, N), device=a_codes.device, dtype=out_dtype)
    _nvfp4_gemm_kernel[(triton.cdiv(M, bm) * triton.cdiv(N, bn),)](
        a_codes,
        a_scales,
        a_gs,
        w_codes,
        w_scales,
        w_gs,
        c,
        M,
        N,
        K,
        BM=bm,
        BN=bn,
        BK=bk,
        GROUP_M=8,
        NATIVE=native,
        num_warps=warps,
        num_stages=stages,
    )
    return c


def quantize_mxfp8(x: torch.Tensor):
    x = x.contiguous()
    M, K = x.shape
    bk = _pick_bk(K)
    codes = torch.empty((M, K), device=x.device, dtype=torch.uint8)
    scales = torch.empty((M, K // 32), device=x.device, dtype=torch.uint8)
    _mxfp8_quant_kernel[(triton.cdiv(M, 32), K // bk)](x, codes, scales, M, K, BM=32, BK=bk, num_warps=8)
    return codes, scales


def quantize_nvfp4(x: torch.Tensor, row_amax: torch.Tensor | None = None):
    x = x.contiguous()
    M, K = x.shape
    bk = _pick_bk(K)
    codes = torch.empty((M, K // 2), device=x.device, dtype=torch.uint8)
    scales = torch.empty((M, K // 16), device=x.device, dtype=torch.uint8)
    gs = torch.empty((M,), device=x.device, dtype=torch.float32)
    amax = row_absmax(x) if row_amax is None else row_amax.reshape(M).to(torch.float32).contiguous()
    _nvfp4_quant_kernel[(triton.cdiv(M, 16), K // bk)](x, amax, codes, scales, gs, M, K, BM=16, BK=bk, num_warps=4)
    return codes, scales, gs


def row_absmax(x: torch.Tensor, bound: float = 6.0) -> torch.Tensor:
    x = x.contiguous()
    M, K = x.shape
    out = torch.empty((M,), device=x.device, dtype=torch.float32)
    _row_absmax_kernel[(triton.cdiv(M, 8),)](
        x, out, M, K, BOUND=bound, BM=8, BK=_pick_bk(K, (1024, 512, 256, 128, 64, 32)), num_warps=4
    )
    return out


E4M3_MAX = 448.0
E2M1_MAX = 6.0
OUTER_DENOM = E4M3_MAX * E2M1_MAX
MX_BLOCK = 32
NVFP4_BLOCK = 16

_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_VALUES = torch.tensor(_E2M1_GRID, dtype=torch.float32)


_ANNOUNCED: set[str] = set()

_GEMM_BACKENDS = ("auto", "native", "fp8", "emulate")
_QAT_GEMM_BACKEND: str = "auto"


def set_qat_gemm_backend(choice: str) -> None:
    global _QAT_GEMM_BACKEND
    _QAT_GEMM_BACKEND = str(choice).strip().lower() or "auto"


def _select_backend(device: torch.device, gemm_backend: str | None = None) -> str:
    choice = _QAT_GEMM_BACKEND if gemm_backend is None else str(gemm_backend).strip().lower()
    if choice == "fake":
        raise ValueError(
            "sparkstreamer_qat_gemm='fake' was removed: it dequantized the packed codes and ran BF16 "
            "matmuls, so it was never faster than BF16. Use 'auto' to pick the packed kernel "
            "this card has, or 'emulate' to check numerics."
        )
    if choice not in _GEMM_BACKENDS:
        raise ValueError(f"sparkstreamer_qat_gemm={choice!r}; expected one of {_GEMM_BACKENDS}")
    if device.type != "cuda":
        raise ValueError("packed QAT GEMM needs a CUDA device; there is no CPU backend")

    major = torch.cuda.get_device_capability(device)[0]
    if choice == "auto":
        if major >= 10:
            return "native"
        if fp8_hopper_supported(device):
            return "fp8"
        raise ValueError(
            f"this card (sm_{major}) has no packed GEMM kernel: block-scaled MMA needs "
            "SM100/SM120 and FP8 needs SM89+. Quantized weights cannot run here."
        )
    if choice == "native" and major < 10:
        if fp8_hopper_supported(device):
            return "fp8"
        raise ValueError(
            f"sparkstreamer_qat_gemm='native' needs block-scaled MMA (SM100/SM120); this card is "
            f"sm_{major} and has no packed kernel. Quantized weights cannot run here."
        )
    if choice == "fp8" and not fp8_hopper_supported(device):
        raise ValueError(f"sparkstreamer_qat_gemm='fp8' needs an FP8 tensor core (sm_89+); this card is sm_{major}.")
    return choice


def _announce_backend(name: str) -> None:
    if name in _ANNOUNCED:
        return
    _ANNOUNCED.add(name)
    detail = {
        "native": "block-scaled MXFP8/NVFP4 tensor-core GEMM on the packed codes (no BF16 weight copy)",
        "fp8": "codes decoded to e4m3, then the SM90 FP8 tensor-core GEMM; the block scale becomes "
        "one per-tensor scale, so re-measure accuracy on this card rather than reusing SM120",
        "emulate": "packed codes decoded to BF16 inside the GEMM (no BF16 weight copy); a test path, "
        "not faster than BF16",
    }[name.rsplit(":", 1)[-1]]
    logger.warning("%s active: %s.", name, detail)


def _f32(v: float, like: torch.Tensor) -> torch.Tensor:
    return torch.tensor(v, dtype=torch.float32, device=like.device)


def decode_mxfp8(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lead = codes.shape[:-1]
    blocks = codes.reshape(*lead, -1, MX_BLOCK).view(torch.float8_e4m3fn).to(torch.float32)
    scale = torch.exp2((scales.to(torch.int32) - 127).to(torch.float32))
    return (blocks * scale.unsqueeze(-1)).reshape(codes.shape)


def decode_nvfp4(codes: torch.Tensor, block_scales: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    lead = codes.shape[:-1]
    low = (codes & 0xF).to(torch.long)
    high = ((codes >> 4) & 0xF).to(torch.long)
    nib = torch.empty(*codes.shape[:-1], codes.shape[-1] * 2, dtype=torch.long, device=codes.device)
    nib[..., 0::2] = low
    nib[..., 1::2] = high
    g = _E2M1_VALUES.to(codes.device)
    val = g[nib & 0x7]
    val = torch.where((nib & 0x8) != 0, -val, val)
    blocks = val.reshape(*lead, -1, NVFP4_BLOCK)
    rel = block_scales.view(torch.float8_e4m3fn).to(torch.float32)
    return (blocks * (rel * global_scale).unsqueeze(-1)).reshape(*lead, codes.shape[-1] * 2)


def quantize_activation_mxfp8(x: torch.Tensor) -> torch.Tensor:
    xf = torch.nan_to_num(x.to(torch.float32), nan=0.0, posinf=E4M3_MAX, neginf=-E4M3_MAX)
    lead = xf.shape[:-1]
    blocks = xf.reshape(*lead, -1, MX_BLOCK)
    amax = blocks.abs().amax(dim=-1)
    mant, exp = torch.frexp(amax / _f32(E4M3_MAX, amax))
    e = torch.where(mant == 0.5, exp - 1, exp).clamp(-127, 127)
    byte = (e + 127).to(torch.uint8)
    byte = torch.where(amax == 0, torch.full_like(byte, 127), byte)
    scale = torch.exp2((byte.to(torch.int32) - 127).to(torch.float32))
    q = (blocks / scale.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX)
    q = q.to(torch.float8_e4m3fn).to(torch.float32)
    return (q * scale.unsqueeze(-1)).reshape(x.shape)


def quantize_activation_nvfp4(x: torch.Tensor, row_amax: torch.Tensor | None = None) -> torch.Tensor:
    xf = torch.nan_to_num(x.to(torch.float32), nan=0.0, posinf=E2M1_MAX, neginf=-E2M1_MAX)
    lead = xf.shape[:-1]
    blocks = xf.reshape(*lead, -1, NVFP4_BLOCK)

    amax = xf.abs().amax(dim=-1, keepdim=True) if row_amax is None else row_amax
    s_g = amax / _f32(OUTER_DENOM, amax)
    safe_g = torch.where(s_g == 0, torch.ones_like(s_g), s_g)

    bmax = blocks.abs().amax(dim=-1)
    rel = (bmax / _f32(E2M1_MAX, bmax) / safe_g).clamp(max=E4M3_MAX)
    rel_q = rel.to(torch.float8_e4m3fn).to(torch.float32)
    sb = rel_q * s_g
    safe_b = torch.where(sb == 0, torch.ones_like(sb), sb)

    q = (blocks / safe_b.unsqueeze(-1)).clamp(-E2M1_MAX, E2M1_MAX)
    q = _e2m1_rne(q)
    q = torch.where((sb == 0).unsqueeze(-1), torch.zeros_like(q), q)
    return (q * sb.unsqueeze(-1)).reshape(x.shape)


def _e2m1_rne(v: torch.Tensor) -> torch.Tensor:
    g = _E2M1_VALUES.to(v.device)
    a = v.abs().clamp(max=E2M1_MAX)
    idx = torch.searchsorted(g, a.contiguous(), right=False)
    hi = idx.clamp(1, len(_E2M1_GRID) - 1)
    lo = (idx - 1).clamp(0, len(_E2M1_GRID) - 2)
    d_lo, d_hi = (a - g[lo]).abs(), (g[hi] - a).abs()
    take_lo = (d_lo < d_hi) | ((d_lo == d_hi) & (lo % 2 == 0))
    mag = g[torch.where(take_lo, lo, hi)]
    return torch.where(v < 0, -mag, mag)


class _QATPackedLinearMethod(LinearMethodBase):
    codes_per_element: int = 1
    block: int = MX_BLOCK

    def create_weights(
        self,
        layer: Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        out_per_partition = sum(output_partition_sizes)
        k = input_size_per_partition
        if k % self.block:
            raise ValueError(f"{type(self).__name__}: K={k} is not a multiple of {self.block}")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = k
        layer.output_size_per_partition = out_per_partition
        layer.orig_dtype = params_dtype

        loader = extra_weight_attrs.get("weight_loader")

        rest = {k: v for k, v in extra_weight_attrs.items() if k != "weight_loader"}

        def _add(name: str, shape: tuple[int, ...], dtype: torch.dtype) -> None:
            p = ModelWeightParameter(
                data=torch.empty(shape, dtype=dtype),
                input_dim=1,
                output_dim=0,
                weight_loader=loader,
            )
            set_weight_attrs(p, rest)
            layer.register_parameter(name, p)

        _add("weight_codes", (out_per_partition, k // self.codes_per_element), torch.uint8)
        _add("weight_scales", (out_per_partition, k // self.block), torch.uint8)

    def process_weights_after_loading(self, layer: Module) -> None:
        layer._qat_backend = _select_backend(layer.weight_codes.device)
        if layer._qat_backend == "fp8" and isinstance(self, QATNVFP4LinearMethod):
            raise ValueError(
                "NVFP4 codes cannot run on the SM90 FP8 path: re-export the checkpoint "
                "with MXFP8 weights (the deployed format)."
            )
        _announce_backend(f"{type(self).__name__}:{layer._qat_backend}")
        if layer._qat_backend == "fp8" and isinstance(self, QATMXFP8LinearMethod):
            layer._qat_weight_cache = prepare_fp8_weight(layer.weight_codes, layer.weight_scales)
        return None

    def apply(self, layer: Module, x: torch.Tensor, bias: torch.Tensor | None = None):
        backend = getattr(layer, "_qat_backend", None) or _select_backend(x.device)
        out = self._kernel_apply(layer, x.reshape(-1, x.shape[-1]), backend=backend)
        out = out.reshape(*x.shape[:-1], out.shape[-1])
        return out if bias is None else out + bias.to(out.dtype)

    def _kernel_apply(self, layer: Module, x: torch.Tensor, backend: str) -> torch.Tensor:
        raise NotImplementedError


class QATMXFP8LinearMethod(_QATPackedLinearMethod):
    codes_per_element = 1
    block = MX_BLOCK

    def _kernel_apply(self, layer: Module, x: torch.Tensor, backend: str) -> torch.Tensor:
        if backend == "fp8":
            cache = getattr(layer, "_qat_weight_cache", None)
            if cache is None:
                cache = prepare_fp8_weight(layer.weight_codes, layer.weight_scales)
                layer._qat_weight_cache = cache
            return fp8_linear_cached(x, cache, out_dtype=x.dtype)
        codes, scales = quantize_mxfp8(x)
        return mxfp8_gemm(
            codes,
            scales,
            layer.weight_codes,
            layer.weight_scales,
            out_dtype=x.dtype,
            native=backend == "native",
        )


class QATNVFP4LinearMethod(_QATPackedLinearMethod):
    codes_per_element = 2
    block = NVFP4_BLOCK

    def create_weights(
        self,
        layer: Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        gs = torch.nn.Parameter(torch.empty(1, dtype=torch.float32), requires_grad=False)
        set_weight_attrs(gs, {"weight_loader": extra_weight_attrs.get("weight_loader")})
        layer.register_parameter("weight_global_scale", gs)

    def _kernel_apply(self, layer: Module, x: torch.Tensor, backend: str) -> torch.Tensor:
        if backend == "fp8":
            raise ValueError(
                "NVFP4 codes cannot run on the SM90 FP8 path: re-export the checkpoint "
                "with MXFP8 weights (the deployed format)."
            )
        row_amax = None
        if getattr(layer, "input_is_parallel", False) and layer.tp_size > 1:
            from vllm.distributed import get_tp_group

            row_amax = row_absmax(x)
            torch.distributed.all_reduce(
                row_amax,
                op=torch.distributed.ReduceOp.MAX,
                group=get_tp_group().device_group,
            )
        codes, scales, gs = quantize_nvfp4(x, row_amax)
        return nvfp4_gemm(
            codes,
            scales,
            gs,
            layer.weight_codes,
            layer.weight_scales,
            layer.weight_global_scale,
            out_dtype=x.dtype,
            native=backend == "native",
        )


class QATNoOpLinearMethod(UnquantizedLinearMethod):
    pass


_ATTN_SUFFIXES = (
    "attn.qkv_proj",
    "attn.out_proj",
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
)
_FFN_SUFFIXES = ("mlp.fc1", "mlp.fc2", "ff.net.0.proj", "ff.net.2")

_MAIN_BLOCK_PREFIXES = re.compile(r"(?:^|\.)(?:transformer_)?blocks\.(?:[0-9]|[1-4][0-9])\.")

_FORMAT_METHODS = {
    "mxfp8": QATMXFP8LinearMethod,
    "nvfp4": QATNVFP4LinearMethod,
    "bf16": UnquantizedLinearMethod,
}


class QATMixedConfig(QuantizationConfig):
    def __init__(
        self,
        ignored_layers: list[str] | None = None,
        layer_formats: dict[str, str] | None = None,
        gemm_backend: str | None = None,
    ) -> None:
        super().__init__()
        self.ignored_layers = list(ignored_layers or [])
        self.layer_formats = dict(layer_formats or {})
        bad = {k: v for k, v in self.layer_formats.items() if v not in _FORMAT_METHODS}
        if bad:
            raise ValueError(f"unknown layer format(s) {bad}; expected {sorted(_FORMAT_METHODS)}")
        if gemm_backend is not None:
            set_qat_gemm_backend(gemm_backend)

    @classmethod
    def get_name(cls) -> str:
        return "sparkstreamer_qat"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[Any]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> QATMixedConfig:
        return cls(**config)

    def _format_for(self, prefix: str) -> str | None:
        if any(prefix.endswith(s) for s in self.ignored_layers):
            return None
        if "refiner" in prefix or not _MAIN_BLOCK_PREFIXES.search(prefix):
            return None
        for suffix, fmt in self.layer_formats.items():
            if prefix.endswith(suffix):
                return fmt
        if any(prefix.endswith(s) for s in _ATTN_SUFFIXES):
            return "mxfp8"
        if any(prefix.endswith(s) for s in _FFN_SUFFIXES):
            return "mxfp8"
        return None

    def quantizes_prefix(self, prefix: str) -> bool:
        fmt = self._format_for(prefix)
        return fmt is not None and fmt != "bf16"

    def get_quant_method(self, layer: Module, prefix: str) -> QuantizeMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        fmt = self._format_for(prefix)
        return UnquantizedLinearMethod() if fmt is None else _FORMAT_METHODS[fmt]()


class QATNoOpConfig(QuantizationConfig):
    def __init__(self, ignored_layers: list[str] | None = None) -> None:
        super().__init__()
        self.ignored_layers = list(ignored_layers or [])

    @classmethod
    def get_name(cls) -> str:
        return "sparkstreamer_qat_noop"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[Any]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> QATNoOpConfig:
        return cls(**config)

    def get_quant_method(self, layer: Module, prefix: str) -> QuantizeMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        if prefix in self.ignored_layers:
            return UnquantizedLinearMethod()
        return QATNoOpLinearMethod()


def _register(layer: nn.Module, name: str, value: torch.Tensor) -> None:
    parameter = nn.Parameter(value, requires_grad=False)
    if getattr(layer, name, None) is not None:
        delattr(layer, name)
    layer.register_parameter(name, parameter)


def quantize_projection(
    layer: nn.Module,
    fmt: str,
    *,
    keep_bf16: bool = True,
    weight_amax: torch.Tensor | float | None = None,
) -> None:
    weight = getattr(layer, "weight", None)
    if not isinstance(weight, torch.Tensor):
        raise ValueError(f"{type(layer).__name__} has no weight to quantize")
    if weight.dtype != torch.bfloat16:
        raise ValueError(f"QAT packing expects a BF16 merged weight, got {weight.dtype}")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    source = weight.detach()

    if fmt == "mxfp8":
        if in_features % 32:
            raise ValueError(f"MXFP8 packing needs K % 32 == 0, got K={in_features}")
        codes, scales = quantize_mxfp8(source)
        method = QATMXFP8LinearMethod()
    elif fmt == "nvfp4":
        if in_features % 16:
            raise ValueError(f"NVFP4 packing needs K % 16 == 0, got K={in_features}")
        if weight_amax is None:
            amax_value = source.float().abs().amax()
        else:
            amax_value = torch.as_tensor(weight_amax, dtype=torch.float32, device=source.device).reshape(())
        amax = amax_value.expand(out_features).contiguous()
        codes, scales, global_scale = quantize_nvfp4(source, amax)
        method = QATNVFP4LinearMethod()
        _register(layer, "weight_global_scale", global_scale[:1].float())
    else:
        raise ValueError(f"unknown quantization format {fmt!r}; expected mxfp8 or nvfp4")

    _register(layer, "weight_codes", codes)
    _register(layer, "weight_scales", scales)

    layer.logical_widths = [out_features]
    layer.input_size_per_partition = in_features
    layer.output_size_per_partition = out_features
    layer.orig_dtype = torch.bfloat16
    layer.quant_method = method
    method.process_weights_after_loading(layer)

    layer._packed_weight_shape = (out_features, in_features)
    if not keep_bf16:
        layer.weight = nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)


_QUANTIZATION_REGISTERED: bool = False


def register_sparkstreamer_quantization() -> None:
    """Register SparkStreamer packed QAT configs via the public factory hook."""
    global _QUANTIZATION_REGISTERED
    if _QUANTIZATION_REGISTERED:
        return
    from vllm_omni.quantization.factory import register_quantization_override

    register_quantization_override("sparkstreamer_qat", lambda **kw: QATMixedConfig(**kw))
    register_quantization_override("sparkstreamer_qat_noop", lambda **kw: QATNoOpConfig(**kw))
    _QUANTIZATION_REGISTERED = True

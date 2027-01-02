# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# ruff: noqa: N803

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import regex as re
import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.model_executor.utils import set_weight_attrs
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from torch.nn import Module

logger = init_logger(__name__)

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


def _is_nvidia_cuda(device: torch.device | None = None) -> bool:
    if getattr(torch.version, "hip", None) is not None:
        return False
    if device is not None:
        return device.type == "cuda"
    return torch.cuda.is_available()


def native_supported(device: torch.device | None = None) -> bool:
    if not _is_nvidia_cuda(device):
        return False
    return torch.cuda.get_device_capability(device)[0] >= 10


def fp8_hopper_supported(device: torch.device | None = None) -> bool:
    if not _is_nvidia_cuda(device):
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
    if _is_nvidia_cuda(x.device) and torch.cuda.get_device_capability(x.device) >= (8, 9):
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


_FP8_MM_MODES: dict[tuple[str, int | None, tuple[int, int] | None], str] = {}

_UNSUPPORTED_SCALED_MM_MARKERS = (
    "not implemented",
    "unsupported",
    "not supported",
    "rowwise",
    "row-wise",
    "scale_a",
    "scale_b",
    "scaling",
    "invalid scaling",
    "must be a scalar",
    "must be 1d",
    "only support",
    "cublaslt",
)


def _fp8_mode_key(device: torch.device) -> tuple[str, int | None, tuple[int, int] | None]:
    cap = torch.cuda.get_device_capability(device) if _is_nvidia_cuda(device) else None
    return (device.type, device.index, cap)


def _is_unsupported_scaled_mm_error(exc: BaseException) -> bool:
    if isinstance(exc, (torch.OutOfMemoryError, torch.cuda.OutOfMemoryError)):
        return False
    if isinstance(exc, NotImplementedError):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    msg = str(exc).lower()
    if any(fatal in msg for fatal in ("out of memory", "cuda error", "illegal memory", "device-side assert", "nccl")):
        return False
    return any(marker in msg for marker in _UNSUPPORTED_SCALED_MM_MARKERS)


def prepare_fp8_weight(layer: Module, *, rowwise: bool) -> tuple[torch.Tensor, torch.Tensor]:
    cache = getattr(layer, "_qat_weight_cache", None)
    if cache is not None and cache[0] == rowwise and cache[1].device == layer.weight_codes.device:
        return cache[1], cache[2]
    values = decode_mxfp8(layer.weight_codes, layer.weight_scales)
    peak = values.abs().amax(dim=-1, keepdim=True) if rowwise else values.abs().amax()
    scale = peak.clamp(min=1e-12) / 448.0
    weight = (values / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous().t()
    if rowwise:
        scale = scale.reshape(1, -1).contiguous()
    layer._qat_weight_cache = (rowwise, weight, scale)
    return weight, scale


def fp8_linear_cached(x: torch.Tensor, layer: Module, *, out_dtype: torch.dtype) -> torch.Tensor:
    key = _fp8_mode_key(x.device)
    mode = _FP8_MM_MODES.get(key)
    if mode in (None, "rowwise"):
        w_row_t, w_row_scale = prepare_fp8_weight(layer, rowwise=True)
        a_fp8, a_scale = quantize_fp8_per_token(x)
        try:
            out = torch._scaled_mm(a_fp8, w_row_t, scale_a=a_scale, scale_b=w_row_scale, out_dtype=out_dtype)
            _FP8_MM_MODES[key] = "rowwise"
            return out
        except Exception as exc:
            if mode == "rowwise" or not _is_unsupported_scaled_mm_error(exc):
                raise
            layer.__dict__.pop("_qat_weight_cache", None)
            del w_row_t, w_row_scale

    w_t_t, w_t_scale = prepare_fp8_weight(layer, rowwise=False)
    xf = torch.nan_to_num(x.float(), nan=0.0, posinf=448.0, neginf=-448.0)
    a_scale = (xf.abs().amax().clamp(min=1e-12) / 448.0).to(torch.float32)
    a_fp8 = (xf / a_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    if mode in (None, "tensor"):
        try:
            out = torch._scaled_mm(a_fp8, w_t_t, scale_a=a_scale, scale_b=w_t_scale, out_dtype=out_dtype)
            _FP8_MM_MODES[key] = "tensor"
            return out
        except Exception as exc:
            if mode == "tensor" or not _is_unsupported_scaled_mm_error(exc):
                raise
            _FP8_MM_MODES[key] = "flashinfer"
    elif mode != "flashinfer":
        raise RuntimeError(f"unsupported cached FP8 mode {mode!r} for {key}")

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


MX_BLOCK = 32
NVFP4_BLOCK = 16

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
    if not _is_nvidia_cuda(device):
        raise ValueError("packed QAT GEMM needs an NVIDIA CUDA device; there is no CPU or ROCm backend")

    capability = torch.cuda.get_device_capability(device)
    major = capability[0]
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
        raise ValueError(f"sparkstreamer_qat_gemm='native' requires SM100 or newer, got sm_{major}")
    if choice == "fp8" and capability < (8, 9):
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


def decode_mxfp8(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lead = codes.shape[:-1]
    blocks = codes.reshape(*lead, -1, MX_BLOCK).view(torch.float8_e4m3fn).to(torch.float32)
    scale = torch.exp2((scales.to(torch.int32) - 127).to(torch.float32))
    return (blocks * scale.unsqueeze(-1)).reshape(codes.shape)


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
        layer._packed_weight_shape = (out_per_partition, k)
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

    def __init__(self, gemm_backend: str | None = None) -> None:
        super().__init__()
        self.gemm_backend = gemm_backend

    def process_weights_after_loading(self, layer: Module) -> None:
        layer._qat_backend = _select_backend(layer.weight_codes.device, gemm_backend=self.gemm_backend)
        if layer._qat_backend == "fp8" and isinstance(self, QATNVFP4LinearMethod):
            raise ValueError(
                "NVFP4 codes cannot run on the SM90 FP8 path: re-export the checkpoint "
                "with MXFP8 weights (the deployed format)."
            )
        _announce_backend(f"{type(self).__name__}:{layer._qat_backend}")
        layer.__dict__.pop("_qat_weight_cache", None)

    def apply(self, layer: Module, x: torch.Tensor, bias: torch.Tensor | None = None):
        backend = getattr(layer, "_qat_backend", None) or _select_backend(x.device, gemm_backend=self.gemm_backend)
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
            return fp8_linear_cached(x, layer, out_dtype=x.dtype)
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
        self.gemm_backend = gemm_backend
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
        if fmt is None:
            return UnquantizedLinearMethod()
        method_cls = _FORMAT_METHODS[fmt]
        if issubclass(method_cls, _QATPackedLinearMethod):
            return method_cls(gemm_backend=self.gemm_backend)
        return method_cls()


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

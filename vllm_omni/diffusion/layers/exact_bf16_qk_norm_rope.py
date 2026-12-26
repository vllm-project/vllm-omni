# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""QK RMSNorm/RoPE matching ATen's CUDA head128 reduction and BF16 roundings."""

import torch
from vllm.logger import init_logger
from vllm.triton_utils import HAS_TRITON, tl, tldevice, triton

from vllm_omni.diffusion.layers.exact_bf16_pointwise import (
    _device_index,
    _eager_complex64_rope,
    _is_cuda_graph_capturing,
    resolve_exact_rope_mode,
)

logger = init_logger(__name__)

_QK_ROTARY_MODE_CACHE: dict[int, tuple[bool, bool] | None] = {}

if HAS_TRITON:

    @triton.jit
    def _fold_halves(values, rows: tl.constexpr, width: tl.constexpr):
        # Match ATen Reduce.cuh descending warp shuffle order (16 -> 8 -> 4 -> 2 -> 1).
        lo, hi = tl.split(tl.permute(tl.reshape(values, (rows, 2, width)), (0, 2, 1)))
        return lo + hi

    @triton.jit
    def _full(
        q_ptr,
        k_ptr,
        qweight_ptr,
        kweight_ptr,
        freq_ptr,
        oq_ptr,
        ok_ptr,
        row_count,
        sequence,
        heads,
        q_stride0,
        q_stride1,
        q_stride2,
        k_stride0,
        k_stride1,
        k_stride2,
        freq_stride0,
        freq_stride1,
        eps: tl.constexpr,
        fuse_real_cos: tl.constexpr,
        fuse_real_sin: tl.constexpr,
        rows_per_block: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * rows_per_block + tl.arange(0, rows_per_block).to(tl.int64)
        lane = tl.arange(0, 32).to(tl.int64)
        head = row % heads
        token = (row // heads) % sequence
        batch = row // (sequence * heads)
        plane = tl.program_id(1)
        if plane == 0:
            base = batch * q_stride0 + token * q_stride1 + head * q_stride2
            input_ptr = q_ptr
            weight_ptr = qweight_ptr
            output_ptr = oq_ptr
        else:
            base = batch * k_stride0 + token * k_stride1 + head * k_stride2
            input_ptr = k_ptr
            weight_ptr = kweight_ptr
            output_ptr = ok_ptr
        i = base[:, None] + lane[None, :] * 4
        mask = row[:, None] < row_count
        a = tl.load(input_ptr + i, mask, 0).to(tl.float32)
        b = tl.load(input_ptr + i + 1, mask, 0).to(tl.float32)
        c = tl.load(input_ptr + i + 2, mask, 0).to(tl.float32)
        d = tl.load(input_ptr + i + 3, mask, 0).to(tl.float32)
        # ATen Reduce.cuh vectorizes four adjacent values per lane, combines
        # them sequentially, then reduces lanes in descending warp offsets.
        # Use explicit _fold_halves instead of tl.sum so the reduction tree
        # order stays deterministic across Triton versions and architectures.
        total = ((a * a + b * b) + c * c) + d * d
        total = _fold_halves(total, rows_per_block, 16)
        total = _fold_halves(total, rows_per_block, 8)
        total = _fold_halves(total, rows_per_block, 4)
        total = _fold_halves(total, rows_per_block, 2)
        total = _fold_halves(total, rows_per_block, 1)
        variance = tl.reshape(total, (rows_per_block,)) / 128
        rrms = tldevice.rsqrt(variance + eps)[:, None]
        wa = tl.load(weight_ptr + lane * 4).to(tl.float32)
        wb = tl.load(weight_ptr + lane * 4 + 1).to(tl.float32)
        wc = tl.load(weight_ptr + lane * 4 + 2).to(tl.float32)
        wd = tl.load(weight_ptr + lane * 4 + 3).to(tl.float32)
        # Eager RMSNorm materializes BF16 after normalization and again after
        # multiplying by the BF16 weight. Each BF16 cast reproduces that rounding;
        # widening back to FP32 preserves the rounded value for the next opmath
        # operation (weight multiplication, then complex-FP32 RoPE).
        a = ((a * rrms).to(tl.bfloat16).to(tl.float32) * wa[None, :]).to(tl.bfloat16).to(tl.float32)
        b = ((b * rrms).to(tl.bfloat16).to(tl.float32) * wb[None, :]).to(tl.bfloat16).to(tl.float32)
        c = ((c * rrms).to(tl.bfloat16).to(tl.float32) * wc[None, :]).to(tl.bfloat16).to(tl.float32)
        d = ((d * rrms).to(tl.bfloat16).to(tl.float32) * wd[None, :]).to(tl.bfloat16).to(tl.float32)
        fi = token[:, None] * freq_stride0 + lane[None, :] * 2 * freq_stride1
        ca = tl.load(freq_ptr + fi, mask, 0)
        sa = tl.load(freq_ptr + fi + 1, mask, 0)
        cb = tl.load(freq_ptr + fi + freq_stride1, mask, 0)
        sb = tl.load(freq_ptr + fi + freq_stride1 + 1, mask, 0)
        out = row[:, None] * 128 + lane[None, :] * 4
        if fuse_real_cos:
            tl.store(output_ptr + out, tl.fma(a, ca, -b * sa).to(tl.bfloat16), mask)
            tl.store(output_ptr + out + 2, tl.fma(c, cb, -d * sb).to(tl.bfloat16), mask)
        else:
            tl.store(output_ptr + out, tl.fma(-b, sa, a * ca).to(tl.bfloat16), mask)
            tl.store(output_ptr + out + 2, tl.fma(-d, sb, c * cb).to(tl.bfloat16), mask)
        if fuse_real_sin:
            tl.store(output_ptr + out + 1, tl.fma(a, sa, b * ca).to(tl.bfloat16), mask)
            tl.store(output_ptr + out + 3, tl.fma(c, sb, d * cb).to(tl.bfloat16), mask)
        else:
            tl.store(output_ptr + out + 1, tl.fma(b, ca, a * sa).to(tl.bfloat16), mask)
            tl.store(output_ptr + out + 3, tl.fma(d, cb, c * sb).to(tl.bfloat16), mask)


def _eager_qk_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    freqs: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _one(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        normed = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w
        return _eager_complex64_rope(normed, freqs)

    return _one(q, wq), _one(k, wk)


def _probe_exact_qk_rotary_mode(device: torch.device, mode: tuple[bool, bool]) -> tuple[bool, bool] | None:
    """Verify that the fused RMSNorm + RoPE kernel matches ATen bit-for-bit on ``device``."""
    fuse_real_cos, fuse_real_sin = mode
    with torch.no_grad(), torch.get_device_module(device).device(device):
        gen = torch.Generator(device=device).manual_seed(0)
        packed = torch.randn(1, 64, 3, 8, 128, generator=gen, device=device, dtype=torch.bfloat16)
        exponents = torch.randint(-8, 8, packed.shape, generator=gen, device=device).float()
        packed.mul_(torch.exp2(exponents).to(torch.bfloat16))
        q_packed, k_packed = packed[:, :, 0], packed[:, :, 1]
        q_cont = q_packed.contiguous()
        k_cont = k_packed.contiguous()
        wq = torch.randn(128, generator=gen, device=device, dtype=torch.bfloat16)
        wk = torch.randn(128, generator=gen, device=device, dtype=torch.bfloat16)
        angles = torch.randn(64, 64, generator=gen, device=device, dtype=torch.float32)
        freqs = torch.complex(angles.cos(), angles.sin())
        ff = torch.view_as_real(freqs)
        oq = torch.empty(q_packed.shape, device=device, dtype=q_packed.dtype)
        ok = torch.empty_like(oq)
        rows = q_packed.numel() // 128

        for q, k in ((q_packed, k_packed), (q_cont, k_cont)):
            ref_q, ref_k = _eager_qk_rotary(q, k, wq, wk, freqs, 1e-6)
            _full[(triton.cdiv(rows, 4), 2)](
                q,
                k,
                wq,
                wk,
                ff,
                oq,
                ok,
                rows,
                q.shape[1],
                q.shape[2],
                *q.stride()[:3],
                *k.stride()[:3],
                *ff.stride()[:2],
                1e-6,
                fuse_real_cos=fuse_real_cos,
                fuse_real_sin=fuse_real_sin,
                rows_per_block=4,
                enable_fp_fusion=False,
            )
            if not (
                torch.equal(oq.view(torch.int16), ref_q.view(torch.int16))
                and torch.equal(ok.view(torch.int16), ref_k.view(torch.int16))
            ):
                return None
        return mode


def _resolve_exact_qk_rotary_mode(device: torch.device) -> tuple[bool, bool] | None:
    """Return the cached bit-exact FMA mode for ``qk_rotary`` on ``device``, or ``None``."""
    mode = resolve_exact_rope_mode(device)
    if mode is None:
        return None
    dev_idx = _device_index(device)
    if dev_idx in _QK_ROTARY_MODE_CACHE:
        return _QK_ROTARY_MODE_CACHE[dev_idx]
    if torch.compiler.is_compiling() or _is_cuda_graph_capturing(device):
        return None
    try:
        verified = _probe_exact_qk_rotary_mode(device, mode)
    except Exception as exc:
        logger.warning_once(
            "Exact BF16 QK-RoPE probe failed on %s (%s: %s); falling back to ATen.",
            str(device),
            type(exc).__name__,
            str(exc),
        )
        return None
    _QK_ROTARY_MODE_CACHE[dev_idx] = verified
    return verified


def qk_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    f: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if (
        not HAS_TRITON
        or torch.version.hip is not None
        or q.device.type != "cuda"
        or q.dtype != torch.bfloat16
        or q.ndim != 4
        or q.shape != k.shape
        or q.shape[-1] != 128
        or q.stride(-1) != 1
        or k.stride(-1) != 1
        or k.device != q.device
        or k.dtype != q.dtype
        or wq.dtype != q.dtype
        or wk.dtype != q.dtype
        or wq.shape != (128,)
        or wk.shape != (128,)
        or not wq.is_contiguous()
        or not wk.is_contiguous()
        or wq.device != q.device
        or wk.device != q.device
        or f.dtype != torch.complex64
        or f.device != q.device
        or f.shape != (q.shape[1], 64)
        or q.numel() == 0
        or torch.compiler.is_compiling()
        or torch.is_grad_enabled()
    ):
        return None
    mode = _resolve_exact_qk_rotary_mode(q.device)
    if mode is None:
        return None
    fuse_real_cos, fuse_real_sin = mode

    oq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    ok = torch.empty_like(oq)
    ff = torch.view_as_real(f)
    rows = q.numel() // 128
    with torch.get_device_module(q.device).device(q.device):
        _full[(triton.cdiv(rows, 4), 2)](
            q,
            k,
            wq,
            wk,
            ff,
            oq,
            ok,
            rows,
            q.shape[1],
            q.shape[2],
            *q.stride()[:3],
            *k.stride()[:3],
            *ff.stride()[:2],
            eps,
            fuse_real_cos=fuse_real_cos,
            fuse_real_sin=fuse_real_sin,
            rows_per_block=4,
            enable_fp_fusion=False,
        )
    return oq, ok

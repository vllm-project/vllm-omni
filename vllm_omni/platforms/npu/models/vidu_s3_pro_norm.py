# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pro RMS normalization with checkpoint BF16 modulation boundaries."""

import torch
from triton.language.extra.cann.extension.vec_ops import insert_slice
from vllm.triton_utils import tl, triton
from .vidu_s3_w4a8 import _VECTOR_GRID


@triton.jit(do_not_specialize=["rows"])
def _rms_modulate(
    x, gain, residual, out, rows,
    width: tl.constexpr, tile_rows: tl.constexpr, add_residual: tl.constexpr, packed_width: tl.constexpr = 0,
):
    col = tl.arange(0, width)
    g = tl.load(gain + col).to(tl.float32)
    for tile in range(tl.program_id(0), tl.cdiv(rows, tile_rows), tl.num_programs(0)):
        row = tile * tile_rows + tl.arange(0, tile_rows)
        offsets = row[:, None] * width + col[None, :]
        valid = row < rows
        if packed_width:
            ix = row[:, None] * packed_width + tl.arange(0, packed_width)[None, :]
            stride = rows * packed_width
            joined = tl.full((tile_rows,width), 0, tl.bfloat16)
            for j in tl.static_range(4):
                part = tl.load(x + j*stride + ix, valid[:, None], 0)
                joined = insert_slice(joined, part, [0,j*packed_width], [tile_rows,packed_width], [1,1])
            v = joined.to(tl.float32)
        else:
            v = tl.load(x + offsets, valid[:, None], 0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(v * v, 1) * (1. / width) + 1e-6)
        # The eager path rounds the normalization and modulation separately.
        normalized = (v * inv[:, None]).to(tl.bfloat16).to(tl.float32)
        y = (normalized * g[None, :]).to(tl.bfloat16)
        if add_residual:
            r = tl.load(residual + offsets, valid[:, None], 0).to(tl.float32)
            y = (r + y.to(tl.float32)).to(tl.bfloat16)
        tl.store(out + offsets, y, valid[:, None])


def rms_modulate(x: torch.Tensor, gain: torch.Tensor, residual: torch.Tensor | None) -> torch.Tensor:
    out = torch.empty_like(x)
    width = x.shape[-1]
    _rms_modulate[_VECTOR_GRID](
        x, gain, residual if residual is not None else x, out, x.numel() // width,
        width, 16 if width == 128 else 2, residual is not None, enable_fp_fusion=False,
    )
    return out


def rms_from_reduced_columns(planes, gain, residual):
    out = torch.empty_like(residual)
    _rms_modulate[_VECTOR_GRID](planes, gain, residual, out, residual.size(0), 4096, 2, True, 1024,
                                enable_fp_fusion=False)
    return out


@triton.jit
def _split_qkv_norm(src, qg, kg, q, k, v, rows: tl.constexpr, block: tl.constexpr):
    col = tl.arange(0, 128)
    gq = tl.load(qg + col).to(tl.float32)
    gk = tl.load(kg + col).to(tl.float32)
    for tile in range(tl.program_id(0), tl.cdiv(rows, block), tl.num_programs(0)):
        row = tile * block + tl.arange(0, block)
        where = row[:, None] * 384 + col[None, :]
        dest = row[:, None] * 128 + col[None, :]
        valid = row[:, None] < rows
        a = tl.load(src + where, valid, 0).to(tl.float32)
        b = tl.load(src + where + 128, valid, 0).to(tl.float32)
        c = tl.load(src + where + 256, valid, 0)
        qa = tl.rsqrt(tl.sum(a*a, 1) * (1./128) + 1e-6)
        kb = tl.rsqrt(tl.sum(b*b, 1) * (1./128) + 1e-6)
        tl.store(q + dest, (a*qa[:, None]).to(tl.bfloat16).to(tl.float32)*gq[None, :], valid)
        tl.store(k + dest, (b*kb[:, None]).to(tl.bfloat16).to(tl.float32)*gk[None, :], valid)
        tl.store(v + dest, c, valid)


@triton.jit
def _dual_affine(x, residual, first_scale, second_scale, out, mlp_input):
    c = tl.arange(0,4096)
    g = tl.load(first_scale+c)
    h = tl.load(second_scale+c)
    for row in range(tl.program_id(0),4128,tl.num_programs(0)):
        ix = row*4096+c
        a = tl.load(x+ix).to(tl.float32)
        iv = tl.div_rn(1.,tl.sqrt_rn(tl.sum(a*a,0)*(1./4096)+1.e-6))
        delta = ((a*iv)*g).to(tl.bfloat16).to(tl.float32)
        b = (delta+tl.load(residual+ix).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        tl.store(out+ix,b)
        iv = tl.div_rn(1.,tl.sqrt_rn(tl.sum(b*b,0)*(1./4096)+1.e-6))
        tl.store(mlp_input+ix,(b*iv)*h)


def dual_refiner_affine(x, residual, g, h):
    out, mlp_input = torch.empty_like(x), torch.empty_like(x)
    _dual_affine[(48,)](x,residual,g,h,out,mlp_input,enable_fp_fusion=False)
    return out,mlp_input


def split_qkv_norm(src, heads, q_gain, k_gain, *, value_out=None):
    shape = (len(src), heads, 128)
    q, k = (src.new_empty(shape) for _ in range(2))
    v = value_out if value_out is not None else src.new_empty(shape)
    _split_qkv_norm[_VECTOR_GRID](src, q_gain, k_gain, q, k, v, len(src)*heads, 16,
                                  enable_fp_fusion=False)
    return q, k, v

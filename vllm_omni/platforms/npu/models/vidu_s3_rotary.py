# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Video RoPE for Vidu's 128-channel Ascend attention heads."""

import os
import torch
from triton.language.extra.cann.extension.vec_ops import extract_slice, insert_slice
from vllm.triton_utils import tl, triton
from .vidu_s3_w4a8 import _VECTOR_GRID


@triton.jit
def _audio_suffix(q, k, v, cosine, sine, oq, ok, ov, n: tl.constexpr, h: tl.constexpr,
                  vh: tl.constexpr, vt: tl.constexpr, block: tl.constexpr):
    r = tl.program_id(0)*block + tl.arange(0,block)
    d = tl.arange(0,128)
    t, head = r//h, r%h
    src = (head*n+t)[:,None]*128+d[None,:]
    dst = r[:,None]*128+d[None,:]
    mask = t[:,None]<n
    c = tl.load(cosine+t[:,None]*16+(d%16)[None,:],mask,0)
    s = tl.load(sine+t[:,None]*16+(d%16)[None,:],mask,0)
    for plane in tl.static_range(2):
        if plane == 0:
            a = tl.load(q+src,mask,0)
            b = tl.load(q+(head*n+t)[:,None]*128+(d^16)[None,:],mask,0)
        else:
            a = tl.load(k+src,mask,0)
            b = tl.load(k+(head*n+t)[:,None]*128+(d^16)[None,:],mask,0)
        rot = tl.where(d[None,:]<16,a*c-b*s,a*c+b*s)
        y = tl.where(d[None,:]<32,rot,a)
        if plane == 0:
            tl.store(oq+dst,y,mask)
        else:
            tl.store(ok+dst,y,mask)
    tl.store(ov+dst,tl.load(v+(head*vh+t*vt)[:,None]+d[None,:],mask,0),mask)


def write_audio_suffix(q,k,v,phases,outs):
    _,heads,n,width = q.shape
    assert width == 128 and q.is_contiguous() and k.is_contiguous()
    assert phases.widths == (32,) and phases.cos.is_contiguous() and phases.sin.is_contiguous()
    assert all(x.is_contiguous() for x in outs) and v.stride(-1)==1
    _audio_suffix[(triton.cdiv(n*heads,8),)](q,k,v,phases.cos,phases.sin,*outs,n,heads,
                                             v.stride(1),v.stride(2),8,enable_fp_fusion=False)


@triton.jit
def _rotate_band(x, cos, sin, output, identity, token, batch_head,
                 tokens: tl.constexpr, xh: tl.constexpr, xt: tl.constexpr,
                 oh: tl.constexpr, ot: tl.constexpr,
                 cos_stride: tl.constexpr, sin_stride: tl.constexpr,
                 start: tl.constexpr, half: tl.constexpr, padded_half: tl.constexpr):
    d = tl.arange(0, padded_half)
    mask = (token[:, None] < tokens) & (d[None, :] < half)
    source = batch_head * xh + token[:, None] * xt + start + d[None, :]
    target = batch_head * oh + token[:, None] * ot + start + d[None, :]
    phase = start // 2 + d[None, :]
    left = tl.load(x + source, mask, 0).to(tl.float32)
    right = tl.load(x + source + half, mask, 0).to(tl.float32)
    c = tl.load(cos + token[:, None] * cos_stride + phase, mask, 0).to(tl.float32)
    s = tl.load(sin + token[:, None] * sin_stride + phase, mask, 0).to(tl.float32)
    # Match the separate FP32 multiplies and add/subtract before the BF16 cast.
    a, b = left * c - right * s, right * c + left * s
    if identity is not None:
        i = tl.load(identity + start + d, d < half, 0).to(tl.float32)
        j = tl.load(identity + start + half + d, d < half, 0).to(tl.float32)
        a = a.to(tl.bfloat16).to(tl.float32) + i[None, :]
        b = b.to(tl.bfloat16).to(tl.float32) + j[None, :]
    tl.store(output + target, a, mask)
    tl.store(output + target + half, b, mask)


@triton.jit
def _video_rotary(x, cos, sin, output, identity, tokens: tl.constexpr, heads: tl.constexpr,
                  xh: tl.constexpr, xt: tl.constexpr, oh: tl.constexpr, ot: tl.constexpr,
                  cs: tl.constexpr, ss: tl.constexpr,
                  block: tl.constexpr, tiles: tl.constexpr):
    for tile in range(tl.program_id(0), heads * tiles, tl.num_programs(0)):
        head = tile // tiles
        token = (tile % tiles) * block + tl.arange(0, block)
        _rotate_band(x, cos, sin, output, identity, token, head, tokens, xh, xt, oh, ot, cs, ss, 0, 16, 16)
        _rotate_band(x, cos, sin, output, identity, token, head, tokens, xh, xt, oh, ot, cs, ss, 32, 24, 32)
        _rotate_band(x, cos, sin, output, identity, token, head, tokens, xh, xt, oh, ot, cs, ss, 80, 24, 32)


@triton.jit
def _refiner_band(x, c, s, out, rows: tl.constexpr, start: tl.constexpr,
                  half: tl.constexpr, offset: tl.constexpr, width: tl.constexpr):
    lo = extract_slice(x, [0, start+offset], [rows,width], [1, 1])
    hi = extract_slice(x, [0, start+half+offset], [rows,width], [1, 1])
    co = extract_slice(c, [0, start//2+offset], [rows,width], [1, 1])
    si = extract_slice(s, [0, start//2+offset], [rows,width], [1, 1])
    out = insert_slice(out, lo*co-hi*si, [0, start+offset], [rows,width], [1, 1])
    return insert_slice(out, hi*co+lo*si, [0, start+half+offset], [rows,width], [1, 1])


@triton.jit
def _refiner_rows(x, cosine, sine, out, rows: tl.constexpr, block: tl.constexpr):
    for tile in range(tl.program_id(0), rows//block, tl.num_programs(0)):
        row = tile*block + tl.arange(0, block)
        ix = row[:, None]*128 + tl.arange(0, 128)[None, :]
        phase = (row//8)[:, None]*64 + tl.arange(0, 64)[None, :]
        a = tl.load(x+ix)
        c, s = tl.load(cosine+phase), tl.load(sine+phase)
        y = tl.full((block, 128), 0, tl.float32)
        y = _refiner_band(a,c,s,y,block,0,16,0,16)
        y = _refiner_band(a,c,s,y,block,32,24,0,16)
        y = _refiner_band(a,c,s,y,block,32,24,16,8)
        y = _refiner_band(a,c,s,y,block,80,24,0,16)
        y = _refiner_band(a,c,s,y,block,80,24,16,8)
        tl.store(out+ix,y)


@triton.jit
def _scale_refiner_rows(x, inv, weight, out, block: tl.constexpr):
    d = tl.arange(0,128)
    gain = tl.load(weight+d).to(tl.float32)
    for tile in range(tl.program_id(0),16512*8//block,tl.num_programs(0)):
        row = tile*block+tl.arange(0,block)
        ix = row[:,None]*128+d[None,:]
        a = tl.load(x+ix).to(tl.float32)
        tl.store(out+ix,(a*tl.load(inv+row)[:,None])*gain[None,:])


def refiner_scaled_rotary(value, weight, phases, out):
    import torch_npu
    x = value.transpose(1,2)
    _, inv = torch_npu.npu_rms_norm(x, weight.float(), epsilon=1e-6)
    y = torch.empty_like(x,dtype=torch.float32)
    _scale_refiner_rows[_VECTOR_GRID](x,inv,weight,y,32,enable_fp_fusion=False)
    _refiner_rows[_VECTOR_GRID](y,phases.cos,phases.sin,out,16512*8,32,enable_fp_fusion=False)
    return out


def expand_refiner_phases(phases):
    d = torch.arange(128, device=phases.cos.device)
    start = torch.where(d < 32, 0, torch.where(d < 80, 32, 80))
    half = torch.where(d < 32, 16, 24)
    low = d-start < half
    cols = start//2+torch.where(low, d-start, d-start-half)
    return phases.cos.index_select(1, cols), phases.sin.index_select(1, cols)*torch.where(low,-1.,1.)


@triton.jit
def _norm_rotate_register(x, co, si, weight, out, block:tl.constexpr):
    d = tl.arange(0,128)
    start = tl.where(d<32,0,tl.where(d<80,32,80))
    half = tl.where(d<32,16,24)
    partner = tl.where(d-start<half,d+half,d-half)
    gain = tl.load(weight+d).to(tl.float32)
    for tile in range(tl.program_id(0),16512*8//block,tl.num_programs(0)):
        r = tile*block+tl.arange(0,block)
        ix = r[:,None]*128+d[None,:]
        a = tl.load(x+ix).to(tl.float32)
        iv = tl.rsqrt(tl.sum(a*a,1)*(1./128)+1.e-6)
        y = (a*iv[:,None])*gain[None,:]
        z = tl.gather(y,tl.broadcast_to(partner[None,:],(block,128)),1)
        phase = (r//8)[:,None]*128+d[None,:]
        tl.store(out+ix,y*tl.load(co+phase)+z*tl.load(si+phase))


def refiner_register_rotary(value, weight, expanded, out):
    _norm_rotate_register[_VECTOR_GRID](value,*expanded,weight,out,32,enable_fp_fusion=False)
    return out


@triton.jit
def _projected_rotary(src, qg, kg, cos, sin, identity, oq, ok, ov, tm, rows: tl.constexpr,
                      block: tl.constexpr, save_time: tl.constexpr, expanded: tl.constexpr=False):
    col = tl.arange(0,128)
    ident = tl.load(identity+col).to(tl.float32)
    start=tl.where(col<32,0,tl.where(col<80,32,80))
    half=tl.where(col<32,16,24)
    low=(col-start)<half
    partner=tl.where(low,col+half,col-half)
    ci=start//2+tl.where(low,col-start,col-start-half)
    for tile in range(tl.program_id(0), rows//block, tl.num_programs(0)):
        row = tile*block+tl.arange(0,block)
        ix = row[:,None]*384+col[None,:]
        dest = row[:,None]*128+col[None,:]
        if expanded:
            phase = (row//8)[:,None]*128+col[None,:]
        else:
            phase = (row//8)[:,None]*64+ci[None,:]
        c,s = tl.load(cos+phase),tl.load(sin+phase)
        for plane in tl.static_range(2):
            a = tl.load(src+ix+128*plane).to(tl.float32)
            gain = tl.load(qg+col) if plane==0 else tl.load(kg+col)
            inv = tl.rsqrt(tl.sum(a*a,1)*(1./128)+1.e-6)
            a = ((a*inv[:,None]).to(tl.bfloat16).to(tl.float32)*gain[None,:].to(tl.float32)).to(tl.bfloat16).to(tl.float32)
            if plane==1 and save_time:
                segment = extract_slice(a,[0,0],[block,32],[1,1])
                tl.store(tm+row[:,None]*32+tl.arange(0,32)[None,:],segment)
            other=tl.gather(a,tl.broadcast_to(partner[None,:],(block,128)),1)
            if expanded:
                y=a*c+other*s
            else:
                y=tl.where(low[None,:],a*c-other*s,a*c+other*s)
            z = y.to(tl.bfloat16).to(tl.float32)+ident[None,:]
            if plane==0:
                tl.store(oq+dest,z)
            else:
                tl.store(ok+dest,z)
        tl.store(ov+dest,tl.load(src+ix+256))


def projected_rotary(src,qg,kg,phases,identity,save_time,*,expanded=False):
    q,k,v = (src.new_empty((3096,8,128)) for _ in range(3))
    temporal = src.new_empty((3096,8,32)) if save_time else None
    co,si=phases.cos,phases.sin
    if expanded:
        tables=getattr(co,"_vidu_bk_phases",None)
        if tables is None:
            tables=co._vidu_bk_phases=expand_refiner_phases(phases)
        co,si=tables
    _projected_rotary[_VECTOR_GRID](src,qg,kg,co,si,identity,q,k,v,
                                    temporal if save_time else v,3096*8,16,save_time,expanded,enable_fp_fusion=False)
    return q,k,v,temporal


def video_rotary_bf16(
    x: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor, *, sequence_major: bool = False,
    out: torch.Tensor | None = None, identity: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rotate independent 32/48/48 bands into the requested output layout."""
    if (
        x.ndim != 4 or x.shape[0] != 1 or x.shape[-1] != 128
        or x.dtype not in (torch.float32, torch.bfloat16) or x.stride(-1) != 1
    ):
        raise ValueError("Expected a single FP32 or BF16 BNSD batch with 128 channels per head")
    if cosine.stride(-1) != 1 or sine.stride(-1) != 1:
        raise ValueError("Expected contiguous RoPE phase channels")
    _, heads, tokens, _ = x.shape
    if out is not None:
        if out.shape != x.shape or out.device != x.device or out.dtype != torch.bfloat16 or out.stride(-1) != 1:
            raise ValueError("RoPE output must match the input shape and have contiguous channels")
    elif sequence_major:
        out = torch.empty((1, tokens, heads, 128), device=x.device, dtype=torch.bfloat16).transpose(1, 2)
    else:
        out = torch.empty(x.shape, device=x.device, dtype=torch.bfloat16)
    if (os.environ.get("VIDU_PRO_REFINER_ROPE_ROWS") == "1" and identity is None
            and sequence_major and (heads, tokens) == (8, 16512) and x.dtype == torch.float32
            and x.stride()[1:] == out.stride()[1:] == (128, 1024, 1)
            and cosine.stride() == sine.stride() == (64, 1)):
        _refiner_rows[_VECTOR_GRID](x, cosine, sine, out, tokens*heads, 32, enable_fp_fusion=False)
        return out
    _video_rotary[_VECTOR_GRID](
        x, cosine, sine, out, identity, tokens, heads, x.stride(1), x.stride(2), out.stride(1), out.stride(2),
        cosine.stride(0), sine.stride(0), 32, triton.cdiv(tokens, 32), enable_fp_fusion=False,
    )
    return out


@triton.jit(do_not_specialize=["rows","head_stride"])
def _write_history_time(x, cos, sin, identity, out, rows, heads: tl.constexpr, cs: tl.constexpr, ss: tl.constexpr,
                        head_stride, head_major:tl.constexpr):
    d = tl.arange(0, 16)
    i0 = tl.load(identity + d).to(tl.float32)
    i1 = tl.load(identity + 16 + d).to(tl.float32)
    for tile in range(tl.program_id(0), tl.cdiv(rows, 64), tl.num_programs(0)):
        row = tile * 64 + tl.arange(0, 64)
        phase = row // heads
        mask = row[:, None] < rows
        left = tl.load(x + row[:, None] * 32 + d[None, :], mask, 0).to(tl.float32)
        right = tl.load(x + row[:, None] * 32 + 16 + d[None, :], mask, 0).to(tl.float32)
        c = tl.load(cos + phase[:, None] * cs + d[None, :], mask, 0).to(tl.float32)
        s = tl.load(sin + phase[:, None] * ss + d[None, :], mask, 0).to(tl.float32)
        # The reference adds the identity after RoPE has rounded to BF16.
        a = (left * c - right * s).to(tl.bfloat16).to(tl.float32)
        b = (right * c + left * s).to(tl.bfloat16).to(tl.float32)
        base = phase*128+(row%heads)*head_stride if head_major else row*128
        tl.store(out + base[:, None] + d[None, :], a + i0[None, :], mask)
        tl.store(out + base[:, None] + 16 + d[None, :], b + i1[None, :], mask)


@triton.jit
def _write_two_history_segments(x0, x1, cos, sin, identity, out, rows: tl.constexpr,
                                heads: tl.constexpr, cs: tl.constexpr, ss: tl.constexpr):
    # Adjacent segments share the phase and output allocations, but each has
    # its own compact temporal-key allocation. Assign whole tiles to segments.
    d = tl.arange(0, 16)
    i0 = tl.load(identity + d).to(tl.float32)
    i1 = tl.load(identity + 16 + d).to(tl.float32)
    for tile in range(tl.program_id(0), 2 * tl.cdiv(rows, 64), tl.num_programs(0)):
        second = tile >= tl.cdiv(rows, 64)
        row = tile % tl.cdiv(rows, 64) * 64 + tl.arange(0, 64)
        global_row = row + second.to(tl.int32) * rows
        mask = row[:, None] < rows
        src = tl.where(second, x1, x0) + row[:, None] * 32 + d[None, :]
        left = tl.load(src, mask, 0).to(tl.float32)
        right = tl.load(src + 16, mask, 0).to(tl.float32)
        phase = (global_row // heads)[:, None]
        c = tl.load(cos + phase * cs + d[None, :], mask, 0).to(tl.float32)
        s = tl.load(sin + phase * ss + d[None, :], mask, 0).to(tl.float32)
        a = (left * c - right * s).to(tl.bfloat16).to(tl.float32)
        b = (right * c + left * s).to(tl.bfloat16).to(tl.float32)
        dst = out + global_row[:, None] * 128 + d[None, :]
        tl.store(dst, a + i0[None, :], mask)
        tl.store(dst + 16, b + i1[None, :], mask)


def write_two_history_segments(out, first, second, cos, sin, identity):
    tokens, heads, _ = first.shape
    _write_two_history_segments[_VECTOR_GRID](
        first, second, cos, sin, identity, out, tokens * heads, heads,
        cos.stride(0), sin.stride(0), enable_fp_fusion=False,
    )
    if not getattr(write_two_history_segments, "_reported", False):
        print(f"Vidu Pro: paired history rebase {tokens} tokens x {heads} heads", flush=True)
        write_two_history_segments._reported = True


def write_history_time(
    out: torch.Tensor, temporal: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor, identity: torch.Tensor,
) -> None:
    """Replace only the rebased temporal band in assembled 128-channel keys."""
    tokens, heads, _ = temporal.shape
    _write_history_time[_VECTOR_GRID](
        temporal, cosine, sine, identity, out, tokens * heads, heads,
        cosine.stride(0), sine.stride(0), out.stride(1), out.stride(0)==128, enable_fp_fusion=False,
    )

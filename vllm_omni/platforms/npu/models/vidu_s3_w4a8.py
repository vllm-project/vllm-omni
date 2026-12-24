# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend W4A8 activation packing and INT32 output scaling for Vidu Pro."""

import os

import torch
from triton.language.extra.cann.extension.vec_ops import extract_slice
from vllm.triton_utils import tl, triton

_VECTOR_GRID = (48,) if os.environ.get("VIDU_PRO_VECTOR48") == "1" else (40,)


@triton.jit
def _unpack_tp4_payload(src, features, scales, weights, ids, tile: tl.constexpr):
    # Four rank-major payloads, each holding contiguous q, scale, weight, id.
    # Copy in int32 units so that FP32 metadata is never converted or rounded.
    qwords = 774 * 1024
    mwords = 774 * 17
    nq = tl.cdiv(qwords, tile)
    nw = tl.cdiv(774*8,tile)
    nt = nq + 1 + 2*nw
    for i in range(tl.program_id(0), 4*nt, tl.num_programs(0)):
        rank = i // nt
        t = i % nt
        j = t*tile + tl.arange(0,tile)
        base = rank*(qwords+mwords)
        if t < nq:
            tl.store(features+rank*qwords+j, tl.load(src+base+j,j<qwords,0),j<qwords)
        elif t == nq:
            k = tl.arange(0,tile)
            tl.store(scales+rank*774+k,tl.load(src+base+qwords+k,k<774,0),k<774)
        elif t < nq+1+nw:
            k = (t-nq-1)*tile+tl.arange(0,tile)
            tl.store(weights+rank*6192+k,tl.load(src+base+qwords+774+k,k<6192,0),k<6192)
        else:
            k = (t-nq-1-nw)*tile+tl.arange(0,tile)
            tl.store(ids+rank*6192+k,tl.load(src+base+qwords+6966+k,k<6192,0),k<6192)


def unpack_tp4_payload(recv):
    q = recv.new_empty((3096,4096))
    s,w,i = (recv.new_empty(n,dtype=torch.int32) for n in (3096,24768,24768))
    _unpack_tp4_payload[_VECTOR_GRID](recv.view(torch.int32),q.view(torch.int32),s,w,i,4096)
    return q,s.view(torch.float32).view(-1,1),w.view(torch.float32).view(-1,8),i.view(-1,8)


def compact_gate_weights(weights, rank):
    # Keep the 128-channel blocks intact. The final 408 global rows use
    # the same ordering as the first 384.
    groups = []
    for segment in range(3):
        cls = rank * 2 + segment
        cls = cls if cls < 7 else 0
        order = [(cls + j if cls % 2 == 0 else cls - 2 - j) % 8 for j in range(8)]
        groups.append(weights.unflatten(-1, (8,128))[:,:,order,:].flatten(-2))
    return torch.cat(groups).contiguous().transpose(1,2)


@triton.jit
def _compact_gate_input(src, dst, rank:tl.constexpr):
    for tile in range(tl.program_id(0),12*12*8,tl.num_programs(0)):
        batch=tile//96
        rr=(tile//8%12)*32+tl.arange(0,32)
        cc=tl.arange(0,128)
        seg=batch//4
        cls=rank*2+seg
        cls=tl.where(cls<7,cls,0)
        bank=tl.where(cls%2==0,(cls+tile%8)%8,(cls+14-tile%8)%8)
        col=(batch%4)*1024+bank*128+cc
        row=seg*384+rr-rank*6
        v=tl.load(src+row[:,None]*4096+col[None,:],(row[:,None]>=0)&(row[:,None]<774),0)
        tl.store(dst+(batch*384+rr[:,None])*1024+(tile%8)*128+cc[None,:],v.to(tl.float32))


@triton.jit
def _compact_gate_sum(src,dst,rank:tl.constexpr):
    for tile in range(tl.program_id(0),tl.cdiv(774,8),tl.num_programs(0)):
        r=tile*8+tl.arange(0,8)
        c=tl.arange(0,256)
        row=r+rank*6
        ix=((row//384*4*384+row%384)*256)[:,None]+c[None,:]
        span=384*256
        a=tl.load(src+ix); b=tl.load(src+span+ix)
        c2=tl.load(src+2*span+ix); d=tl.load(src+3*span+ix)
        tl.store(dst+r[:,None]*256+c[None,:],(a+c2)+(b+d),r[:,None]<774)


def compact_gate_logits(hidden, weights, rank):
    buf=hidden.new_empty((12,384,1024),dtype=torch.float32)
    _compact_gate_input[_VECTOR_GRID](hidden,buf,rank,enable_fp_fusion=False)
    partial=torch.bmm(buf,weights)
    out=hidden.new_empty((774,256),dtype=torch.float32)
    _compact_gate_sum[_VECTOR_GRID](partial,out,rank,enable_fp_fusion=False)
    return out


def join_tp4_columns(tiles):
    # Explicit BF16 intermediate sums match the two TP4 groups' strict
    # ReduceScatter at this shape. A single FP32 reduction changes outputs.
    return torch.cat([(a+c)+(b+d) for a,b,c,d in
                      (t.view(4,774,1024).unbind(0) for t in tiles)],dim=1)


@triton.jit
def _write_tp4_column(src,out,col:tl.constexpr,rows:tl.constexpr,block:tl.constexpr):
    cols=tl.arange(0,1024)
    for i in range(tl.program_id(0),tl.cdiv(rows,block),tl.num_programs(0)):
        row=i*block+tl.arange(0,block)
        ix=row[:,None]*1024+cols[None,:]
        valid=row[:,None]<rows
        a=tl.load(src+ix,valid,0).to(tl.float32)
        b=tl.load(src+rows*1024+ix,valid,0).to(tl.float32)
        c=tl.load(src+2*rows*1024+ix,valid,0).to(tl.float32)
        d=tl.load(src+3*rows*1024+ix,valid,0).to(tl.float32)
        even=(a+c).to(tl.bfloat16).to(tl.float32)
        odd=(b+d).to(tl.bfloat16).to(tl.float32)
        tl.store(out+row[:,None]*4096+col*1024+cols[None,:],even+odd,valid)


def write_tp4_column(src,out,col):
    _write_tp4_column[_VECTOR_GRID](src,out,col,774,2,enable_fp_fusion=False)


@triton.jit(do_not_specialize=["rows"])
def _invert_routes(indices, reverse, token, expert, rows, topk: tl.constexpr, block: tl.constexpr):
    for tile in range(tl.program_id(0), tl.cdiv(rows, block), tl.num_programs(0)):
        slot = tile * block + tl.arange(0, block)
        mask = slot < rows
        target = tl.load(reverse + slot, mask, 0)
        expert_id = tl.load(indices + slot, mask, 0)
        tl.store(token + target, slot // topk, mask)
        tl.store(expert + target, expert_id, mask)


def invert_routes(indices: torch.Tensor, reverse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert a permutation of valid TopK slots into expert-major row metadata."""
    token = torch.empty_like(reverse)
    expert = torch.empty_like(reverse)
    if reverse.numel():
        _invert_routes[_VECTOR_GRID](indices, reverse, token, expert, reverse.numel(), indices.shape[1], 256)
    return token, expert


@triton.jit(do_not_specialize=["rows"])
def _route_fc1_metadata(indices, reverse, scale, routed_scale, experts, rows, topk: tl.constexpr):
    for tile in range(tl.program_id(0), tl.cdiv(rows, 128), tl.num_programs(0)):
        slot = tile * 128 + tl.arange(0, 128)
        valid = slot < rows
        target = tl.load(reverse + slot, valid, 0)
        tl.store(experts + target, tl.load(indices + slot, valid, 0), valid)
        tl.store(routed_scale + target, tl.load(scale + slot // topk, valid, 0), valid)


def route_fc1_metadata(
    indices: torch.Tensor, reverse: torch.Tensor, scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    experts = torch.empty_like(reverse)
    routed_scale = scale.new_empty((reverse.numel(), 1))
    _route_fc1_metadata[_VECTOR_GRID](indices, reverse, scale, routed_scale, experts, reverse.numel(), indices.shape[1])
    return experts, routed_scale


@triton.jit(do_not_specialize=["rows"])
def _compute_scales(
    x, smooth, token, expert, row_scales,
    rows, width: tl.constexpr, padded: tl.constexpr, stride: tl.constexpr,
    grouped: tl.constexpr, gather: tl.constexpr, tile_cols: tl.constexpr,
):
    cols = tl.arange(0, tile_cols)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        src = tl.load(token + row) if gather else row
        expert_id = tl.load(expert + row) if grouped else 0
        value = tl.load(x + src * stride + cols, cols < width, 0)
        inv = tl.load(smooth + expert_id * padded + cols, cols < width, 0)
        scale = tl.maximum(tl.max(tl.abs(value.to(tl.float32) * inv), 0), 1.e-8) * (1.0 / 127.0)
        tl.store(row_scales + row, scale)


@triton.jit
def _quantize(value, row_scale, reciprocal_seed: tl.constexpr, compare_midpoint: tl.constexpr):
    s = row_scale[:, None]
    # The first quotient only selects a half-integer for the residual.
    if reciprocal_seed:
        guess = value * tl.div_rn(1.0, row_scale)[:, None]
    else:
        guess = tl.div_rn(value, s)
    midpoint = tl.minimum(tl.floor(tl.abs(guess)), 126.0) + 0.5
    midpoint = tl.where(value > 0, midpoint, tl.where(value < 0, -midpoint, 0.0))
    high = s.to(tl.bfloat16).to(tl.float32)
    residual = (value - midpoint * high) - midpoint * (s - high)
    if compare_midpoint:
        # Rounded FP32 addition stays at the half integer for a quotient
        # within half an ULP. Compare the residual in the original scale.
        # The lower ULP differs at 0.5, where rounding down and tying both
        # select the even integer zero.
        magnitude = tl.abs(midpoint)
        exponent = tl.maximum(magnitude, 0.5).to(tl.int32, bitcast=True) & 0x7F800000
        half_ulp = (exponent - (24 << 23)).to(tl.float32, bitcast=True)
        tolerance = half_ulp * s
        signed_residual = tl.where(value < 0, -residual, residual)
        lo = magnitude.to(tl.int32)
        add = tl.where((lo & 1) != 0, signed_residual >= -tolerance, signed_residual > tolerance)
        negative = value < 0
    else:
        corrected = midpoint + tl.div_rn(residual, s)
        magnitude = tl.abs(corrected)
        lo = tl.floor(magnitude)
        frac = magnitude - lo
        add = (frac > 0.5) | ((frac == 0.5) & ((lo.to(tl.int32) & 1) != 0))
        negative = corrected < 0
    # Triton's float-to-int cast truncates, so the value is already integral.
    result = tl.minimum(lo + add.to(lo.dtype), 127)
    return tl.where(negative, -result, result)


@triton.jit
def _quantize_magnitude(value, scale, fused_residual:tl.constexpr):
    # Round absolute values at the same FP32 half-ULP boundary. Restore
    # the sign only after integer rounding; +/-zero both produce INT8 zero.
    mag = tl.abs(value)
    lo = tl.minimum((mag * tl.div_rn(1.0, scale)[:,None]).to(tl.int32), 126)
    midpoint = lo.to(tl.float32) + 0.5
    s = scale[:,None]
    if fused_residual:
        residual = tl.fma(-midpoint, s, mag)
    else:
        hi = s.to(tl.bfloat16).to(tl.float32)
        residual = (mag - midpoint * hi) - midpoint * (s - hi)
    exp = midpoint.to(tl.int32,bitcast=True) & 0x7F800000
    tol = (exp - (24 << 23)).to(tl.float32,bitcast=True) * s
    add = tl.where((lo & 1) != 0, residual >= -tol, residual > tol)
    level = lo + add.to(tl.int32)
    return tl.where(value < 0, -level, level)


@triton.jit(do_not_specialize=["rows"])
def _pack_rows(
    x, smooth, token, expert, packed, row_scales,
    rows, width: tl.constexpr, padded: tl.constexpr, stride: tl.constexpr,
    grouped: tl.constexpr, gather: tl.constexpr, tile_rows: tl.constexpr, tile_cols: tl.constexpr,
    reciprocal_seed: tl.constexpr, compare_midpoint: tl.constexpr, magnitude: tl.constexpr = False,
):
    count_cols: tl.constexpr = tl.cdiv(padded, tile_cols)
    for tile in range(tl.program_id(0), tl.cdiv(rows, tile_rows) * count_cols, tl.num_programs(0)):
        row = (tile // count_cols) * tile_rows + tl.arange(0, tile_rows)
        col = (tile % count_cols) * tile_cols + tl.arange(0, tile_cols)
        valid = row < rows
        mask = valid[:, None] & (col[None, :] < width)
        src = tl.load(token + row, valid, 0) if gather else row
        expert_id = tl.load(expert + row, valid, 0) if grouped else tl.full((tile_rows,), 0, tl.int32)
        value = tl.load(x + src[:, None] * stride + col[None, :], mask, 0)
        inv = tl.load(smooth + expert_id[:, None] * padded + col[None, :], mask, 0)
        value = value.to(tl.float32) * inv
        row_scale = tl.load(row_scales + row, valid, 1.0)
        if magnitude:
            result = _quantize_magnitude(value, row_scale, False)
        else:
            result = _quantize(value, row_scale, reciprocal_seed, compare_midpoint)
        tl.store(packed + row[:, None] * padded + col[None, :], result, valid[:, None] & (col[None, :] < padded))


@triton.jit(do_not_specialize=["rows"])
def _pack_expert_fc2(
    x, smooth, expert, packed, row_scales, rows,
    tile_rows: tl.constexpr, width: tl.constexpr,
):
    cols = tl.arange(0, width)
    for tile in range(tl.program_id(0), tl.cdiv(rows, tile_rows), tl.num_programs(0)):
        row = tile * tile_rows + tl.arange(0, tile_rows)
        mask = row < rows
        expert_id = tl.load(expert + row, mask, 0)
        offsets = row[:, None] * width + cols[None, :]
        x_tile = tl.load(x + offsets, mask[:, None], 0).to(tl.float32)
        inv = tl.load(smooth + expert_id[:, None] * width + cols[None, :], mask[:, None], 0)
        value = x_tile * inv
        row_scale = tl.maximum(tl.max(tl.abs(value), 1), 1.0e-8) * (1.0 / 127.0)
        result = _quantize(value, row_scale, True, True)
        tl.store(row_scales + row, row_scale, mask)
        tl.store(packed + offsets, result, mask[:, None])


@triton.jit(do_not_specialize=["rows"])
def _scale_rows(
    dot, row_scales, channels, expert, out,
    rows, width: tl.constexpr, grouped: tl.constexpr,
    tile_rows: tl.constexpr, tile_cols: tl.constexpr,
):
    count_cols: tl.constexpr = tl.cdiv(width, tile_cols)
    for tile in range(tl.program_id(0), tl.cdiv(rows, tile_rows) * count_cols, tl.num_programs(0)):
        row = (tile // count_cols) * tile_rows + tl.arange(0, tile_rows)
        col = (tile % count_cols) * tile_cols + tl.arange(0, tile_cols)
        valid = row < rows
        mask = valid[:, None] & (col[None, :] < width)
        offsets = row[:, None] * width + col[None, :]
        expert_id = tl.load(expert + row, valid, 0) if grouped else tl.full((tile_rows,), 0, tl.int32)
        x = tl.load(dot + offsets, mask, 0).to(tl.float32)
        scale = tl.load(row_scales + row, valid, 0)
        channel = tl.load(channels + expert_id[:, None] * width + col[None, :], mask, 0)
        tl.store(out + offsets, (x * scale[:, None]) * channel, mask)


@triton.jit
def _shared_scales(x, smooth, scales, rows:tl.constexpr, weights=None, ids=None, out_w=None, out_i=None):
    col = tl.arange(0,4096)
    inv = tl.load(smooth+col)
    for tile in range(tl.program_id(0),tl.cdiv(rows,4),tl.num_programs(0)):
        row = tile*4+tl.arange(0,4)
        val = tl.load(x+row[:,None]*4096+col[None,:],row[:,None]<rows,0).to(tl.float32)*inv[None,:]
        tl.store(scales+row,tl.maximum(tl.max(tl.abs(val),1),1.e-8)*(1./127.),row<rows)
        if weights is not None:
            k = tile*32+tl.arange(0,32)
            tl.store(out_w+k,tl.load(weights+k,k<rows*8,0),k<rows*8)
            tl.store(out_i+k,tl.load(ids+k,k<rows*8,0).to(tl.int32),k<rows*8)


def pack_tp4_send(x,smooth,weights,ids):
    rows = 774
    lengths = (rows*4096,rows*4,rows*32,rows*32)
    send = x.new_empty(sum(lengths),dtype=torch.int8)
    q,s,w,i = send.split(lengths)
    s = s.view(torch.float32)
    _shared_scales[_VECTOR_GRID](x,smooth,s,rows,weights.contiguous(),ids.contiguous(),
                                 w.view(torch.float32),i.view(torch.int32),enable_fp_fusion=False)
    _pack_rows[_VECTOR_GRID](x,smooth,q,q,q,s,rows,4096,4096,4096,False,False,
                             8,512,True,False,enable_fp_fusion=False)
    return send,lengths


@triton.jit
def _pack_shared_rows(x, smooth, packed, scales, rows: tl.constexpr, br: tl.constexpr):
    cols = tl.arange(0, 4096)
    inv = tl.load(smooth + cols)
    for tile in range(tl.program_id(0), tl.cdiv(rows, br), tl.num_programs(0)):
        row = tile * br + tl.arange(0, br)
        offsets = row[:,None] * 4096 + cols[None,:]
        valid = row[:,None] < rows
        v = tl.load(x + offsets, valid, 0).to(tl.float32) * inv[None,:]
        scale = tl.maximum(tl.max(tl.abs(v),1),1.e-8) * (1.0/127.0)
        for j in tl.static_range(8):
            sub = extract_slice(v, [0,j*512], [br,512], [1,1])
            idx = row[:,None]*4096 + j*512 + tl.arange(0,512)[None,:]
            tl.store(packed+idx,_quantize(sub,scale,True,True),valid)
        tl.store(scales+row,scale,row<rows)


def pack_rows(
    x: torch.Tensor, smooth: torch.Tensor, *,
    expert: torch.Tensor | None = None, token: torch.Tensor | None = None,
    outputs: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.shape[0] if expert is None else expert.numel()
    padded = smooth.shape[-1]
    if outputs is None:
        packed = torch.empty((rows, padded), device=x.device, dtype=torch.int8)
        scale = torch.empty((rows, 1), device=x.device, dtype=torch.float32)
    else:
        packed, scale = outputs
    if rows:
        if (os.environ.get("VIDU_PRO_PACK_SHARED_ONCE") == "1" and expert is None and token is None
                and x.is_contiguous() and x.shape == (774,4096) and padded == 4096
                and smooth.is_contiguous() and smooth.numel() == 4096):
            _pack_shared_rows[_VECTOR_GRID](x, smooth, packed, scale, rows, 1, enable_fp_fusion=False)
            return packed, scale
        if (
            os.environ.get("VIDU_PRO_PACK_FC2") == "1" and expert is not None and token is None
            and x.is_contiguous() and x.shape == (rows, 512) and padded == 512
        ):
            _pack_expert_fc2[_VECTOR_GRID](x, smooth, expert, packed, scale, rows, 8, 512, enable_fp_fusion=False)
            return packed, scale
        tok = token if token is not None else packed
        exp = expert if expert is not None else packed
        grouped, gather = expert is not None, token is not None
        if (os.environ.get("VIDU_PRO_PACK_SHARED_TILED") == "1" and not grouped and not gather
                and x.is_contiguous() and (x.shape == (774,4096) or
                    (x.shape == (3096,4096) and os.environ.get("VIDU_PRO_PACK_GATHERED") == "1")) and padded == 4096
                and smooth.is_contiguous() and smooth.numel() == 4096):
            _shared_scales[_VECTOR_GRID](x,smooth,scale,rows,enable_fp_fusion=False)
            magnitude = rows == 774 and os.getenv("VIDU_PRO_INPUT_MAG_ROUND") == "1"
            _pack_rows[_VECTOR_GRID](x,smooth,tok,exp,packed,scale,rows,4096,4096,4096,False,False,
                                     8,512,True,False,magnitude,enable_fp_fusion=False)
            if magnitude and not getattr(pack_rows, "_reported_input_mag", False):
                print("Vidu Pro: magnitude rounding on local 774x4096 input", flush=True)
                pack_rows._reported_input_mag = True
            return packed, scale
        _compute_scales[_VECTOR_GRID](
            x, smooth, tok, exp, scale, rows, x.shape[-1], padded, x.stride(0), grouped, gather,
            triton.next_power_of_2(x.shape[-1]), enable_fp_fusion=False,
        )
        _pack_rows[_VECTOR_GRID](
            x, smooth, tok, exp, packed, scale, rows, x.shape[-1], padded, x.stride(0), grouped, gather,
            4, 512, os.environ.get("VIDU_PRO_RECIPROCAL_SEED") == "1",
            os.environ.get("VIDU_PRO_PACK_COMPARE") == "1", enable_fp_fusion=False,
        )
    return packed, scale


@triton.jit
def _expert_bridge(dot, scales, channels, smooth, expert, quant, out_scale, rows: tl.constexpr,
                   block: tl.constexpr = 8, shared_expert: tl.constexpr = False, rounding: tl.constexpr = 0):
    for tile in range(tl.program_id(0), tl.cdiv(rows, block), tl.num_programs(0)):
        r = tile * block + tl.arange(0, block)
        c = tl.arange(0, 512)
        off = r[:, None] * 512 + c[None, :]
        mask = r[:, None] < rows
        if shared_expert:
            # Dispatch groups rows in expert order. Equal endpoints imply a
            # single expert in this tile, including a partial final tile.
            first = tl.load(expert+tile*block)
            last = tl.load(expert+tl.minimum(rows-1,(tile+1)*block-1))
            if first == last:
                ch = tl.broadcast_to(tl.load(channels+first*512+c)[None,:],(block,512))
                sm = tl.broadcast_to(tl.load(smooth+first*512+c)[None,:],(block,512))
            else:
                ec = tl.load(expert+r, r<rows, 0)[:,None]*512+c[None,:]
                ch = tl.load(channels+ec,mask,0)
                sm = tl.load(smooth+ec,mask,0)
        else:
            ec = tl.load(expert+r, r<rows, 0)[:,None]*512+c[None,:]
            ch = tl.load(channels+ec,mask,0)
            sm = tl.load(smooth+ec,mask,0)
        d = tl.load(dot+off, mask, 0).to(tl.float32)
        z = ((d * tl.load(scales+r,r<rows,0)[:,None]) * ch).to(tl.bfloat16).to(tl.float32)
        # Match the native BF16 GELU on Ascend before applying FC2 smoothing.
        g = (z / (1.0 + tl.exp(-1.5957691216057308 * (z + ((0.044715*z)*z)*z)))).to(tl.bfloat16)
        value = g.to(tl.float32) * sm
        s = tl.maximum(tl.max(tl.abs(value), 1), 1.e-8) * (1.0 / 127.0)
        if rounding:
            q = _quantize_magnitude(value, s, rounding == 2)
        else:
            q = _quantize(value, s, True, True)
        tl.store(quant+off, q, mask)
        tl.store(out_scale+r, s, r<rows)


def pack_expert_bridge(routed, weight, channels, smooth, routing, *, mark=None):
    import torch_npu
    quant, scales = routed
    counts = getattr(routing, "group_counts", None)
    hint = quant.shape == (24768,4096) and os.getenv("VIDU_PRO_FC1_HINT192") == "1"
    dot = torch_npu.npu_grouped_matmul([quant], [weight], group_list=routing.row_offsets[1:].long() if counts is None else counts,
        group_type=0, group_list_type=int(counts is not None), split_item=3, output_dtype=torch.int32,
        **({"tuning_config":[192]} if hint else {}))[0]
    if hint and not getattr(pack_expert_bridge, "_reported_hint192", False):
        print("Vidu Pro: FC1 grouped matmul returned with tuning_config=[192]", flush=True)
        pack_expert_bridge._reported_hint192 = True
    if mark: mark("fc1_dot")
    packed = dot.new_empty(dot.shape, dtype=torch.int8)
    out_scale = scales.new_empty((dot.size(0), 1))
    shared = dot.shape == (24768,512) and os.getenv("VIDU_PRO_BRIDGE_SHARED_EXPERT") == "1"
    magnitude = shared and os.getenv("VIDU_PRO_BRIDGE_MAG_ROUND") == "1"
    _expert_bridge[_VECTOR_GRID](dot, scales, channels, smooth, routing.expert_indices, packed, out_scale,
                                dot.size(0), 8, shared, int(magnitude), enable_fp_fusion=False)
    if magnitude and not getattr(pack_expert_bridge, "_reported_magnitude", False):
        print("Vidu Pro: magnitude-first expert bridge rounding", flush=True)
        pack_expert_bridge._reported_magnitude = True
    if shared and not getattr(pack_expert_bridge, "_reported_shared", False):
        print("Vidu Pro: sharing expert scales within 8-row bridge tiles", flush=True)
        pack_expert_bridge._reported_shared = True
    return packed, out_scale


def scale_rows(
    dot: torch.Tensor, row_scales: torch.Tensor, channels: torch.Tensor, dtype: torch.dtype,
    *, expert: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, width = dot.shape
    out = torch.empty((rows, width), device=dot.device, dtype=dtype)
    if rows:
        _scale_rows[_VECTOR_GRID](
            dot, row_scales, channels, expert if expert is not None else out, out,
            rows, width, expert is not None, 8, 512, enable_fp_fusion=False,
        )
    return out


@triton.jit(do_not_specialize=["tokens", "rows"])
def _scale_combine(
    dot, row_scales, channels, experts, reverse, weights, out, tokens, rows,
    width: tl.constexpr, topk: tl.constexpr, ws0: tl.constexpr, ws1: tl.constexpr,
    tile_rows: tl.constexpr, tile_cols: tl.constexpr,
):
    count_cols: tl.constexpr = tl.cdiv(width, tile_cols)
    for tile in range(tl.program_id(0), tl.cdiv(tokens, tile_rows) * count_cols, tl.num_programs(0)):
        row = (tile // count_cols) * tile_rows + tl.arange(0, tile_rows)
        col = (tile % count_cols) * tile_cols + tl.arange(0, tile_cols)
        valid = row < tokens
        total = tl.full((tile_rows, tile_cols), 0, tl.float32)
        for slot in range(topk):
            src = tl.load(reverse + row * topk + slot, valid, -1)
            active = (src >= 0) & (src < rows)
            mask = active[:, None] & (col[None, :] < width)
            expert_id = tl.load(experts + src, active, 0)
            value = tl.load(dot + src[:, None] * width + col[None, :], mask, 0).to(tl.float32)
            scale = tl.load(row_scales + src, active, 0)
            ch = tl.load(channels + expert_id[:, None] * width + col[None, :], mask, 0)
            # FC2 returns BF16 before the router multiplies and sums in FP32.
            scaled = ((value * scale[:, None]) * ch).to(tl.bfloat16).to(tl.float32)
            factor = tl.load(weights + row * ws0 + slot * ws1, active, 0).to(tl.float32)
            total = total + scaled * factor[:, None]
        offsets = row[:, None] * width + col[None, :]
        tl.store(out + offsets, total, valid[:, None] & (col[None, :] < width))


@triton.jit(do_not_specialize=["tokens"])
def _scale_combine_top8(
    dot, row_scales, channels, experts, reverse, weights, out, tokens,
    width: tl.constexpr,
):
    cols = tl.arange(0, width)
    for token in range(tl.program_id(0), tokens, tl.num_programs(0)):
        total = tl.full((width,), 0., tl.float32)
        # Unroll the loads and compute, but keep the FP32 additions in slot order.
        for slot in tl.static_range(0, 8):
            src = tl.load(reverse + token * 8 + slot)
            expert_id = tl.load(experts + src)
            scale = tl.load(row_scales + src)
            weight = tl.load(weights + token * 8 + slot)
            value = tl.load(dot + src * width + cols).to(tl.float32)
            channel = tl.load(channels + expert_id * width + cols)
            scaled = ((value * scale) * channel).to(tl.bfloat16).to(tl.float32)
            total = total + scaled * weight
        tl.store(out + token * width + cols, total)


@triton.jit
def _fc2_slot_map(reverse, experts, scale, ids, scales):
    slot = tl.program_id(0) * 128 + tl.arange(0, 128)
    valid = slot < 24768
    src = tl.load(reverse + slot, valid, 0)
    exp = tl.load(experts + src, valid, 0)
    tl.store(ids + slot, src | (exp << 16), valid)
    tl.store(scales + slot, tl.load(scale + src, valid, 0), valid)


def fc2_slot_map(reverse, experts, scale):
    ids = reverse.new_empty(24768, dtype=torch.int32)
    scales = scale.new_empty(24768)
    _fc2_slot_map[(triton.cdiv(24768,128),)](reverse,experts,scale,ids,scales)
    return ids, scales


@triton.jit(do_not_specialize=["tokens"])
def _combine_fc2_columns(
    dot, row_scales, channels, experts, reverse, weights, out, tokens,
    offset: tl.constexpr, columns: tl.constexpr, out_width: tl.constexpr, out_offset: tl.constexpr,
    token_ids: tl.constexpr, slot_map: tl.constexpr = False, channel_stride: tl.constexpr = 4096,
):
    cols = tl.arange(0, columns)
    for token in range(tl.program_id(0), tokens, tl.num_programs(0)):
        total = tl.full((columns,), 0., tl.float32)
        for slot in tl.static_range(0, 8):
            src = tl.load(reverse + token * 8 + slot)
            if slot_map:
                expert_id = src >> 16
                src = src & 65535
                scale = tl.load(row_scales + token * 8 + slot)
            else:
                expert_id = tl.load(experts + (token * 8 + slot if token_ids else src))
                scale = tl.load(row_scales + src)
            weight = tl.load(weights + token * 8 + slot)
            value = tl.load(dot + src * columns + cols).to(tl.float32)
            channel = tl.load(channels + expert_id * channel_stride + cols + offset)
            scaled = ((value * scale) * channel).to(tl.bfloat16).to(tl.float32)
            total = total + scaled * weight
        tl.store(out + token * out_width + cols + out_offset, total)


@triton.jit(do_not_specialize=["tokens"])
def _combine_fc2_tile(
    dot, row_scales, channels, experts, reverse, weights, out, tokens,
    offset: tl.constexpr, columns: tl.constexpr, out_width: tl.constexpr, out_offset: tl.constexpr,
    nr: tl.constexpr, nc: tl.constexpr,
):
    groups: tl.constexpr = columns // nc
    for t in range(tl.program_id(0), tl.cdiv(tokens, nr) * groups, tl.num_programs(0)):
        row = t // groups * nr + tl.arange(0, nr)
        col = t % groups * nc + tl.arange(0, nc)
        mask = row < tokens
        total = tl.full((nr, nc), 0., tl.float32)
        for slot in tl.static_range(0, 8):
            src = tl.load(reverse + row * 8 + slot, mask, 0)
            expert = tl.load(experts + src, mask, 0)
            scale = tl.load(row_scales + src, mask, 0)
            weight = tl.load(weights + row * 8 + slot, mask, 0)
            value = tl.load(dot + src[:, None] * columns + col[None, :], mask[:, None], 0).to(tl.float32)
            channel = tl.load(channels + expert[:, None] * 4096 + offset + col[None, :], mask[:, None], 0)
            scaled = ((value * scale[:, None]) * channel).to(tl.bfloat16).to(tl.float32)
            total = total + scaled * weight[:, None]
        tl.store(out + row[:, None] * out_width + out_offset + col[None, :], total, mask[:, None])


def combine_fc2_columns(
    dot: torch.Tensor, scale: torch.Tensor, channels: torch.Tensor, expert: torch.Tensor,
    reverse: torch.Tensor, weights: torch.Tensor, out: torch.Tensor, offset: int, *, tile_offset=None, token_ids=None,
) -> None:
    if len(out):
        if os.getenv("VIDU_PRO_FC2_MIDDLE_SUBTILES") == "1" and dot.size(1) == out.size(1) == 2048:
            _combine_fc2_tile[(48,)](
                dot, scale, channels, expert, reverse, weights, out, len(out), offset,
                2048, 2048, 0, 4, 256, enable_fp_fusion=False,
            )
            return
        if os.environ.get("VIDU_PRO_BATCHED_TOP8") == "1" and dot.size(1) == 1024:
            _combine_fc2_tile[(48,)](
                dot, scale, channels, expert, reverse, weights, out, len(out), offset,
                dot.size(1), out.size(1), offset if out.size(1) == 4096 else 0,
                4, 256, enable_fp_fusion=False,
            )
            return
        grid = _VECTOR_GRID
        if (os.getenv("VIDU_PRO_FC2_COMBINE_GRID40") == "1" and len(out) == 3096
                and dot.shape == (24768, 1024) and grid == (48,)):
            grid = (40,)
            if not getattr(combine_fc2_columns, "_reported_grid40", False):
                print("Vidu Pro: FC2 column combine uses a 40-program grid", flush=True)
                combine_fc2_columns._reported_grid40 = True
        _combine_fc2_columns[grid](
            dot, scale, channels, expert if token_ids is None else token_ids, reverse, weights, out, len(out), offset, dot.shape[1], out.shape[1],
            (offset if out.shape[1] == 4096 else 0) if tile_offset is None else tile_offset,
            token_ids is not None,
            enable_fp_fusion=False,
        )


def scale_combine(
    dot: torch.Tensor, scale: torch.Tensor, channels: torch.Tensor, expert: torch.Tensor,
    reverse: torch.Tensor, weights: torch.Tensor, *, all_routes_valid: bool = False,
) -> torch.Tensor:
    tokens, topk = reverse.shape
    rows, width = dot.shape
    out = torch.empty((tokens, width), device=dot.device, dtype=torch.bfloat16)
    if tokens:
        if (
            all_routes_valid and width == 4096 and topk == 8
            and weights.is_contiguous() and os.environ.get("VIDU_PRO_UNROLLED_COMBINE") == "1"
        ):
            _scale_combine_top8[_VECTOR_GRID](
                dot, scale, channels, expert, reverse, weights, out, tokens, width, enable_fp_fusion=False,
            )
            return out
        tile_rows, tile_cols = (1, 4096) if width == 4096 and os.environ.get("VIDU_PRO_FULL_ROW_COMBINE") == "1" else (4, 512)
        _scale_combine[_VECTOR_GRID](
            dot, scale, channels, expert, reverse, weights, out, tokens, rows,
            width, topk, weights.stride(0), weights.stride(1), tile_rows, tile_cols, enable_fp_fusion=False,
        )
    return out

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-request MiniMax-H3 INT8 sequence to head redistributor."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .quant_abi import ContractError, Granularity, Layout, Producer, QuantTensor, bind


@dataclass(frozen=True)
class Shard:
    rank: int
    world: int
    rows: int
    heads: int
    length: int

    def __post_init__(self):
        if not (
            0 <= self.rank < self.world <= 56
            and 1 <= self.heads <= 56
            and self.heads % self.world == 0
            and self.rows >= 128
            and (self.world - 1) * self.rows < self.length <= self.world * self.rows <= 131072
        ):
            raise ContractError("ulysses_geometry")

    @property
    def start(self):
        return self.rank * self.rows

    @property
    def valid(self):
        return min(self.rows, self.length - self.start)

    @property
    def prefix(self):
        return self.start % 128

    @property
    def left(self):
        return self.prefix != 0

    @property
    def right(self):
        return self.rank + 1 < self.world and (self.start + self.rows) % 128 != 0

    @property
    def blocks(self):
        return (self.prefix + self.valid + 127) // 128

    @property
    def slots(self):
        return (self.rows + 254) // 128

    @property
    def local_heads(self):
        return self.heads // self.world


def _all_to_all(send, group):
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    return received


def exchange(codes, scales, vscale, spec, group, *, floating=None, row_major=False):
    """Send each dtype separately. The first shard of a split block owns its scale."""
    w, h, s = spec.world, spec.local_heads, spec.rows
    qk8, pv8 = scales is not None, vscale is not None
    parts = 2 * int(qk8) + int(pv8)
    if row_major and parts != 3:
        raise ContractError("ulysses_row_mode")
    axes = (s, parts) if row_major else (parts, s)
    if not parts or codes.shape != (w, *axes, h, 128) or codes.dtype != torch.int8 or not codes.is_contiguous():
        raise ContractError("ulysses_payload")
    if parts < 3:
        if (
            floating is None
            or floating.shape != (w, 3 - parts, s, h, 128)
            or floating.dtype != torch.bfloat16
            or not floating.is_contiguous()
            or floating.device != codes.device
        ):
            raise ContractError("ulysses_float_payload")
    elif floating is not None:
        raise ContractError("ulysses_extra_payload")

    messages = []
    if qk8:
        if (
            scales.shape != (2, spec.heads, spec.slots)
            or scales.dtype != torch.float32
            or scales.device != codes.device
        ):
            raise ContractError("ulysses_qk_scales")
        messages.append(scales.transpose(0, 1).flatten(1))
    if pv8:
        if vscale.shape != (spec.heads,) or vscale.dtype != torch.float32 or vscale.device != codes.device:
            raise ContractError("ulysses_v_scale")
        messages.append(vscale[:, None])
    scale_msg = torch.cat(messages, dim=-1).view(w, h, -1)

    def receive(buf):
        gathered = _all_to_all(buf, group)
        if row_major:
            # Source and token axes are adjacent. Keep the role slices strided
            # until Laser packs them, avoiding a second full-sized QKV buffer.
            return gathered.view(w * s, parts, h, 128)[: spec.length].transpose(0, 1)
        return gathered.transpose(0, 1).reshape(buf.size(1), w * s, h, 128)[:, : spec.length]

    low = receive(codes)
    high = receive(floating) if floating is not None else None
    scale_rx = _all_to_all(scale_msg, group)
    qs = ks = None
    if qk8:
        blocks = []
        for src in range(w):
            shard = Shard(src, w, s, spec.heads, spec.length)
            pair = scale_rx[src, :, : 2 * spec.slots].view(h, 2, spec.slots)
            blocks.append(pair[:, :, int(shard.left) : shard.blocks])
        joined = torch.cat(blocks, dim=2).transpose(0, 1).contiguous()
        if joined.size(2) != (spec.length + 127) // 128:
            raise ContractError("ulysses_scale_count")
        qs, ks = joined[0].unsqueeze(0), joined[1].unsqueeze(0)
    vs = scale_rx[0, :, -1].contiguous() if pv8 else None
    q, k = low[:2] if qk8 else high
    v = low[-1] if pv8 else high[0]

    def item(role, data, scale, granularity):
        value = data.unsqueeze(0)
        return QuantTensor(
            role,
            value,
            scale,
            tuple(value.shape),
            spec.length,
            Layout.COMM,
            granularity if scale is not None else Granularity.NONE,
            Producer.ULYSSES,
            torch.int32 if scale is not None else torch.float32,
        )

    return item("q", q, qs, Granularity.BLOCK), item("k", k, ks, Granularity.BLOCK), item("v", v, vs, Granularity.HEAD)


def transport(
    projection, wq, wk, table, eps, length, group, *, mode="both", normalize=None, kernels=None, row_major=False
):
    if kernels is None:
        from mindiesd import laser_ulysses as encoder

        kernels = encoder
    spec = Shard(dist.get_rank(group), dist.get_world_size(group), len(projection), projection.shape[1] // 384, length)
    if mode not in ("qk8_all", "pv8", "both") or (mode == "pv8" and normalize is None):
        raise ContractError("ulysses_mode")
    qk8, pv8 = mode != "pv8", mode != "qk8_all"
    if row_major and mode != "both":
        raise ContractError("ulysses_row_mode")
    stats = kernels.statistics(projection, wq, wk, table, eps, spec, qk8=qk8, pv8=pv8)
    dist.all_reduce(stats, op=dist.ReduceOp.MAX, group=group)
    if row_major:
        codes, scales, vscale = kernels.encode_rows(projection, wq, wk, table, eps, spec, stats)
        return exchange(codes, scales, vscale, spec, group, row_major=True)
    codes, scales, vscale = kernels.encode_shards(
        projection,
        wq,
        wk,
        table,
        eps,
        spec,
        stats,
        qk8=qk8,
        pv8=pv8,
    )
    floating = None
    if not (qk8 and pv8):
        q, k, v = projection.view(spec.rows, 3, spec.heads, 128).unbind(1)
        if qk8:
            floating = v.view(spec.rows, spec.world, spec.local_heads, 128).transpose(0, 1).unsqueeze(1)
        else:
            q, k = normalize(q, k, table)
            floating = torch.stack((q, k)).view(2, spec.rows, spec.world, spec.local_heads, 128).permute(2, 0, 1, 3, 4)
        floating = floating.contiguous()
    return exchange(codes, scales, vscale, spec, group, floating=floating)


def pack_received(items, *, layout=None):
    if layout is None:
        from mindiesd.laser_rope_pack import layout as default_layout

        layout = default_layout
    q, k, v = items
    if (
        q.quantized != k.quantized
        or not (q.quantized or v.quantized)
        or any(
            t.role != role
            or t.layout != Layout.COMM
            or t.producer != Producer.ULYSSES
            or t.logical_shape != q.logical_shape
            or t.valid != q.logical_shape[1]
            or t.logical_shape[0] != 1
            or t.logical_shape[3] != 128
            for t, role in zip(items, "qkv")
        )
    ):
        raise ContractError("ulysses_contract")
    n = q.valid

    def pack(t):
        if t.quantized:
            expected = Granularity.HEAD if t.role == "v" else Granularity.BLOCK
            if t.granularity != expected:
                raise ContractError("ulysses_scale_contract")
            return layout(t.data, t.role == "v")
        if t.dtype != torch.bfloat16 or t.divisor != 1:
            raise ContractError("ulysses_float_contract")
        value = t.data.transpose(1, 2).contiguous()
        value = (value.float() / 256).half() if t.role == "v" else value / 256
        return F.pad(value, (0, 0, 0, (-n) % 256))

    x, y, z = map(pack, items)
    qs = ks = None
    if q.quantized:
        qs, ks = (F.pad(t.scale, (0, x.size(2) // 128 - t.scale.size(2))) for t in (q, k))
    return bind(q.data, k.data, v.data, n, x, y, z, qs, ks, v.scale, qk8=q.quantized, pv8=v.quantized)


def attend(items, total, layer, step):
    from .dense07 import log, record_inputs

    args = pack_received(items)
    record_inputs(args, layer, step)
    q, k, v = args.q, args.k, args.v
    n = q.valid
    pad = (-n) % 256
    ops = torch.ops.mindiesd
    if args.qk8 and args.pv8:
        y = ops.laser_pv_fuse(q.data, k.data, v.data, q.scale, k.scale, v.scale, pad, 7)
    elif args.qk8:
        y = ops.laser_tuned(q.data, k.data, v.data, q.scale, k.scale, pad) * 256.0
    else:
        y = ops.laser_pv_only(q.data, k.data, v.data, v.scale, pad, 7)
    if y.dtype != torch.bfloat16 or y.shape != q.data.shape or y.device != q.data.device:
        raise ContractError("ulysses_laser_output")
    out = restore_padding(y, n, total)
    log(
        "dense10",
        layer=layer,
        step=step,
        kernel=args.kernel,
        valid=n,
        total=total,
        qkv_dtype=[str(t.dtype) for t in items],
        scale_dtype="float32",
        heads=q.data.size(1),
        blocks=q.data.size(2) // 128,
    )
    return out


def restore_padding(y, n, total):
    if not 0 < n <= total <= 131072:
        raise ContractError("ulysses_padding")
    return F.pad(y[:, :, :n].transpose(1, 2), (0, 0, 0, 0, 0, total - n)).contiguous()

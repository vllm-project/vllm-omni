# SPDX-License-Identifier: Apache-2.0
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
        if not (0 <= self.rank < self.world <= 56 and 1 <= self.heads <= 56
                and self.heads % self.world == 0 and self.rows >= 128
                and (self.world - 1) * self.rows < self.length <= self.world * self.rows <= 131072):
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
        # Fixed-size scale messages for aligned and split source blocks.
        return (self.rows + 254) // 128

    @property
    def local_heads(self):
        return self.heads // self.world


def exchange(codes, scales, vscale, spec, group):
    """Source rank is the leading receive dimension. A split block's first sender owns its scale."""
    w, h, s = spec.world, spec.local_heads, spec.rows
    if (codes.shape != (3, s, spec.heads, 128) or codes.dtype != torch.int8
            or scales.shape != (2, spec.heads, spec.slots)
            or vscale.shape != (spec.heads,) or scales.dtype != torch.float32
            or vscale.dtype != torch.float32 or scales.device != codes.device
            or vscale.device != codes.device):
        raise ContractError("ulysses_payload")
    payload = codes.view(3, s, w, h, 128).permute(2, 0, 1, 3, 4).contiguous()
    scale_msg = torch.cat((scales.permute(1, 0, 2).flatten(1), vscale[:, None]), dim=-1).view(w, h, -1)
    received = torch.empty_like(payload)
    scale_rx = torch.empty_like(scale_msg)
    dist.all_to_all_single(received, payload, group=group)
    dist.all_to_all_single(scale_rx, scale_msg, group=group)

    # Drop nine alignment rows in the 105527-row case. The Laser ABI later pads to 256.
    data = received.transpose(0, 1).reshape(3, w * s, h, 128)[:, :spec.length]
    blocks = []
    for src in range(w):
        shard = Shard(src, w, s, spec.heads, spec.length)
        pair = scale_rx[src, :, :-1].view(h, 2, spec.slots)
        blocks.append(pair[:, :, int(shard.left):shard.blocks])
    joined = torch.cat(blocks, dim=2).transpose(0, 1).contiguous()
    if joined.size(2) != (spec.length + 127) // 128:
        raise ContractError("ulysses_scale_count")
    tensors = []
    for i, role in enumerate("qkv"):
        value = data[i].unsqueeze(0)
        scale = scale_rx[0, :, -1].contiguous() if i == 2 else joined[i].unsqueeze(0)
        tensors.append(QuantTensor(
            role, value, scale, tuple(value.shape), spec.length, Layout.COMM,
            Granularity.HEAD if i == 2 else Granularity.BLOCK, Producer.ULYSSES, torch.int32,
        ))
    return tuple(tensors)


def transport(projection, wq, wk, table, eps, length, group, *, kernels=None):
    if kernels is None:
        from mindiesd import laser_ulysses as kernels
    spec = Shard(dist.get_rank(group), dist.get_world_size(group), len(projection),
                 projection.shape[1] // 384, length)
    stats = kernels.statistics(projection, wq, wk, table, eps, spec)
    dist.all_reduce(stats, op=dist.ReduceOp.MAX, group=group)
    codes, scales, vscale = kernels.encode(projection, wq, wk, table, eps, spec, stats)
    return exchange(codes, scales, vscale, spec, group)


def pack_received(items, *, layout=None):
    if layout is None:
        from mindiesd.laser_rope_pack import layout
    q, k, v = items
    if any(t.role != role or t.layout != Layout.COMM or not t.quantized
           or t.producer != Producer.ULYSSES or t.logical_shape != q.logical_shape
           or t.valid != q.logical_shape[1] or t.logical_shape[0] != 1
           or t.logical_shape[3] != 128 or t.granularity != (
               Granularity.HEAD if role == "v" else Granularity.BLOCK)
           for t, role in zip(items, "qkv")):
        raise ContractError("ulysses_contract")
    n = q.valid
    x, y, z = (layout(t.data, t.role == "v") for t in items)
    qs, ks = (F.pad(t.scale, (0, x.size(2) // 128 - t.scale.size(2))) for t in (q, k))
    return bind(q.data, k.data, v.data, n, x, y, z, qs, ks, v.scale, qk8=True, pv8=True)


def attend(items, total, layer, step):
    from .dense07 import log, record_inputs

    args = pack_received(items)
    record_inputs(args, layer, step)
    q, k, v = args.q, args.k, args.v
    n = q.valid
    pad = (-n) % 256
    y = torch.ops.mindiesd.laser_pv_fuse(q.data, k.data, v.data, q.scale, k.scale, v.scale, pad, 7)
    if y.dtype != torch.bfloat16 or y.shape != q.data.shape or y.device != q.data.device:
        raise ContractError("ulysses_laser_output")
    out = restore_padding(y, n, total)
    log("dense10", layer=layer, step=step, kernel=args.kernel, valid=n, total=total,
        qkv_dtype="int8", scale_dtype="float32", heads=q.data.size(1), blocks=q.scale.size(2))
    return out


def restore_padding(y, n, total):
    if not 0 < n <= total <= 131072:
        raise ContractError("ulysses_padding")
    return F.pad(y[:, :, :n].transpose(1, 2), (0, 0, 0, 0, 0, total - n)).contiguous()

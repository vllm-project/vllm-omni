# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax H3 attention ABI v1. Metadata validation never synchronizes the device."""

from dataclasses import dataclass
from enum import Enum
from typing import Literal

import torch


class Layout(str, Enum):
    BSND = "BSND"
    COMM = "SHARD_BSND"
    BNSD = "BNSD"
    VT = "BNSD_V_TRANSPOSE_128"


class Granularity(str, Enum):
    NONE = "none"
    HEAD = "per_head"
    TOKEN = "per_token"
    BLOCK = "block128"
    TENSOR = "per_tensor"


class Producer(str, Enum):
    QKV = "qkv"
    ROPE = "rope"
    ULYSSES = "ulysses"
    PACK = "post_ulysses_pack"
    ATTENTION = "attention"


class ContractError(ValueError):
    """The exception message is a machine-readable reason code."""


@dataclass(frozen=True, slots=True)
class QuantTensor:
    role: Literal["q", "k", "v", "out"]
    data: torch.Tensor
    scale: torch.Tensor | None
    logical_shape: tuple[int, int, int, int]
    valid: int
    layout: Layout
    granularity: Granularity
    producer: Producer
    accum_dtype: torch.dtype = torch.float32
    divisor: int = 1

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def quantized(self):
        return self.dtype == torch.int8

    def __post_init__(self):
        if self.role not in ("q", "k", "v", "out") or not isinstance(self.producer, Producer):
            raise ContractError("identity")
        if not isinstance(self.layout, Layout) or not isinstance(self.granularity, Granularity):
            raise ContractError("format")
        if not isinstance(self.logical_shape, tuple) or len(self.logical_shape) != 4:
            raise ContractError("shape")
        b, s, h, d = self.logical_shape
        if min(b, s, h, d) <= 0 or not 0 < self.valid <= s:
            raise ContractError("length")
        if self.accum_dtype not in (torch.float32, torch.bfloat16, torch.int32):
            raise ContractError("accumulator")
        packed = self.layout in (Layout.BNSD, Layout.VT)
        length = (s + 255) // 256 * 256 if packed else s
        expected = (b, h, length, d) if packed else self.logical_shape
        if tuple(self.data.shape) != expected or (packed and not self.data.is_contiguous()):
            raise ContractError("layout_mismatch")
        if self.layout == Layout.VT and (self.role != "v" or d != 128 or not self.quantized):
            raise ContractError("v_layout")
        if self.divisor not in (1, 256) or (self.quantized and self.divisor != 1):
            raise ContractError("divisor")
        if not self.quantized:
            if (
                self.dtype not in (torch.float16, torch.bfloat16)
                or self.scale is not None
                or self.granularity != Granularity.NONE
            ):
                raise ContractError("float_storage")
            return
        shapes = {
            Granularity.BLOCK: (b, h, (length + 127) // 128),
            Granularity.HEAD: (h,),
            Granularity.TOKEN: (b, h, length),
            Granularity.TENSOR: (1,),
        }
        z = self.scale
        if (
            z is None
            or tuple(z.shape) != shapes.get(self.granularity)
            or z.dtype != torch.float32
            or not z.is_contiguous()
            or z.device != self.data.device
        ):
            raise ContractError("scale_mismatch")

    def audit_values(self):
        if self.scale is None:
            return
        ok = self.scale.isfinite() & (self.scale > 0)
        if self.layout == Layout.BNSD and self.granularity == Granularity.BLOCK and self.role in ("q", "k"):
            zero = self.data.unflatten(2, (-1, 128)).eq(0).all(dim=-1).all(dim=-1)
            ok = ok | ((self.scale == 0) & zero)
        if not bool(ok.all()):
            raise ContractError("scale_value")

    def metadata(self):
        return dict(
            role=self.role,
            dtype=str(self.dtype),
            quantized=self.quantized,
            producer=self.producer,
            layout=self.layout,
            logical=self.logical_shape,
            physical=tuple(self.data.shape),
            valid=self.valid,
            divisor=self.divisor,
            granularity=self.granularity,
            accum=str(self.accum_dtype),
            scale=None if self.scale is None else (str(self.scale.dtype), tuple(self.scale.shape)),
        )


@dataclass(frozen=True, slots=True)
class LaserInputs:
    q: QuantTensor
    k: QuantTensor
    v: QuantTensor
    qk8: bool
    pv8: bool

    def __post_init__(self):
        q, k, v = self.q, self.k, self.v
        if (q.role, k.role, v.role) != ("q", "k", "v"):
            raise ContractError("role_order")
        if not (q.data.device == k.data.device == v.data.device):
            raise ContractError("device")
        if (
            k.logical_shape != v.logical_shape
            or k.valid != v.valid
            or k.valid != k.logical_shape[1]
            or q.logical_shape[2:] != k.logical_shape[2:]
            or q.logical_shape[0] != 1
            or k.logical_shape[0] != 1
            or not 1 <= q.logical_shape[2] <= 56
            or q.logical_shape[3] != 128
            or max(q.logical_shape[1], k.valid) > 131072
        ):
            raise ContractError("geometry")
        for t in (q, k, v):
            is_v = t.role == "v"
            low = self.pv8 if is_v else self.qk8
            dt = torch.int8 if low else (torch.float16 if is_v else torch.bfloat16)
            gran = (Granularity.HEAD if is_v else Granularity.BLOCK) if low else Granularity.NONE
            layout = Layout.VT if low and is_v else Layout.BNSD
            if (
                t.dtype != dt
                or t.granularity != gran
                or t.layout != layout
                or t.divisor != (1 if low else 256)
                or t.producer != Producer.PACK
                or t.accum_dtype != (torch.int32 if low else torch.float32)
            ):
                raise ContractError("consumer_contract")
        if not self.qk8 and not self.pv8:
            raise ContractError("disabled")

    @property
    def kernel(self):
        return ("LaserPvFuse" if self.qk8 else "LaserPvOnly") if self.pv8 else "LaserTuned"


def bind(q, k, v, n, x, y, z, qs=None, ks=None, vs=None, *, qk8, pv8):
    def item(role, src, data, scale, valid, low):
        vt = role == "v" and low
        gran = Granularity.HEAD if vt else Granularity.BLOCK
        return QuantTensor(
            role,
            data,
            scale,
            tuple(src.shape),
            valid,
            Layout.VT if vt else Layout.BNSD,
            gran if low else Granularity.NONE,
            Producer.PACK,
            torch.int32 if low else torch.float32,
            1 if low else 256,
        )

    return LaserInputs(
        item("q", q, x, qs, n, qk8), item("k", k, y, ks, k.size(1), qk8), item("v", v, z, vs, v.size(1), pv8), qk8, pv8
    )


def shard_scales(t: QuantTensor, world: int, rank: int, *, global_head_scale=False):
    """Reference send slice, not a collective. Receiver concatenates token axes in source order."""
    b, s, h, d = t.logical_shape
    if t.layout not in (Layout.COMM, Layout.BSND) or not t.quantized or t.valid != s:
        raise ContractError("comm_layout")
    if not 0 <= rank < world or h % world:
        raise ContractError("head_partition")
    if t.granularity == Granularity.BLOCK and s % 128:
        raise ContractError("block_boundary")
    start = rank * (h // world)
    if t.scale is None:
        raise ContractError("missing_scale")
    if t.granularity == Granularity.HEAD and global_head_scale:
        return t.scale.narrow(0, start, h // world).contiguous()
    if t.granularity not in (Granularity.TOKEN, Granularity.BLOCK):
        raise ContractError("global_scale_required")
    return t.scale.narrow(1, start, h // world).contiguous()


def validate_rope(before: QuantTensor, after: QuantTensor, *, inherit=False):
    """Require explicit opt-in for a reused scale. Numerical suitability is producer-owned."""
    if (
        before.role not in ("q", "k")
        or before.role != after.role
        or after.producer != Producer.ROPE
        or before.logical_shape != after.logical_shape
        or before.valid != after.valid
        or before.data.device != after.data.device
        or not after.quantized
    ):
        raise ContractError("rope_contract")
    if before.scale is not None:
        if after.scale is None:
            raise ContractError("missing_scale")
        same = before.scale.data_ptr() == after.scale.data_ptr()
        if same != inherit or (inherit and before.granularity != after.granularity):
            raise ContractError("rope_scale_policy")
    elif inherit:
        raise ContractError("rope_scale_policy")

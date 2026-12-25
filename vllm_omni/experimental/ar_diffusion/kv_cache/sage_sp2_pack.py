# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Transient Sage SM90 packing from the 160-row BF16 LingBot cache."""

from functools import cache
from importlib import import_module

from vllm.triton_utils import HAS_TRITON, tl, tldevice, triton


@cache
def _value_packer():
    if not HAS_TRITON:
        raise RuntimeError("LingBot SP2 Sage value packing requires Triton Gluon.")
    try:
        gluon = import_module("triton.experimental.gluon")
    except ImportError as exc:
        raise RuntimeError("LingBot SP2 Sage value packing requires Triton Gluon.") from exc
    gl = gluon.language

    @gluon.jit
    def pack_v(
        V,
        Table,
        Out,
        N: tl.constexpr,
        Padded: tl.constexpr,
        Heads: tl.constexpr,
        BlockRows: tl.constexpr,
        BlockDim: tl.constexpr,
        LoadLayout: tl.constexpr,
        StoreLayout: tl.constexpr,
    ):
        tile = gl.program_id(0)
        head = gl.program_id(1)
        dim_tile = gl.program_id(2)

        rows = gl.arange(0, BlockRows, layout=gl.SliceLayout(1, LoadLayout))
        dims = gl.arange(0, BlockDim, layout=gl.SliceLayout(0, LoadLayout))
        logical = tile * BlockRows + ((rows & 12) >> 1) + ((rows & 2) << 2) + (rows & ~14)
        page = gl.load(Table + tile // 5, tile * BlockRows < N, other=0)
        physical = page * 160 + logical % 160
        x = gl.load(
            V + physical[:, None] * (Heads * 128) + head * 128 + dim_tile * BlockDim + dims[None, :],
            logical[:, None] < N,
            other=0,
        )
        x = gl.convert_layout(x.to(gl.float32).to(gl.float8e4nv), StoreLayout)

        out_rows = gl.arange(0, BlockRows, layout=gl.SliceLayout(1, StoreLayout))
        out_dims = gl.arange(0, BlockDim, layout=gl.SliceLayout(0, StoreLayout))
        out_row = tile * BlockRows + out_rows
        out_dim = dim_tile * BlockDim + out_dims
        gl.store(Out + (out_dim[None, :] * Heads + head) * Padded + out_row[:, None], x)

    load = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    store = gl.BlockedLayout([4, 1], [8, 4], [1, 4], [0, 1])
    return pack_v, load, store


@triton.jit
def pack_k(K, Table, Out, Scale, N: tl.constexpr, Heads: tl.constexpr):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    rows = tile * 128 + tl.arange(0, 128)
    dims = tl.arange(0, 128)
    page = tl.load(Table + rows // 160, rows < N, other=0)
    physical = page * 160 + rows % 160
    x = tl.load(
        K + physical[:, None] * (Heads * 128) + head * 128 + dims[None, :],
        rows[:, None] < N,
        other=0,
    ).to(tl.float32)
    maximum = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1.0e-7)
    codes = tldevice.rint(x * (127.0 / maximum)).to(tl.int8)
    tl.store(
        Out + rows[:, None] * (Heads * 128) + head * 128 + dims[None, :],
        codes,
        rows[:, None] < N,
    )
    tl.store(Scale + head * triton.cdiv(N, 128) + tile, maximum / 127.0)


def v_configurations():
    _, load, store = _value_packer()
    return {"32x128w4": (32, 128, 4, load, store)}


def launch_v(value, table, out, n, configuration):
    pack_v, _, _ = _value_packer()
    rows, dim, warps, load, store = configuration
    heads, padded = value.size(2), out.size(-1)
    pack_v[(padded // rows, heads, 128 // dim)](
        value,
        table,
        out,
        n,
        padded,
        heads,
        rows,
        dim,
        load,
        store,
        num_warps=warps,
    )


def launch_k(key, table, out, scales, n, warps):
    heads = key.size(2)
    pack_k[(triton.cdiv(n, 128), heads)](key, table, out, scales, n, heads, num_warps=warps)

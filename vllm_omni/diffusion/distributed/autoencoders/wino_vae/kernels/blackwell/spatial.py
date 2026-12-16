# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Spatial Winograd F(4x4, 3x3) for the frame-pair convs on Blackwell (sm100): input transform,
one batched tcgen05 GEMM over the 36 coordinates of every component (fp16 in, fp32 accumulate,
fp16 out; :mod:`.dense_gemm_persistent`),
output transform. Interpolation points (0, +-3/2, +-5/8, inf). :func:`spatial_filters`
transforms a conv's filters.

The fused F(2,3)-horizontal / direct-vertical conv for the 256-output-channel level lives in
:mod:`.fused_conv`; :func:`wino_spatial_conv_fused` is its per-component entry point.
"""

from __future__ import annotations

import functools

import torch
from vllm.logger import init_logger

from ...operands import check_aligned, check_device

logger = init_logger(__name__)


@functools.cache
def sm100_wino_available() -> bool:
    """Blackwell (sm100) and ``nvidia-cutlass-dsl`` installed with the sm100 pipeline pieces. Without them the
    portable cuBLAS path runs; a DSL that is installed but lacks those pieces says so once."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        return False
    try:
        import cutlass.cute  # noqa: F401
    except ImportError:
        return False
    try:
        from . import (  # noqa: F401
            dense_gemm_persistent,  # noqa: F401
            fused_conv,
            transforms,
        )
    except ImportError as exc:
        logger.warning("WinoVae: the Blackwell spatial Winograd kernels are unavailable, using cuBLAS: %s", exc)
        return False
    return True


def spatial_filters(g: list[torch.Tensor]) -> torch.Tensor:
    """``U [36, components, Cout, Cin]`` fp16: ``G g G^T`` per component filter ``g[k]
    [Cout, Cin, 3, 3]`` (fp32 math, rounded once), batch index ``coord * components + k``."""
    from ...wino_tables import SPATIAL_WINO

    comps = len(g)
    cout, cin = g[0].shape[:2]
    gmat = torch.tensor(SPATIAL_WINO[4]["G"], dtype=torch.float32, device=g[0].device)
    u = torch.einsum("ia,kocab,jb->ijkoc", gmat, torch.stack(g).float(), gmat)
    return u.reshape(36, comps, cout, cin).to(torch.float16).contiguous()


def spatial_eligible(cin: int, cout: int, width: int) -> bool:
    """Shapes :func:`wino_spatial_conv` accepts: K tiles of 64 input channels, 256-row Cout
    tiles, 4-pixel tile columns."""
    return cin % 64 == 0 and cout % 256 == 0 and width % 4 == 0


def wino_spatial_conv(d: torch.Tensor, u: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """3x3 conv (padding 1) of the component inputs by their filters: ``D [components, pairs,
    H*W, Cin]`` (bf16 or fp16) -> ``M [components, pairs, H*W, Cout]`` (bias-free, in ``D``'s
    dtype), ``u`` from :func:`spatial_filters`. ``width`` must be a multiple of 4."""
    _check_components(d, height, width)
    comps, pairs, positions, cin = d.shape
    cout = u.shape[2]
    if u.dtype != torch.float16 or u.dim() != 4 or tuple(u.shape[:2]) != (36, comps) or u.shape[3] != cin:
        raise ValueError(f"u must be spatial_filters' fp16 [36, {comps}, Cout, {cin}], got {list(u.shape)}")
    if not u.is_contiguous() or width % 4:
        raise ValueError("u must be contiguous and the width a multiple of 4")
    check_device(d.device, d=d, u=u)
    check_aligned(16, d=d, u=u)
    x = d.view(comps * pairs, height, width, cin)
    y = torch.empty((comps * pairs, height, width, cout), dtype=d.dtype, device=d.device)
    _run(x, u, y, comps, pairs)
    return y.view(comps, pairs, positions, cout)


# Compiled kernels. The transforms bake shapes, strides and dtypes into the code; the GEMM takes
# dynamic layouts and bakes the N tile and the device's active-cluster count.
_transforms: dict = {}
_gemms: dict = {}
_GEMM_N_TILES = (256, 224, 192)


def _transform(name: str, jit_fn, tensors: list[torch.Tensor], consts: tuple):
    """The launcher of a transform kernel for these tensors, compiled on first use."""
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    key = (
        name,
        tensors[0].device.index,
        *((tuple(t.shape), t.stride(), t.dtype) for t in tensors),
        *consts,
    )
    args = [from_dlpack(t, assumed_align=16) for t in tensors]
    fn = _transforms.get(key)
    if fn is None:
        fn = cute.compile(jit_fn, *args, *consts, make_fake_stream())
        _transforms[key] = fn
    return lambda stream: fn(*args, stream)


def _gemm_n_tile(tiles: int) -> int:
    """GEMM N tile over the Winograd tiles: least padding, ties to the larger tile."""
    return min(_GEMM_N_TILES, key=lambda n: (-(-tiles // n) * n, -n))


def _gemm(a, b, c, n_tile: int, device: int, dtypes: tuple):
    """The batched GEMM ``C[l] = A[l] B[l]^T`` (M = Cout, N = tiles, K = Cin, batched over the
    coordinates x components) on the static persistent schedule, compiled once per device, N
    tile and dtypes."""
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass.cute.runtime import make_fake_stream

    from .dense_gemm_persistent import (
        PersistentDenseGemmKernel,
    )

    key = (device, n_tile, dtypes)
    fn = _gemms.get(key)
    if fn is None:
        max_clusters = utils.HardwareInfo().get_max_active_clusters(2)
        op = PersistentDenseGemmKernel(
            acc_dtype=cutlass.Float32,
            use_2cta_instrs=True,
            mma_tiler_mn=(256, n_tile),
            cluster_shape_mn=(2, 1),
        )
        fn = cute.compile(op, a, b, c, max_clusters, make_fake_stream())
        _gemms[key] = fn
    return fn


def _run(x: torch.Tensor, u: torch.Tensor, y: torch.Tensor, comps: int, pairs: int) -> None:
    from cutlass.cute.runtime import from_dlpack

    from ..common import current_stream
    from . import transforms

    frames, height, width, cin = x.shape
    cout = u.shape[2]
    tiles = transforms.num_tiles(pairs, height, width)
    dev = x.device
    v = torch.empty((36, comps * tiles, cin), dtype=torch.float16, device=dev)
    m = torch.empty((36, comps * tiles, cout), dtype=torch.float16, device=dev)
    stream = current_stream(dev.index)
    _transform("in", transforms.in_xform, [x, v], (frames, height, width, cin))(stream)
    a = from_dlpack(u.view(36 * comps, cout, cin).permute(1, 2, 0), assumed_align=16)
    b = from_dlpack(v.view(36 * comps, tiles, cin).permute(1, 2, 0), assumed_align=16)
    c = from_dlpack(m.view(36 * comps, tiles, cout).permute(2, 1, 0), assumed_align=16)
    a = a.mark_layout_dynamic(leading_dim=1)
    b = b.mark_layout_dynamic(leading_dim=1)
    c = c.mark_layout_dynamic(leading_dim=0)
    gemm = _gemm(a, b, c, _gemm_n_tile(tiles), dev.index, (u.dtype, v.dtype, m.dtype))
    gemm(a, b, c, stream)
    _transform("out", transforms.out_xform, [m, y], (frames, height, width, cout))(stream)


def _check_components(d: torch.Tensor, height: int, width: int) -> None:
    """``D`` is a contiguous bf16 / fp16 ``[components, pairs, height * width, Cin]`` (the launchers view it as
    frames)."""
    if d.dim() != 4 or d.dtype not in (torch.bfloat16, torch.float16) or not d.is_contiguous():
        raise ValueError("d must be a contiguous bf16 or fp16 [components, pairs, H*W, Cin] tensor")
    if d.shape[2] != height * width:
        raise ValueError(f"d holds {d.shape[2]} positions per frame, not {height} x {width}")


def fused_eligible(cin: int, cout: int, height: int, width: int) -> bool:
    """Shapes the fused conv covers (:func:`fused_conv.supports`)."""
    from . import fused_conv

    return fused_conv.supports(cin, cout, height, width)


def fused_filters(g: list[torch.Tensor]) -> list[torch.Tensor]:
    """Transformed filters for :func:`wino_spatial_conv_fused`, one per component filter
    ``g[k] [Cout, Cin, 3, 3]``."""
    from . import fused_conv

    return [fused_conv.prepare(gk.contiguous().to(torch.bfloat16)) for gk in g]


def wino_spatial_conv_fused(d: torch.Tensor, filters: list[torch.Tensor], height: int, width: int) -> torch.Tensor:
    """The fused F(2,3)-horizontal / direct-vertical 3x3 conv per component: ``D [components,
    pairs, H*W, Cin]`` (bf16 or fp16) -> ``M [components, pairs, H*W, 256]`` in ``D``'s dtype,
    one stacked buffer (the consumer norm kernel reads the components at one stride)."""
    from . import fused_conv

    _check_components(d, height, width)
    comps, pairs, positions, cin = d.shape
    if len(filters) != comps:
        raise ValueError(f"{comps} components need {comps} filters, got {len(filters)}")
    cout = filters[0].shape[0]
    y = torch.empty((comps, pairs, height, width, cout), dtype=d.dtype, device=d.device)
    x = d.view(comps, pairs, height, width, cin)
    for k in range(comps):
        fused_conv.run_prepared(x[k], filters[k], y[k])
    return y.view(comps, pairs, positions, cout)

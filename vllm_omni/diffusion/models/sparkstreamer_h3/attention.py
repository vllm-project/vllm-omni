# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# Chunk-causal attention, camera and layout arithmetic adapted from SolarWM,
# Copyright 2026 SolarWM Contributors (Apache-2.0).
# Camera projective arithmetic also derives from PRoPE, Copyright (c) Authors of
# "PRoPE: Projective Positional Encoding for Multiview Transformers" (MIT; text in NOTICE).
# ruff: noqa: N803

from __future__ import annotations

import atexit as _atexit
import contextlib
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from . import cache as _cache_mod
from .rola import SparkARServingRoLa

if TYPE_CHECKING:
    from .config import SparkStreamerConfig
    from .transformer import SparkARPackedLayout

logger = init_logger(__name__)


def is_writing() -> bool:
    from .pipeline import is_writing as _is_writing

    return _is_writing()


_ENABLED: bool = False
_ACTIVE_PREFIX = 0


def set_active_prefix_rows(rows: int) -> None:
    global _ACTIVE_PREFIX
    _ACTIVE_PREFIX = int(rows)


def install_prefix_mlp_cache(transformer: nn.Module) -> dict[str, Any]:
    blocks = list(getattr(transformer, "blocks", []) or [])
    if not _ENABLED or not blocks:
        return {"enabled": False, "blocks": 0}
    stores: list[dict[str, Any]] = []
    for block in blocks:
        mlp = getattr(block, "mlp", None)
        if mlp is None:
            raise ValueError("prefix MLP cache requires blocks with an mlp child")
        if getattr(mlp, "_sparkar_prefix_store", None) is not None:
            stores.append(mlp._sparkar_prefix_store)
            continue
        original = mlp.forward
        store: dict[tuple[int, bool], torch.Tensor] = {}

        def forward(x: torch.Tensor, _original=original, _store=store):
            prefix = _ACTIVE_PREFIX
            if prefix <= 0 or x.ndim != 2 or x.shape[0] <= prefix:
                return _original(x)
            key = (prefix, is_writing())
            cached = _store.get(key)
            if cached is None or cached.shape[1] != x.shape[1] or cached.dtype != x.dtype or cached.device != x.device:
                out = _original(x)
                _store[key] = out[:prefix].clone()
                return out
            tail = _original(x[prefix:])
            return torch.cat((cached, tail), dim=0)

        mlp.forward = forward
        mlp._sparkar_prefix_store = store
        stores.append(store)
    transformer._sparkar_prefix_stores = stores
    return {"enabled": True, "blocks": len(stores)}


def reset_prefix_mlp_cache(transformer: nn.Module) -> None:
    for store in getattr(transformer, "_sparkar_prefix_stores", []) or []:
        store.clear()


def prefix_mlp_cache_bytes(transformer: nn.Module) -> int:
    stores = getattr(transformer, "_sparkar_prefix_stores", []) or []
    return sum(v.numel() * v.element_size() for store in stores for v in store.values())


_SEGMENT_ENABLED: bool = False
_SEGMENTS: dict[tuple[int, int, bool], torch.Tensor] = {}


def cached_segment(layer: int, segment: int, build) -> torch.Tensor:
    if not _SEGMENT_ENABLED:
        return build()
    key = (int(layer), int(segment), is_writing())
    value = _SEGMENTS.get(key)
    if value is None:
        value = build()
        _SEGMENTS[key] = value
    return value


def reset_segment_cache() -> None:
    _SEGMENTS.clear()


def segment_cache_bytes() -> int:
    return sum(t.numel() * t.element_size() for t in _SEGMENTS.values())


_VISIBLE_ENABLED: bool = False
_VISIBLE: dict[int, dict[str, Any]] = {}


def visible_window(
    layer: int,
    chunk_index: int,
    *,
    prefix_key,
    history_keys,
    current_key,
    prefix_value,
    history_values,
    current_value,
):
    if not _VISIBLE_ENABLED:
        return (
            torch.cat([prefix_key, *history_keys, current_key], dim=1),
            torch.cat([prefix_value, *history_values, current_value], dim=1),
        )
    total = prefix_key.shape[1] + sum(part.shape[1] for part in history_keys) + current_key.shape[1]
    head = total - current_key.shape[1]
    entry = _VISIBLE.get(layer)
    if (
        entry is None
        or entry["total"] != total
        or entry["key"].shape != (prefix_key.shape[0], total, prefix_key.shape[2], prefix_key.shape[3])
        or entry["key"].dtype != prefix_key.dtype
    ):
        entry = {
            "key": torch.empty(
                (prefix_key.shape[0], total, prefix_key.shape[2], prefix_key.shape[3]),
                device=prefix_key.device,
                dtype=prefix_key.dtype,
            ),
            "value": torch.empty(
                (prefix_value.shape[0], total, prefix_value.shape[2], prefix_value.shape[3]),
                device=prefix_value.device,
                dtype=prefix_value.dtype,
            ),
            "total": total,
            "chunk": -1,
        }
        _VISIBLE[layer] = entry
    if entry["chunk"] != chunk_index:
        for buf, first, parts in (
            (entry["key"], prefix_key, history_keys),
            (entry["value"], prefix_value, history_values),
        ):
            offset = 0
            for piece in (first, *parts):
                width = piece.shape[1]
                buf[:, offset : offset + width] = piece
                offset += width
        entry["chunk"] = chunk_index
    entry["key"][:, head:] = current_key
    entry["value"][:, head:] = current_value
    return entry["key"], entry["value"]


def reset_visible_window() -> None:
    _VISIBLE.clear()


def visible_window_bytes() -> int:
    return sum(
        e["key"].numel() * e["key"].element_size() + e["value"].numel() * e["value"].element_size()
        for e in _VISIBLE.values()
    )


_BS: int = 8
_WARPS: int = 4


@triton.jit
def _transform(
    X,
    C,
    S,
    M,
    Y,
    N: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    XB: tl.constexpr,
    XH: tl.constexpr,
    XS: tl.constexpr,
    CB: tl.constexpr,
    CI: tl.constexpr,
    CJ: tl.constexpr,
    SILU: tl.constexpr,
    ROPE: tl.constexpr,
    BS: tl.constexpr,
):
    row = tl.program_id(0) * BS + tl.arange(0, BS)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    c = tl.arange(0, 128)
    valid = row < N
    base = b * XB + h * XH + row[:, None] * XS
    x = tl.load(X + base + c[None, :], valid[:, None], 0).to(tl.float32)
    if SILU:
        x = (x * tl.sigmoid(x)).to(Y.dtype.element_ty).to(tl.float32)
    if ROPE:
        partner = tl.where(c < R // 2, c + R // 2, c - R // 2)
        z = tl.load(X + base + partner[None, :], valid[:, None] & (c[None, :] < R), 0).to(tl.float32)
        if SILU:
            z = (z * tl.sigmoid(z)).to(Y.dtype.element_ty).to(tl.float32)
        co = (
            tl.load(C + row[:, None] * R + c[None, :], valid[:, None] & (c[None, :] < R), 0)
            .to(Y.dtype.element_ty)
            .to(tl.float32)
        )
        si = (
            tl.load(S + row[:, None] * R + c[None, :], valid[:, None] & (c[None, :] < R), 0)
            .to(Y.dtype.element_ty)
            .to(tl.float32)
        )
        z = tl.where(c[None, :] < R // 2, -z, z)
        a = (x * co).to(Y.dtype.element_ty).to(tl.float32)
        d = (z * si).to(Y.dtype.element_ty).to(tl.float32)
        x = tl.where(c[None, :] < R, (a + d).to(Y.dtype.element_ty).to(tl.float32), x)
    group = 96 + ((c - 96) // 4) * 4
    acc = tl.full((BS, 128), 0, tl.float32)
    for j in tl.static_range(4):
        z = tl.load(X + base + group[None, :] + j, valid[:, None] & (c[None, :] >= 96), 0).to(tl.float32)
        if SILU:
            z = (z * tl.sigmoid(z)).to(Y.dtype.element_ty).to(tl.float32)
        m = tl.load(
            M + b * CB + row[:, None] * 16 + (c[None, :] % 4) * CI + j * CJ, valid[:, None] & (c[None, :] >= 96), 0
        ).to(tl.float32)
        acc = acc + z * m
    x = tl.where(c[None, :] >= 96, acc, x)
    tl.store(Y + (bh * N + row[:, None]) * 128 + c[None, :], x, valid[:, None])


_CALLS = 0


@_atexit.register
def _report_fused_calls():
    if _CALLS:
        logger.info(f"[fused-transform] calls={_CALLS}")


def fused_rope_prope(x, cos, sin, cam, *, rot=96, silu=False, out=None, rope=True):
    global _CALLS
    _CALLS += 1
    if x.shape[-1] != 128 or cam is None:
        raise ValueError("H3 fused transform requires width128 and camera matrix")
    if x.requires_grad and torch.is_grad_enabled():
        raise RuntimeError("H3 fused transform is inference-only")
    b, h, n, d = x.shape
    if out is None:
        out = torch.empty((b, h, n, d), device=x.device, dtype=x.dtype)
    if cam.stride(1) != 16:
        raise ValueError("camera row stride must be 16")
    _transform[(triton.cdiv(n, _BS), b * h)](
        x,
        cos,
        sin,
        cam,
        out,
        n,
        h,
        rot,
        *x.stride()[:3],
        cam.stride(0),
        cam.stride(2),
        cam.stride(3),
        silu,
        rope,
        _BS,
        num_warps=_WARPS,
        enable_fp_fusion=False,
    )
    return out


def can_fuse(query, rotary, matrix) -> bool:
    if torch.is_grad_enabled() or query.dtype != torch.bfloat16:
        return False
    if query.ndim != 4 or query.shape[-1] != 128:
        return False
    if rotary is None or len(rotary) != 2:
        return False
    cos = rotary[0]
    if cos.shape[-1] != 96 or cos.shape[0] != query.shape[2]:
        return False
    if matrix is None or matrix.stride(1) != 16:
        return False
    return True


@triton.jit
def _gate_fusion(
    S,
    L,
    G,
    B,
    OUT,
    N: tl.constexpr,
    H: tl.constexpr,
    HO: tl.constexpr,
    SB: tl.constexpr,
    SH: tl.constexpr,
    SS: tl.constexpr,
    LB: tl.constexpr,
    LH: tl.constexpr,
    LS: tl.constexpr,
):
    row = tl.program_id(0)
    bh = tl.program_id(1)
    d = tl.arange(0, 128)
    s = tl.load(S + (bh // H) * SB + (bh % H) * SH + row * SS + d).to(tl.float32)
    lr = tl.load(L + (bh // H) * LB + (bh % H) * LH + row * LS + d).to(tl.float32)
    g = tl.load(G + bh * N + row).to(tl.float32)
    bias = tl.load(B + HO + bh % H).to(tl.float32)
    g = (g + bias).to(OUT.dtype.element_ty).to(tl.float32)
    g = tl.sigmoid(g).to(OUT.dtype.element_ty).to(tl.float32)
    sq = (s * s).to(OUT.dtype.element_ty).to(tl.float32)
    mean = (tl.sum(sq, 0) / 128).to(OUT.dtype.element_ty).to(tl.float32)
    scale = tl.sqrt((mean + 1e-5).to(OUT.dtype.element_ty).to(tl.float32)).to(OUT.dtype.element_ty).to(tl.float32)
    z = ((s / scale) + g * lr) * scale
    tl.store(OUT + (bh * N + row) * 128 + d, z)


def fused_gate(sparse, lowrank, logits, bias, head_offset):
    b, h, n, d = sparse.shape
    out = torch.empty_like(sparse)
    _gate_fusion[(n, b * h)](
        sparse,
        lowrank,
        logits,
        bias,
        out,
        n,
        h,
        head_offset,
        *sparse.stride()[:3],
        *lowrank.stride()[:3],
        enable_fp_fusion=False,
    )
    return out


_FAST_BS = 8
_FAST_WARPS = 4


@triton.jit(do_not_specialize=["N"])
def _transform2(
    X,
    C,
    S,
    M,
    Y,
    N,
    XB,
    XH,
    XS,
    YB,
    YH,
    YS,
    CB,
    CI,
    CJ,
    H: tl.constexpr,
    R: tl.constexpr,
    SILU: tl.constexpr,
    ROPE: tl.constexpr,
    BS: tl.constexpr,
):
    bh = tl.program_id(0)
    row = tl.program_id(1) * BS + tl.arange(0, BS)
    b = bh // H
    h = bh % H
    c = tl.arange(0, 128)
    valid = row < N
    base = b * XB + h * XH + row[:, None] * XS
    x = tl.load(X + base + c[None, :], valid[:, None], 0).to(tl.float32)
    if SILU:
        x = (x * tl.sigmoid(x)).to(Y.dtype.element_ty).to(tl.float32)
    if ROPE:
        partner = tl.where(c < R // 2, c + R // 2, c - R // 2)
        z = tl.load(X + base + partner[None, :], valid[:, None] & (c[None, :] < R), 0).to(tl.float32)
        if SILU:
            z = (z * tl.sigmoid(z)).to(Y.dtype.element_ty).to(tl.float32)
        co = (
            tl.load(C + row[:, None] * R + c[None, :], valid[:, None] & (c[None, :] < R), 0)
            .to(Y.dtype.element_ty)
            .to(tl.float32)
        )
        si = (
            tl.load(S + row[:, None] * R + c[None, :], valid[:, None] & (c[None, :] < R), 0)
            .to(Y.dtype.element_ty)
            .to(tl.float32)
        )
        z = tl.where(c[None, :] < R // 2, -z, z)
        a = (x * co).to(Y.dtype.element_ty).to(tl.float32)
        d = (z * si).to(Y.dtype.element_ty).to(tl.float32)
        x = tl.where(c[None, :] < R, (a + d).to(Y.dtype.element_ty).to(tl.float32), x)
    group = 96 + ((c - 96) // 4) * 4
    acc = tl.full((BS, 128), 0, tl.float32)
    for j in tl.static_range(4):
        z = tl.load(X + base + group[None, :] + j, valid[:, None] & (c[None, :] >= 96), 0).to(tl.float32)
        if SILU:
            z = (z * tl.sigmoid(z)).to(Y.dtype.element_ty).to(tl.float32)
        m = tl.load(
            M + b * CB + row[:, None] * 16 + (c[None, :] % 4) * CI + j * CJ, valid[:, None] & (c[None, :] >= 96), 0
        ).to(tl.float32)
        acc = acc + z * m
    x = tl.where(c[None, :] >= 96, acc, x)
    tl.store(Y + b * YB + h * YH + row[:, None] * YS + c[None, :], x, valid[:, None])


def transform_into(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cam: torch.Tensor,
    out: torch.Tensor,
    *,
    rope: bool = True,
    silu: bool = False,
) -> torch.Tensor:
    b, h, n, d = x.shape
    if n == 0:
        return out
    if d != 128 or tuple(out.shape) != (b, h, n, d) or x.stride(3) != 1 or out.stride(3) != 1:
        raise ValueError("transform_into expects matching [B,H,N,128] views with unit channel stride")
    if cam.stride(1) != 16 or (rope and (cos.stride(0) != 96 or cos.stride(1) != 1 or sin.stride() != cos.stride())):
        raise ValueError("transform_into expects [N,96] row-major tables and a stride-16 camera matrix")
    _transform2[(b * h, triton.cdiv(n, _FAST_BS))](
        x,
        cos,
        sin,
        cam,
        out,
        n,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        cam.stride(0),
        cam.stride(2),
        cam.stride(3),
        H=h,
        R=96,
        SILU=silu,
        ROPE=rope,
        BS=_FAST_BS,
        num_warps=_FAST_WARPS,
        enable_fp_fusion=False,
    )
    return out


def prope_matrices(*args, **kwargs):
    from .transformer import prope_matrices as _fn

    return _fn(*args, **kwargs)


def apply_prope_matrices(*args, **kwargs):
    from .transformer import apply_prope_matrices as _fn

    return _fn(*args, **kwargs)


def native_video_position_grid(*args, **kwargs):
    from .transformer import native_video_position_grid as _fn

    return _fn(*args, **kwargs)


_PREFIX_PROBE: bool = False
_PREFIX_FINGERPRINTS: list = []


def _report_prefix_probe() -> None:
    if not _PREFIX_PROBE or not _PREFIX_FINGERPRINTS:
        return
    by_layer: dict[int, list] = {}
    for layer, chunk, k_sum, v_sum, k_first, k_last in _PREFIX_FINGERPRINTS:
        by_layer.setdefault(layer, []).append((chunk, k_sum, v_sum, k_first, k_last))
    unstable = 0
    for layer in sorted(by_layer):
        entries = by_layer[layer]
        base = entries[0][1:]
        for entry in entries[1:]:
            if entry[1:] != base:
                unstable += 1
                logger.info(
                    "[prefix-probe] layer=%d MISMATCH chunk=%s k=%.6f vs %.6f",
                    layer,
                    entry[0],
                    entry[1],
                    base[0],
                )
                break
    total = len(by_layer)
    logger.info(
        "[prefix-probe] layers=%d unstable=%d calls=%d per_layer=%d",
        total,
        unstable,
        len(_PREFIX_FINGERPRINTS),
        len(_PREFIX_FINGERPRINTS) // max(1, total),
    )


_FUSE_ROPE_PROPE: bool = False
_AV_WINDOW_CACHE: str = "auto"
_KV_OFFLOAD_FLAG: bool = False

Rotary = tuple[torch.Tensor, torch.Tensor]

_WINDOW_ROTARY_CACHE: dict[tuple, Rotary] = {}
RawKVEntry = tuple[int, torch.Tensor, torch.Tensor]


class SparkARServingKVCache(Protocol):
    def history(self, layer: int, chunk_index: int) -> Sequence[RawKVEntry]: ...

    def stage(self, layer: int, chunk_index: int, key: torch.Tensor, value: torch.Tensor) -> None: ...


@dataclass(frozen=True)
class SparkARAttentionContext:
    layout: SparkARPackedLayout
    viewmats: torch.Tensor
    intrinsics: torch.Tensor
    chunk_index: int
    cache: SparkARServingKVCache
    commit_cache: bool = False
    prefix_rotary: Rotary | None = None
    window_rotaries: dict[int, Rotary] | None = None
    prefix_view: torch.Tensor | None = None
    prefix_intrinsics: torch.Tensor | None = None
    segment_cameras: tuple[tuple[torch.Tensor, torch.Tensor], ...] | None = None
    prope_matrices: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...] | None = None
    rola: SparkARServingRoLa | None = None
    rola_head_offset: int = 0
    av_plan: Any = None
    av_window: tuple | None = None
    av_audio_rotary: Rotary | None = None


def prepare_sparkar_rotaries(
    control: SparkARAttentionContext,
    rope: Callable[[torch.Tensor], torch.Tensor],
    *,
    dtype: torch.dtype | None = None,
):
    layout = control.layout
    device = layout.position_ids.device
    prefix = int(layout.condition_indices.numel()) + int(layout.audio_indices.numel())
    condition_rows = int(layout.condition_indices.numel())
    rows_per_frame = int(layout.rows_per_video_frame)
    if control.av_plan is not None:
        return _prepare_av(control, rope, dtype=dtype)

    def rotary(positions: torch.Tensor) -> Rotary:
        frequencies = rope(positions.unsqueeze(0))
        return frequencies.cos(), frequencies.sin()

    index = control.chunk_index
    first = max(0, index - _cache_mod.HISTORY_CHUNKS)
    local_frames = (index - first + 1) * 5
    origin = float(layout.text_indices.numel())
    cache_key = (
        local_frames,
        layout.latent_height,
        layout.latent_width,
        layout.patch_size,
        origin,
        str(device),
    )
    rotations = {local_frames: _WINDOW_ROTARY_CACHE.get(cache_key)}
    if rotations[local_frames] is None:
        positions = native_video_position_grid(
            local_frames,
            layout.latent_height,
            layout.latent_width,
            patch_size=layout.patch_size,
            origin=origin,
            device=device,
        )
        rotations[local_frames] = rotary(positions)
        _WINDOW_ROTARY_CACHE[cache_key] = rotations[local_frames]

    prefix_view = torch.eye(4, device=device, dtype=torch.float32).repeat(1, prefix, 1, 1)
    prefix_intrinsics = torch.eye(3, device=device, dtype=torch.float32).repeat(1, prefix, 1, 1)
    anchor_rows = layout.condition_video_indices.to(device=device, dtype=torch.long)
    prefix_view[:, anchor_rows] = control.viewmats[:, :1].to(device=device)
    prefix_intrinsics[:, anchor_rows] = control.intrinsics[:, :1].to(device=device)

    def camera_for_frames(start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            control.viewmats[:, 1 + start : 1 + stop].to(device).repeat_interleave(rows_per_frame, dim=1),
            control.intrinsics[:, 1 + start : 1 + stop].to(device).repeat_interleave(rows_per_frame, dim=1),
        )

    condition_camera = (prefix_view[:, :condition_rows], prefix_intrinsics[:, :condition_rows])
    prefix_camera = (prefix_view, prefix_intrinsics)
    window_camera = camera_for_frames(first * 5, (index + 1) * 5)
    current_camera = camera_for_frames(index * 5, (index + 1) * 5)
    key_camera = tuple(torch.cat((p, w), dim=1) for p, w in zip(prefix_camera, window_camera, strict=True))
    segment_cameras = (
        (condition_camera, condition_camera),
        ((prefix_view[:, condition_rows:prefix], prefix_intrinsics[:, condition_rows:prefix]), prefix_camera),
        (current_camera, key_camera),
    )

    build_dtype = dtype if dtype is not None else torch.bfloat16
    matrices = tuple(prope_matrices(qc[0], kc[0], build_dtype) for qc, kc in segment_cameras)
    return replace(
        control,
        prefix_rotary=rotary(layout.position_ids[:prefix]),
        window_rotaries=rotations,
        prefix_view=prefix_view,
        prefix_intrinsics=prefix_intrinsics,
        segment_cameras=segment_cameras,
        prope_matrices=matrices,
    )


def _prepare_av(
    control: SparkARAttentionContext,
    rope: Callable[[torch.Tensor], torch.Tensor],
    *,
    dtype: torch.dtype | None = None,
) -> SparkARAttentionContext:
    from .transformer import audio_positions

    layout = control.layout
    device = layout.position_ids.device
    plan = control.av_plan
    condition_rows = int(layout.condition_indices.numel())
    own_rows = int(layout.audio_indices.numel())
    rows_per_frame = int(layout.rows_per_video_frame)
    index = control.chunk_index
    if own_rows != 2 * int(plan.latents(index).numel()):
        raise ValueError(
            f"SparkStreamer AV chunk {index} carries {own_rows} audio rows, its plan {2 * plan.latents(index).numel()}"
        )

    def rotary(positions: torch.Tensor) -> Rotary:
        frequencies = rope(positions.unsqueeze(0))
        return frequencies.cos(), frequencies.sin()

    first, kept = plan.window(index, _cache_mod.HISTORY_CHUNKS)
    local_frames = (index - first + 1) * 5
    origin = float(layout.text_indices.numel())
    video_grid = native_video_position_grid(
        local_frames,
        layout.latent_height,
        layout.latent_width,
        patch_size=layout.patch_size,
        origin=origin,
        device=device,
    )
    width_grid = video_grid[:rows_per_frame, 2]
    window_rows = []
    blocks = []
    for earlier, rows in kept:
        latents = plan.row_latents(plan.latents(earlier))
        latents = latents if rows is None else latents[rows]
        window_rows.append(latents)
        blocks.append(int(latents.numel()))
    own = plan.row_latents(plan.latents(index))
    window_rows.append(own)
    blocks.append(int(own.numel()))
    positions = audio_positions(
        torch.cat(window_rows).to(device),
        num_text=int(origin),
        first_chunk=first,
        width_first=float(width_grid[0]),
        width_last=float(width_grid[-1]),
        channel_rows=tuple(blocks),
    )
    audio_keys = int(positions.shape[0])

    prefix_view = torch.eye(4, device=device, dtype=torch.float32).repeat(1, condition_rows, 1, 1)
    prefix_intrinsics = torch.eye(3, device=device, dtype=torch.float32).repeat(1, condition_rows, 1, 1)
    anchor_rows = layout.condition_video_indices.to(device=device, dtype=torch.long)
    prefix_view[:, anchor_rows] = control.viewmats[:, :1].to(device=device)
    prefix_intrinsics[:, anchor_rows] = control.intrinsics[:, :1].to(device=device)

    def camera_for_frames(start: int, stop: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            control.viewmats[:, 1 + start : 1 + stop].to(device).repeat_interleave(rows_per_frame, dim=1),
            control.intrinsics[:, 1 + start : 1 + stop].to(device).repeat_interleave(rows_per_frame, dim=1),
        )

    def identity(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.eye(4, device=device, dtype=torch.float32).repeat(1, rows, 1, 1),
            torch.eye(3, device=device, dtype=torch.float32).repeat(1, rows, 1, 1),
        )

    condition_camera = (prefix_view, prefix_intrinsics)
    window_camera = camera_for_frames(first * 5, (index + 1) * 5)
    current_camera = camera_for_frames(index * 5, (index + 1) * 5)
    key_camera = tuple(
        torch.cat(parts, dim=1) for parts in zip(condition_camera, identity(audio_keys), window_camera, strict=True)
    )
    segment_cameras = (
        (condition_camera, condition_camera),
        (identity(own_rows), key_camera),
        (current_camera, key_camera),
    )
    build_dtype = dtype if dtype is not None else torch.bfloat16
    m0 = prope_matrices(segment_cameras[0][0][0], segment_cameras[0][1][0], build_dtype)
    m1 = prope_matrices(segment_cameras[1][0][0], segment_cameras[1][1][0], build_dtype)
    m2_q, _, m2_o = prope_matrices(segment_cameras[2][0][0], segment_cameras[2][0][0], build_dtype)
    matrices = (m0, m1, (m2_q, m1[1], m2_o))
    return replace(
        control,
        prefix_rotary=rotary(layout.position_ids[:condition_rows]),
        window_rotaries={local_frames: rotary(video_grid)},
        prefix_view=prefix_view,
        prefix_intrinsics=prefix_intrinsics,
        segment_cameras=segment_cameras,
        prope_matrices=matrices,
        av_window=tuple(kept),
        av_audio_rotary=rotary(positions),
    )


def apply_mm_rope(hidden: torch.Tensor, rotary: Rotary) -> torch.Tensor:
    cos, sin = rotary
    rotary_dim = cos.shape[-1]
    if cos.shape != sin.shape or cos.shape[0] != hidden.shape[1] or rotary_dim > hidden.shape[-1]:
        raise ValueError("SparkStreamer MM-RoPE shape does not match its attention segment")
    if rotary_dim % 2:
        raise ValueError("SparkStreamer MM-RoPE requires an even rotary dimension")
    selected, passthrough = hidden[..., :rotary_dim], hidden[..., rotary_dim:]
    first, second = selected.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    cos = cos.to(device=hidden.device, dtype=hidden.dtype)[None, :, None, :]
    sin = sin.to(device=hidden.device, dtype=hidden.dtype)[None, :, None, :]
    return torch.cat((selected * cos + rotated * sin, passthrough), dim=-1).contiguous()


def _slice_rotary(rotary: Rotary, start: int, stop: int) -> Rotary:
    return rotary[0][start:stop], rotary[1][start:stop]


def _cat_rotary(first: Rotary, second: Rotary) -> Rotary:
    return torch.cat((first[0], second[0])), torch.cat((first[1], second[1]))


def _sdpa(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), dropout_p=0.0, is_causal=False
    ).transpose(1, 2)


def _av_window_cache_enabled(device: torch.device) -> bool:
    raw = _AV_WINDOW_CACHE
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_properties(device).total_memory >= 64 * (1024**3)


def _av_window_kv(
    fast,
    layer: int,
    index: int,
    *,
    cond_k: torch.Tensor,
    cond_v: torch.Tensor,
    audio_keys: list[torch.Tensor],
    audio_values: list[torch.Tensor],
    own_key: torch.Tensor,
    own_value: torch.Tensor,
    history: list[tuple[int, torch.Tensor, torch.Tensor]],
    current_key: torch.Tensor,
    current_value: torch.Tensor,
    key_rotary: Rotary,
    cam: torch.Tensor,
    rola_mod,
    need_k_lr: bool,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor | None]:
    cond_rows = cond_k.shape[1]
    hist_audio_rows = sum(part.shape[1] for part in audio_keys)
    own_rows = own_key.shape[1]
    prefix_rows = cond_rows + hist_audio_rows + own_rows
    hist_video_rows = sum(entry[1].shape[1] for entry in history)
    cur_rows = current_key.shape[1]
    total_rows = prefix_rows + hist_video_rows + cur_rows

    cur_role = bool(role(fast))
    heads = cond_k.shape[2]
    key_cos, key_sin = key_rotary[0], key_rotary[1]
    entry = fast.av_windows.get(layer)
    if (
        entry is None
        or entry["width"] != total_rows
        or entry["k"].dtype != cond_k.dtype
        or entry["k"].device != cond_k.device
    ):
        shape = (1, heads, total_rows, 128)
        entry = {
            "k": torch.empty(shape, device=cond_k.device, dtype=cond_k.dtype),
            "v": torch.empty(shape, device=cond_k.device, dtype=cond_k.dtype),
            "k_lr": None,
            "kv_lr_frozen": None,
            "width": total_rows,
            "chunk": -1,
            "cond_role": None,
            "k_lr_key": None,
        }
        fast.av_windows[layer] = entry

    k_buf, v_buf = entry["k"], entry["v"]
    cond_sig = (cur_role, cond_k.data_ptr(), cond_v.data_ptr())
    if entry["cond_role"] != cond_sig:
        transform_into(
            cond_k.transpose(1, 2),
            key_cos[:cond_rows],
            key_sin[:cond_rows],
            cam[:, :cond_rows],
            k_buf[:, :, :cond_rows],
        )
        transform_into(
            cond_v.transpose(1, 2),
            key_cos[:cond_rows],
            key_sin[:cond_rows],
            cam[:, :cond_rows],
            v_buf[:, :, :cond_rows],
            rope=False,
        )
        entry["cond_role"] = cond_sig

    if entry["chunk"] != index:
        pos = cond_rows
        for ak, av in zip(audio_keys, audio_values):
            n = ak.shape[1]
            if n:
                transform_into(
                    ak.transpose(1, 2),
                    key_cos[pos : pos + n],
                    key_sin[pos : pos + n],
                    cam[:, pos : pos + n],
                    k_buf[:, :, pos : pos + n],
                )
                transform_into(
                    av.transpose(1, 2),
                    key_cos[pos : pos + n],
                    key_sin[pos : pos + n],
                    cam[:, pos : pos + n],
                    v_buf[:, :, pos : pos + n],
                    rope=False,
                )
                pos += n
        pos = prefix_rows
        for _, hk, hv in history:
            n = hk.shape[1]
            if n:
                transform_into(
                    hk.transpose(1, 2),
                    key_cos[pos : pos + n],
                    key_sin[pos : pos + n],
                    cam[:, pos : pos + n],
                    k_buf[:, :, pos : pos + n],
                )
                transform_into(
                    hv.transpose(1, 2),
                    key_cos[pos : pos + n],
                    key_sin[pos : pos + n],
                    cam[:, pos : pos + n],
                    v_buf[:, :, pos : pos + n],
                    rope=False,
                )
                pos += n
        entry["chunk"] = index

    own_start = cond_rows + hist_audio_rows
    if own_rows:
        transform_into(
            own_key.transpose(1, 2),
            key_cos[own_start : own_start + own_rows],
            key_sin[own_start : own_start + own_rows],
            cam[:, own_start : own_start + own_rows],
            k_buf[:, :, own_start : own_start + own_rows],
        )
        transform_into(
            own_value.transpose(1, 2),
            key_cos[own_start : own_start + own_rows],
            key_sin[own_start : own_start + own_rows],
            cam[:, own_start : own_start + own_rows],
            v_buf[:, :, own_start : own_start + own_rows],
            rope=False,
        )
    cur_start = prefix_rows + hist_video_rows
    if cur_rows:
        transform_into(
            current_key.transpose(1, 2),
            key_cos[cur_start : cur_start + cur_rows],
            key_sin[cur_start : cur_start + cur_rows],
            cam[:, cur_start : cur_start + cur_rows],
            k_buf[:, :, cur_start : cur_start + cur_rows],
        )
        transform_into(
            current_value.transpose(1, 2),
            key_cos[cur_start : cur_start + cur_rows],
            key_sin[cur_start : cur_start + cur_rows],
            cam[:, cur_start : cur_start + cur_rows],
            v_buf[:, :, cur_start : cur_start + cur_rows],
            rope=False,
        )

    k_lr_buf: torch.Tensor | None = None
    if need_k_lr and rola_mod is not None:
        k_lr_buf = entry["k_lr"]
        if k_lr_buf is None or k_lr_buf.shape[2] != total_rows or k_lr_buf.dtype != cond_k.dtype:
            k_lr_buf = torch.empty((1, heads, total_rows, 128), device=cond_k.device, dtype=cond_k.dtype)
            entry["k_lr"] = k_lr_buf
            entry["k_lr_key"] = None
        k_lr_key = (index, id(rola_mod), cond_sig)
        if entry["k_lr_key"] != k_lr_key:
            transform_into(
                rola_mod.proj_k(cond_k.transpose(1, 2)),
                key_cos[:cond_rows],
                key_sin[:cond_rows],
                cam[:, :cond_rows],
                k_lr_buf[:, :, :cond_rows],
                silu=True,
            )
            pos = cond_rows
            for ak in audio_keys:
                n = ak.shape[1]
                if n:
                    transform_into(
                        rola_mod.proj_k(ak.transpose(1, 2)),
                        key_cos[pos : pos + n],
                        key_sin[pos : pos + n],
                        cam[:, pos : pos + n],
                        k_lr_buf[:, :, pos : pos + n],
                        silu=True,
                    )
                    pos += n
            pos = prefix_rows
            for _, hk, _ in history:
                n = hk.shape[1]
                if n:
                    transform_into(
                        rola_mod.proj_k(hk.transpose(1, 2)),
                        key_cos[pos : pos + n],
                        key_sin[pos : pos + n],
                        cam[:, pos : pos + n],
                        k_lr_buf[:, :, pos : pos + n],
                        silu=True,
                    )
                    pos += n
            kv_lr_frozen = torch.matmul(
                k_lr_buf[:, :, :own_start].transpose(-2, -1),
                v_buf[:, :, :own_start],
            )
            if hist_video_rows:
                kv_lr_frozen = kv_lr_frozen + torch.matmul(
                    k_lr_buf[:, :, prefix_rows:cur_start].transpose(-2, -1),
                    v_buf[:, :, prefix_rows:cur_start],
                )
            entry["kv_lr_frozen"] = (kv_lr_frozen, own_start, own_rows, cur_start, cur_rows)
            entry["k_lr_key"] = k_lr_key
        if own_rows:
            transform_into(
                rola_mod.proj_k(own_key.transpose(1, 2)),
                key_cos[own_start : own_start + own_rows],
                key_sin[own_start : own_start + own_rows],
                cam[:, own_start : own_start + own_rows],
                k_lr_buf[:, :, own_start : own_start + own_rows],
                silu=True,
            )
        if cur_rows:
            transform_into(
                rola_mod.proj_k(current_key.transpose(1, 2)),
                key_cos[cur_start : cur_start + cur_rows],
                key_sin[cur_start : cur_start + cur_rows],
                cam[:, cur_start : cur_start + cur_rows],
                k_lr_buf[:, :, cur_start : cur_start + cur_rows],
                silu=True,
            )

    return (k_buf, v_buf), k_lr_buf


def _av_groups(
    query,
    key,
    value,
    *,
    control,
    layer,
    calculate,
    segment_matrices,
    outputs,
    condition_key: torch.Tensor | None = None,
    condition_value: torch.Tensor | None = None,
):
    layout = control.layout
    condition_rows = int(layout.condition_indices.numel())
    own_rows = int(layout.audio_indices.numel())
    rows_per_frame = int(layout.rows_per_video_frame)
    index = control.chunk_index
    first = max(0, index - _cache_mod.HISTORY_CHUNKS)
    history = control.cache.history(layer, index)
    audio_history = control.cache.audio_history(layer, index)
    if any(entry[1].device != key.device for entry in history):
        materialize = getattr(control.cache, "history_window", None)
        if materialize is not None:
            history = materialize(layer, index, key.device)
        else:
            history = [(c, k.to(key.device), v.to(key.device)) for c, k, v in history]
    expected_chunks = list(range(first, index))
    if [entry[0] for entry in history] != expected_chunks or [entry[0] for entry in audio_history] != expected_chunks:
        raise RuntimeError(f"SparkStreamer AV raw KV history differs at layer={layer}, chunk={index}")
    kept = dict(control.av_window or ())
    audio_keys, audio_values = [], []
    for chunk, audio_key, audio_value in audio_history:
        rows = kept.get(chunk)
        if rows is not None:
            rows = rows.to(audio_key.device)
            audio_key, audio_value = audio_key[:, rows], audio_value[:, rows]
        audio_keys.append(audio_key)
        audio_values.append(audio_value)
    if condition_key is None:
        video_start = condition_rows + own_rows
        cond_k, cond_v = key[:, :condition_rows], value[:, :condition_rows]
        own_query = query[:, condition_rows:video_start]
        current_query = query[:, video_start:]
        own_key, own_value = key[:, condition_rows:video_start], value[:, condition_rows:video_start]
        current_key, current_value = key[:, video_start:], value[:, video_start:]
    else:
        cond_k, cond_v = condition_key, condition_value
        own_query = query[:, :own_rows]
        current_query = query[:, own_rows:]
        own_key, own_value = key[:, :own_rows], value[:, :own_rows]
        current_key, current_value = key[:, own_rows:], value[:, own_rows:]
    audio_rows = sum(part.shape[1] for part in audio_keys) + own_rows
    if control.av_audio_rotary is None or control.av_audio_rotary[0].shape[0] != audio_rows:
        raise RuntimeError(f"SparkStreamer AV audio window has {audio_rows} rows, its rotary a different count")
    local_frames = (index - first + 1) * 5
    window_rotary = control.window_rotaries[local_frames]
    fast = AV_RUN.get()
    key_rotary = None
    if fast is not None:
        rk = getattr(fast, "av_key_rotary", None)
        if rk is not None and rk[0] == (index, id(layout)):
            key_rotary = rk[1]
    if key_rotary is None:
        condition_rotary = _slice_rotary(control.prefix_rotary, 0, condition_rows)
        key_rotary = _cat_rotary(_cat_rotary(condition_rotary, control.av_audio_rotary), window_rotary)
        if fast is not None:
            fast.av_key_rotary = ((index, id(layout)), key_rotary)
    video_history_rows = sum(entry[1].shape[1] for entry in history)
    total_key_rows = condition_rows + audio_rows + video_history_rows + current_key.shape[1]
    if total_key_rows != key_rotary[0].shape[0]:
        raise RuntimeError("SparkStreamer AV keys and their rotary differ in length")
    own_rotary = _slice_rotary(control.av_audio_rotary, audio_rows - own_rows, audio_rows)
    current_rotary = _slice_rotary(window_rotary, (local_frames - 5) * rows_per_frame, local_frames * rows_per_frame)

    use_rola = control.rola is not None and control.rola.config.enabled and index >= control.rola.config.dense_chunks
    shared_kv: tuple[torch.Tensor, torch.Tensor] | None = None
    shared_k_lr: torch.Tensor | None = None
    shared_kv_lr_frozen: tuple[torch.Tensor, int, int, int, int] | None = None
    visible_key = visible_value = None

    if (
        fast is not None
        and _FUSE_ROPE_PROPE
        and not torch.is_grad_enabled()
        and _av_window_cache_enabled(key.device)
        and key.dtype == torch.bfloat16
        and query.dtype == torch.bfloat16
        and key.shape[-1] == 128
        and key_rotary[0].shape[-1] == 96
        and segment_matrices[1][0].stride(1) == 16
        and segment_matrices[1][1].stride(1) == 16
        and segment_matrices[2][0].stride(1) == 16
        and (not use_rola or control.rola.config.rank == control.rola.head_dim)
    ):
        from .rola import _LOWRANK_ENABLED

        shared_kv, shared_k_lr = _av_window_kv(
            fast,
            layer,
            index,
            cond_k=cond_k,
            cond_v=cond_v,
            audio_keys=audio_keys,
            audio_values=audio_values,
            own_key=own_key,
            own_value=own_value,
            history=history,
            current_key=current_key,
            current_value=current_value,
            key_rotary=key_rotary,
            cam=segment_matrices[1][1],
            rola_mod=control.rola if use_rola else None,
            need_k_lr=use_rola and _LOWRANK_ENABLED,
        )
        if shared_k_lr is not None:
            shared_kv_lr_frozen = fast.av_windows[layer].get("kv_lr_frozen")
    else:
        visible_key = torch.cat((cond_k, *audio_keys, own_key, *(entry[1] for entry in history), current_key), dim=1)
        visible_value = torch.cat(
            (cond_v, *audio_values, own_value, *(entry[2] for entry in history), current_value), dim=1
        )
        if _FUSE_ROPE_PROPE:
            kh = visible_key.transpose(1, 2)
            if can_fuse(kh, key_rotary, segment_matrices[1][1]):
                vh = visible_value.transpose(1, 2)
                shared_kv = (
                    fused_rope_prope(kh, key_rotary[0], key_rotary[1], segment_matrices[1][1], rot=96),
                    fused_rope_prope(vh, key_rotary[0], key_rotary[1], segment_matrices[1][1], rot=96, rope=False),
                )

    outputs.append(
        calculate(
            own_query,
            visible_key,
            visible_value,
            own_rotary,
            key_rotary,
            segment_matrices[1],
            pretransformed_kv=shared_kv,
        )
    )
    if not use_rola:
        outputs.append(
            calculate(
                current_query,
                visible_key,
                visible_value,
                current_rotary,
                key_rotary,
                segment_matrices[2],
                pretransformed_kv=shared_kv,
            )
        )
    else:
        current_camera, key_camera = control.segment_cameras[2]
        prefix_rows = condition_rows + audio_rows
        rola_output = control.rola(
            current_query.transpose(1, 2),
            None if visible_key is None else visible_key.transpose(1, 2),
            None if visible_value is None else visible_value.transpose(1, 2),
            prefix_rows=prefix_rows,
            current_key_start=prefix_rows + video_history_rows,
            head_offset=control.rola_head_offset,
            query_rotary=current_rotary,
            key_rotary=key_rotary,
            query_viewmats=current_camera[0],
            query_k=current_camera[1],
            key_viewmats=key_camera[0],
            key_k=key_camera[1],
            matrices=segment_matrices[2] if _FUSE_ROPE_PROPE else None,
            pretransformed_kv=shared_kv,
            pretransformed_k_lr=shared_k_lr,
            pretransformed_kv_lr_frozen=shared_kv_lr_frozen,
        )
        outputs.append(rola_output.transpose(1, 2))
    if control.commit_cache:
        control.cache.stage(layer, index, current_key, current_value)
        control.cache.stage_audio(layer, index, own_key, own_value)
    return torch.cat(outputs, dim=1)


def _calculator(control: SparkARAttentionContext, dtype: torch.dtype, attend=None):
    attend = _sdpa if attend is None else attend
    if control.segment_cameras is None or control.prope_matrices is None:
        raise ValueError("SparkStreamer camera tables must be prepared before attention")
    if control.prope_matrices[0][0].dtype != dtype:
        segment_matrices = tuple(prope_matrices(qc[0], kc[0], dtype) for qc, kc in control.segment_cameras)
    else:
        segment_matrices = control.prope_matrices

    def calculate(q, k, v, qrotary, krotary, matrices, *, pretransformed_kv=None):
        qh = q.transpose(1, 2)
        kh = None if k is None else k.transpose(1, 2)
        vh = None if v is None else v.transpose(1, 2)
        if (
            _FUSE_ROPE_PROPE
            and can_fuse(qh, qrotary, matrices[0])
            and (pretransformed_kv is not None or can_fuse(kh, krotary, matrices[1]))
        ):
            qh = fused_rope_prope(qh, qrotary[0], qrotary[1], matrices[0], rot=96)
            if pretransformed_kv is not None:
                kh, vh = pretransformed_kv
            else:
                kh = fused_rope_prope(kh, krotary[0], krotary[1], matrices[1], rot=96)
                vh = fused_rope_prope(vh, krotary[0], krotary[1], matrices[1], rot=96, rope=False)
            output = attend(qh.transpose(1, 2), kh.transpose(1, 2), vh.transpose(1, 2))
            fused = fused_rope_prope(output.transpose(1, 2), qrotary[0], qrotary[1], matrices[2], rot=96, rope=False)
            return fused.transpose(1, 2)
        q = apply_mm_rope(q, qrotary)
        k = apply_mm_rope(k, krotary)
        q, k, v, output_basis = apply_prope_matrices(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), matrices)
        output = attend(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return output_basis(output.transpose(1, 2)).transpose(1, 2)

    return calculate, segment_matrices


def av_current_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    control: SparkARAttentionContext,
    layer: int,
    condition_key: torch.Tensor,
    condition_value: torch.Tensor,
) -> torch.Tensor:
    condition_rows = int(control.layout.condition_indices.numel())
    current_rows = int(control.layout.sequence_length) - condition_rows
    if query.shape[1] != current_rows or key.shape != query.shape or value.shape != query.shape:
        raise ValueError(f"SparkStreamer AV fast attention expects [1,{current_rows},H,128] current rows")
    if condition_key.shape[1] != condition_rows or condition_key.shape[2:] != key.shape[2:]:
        raise ValueError("SparkStreamer AV fast attention: recorded condition K/V differ from the layout")
    if control.prefix_rotary is None or control.window_rotaries is None or control.av_plan is None:
        raise ValueError("SparkStreamer AV fast attention needs a prepared chunk-causal AV context")
    if control.commit_cache and torch.is_grad_enabled():
        raise RuntimeError("SparkStreamer raw KV commits require a no-grad clean forward")
    calculate, segment_matrices = _calculator(control, query.dtype)
    return _av_groups(
        query,
        key,
        value,
        control=control,
        layer=layer,
        calculate=calculate,
        segment_matrices=segment_matrices,
        outputs=[],
        condition_key=condition_key,
        condition_value=condition_value,
    )


def sparkar_rollout_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    control: SparkARAttentionContext,
    layer: int,
    attend: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = _sdpa,
) -> torch.Tensor:
    layout = control.layout
    condition_rows = int(layout.condition_indices.numel())
    prefix = condition_rows + int(layout.audio_indices.numel())
    rows_per_frame = int(layout.rows_per_video_frame)
    chunk_rows = 5 * rows_per_frame
    expected = prefix + chunk_rows
    if query.ndim != 4 or query.shape != key.shape or query.shape != value.shape:
        raise ValueError("SparkStreamer attention requires equal [B,S,H,D] Q/K/V tensors")
    if query.shape[0] != 1 or query.shape[1] != expected or query.shape[-1] != 128:
        raise ValueError(f"SparkStreamer attention requires [1,{expected},H,128], got {tuple(query.shape)}")
    if condition_rows <= 0 or rows_per_frame <= 0:
        raise ValueError("SparkStreamer attention requires a nonempty condition prefix and spatial grid")
    if control.chunk_index < 0:
        raise ValueError("SparkStreamer chunk_index must be non-negative")
    if control.prefix_rotary is None or control.window_rotaries is None:
        raise ValueError("SparkStreamer rotaries must be prepared before attention")
    if control.commit_cache and torch.is_grad_enabled():
        raise RuntimeError("SparkStreamer raw KV commits require a no-grad clean forward")
    frames_needed = 1 + (control.chunk_index + 1) * 5
    if (
        control.viewmats.ndim != 4
        or control.intrinsics.ndim != 4
        or control.viewmats.shape[:2] != control.intrinsics.shape[:2]
        or control.viewmats.shape[0] != query.shape[0]
        or control.viewmats.shape[1] < frames_needed
    ):
        raise ValueError("SparkStreamer camera metadata must cover the anchor and current latent chunk")

    calculate, segment_matrices = _calculator(control, query.dtype, attend)
    prefix_rotary = control.prefix_rotary
    if _PREFIX_PROBE:
        with torch.no_grad():
            probe_k = key[:, :condition_rows].float()
            probe_v = value[:, :condition_rows].float()
            _PREFIX_FINGERPRINTS.append(
                (
                    layer,
                    control.chunk_index,
                    float(probe_k.abs().sum()),
                    float(probe_v.abs().sum()),
                    float(probe_k[0, 0].sum()),
                    float(probe_k[0, -1].sum()),
                )
            )
    condition_rotary = _slice_rotary(prefix_rotary, 0, condition_rows)

    outputs = [
        cached_segment(
            layer,
            0,
            lambda: calculate(
                query[:, :condition_rows],
                key[:, :condition_rows],
                value[:, :condition_rows],
                condition_rotary,
                condition_rotary,
                segment_matrices[0],
            ),
        )
    ]
    if control.av_plan is not None:
        return _av_groups(
            query,
            key,
            value,
            control=control,
            layer=layer,
            calculate=calculate,
            segment_matrices=segment_matrices,
            outputs=outputs,
        )
    if prefix > condition_rows:
        outputs.append(
            cached_segment(
                layer,
                1,
                lambda: calculate(
                    query[:, condition_rows:prefix],
                    key[:, :prefix],
                    value[:, :prefix],
                    _slice_rotary(prefix_rotary, condition_rows, prefix),
                    prefix_rotary,
                    segment_matrices[1],
                ),
            )
        )

    index = control.chunk_index
    first = max(0, index - _cache_mod.HISTORY_CHUNKS)
    history = control.cache.history(layer, index)
    if any(entry[1].device != key.device for entry in history):
        materialize = getattr(control.cache, "history_window", None)
        if materialize is not None:
            history = materialize(layer, index, key.device)
        else:
            history = [
                (chunk, entry_key.to(key.device), entry_value.to(value.device))
                for chunk, entry_key, entry_value in history
            ]
    if [entry[0] for entry in history] != list(range(first, index)):
        raise RuntimeError(f"SparkStreamer raw KV history differs at layer={layer}, chunk={index}")
    expected_history_shape = (query.shape[0], chunk_rows, query.shape[2], query.shape[3])
    for _, history_key, history_value in history:
        if (
            history_key.shape != expected_history_shape
            or history_value.shape != expected_history_shape
            or history_key.device != key.device
            or history_value.device != value.device
            or history_key.dtype != key.dtype
            or history_value.dtype != value.dtype
        ):
            raise ValueError("SparkStreamer raw KV history geometry, dtype or device differs from the current chunk")
    history_keys = [entry[1] for entry in history]
    history_values = [entry[2] for entry in history]
    history_rows = sum(part.shape[1] for part in history_keys)
    current_key, current_value = key[:, prefix:], value[:, prefix:]

    visible_key, visible_value = visible_window(
        layer,
        index,
        prefix_key=key[:, :prefix],
        history_keys=history_keys,
        current_key=current_key,
        prefix_value=value[:, :prefix],
        history_values=history_values,
        current_value=current_value,
    )
    local_frames = (index - first + 1) * 5
    rotary = control.window_rotaries[local_frames]
    current_rotary = _slice_rotary(rotary, (local_frames - 5) * rows_per_frame, local_frames * rows_per_frame)
    current_query = query[:, prefix:]
    current_key_rotary = _cat_rotary(prefix_rotary, rotary)
    current_camera, key_camera = control.segment_cameras[2]
    if (
        control.rola is None
        or not control.rola.config.enabled
        or control.chunk_index < control.rola.config.dense_chunks
    ):
        outputs.append(
            calculate(
                current_query,
                visible_key,
                visible_value,
                current_rotary,
                current_key_rotary,
                segment_matrices[2],
            )
        )
    else:
        rola_output = control.rola(
            current_query.transpose(1, 2),
            visible_key.transpose(1, 2),
            visible_value.transpose(1, 2),
            prefix_rows=prefix,
            current_key_start=prefix + history_rows,
            head_offset=control.rola_head_offset,
            query_rotary=current_rotary,
            key_rotary=current_key_rotary,
            query_viewmats=current_camera[0],
            query_k=current_camera[1],
            key_viewmats=key_camera[0],
            key_k=key_camera[1],
            matrices=segment_matrices[2] if _FUSE_ROPE_PROPE else None,
        )
        outputs.append(rola_output.transpose(1, 2))
    if control.commit_cache:
        control.cache.stage(layer, index, current_key, current_value)
    return torch.cat(outputs, dim=1)


ENABLED: bool = False
VAE_GRAPH: bool = True
VAE_SPREAD: bool = True
CAPTURE: str = "warmup"


def apply_runtime_config(cfg: SparkStreamerConfig) -> None:
    global _ENABLED, _SEGMENT_ENABLED, _VISIBLE_ENABLED, _BS, _WARPS
    global _PREFIX_PROBE, _FUSE_ROPE_PROPE, _AV_WINDOW_CACHE, _KV_OFFLOAD_FLAG
    global ENABLED, VAE_GRAPH, VAE_SPREAD, CAPTURE
    _ENABLED = cfg.prefix_mlp_cache
    _SEGMENT_ENABLED = cfg.segment_cache
    _VISIBLE_ENABLED = cfg.visible_buffer
    _BS = cfg.fused_bs
    _WARPS = cfg.fused_warps
    _PREFIX_PROBE = cfg.prefix_probe
    _FUSE_ROPE_PROPE = cfg.fuse_rope_prope
    _AV_WINDOW_CACHE = cfg.av_window_cache
    _KV_OFFLOAD_FLAG = cfg.kv_offload in ("1", "true", "yes", "on")
    ENABLED = cfg.fast
    VAE_GRAPH = cfg.fast_vae_graph
    VAE_SPREAD = cfg.fast_vae_spread
    CAPTURE = cfg.fast_capture


def writing(*args, **kwargs):
    from .pipeline import writing as _writing

    return _writing(*args, **kwargs)


PLAN: ContextVar[Any] = ContextVar("sparkstreamer_fast_plan", default=None)
RUN: ContextVar[Any] = ContextVar("sparkstreamer_fast_run", default=None)
CAPTURE_TARGET: ContextVar[Any] = ContextVar("sparkstreamer_fast_capture", default=None)
AV_RUN: ContextVar[Any] = ContextVar("sparkstreamer_fast_av_run", default=None)


def role(fast) -> bool:
    return bool(is_writing() and fast.sgf_plus)


@contextlib.contextmanager
def plan_key(key):
    token = PLAN.set(key)
    try:
        yield
    finally:
        PLAN.reset(token)


@contextlib.contextmanager
def capture_prefix(fast: FastState):
    token = CAPTURE_TARGET.set(fast)
    try:
        yield
    finally:
        CAPTURE_TARGET.reset(token)
    current = role(fast)
    captured = sum(1 for writes, _ in fast.prefix_kv if writes is current)
    if captured != fast.layers:
        raise RuntimeError(
            f"SparkStreamer fast path captured {captured}/{fast.layers} prefix layers for role writes={current}"
        )
    fast.ready = True


def install_plan_cache(transformer) -> None:
    if getattr(transformer, "_sparkar_plan_stores", None) is not None:
        return
    stores = []
    for module in [block.adaln_proj for block in transformer.blocks] + [transformer.final_layer.adaln_proj]:
        original = module.forward
        store: dict = {}

        def forward(t_emb, _original=original, _store=store):
            key = PLAN.get()
            if key is None:
                return _original(t_emb)
            value = _store.get(key)
            if value is None:
                value = _store[key] = _original(t_emb)
            return value

        module.forward = forward
        stores.append(store)
    transformer._sparkar_plan_stores = stores
    if transformer.adaln_cache is not None:
        transformer.adaln_cache.max_bytes = 0


def reset_plan_cache(transformer) -> None:
    for store in getattr(transformer, "_sparkar_plan_stores", None) or []:
        store.clear()


@dataclass
class FastState:
    viewmats: torch.Tensor
    intrinsics: torch.Tensor
    noise: torch.Tensor
    times: torch.Tensor
    one: torch.Tensor
    group: Any
    rank: int
    world: int
    layers: int
    sgf_plus: bool = False
    prefix_kv: dict[tuple[bool, int], tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    windows: dict[tuple[bool, int], dict[str, Any]] = field(default_factory=dict)
    av_windows: dict[int, dict[str, Any]] = field(default_factory=dict)
    plans: dict[Any, SimpleNamespace] = field(default_factory=dict)
    tables: SimpleNamespace | None = None
    row_index: torch.Tensor | None = None
    ready: bool = False
    warmed: bool = False


def kv_growth_bytes(fast: FastState, layout, heads: int) -> int:
    prefix = int(layout.condition_indices.numel()) + int(layout.audio_indices.numel())
    rows = 5 * int(layout.rows_per_video_frame)
    row = heads * 128 * 2
    window = prefix + (_cache_mod.HISTORY_CHUNKS + 1) * rows
    return fast.layers * 2 * row * (window + _cache_mod.HISTORY_CHUNKS * rows + prefix) + (4 << 30)


def supported(pipeline) -> str | None:
    if (getattr(pipeline, "_kv_offload", False) or _KV_OFFLOAD_FLAG) and not getattr(pipeline, "_av", False):
        return "raw KV offloaded to the host"

    transformer = pipeline.transformer
    config = transformer.rola_config
    if getattr(pipeline, "_relay_steps", 0):
        return f"CrossDistill relay sampling (relay_steps={pipeline._relay_steps})"
    if getattr(pipeline, "_av", False):
        if getattr(pipeline, "_offload_blocks", 0):
            return "block offload"
        return None
    if not _FUSE_ROPE_PROPE:
        return "sparkstreamer_fuse_rope_prope=False"
    if config.enabled and (config.rank != 128 or config.provider != "triton"):
        return f"RoLa rank={config.rank} provider={config.provider}"
    if getattr(transformer, "_activation_dtype", None) != torch.bfloat16:
        return "activations are not BF16"
    if getattr(pipeline, "_offload_blocks", 0):
        return "block offload"
    if getattr(pipeline, "_adaln_offload", False) and not getattr(transformer, "_adaln_precompute_caches", None):
        return "AdaLN offload without its exact projection cache"
    attn = transformer.blocks[0].attn
    if attn.num_kv_heads != attn.num_heads or attn.head_dim != 128:
        return "grouped KV heads or head_dim != 128"
    return None


def create(pipeline, session) -> FastState:
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

    from .pipeline import stage2_timesteps

    sp = get_sp_group()
    if sp.world_size != sp.ulysses_world_size or sp.rank_in_group != sp.ulysses_rank:
        raise NotImplementedError("SparkStreamer fast path requires pure Ulysses sequence parallelism")
    device = pipeline.device
    camera = session.inputs.camera
    return FastState(
        viewmats=camera.viewmats.to(device),
        intrinsics=camera.intrinsics.to(device),
        noise=session.initial_noise.to(device),
        times=stage2_timesteps(device),
        one=torch.ones((), device=device, dtype=torch.float32),
        group=sp.ulysses_group,
        rank=int(sp.ulysses_rank),
        world=int(sp.ulysses_world_size),
        layers=len(pipeline.transformer.blocks),
        sgf_plus=bool(getattr(pipeline, "_sgf_plus", False) or getattr(pipeline, "_adapter_has_writer", False)),
    )


def chunk_tables(fast: FastState, layout, index: int, rope) -> SimpleNamespace:
    if fast.tables is not None and fast.tables.index == index:
        return fast.tables
    from .cache import HISTORY_CHUNKS

    condition_rows = int(layout.condition_indices.numel())
    prefix = condition_rows + int(layout.audio_indices.numel())
    rows = 5 * int(layout.rows_per_video_frame)
    if layout.sequence_length != prefix + rows:
        raise ValueError("SparkStreamer fast path expects prefix + one five-frame chunk")
    first = max(0, index - HISTORY_CHUNKS)
    local_frames = (index - first + 1) * 5
    control = prepare_sparkar_rotaries(
        SparkARAttentionContext(layout, fast.viewmats, fast.intrinsics, index, None), rope, dtype=torch.bfloat16
    )
    key_rotary = _cat_rotary(control.prefix_rotary, control.window_rotaries[local_frames])
    query_matrix, kv_matrix, output_matrix = control.prope_matrices[2]
    if kv_matrix.dtype != torch.bfloat16 or kv_matrix.stride(1) != 16 or query_matrix.stride(1) != 16:
        raise ValueError("SparkStreamer fast path expects BF16 PRoPE matrices with row stride 16")
    width = prefix + (index - first) * rows + rows
    key_cos = key_rotary[0].to(torch.bfloat16)
    key_sin = key_rotary[1].to(torch.bfloat16)
    if key_cos.shape != (width, 96):
        raise ValueError("SparkStreamer fast path rotary window differs from the KV window")
    fast.tables = SimpleNamespace(
        index=index,
        first=first,
        prefix=prefix,
        rows=rows,
        width=width,
        key_cos=key_cos,
        key_sin=key_sin,
        kv_matrix=kv_matrix,
        query_cos=key_cos[width - rows :],
        query_sin=key_sin[width - rows :],
        query_matrix=query_matrix,
        output_matrix=output_matrix,
    )
    return fast.tables


def window_kv(fast: FastState, tables: SimpleNamespace, layer: int, cache) -> tuple[torch.Tensor, torch.Tensor]:

    key = (role(fast), layer)
    entry = fast.windows.get(key)
    raw_k, raw_v = fast.prefix_kv[key]
    pieces = []
    if entry is None or entry["width"] != tables.width:
        heads = raw_k.shape[2]
        shape = (1, heads, tables.width, 128)
        entry = {
            "k": torch.empty(shape, device=raw_k.device, dtype=raw_k.dtype),
            "v": torch.empty(shape, device=raw_k.device, dtype=raw_k.dtype),
            "width": tables.width,
            "chunk": -1,
        }
        fast.windows[key] = entry
        pieces.append((0, raw_k, raw_v))
    if entry["chunk"] != tables.index:
        history = cache.history(layer, tables.index)
        if [item[0] for item in history] != list(range(tables.first, tables.index)):
            raise RuntimeError(f"SparkStreamer raw KV history differs at layer={layer}, chunk={tables.index}")
        for position, (_, key, value) in enumerate(history):
            if (
                key.shape != (1, tables.rows, raw_k.shape[2], 128)
                or key.dtype != raw_k.dtype
                or key.device != raw_k.device
            ):
                raise ValueError(
                    "SparkStreamer raw KV history geometry, dtype or device differs from the current chunk"
                )
            pieces.append((tables.prefix + position * tables.rows, key, value))
        for start, key, value in pieces:
            stop = start + key.shape[1]
            cos, sin, cam = tables.key_cos[start:stop], tables.key_sin[start:stop], tables.kv_matrix[:, start:stop]
            transform_into(key.transpose(1, 2), cos, sin, cam, entry["k"][:, :, start:stop])
            transform_into(value.transpose(1, 2), cos, sin, cam, entry["v"][:, :, start:stop], rope=False)
        entry["chunk"] = tables.index
    return entry["k"], entry["v"]


def exchange_qkv(qkv: torch.Tensor, world: int, local: int, dim: int, group) -> torch.Tensor:
    rows = qkv.shape[0]
    if world == 1:
        return qkv.view(rows, 3, local, dim)
    send = qkv.view(rows, 3, world, local, dim).permute(2, 0, 1, 3, 4).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    return recv.view(world * rows, 3, local, dim)


def exchange_out(rowmajor: torch.Tensor, world: int, local: int, dim: int, group) -> torch.Tensor:
    rows = rowmajor.shape[0] // world
    if world == 1:
        return rowmajor.view(rows, local * dim)
    exchanged = torch.empty_like(rowmajor)
    dist.all_to_all_single(exchanged, rowmajor, group=group)
    return exchanged.view(world, rows, local, dim).permute(1, 0, 2, 3).reshape(rows, world * local * dim)


def raw_window_keys(fast: FastState, tables: SimpleNamespace, layer: int, cache, k: torch.Tensor) -> torch.Tensor:
    raw_k, _ = fast.prefix_kv[(role(fast), layer)]
    history = cache.history(layer, tables.index)
    window = torch.cat((raw_k, *(item[1] for item in history), k.unsqueeze(0)), dim=1)
    if window.shape[1] != tables.width:
        raise RuntimeError(
            f"SparkStreamer fast path raw key window has {window.shape[1]} rows, expected {tables.width}"
        )
    return window.transpose(1, 2)


def rola_low_rank(rola, fast: FastState, tables: SimpleNamespace, layer: int, cache, q, k, value, sparse):

    if rola.config.rank != rola.head_dim:
        raise ValueError("SparkStreamer fast path RoLA low-rank branch needs rank == head_dim (128)")
    query = q.unsqueeze(0).transpose(1, 2)
    key = raw_window_keys(fast, tables, layer, cache, k)
    q_lr = fused_rope_prope(
        rola.proj_q(query), tables.query_cos, tables.query_sin, tables.query_matrix, rot=96, silu=True
    )
    k_lr = fused_rope_prope(rola.proj_k(key), tables.key_cos, tables.key_sin, tables.kv_matrix, rot=96, silu=True)
    lowrank = F.rms_norm(torch.matmul(q_lr, torch.matmul(k_lr.transpose(-2, -1), value)), [rola.head_dim])
    return fused_gate(sparse, lowrank, rola.gate_proj(query), rola.gate_bias, fast.rank * query.shape[1])


def attention_fast(attn, x: torch.Tensor, run: SimpleNamespace) -> torch.Tensor:

    fast, tables, layer = run.fast, run.tables, attn.layer
    world, dim = fast.world, attn.head_dim
    rows, local = x.shape[0], attn.num_heads // world
    n = rows * world
    if n != tables.rows:
        raise ValueError(f"SparkStreamer fast path expects {tables.rows} current rows, got {n}")
    qkv, _ = attn.qkv_proj(x)
    packed = exchange_qkv(qkv, world, local, dim, fast.group)
    q = attn.q_norm(packed[:, 0])
    k = attn.k_norm(packed[:, 1])
    v = packed[:, 2]
    query = torch.empty((1, local, n, dim), device=x.device, dtype=x.dtype)
    transform_into(q.unsqueeze(0).transpose(1, 2), tables.query_cos, tables.query_sin, tables.query_matrix, query)
    key, value = window_kv(fast, tables, layer, run.cache)
    lo = tables.width - n
    cos, sin, cam = tables.key_cos[lo:], tables.key_sin[lo:], tables.kv_matrix[:, lo:]
    transform_into(k.unsqueeze(0).transpose(1, 2), cos, sin, cam, key[:, :, lo:])
    transform_into(v.unsqueeze(0).transpose(1, 2), cos, sin, cam, value[:, :, lo:], rope=False)
    if attn.rola is None or tables.index < attn.rola.config.dense_chunks:
        out = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
    else:
        from .rola import build_rola_block_map, triton_block_sparse_attention

        config = attn.rola.config
        block_map, _, _, _ = build_rola_block_map(
            query, key, prefix_rows=tables.prefix, current_key_start=lo, config=config, pad=False
        )
        out = triton_block_sparse_attention(
            query, key, value, block_map, config=config, prefix_rows=tables.prefix, current_key_start=lo
        )
        from .rola import _LOWRANK_ENABLED

        if _LOWRANK_ENABLED:
            out = rola_low_rank(attn.rola, fast, tables, layer, run.cache, q, k, value, out)
    rowmajor = torch.empty((n, local, dim), device=x.device, dtype=x.dtype)
    transform_into(
        out, tables.query_cos, tables.query_sin, tables.output_matrix, rowmajor.unsqueeze(0).transpose(1, 2), rope=False
    )
    if run.commit:
        run.cache.stage(layer, tables.index, k.unsqueeze(0), v.unsqueeze(0))
    output, _ = attn.out_proj(exchange_out(rowmajor, world, local, dim, fast.group))
    return output


def build_plan(transformer, fast: FastState, layout, video_t, audio_t) -> SimpleNamespace:
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MINIMAX_H3_ADALN_MODALITY_NUM

    from .transformer import build_row_timesteps

    total = int(layout.sequence_length)
    packed = (total + fast.world - 1) // fast.world * fast.world
    times, inverse = build_row_timesteps(layout, video_t, audio_t, text_timestep=1.0, condition_video_timestep=0.999)
    if packed > total:
        row_times = torch.cat((times[inverse], times.new_ones(packed - total)))
        times, inverse = torch.unique(row_times, sorted=True, return_inverse=True)
    tags = torch.full((packed,), -1, dtype=torch.long, device=inverse.device)
    tags[:total] = layout.token_tags
    combined = inverse * MINIMAX_H3_ADALN_MODALITY_NUM + tags.clamp(min=0)
    return SimpleNamespace(inverse=inverse, combined=combined, t_emb=transformer.time_embedder(times))


def predict_video_fast(transformer, fast: FastState, session, latent, time, *, cache, key, commit=False):
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
    from vllm_omni.diffusion.layers.indexed_modulation import indexed_scale_shift_

    from .transformer import patchify_video, unpatchify_video

    if not fast.ready:
        raise RuntimeError("SparkStreamer fast path needs the prefix K/V of one full forward")
    layout = session.layout
    plan = fast.plans.get(key)
    if plan is None:
        plan = fast.plans[key] = build_plan(transformer, fast, layout, time, session.audio_t)
    tables = chunk_tables(fast, layout, session.next_chunk, transformer.rope)
    rows = tables.rows // fast.world
    start = fast.rank * rows
    offset = tables.prefix + start
    if fast.row_index is None:
        fast.row_index = torch.arange(rows, device=latent.device)
    embed, _ = transformer.video_patch_proj(patchify_video(latent, layout.patch_size)[0, start : start + rows])
    hidden = torch.zeros((rows, transformer.hidden_size), device=latent.device, dtype=torch.bfloat16)
    hidden.index_add_(0, fast.row_index, embed.to(torch.bfloat16))
    combined = plan.combined[offset : offset + rows]
    set_active_prefix_rows(0)
    token = RUN.set(SimpleNamespace(fast=fast, tables=tables, cache=cache, commit=commit))
    try:
        with plan_key(key), writing(commit and fast.sgf_plus):
            for block in transformer.blocks:
                hidden = block(
                    hidden,
                    t_emb=plan.t_emb,
                    combined_indices=combined,
                    rope_table=None,
                    cu_seqlens=None,
                    max_seqlen=0,
                    packed_total=0,
                )
            final = transformer.final_layer
            shift, scale = final.adaln_proj(plan.t_emb)
            span = plan.inverse.numel() // fast.world
            if span > rows:
                at = tables.prefix if fast.world == 1 else 0
                padded = hidden.new_zeros((span, hidden.shape[1]))
                padded[at : at + rows] = hidden
                inverse = plan.inverse.new_zeros(span)
                inverse[at : at + rows] = plan.inverse[offset : offset + rows]
            else:
                at, padded, inverse = 0, hidden, plan.inverse[offset : offset + rows]
            h = indexed_scale_shift_(final.norm(padded), shift, scale, inverse)
            video, _ = final.video_out(h.to(torch.float32))
            video = video[at : at + rows]
    finally:
        RUN.reset(token)
    video = get_sp_group().all_gather(video, dim=0)
    return unpatchify_video(video.unsqueeze(0), 5, layout.latent_height, layout.latent_width, layout.patch_size)


def condition_ready(fast: FastState) -> bool:
    current = role(fast)
    return all((current, layer) in fast.prefix_kv for layer in range(fast.layers))


def predict_av_fast(transformer, fast: FastState, layout, context, video, audio_rows, video_t, audio_t):
    from vllm_omni.diffusion.distributed.parallel_state import get_sp_group
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MINIMAX_H3_ADALN_MODALITY_NUM

    from .transformer import _SPARKAR_ATTENTION, build_row_timesteps, patchify_video, unpatchify_video

    if not condition_ready(fast):
        raise RuntimeError("SparkStreamer AV fast path needs the condition K/V of one full forward of this role")
    if context.layout is not layout or context.av_plan is None:
        raise ValueError("SparkStreamer AV fast path needs the chunk's own chunk-causal AV context")
    device = video.device
    condition_rows = int(layout.condition_indices.numel())
    own = int(layout.audio_indices.numel())
    noisy_cpu = layout.noisy_video_indices
    current = own + int(noisy_cpu.numel())
    if int(layout.sequence_length) != condition_rows + current or int(noisy_cpu[0]) != condition_rows + own:
        raise ValueError("SparkStreamer AV fast path expects [condition | own audio | current video] rows")
    if audio_rows.shape != (1, own, transformer.arch.audio_latents_dim):
        raise ValueError("SparkStreamer AV fast path audio rows differ from the layout")
    world, rank = fast.world, fast.rank
    padded = (current + world - 1) // world * world
    local = padded // world
    av_step_key = (
        "av",
        bool(role(fast)),
        round(float(video_t), 7),
        round(float(audio_t), 7),
        id(layout),
    )
    step_plan = fast.plans.get(av_step_key)
    if step_plan is None:
        times, inverse_cpu = build_row_timesteps(
            layout, video_t, audio_t, text_timestep=1.0, condition_video_timestep=0.999
        )
        pad_inv = int(inverse_cpu[0])
        inverse = inverse_cpu.to(device)
        tags = layout.token_tags.to(device)[condition_rows:].clamp(min=0)
        inverse_rows = inverse.new_full((padded,), pad_inv)
        inverse_rows[:current] = inverse[condition_rows:]
        tag_rows = tags.new_zeros(padded)
        tag_rows[:current] = tags
        combined = inverse_rows * MINIMAX_H3_ADALN_MODALITY_NUM + tag_rows
        combined_local = combined[rank * local : (rank + 1) * local]
        t_emb = transformer.time_embedder(times.to(device))
        step_plan = SimpleNamespace(t_emb=t_emb, inverse_rows=inverse_rows, combined_local=combined_local)
        fast.plans[av_step_key] = step_plan
    t_emb = step_plan.t_emb
    inverse_rows = step_plan.inverse_rows
    combined_local = step_plan.combined_local
    if getattr(transformer, "adaln_cache", None) is not None:
        transformer.adaln_cache.prepare(t_emb)
    audio_embed, _ = transformer.audio_patch_proj(audio_rows[0].to(torch.float32))
    video_embed, _ = transformer.video_patch_proj(patchify_video(video, layout.patch_size)[0].to(torch.float32))
    rows = torch.zeros((padded, transformer.hidden_size), device=device, dtype=torch.bfloat16)
    rows[:own] = audio_embed.to(torch.bfloat16)
    rows[own:current] = video_embed.to(torch.bfloat16)
    hidden = rows[rank * local : (rank + 1) * local]
    prepared_cache = getattr(fast, "av_prepared", None)
    cache_key = (context.chunk_index, id(layout))
    if prepared_cache is not None and prepared_cache[0] == cache_key:
        from dataclasses import replace

        prepared = replace(
            prepared_cache[1],
            cache=context.cache,
            commit_cache=context.commit_cache,
            rola=context.rola,
            rola_head_offset=context.rola_head_offset,
        )
    else:
        prepared = prepare_sparkar_rotaries(
            context, transformer.rope, dtype=getattr(transformer, "_activation_dtype", None)
        )
        fast.av_prepared = (cache_key, prepared)
    set_active_prefix_rows(0)
    token, fast_token = _SPARKAR_ATTENTION.set(prepared), AV_RUN.set(fast)
    try:
        with plan_key(av_step_key):
            for block in transformer.blocks:
                hidden = block(
                    hidden,
                    t_emb=t_emb,
                    combined_indices=combined_local,
                    rope_table=None,
                    cu_seqlens=None,
                    max_seqlen=0,
                    packed_total=padded,
                )
    finally:
        AV_RUN.reset(fast_token)
        _SPARKAR_ATTENTION.reset(token)
    if world > 1:
        hidden = get_sp_group().all_gather(hidden, dim=0)
    with plan_key(av_step_key):
        video_logits, audio_logits = transformer.final_layer(hidden, t_emb=t_emb, inverse_indices=inverse_rows)
    velocity = unpatchify_video(
        video_logits[own:current].unsqueeze(0), 5, layout.latent_height, layout.latent_width, layout.patch_size
    )
    audio = audio_logits[:own].reshape(1, 2, own // 2, transformer.arch.audio_latents_dim).permute(0, 1, 3, 2)
    return velocity, audio

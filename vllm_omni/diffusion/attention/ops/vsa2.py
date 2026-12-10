# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""VSA2 block-sparse attention over a dense prefix and one tiled video, forward only.

VSA2 is Zhang et al., "Improving Video Sparse Attention with Fine-grained Router and Sparse Rebasing" (ICML 2026),
as FastVideo's VSA-H3 ``vsa2`` variant runs it at 128-token (4 x 4 x 8) tiles. FastVideo's
``fastvideo-kernel/vsa2_train/reference.py`` defines the result exactly; this module computes the same result:

* Blocks: the prefix rows in 128-row blocks, then the video's tiles. A partial tile holds the tokens the latent's
  edge leaves it; with ``first_time_tile`` the short tile along time holds the first frames instead of the last.
* Coarse branch: dense attention between the blocks' mean-pooled Q, K and V (prefix blocks included), in FP32.
* Router: Q and K mean-pooled over the 2 x 2 x 2 windows of each tile (16 per tile, by the tokens' positions); each
  video query window takes a softmax over every video key window, the probabilities are pooled to tile pairs (sum over
  window pairs / 256), and each head keeps its top ``N_v * topk`` tile pairs over all ``N_v^2`` plus every diagonal
  pair. Windows without a token are neither keys nor queries: a dead key window borrows a live window's key so the
  row maximum is a live logit, and its probability is zeroed before the softmax sum. The logits are FP16 products
  accumulated in FP32, as the fused FastVideo kernel computes them; selections may differ only between pairs scored
  at the threshold.
* Fine branch: exact attention of each row over the blocks its block keeps, on the shared block-sparse providers.
  Prefix queries keep every block; video tiles keep every prefix block and the tiles selected for them.
* Gated merge: ``out = fine + gate * coarse`` on the video rows; the prefix rows have no gate.

The router materializes at most ``ROUTER_CHUNK_ELEMENTS`` FP32 logits at a time, so memory stays bounded for long
videos.

``vsa2_attention_fused`` runs the same computation on FastVideo's fused ``vsa2_train`` kernels instead, when they are
available: an importable ``vsa2_train`` module, or a FastVideo checkout's ``fastvideo-kernel/vsa2_train`` directory
named by ``FASTVIDEO_VSA2_TRAIN_DIR``, on an sm_100a / sm_103a GPU (B200, GB200, B300). The kernels build from source
on first use; they are never a dependency of vLLM-Omni.
"""

from __future__ import annotations

import functools
import importlib
import importlib.util
import math
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.ops.block_sparse import block_sparse_attn_bshd, mean_pool_tiles
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)

VSA2_TILE = (4, 4, 8)
VSA2_WINDOW = (2, 2, 2)
VSA2_BLOCK_ROWS = math.prod(VSA2_TILE)
VSA2_WINDOWS_PER_TILE = math.prod(t // w for t, w in zip(VSA2_TILE, VSA2_WINDOW))
ROUTER_CHUNK_ELEMENTS = 1 << 28
VSA2_TRAIN_DIR_ENV = "FASTVIDEO_VSA2_TRAIN_DIR"
VSA2_TRAIN_CAPABILITIES = ((10, 0), (10, 3))


def vsa2_topk(sparsity: float, num_video_tiles: int) -> int:
    """Video tiles kept per query tile on average: FastVideo's ``compute_topk``, clamped to ``[1, N_v]``."""
    return max(1, min(math.ceil((1.0 - sparsity) * num_video_tiles), num_video_tiles))


@dataclass(frozen=True)
class VSA2Geometry:
    """Where every prefix and video token sits in VSA2's tiled sequence.

    ``block_sizes`` holds each block's token count (the prefix blocks, then the video tiles); a block's tokens fill
    its first rows. ``prefix_rows`` and ``video_rows`` give the tiled row of each prefix token and of each video token
    in raster ``(t, h, w)`` order; ``video_windows`` gives each video token's router window (``tile * 16 + window``)
    and ``live_windows`` which windows hold a token. ``slot_tokens`` lists, for every slot of every tile in the
    tile's own ``(t, h, w)`` raster order, the video token there, or ``T * H * W`` where the latent's edge leaves the
    slot empty; ``window_sources`` maps each window to itself when live and to its tile's first window (always live)
    otherwise. ``window_counts``, ``dead_windows`` and ``rows`` (prefix then video rows) are kept here so the
    per-layer call does no host synchronization. ``fused_rows`` maps the same tokens onto the fused kernels' layout,
    where every token sits at its own slot of its tile.
    """

    prefix_blocks: int
    video_blocks: int
    block_sizes: torch.Tensor
    prefix_rows: torch.Tensor
    video_rows: torch.Tensor
    video_windows: torch.Tensor
    live_windows: torch.Tensor
    slot_tokens: torch.Tensor
    window_sources: torch.Tensor
    window_counts: torch.Tensor
    dead_windows: torch.Tensor
    rows: torch.Tensor
    fused_rows: torch.Tensor

    @property
    def blocks(self) -> int:
        """All blocks, prefix and video."""
        return self.prefix_blocks + self.video_blocks


@functools.lru_cache(maxsize=16)
def vsa2_geometry(
    prefix_len: int, video_grid: tuple[int, int, int], first_time_tile: bool, device: torch.device
) -> VSA2Geometry:
    """VSA2's layout of ``prefix_len`` dense rows followed by a ``(T, H, W)`` video latent."""
    if prefix_len < 0 or len(video_grid) != 3 or any(int(size) <= 0 for size in video_grid):
        raise ValueError(
            f"VSA2 needs a non-negative prefix and a positive (T, H, W) grid, got {prefix_len}, {video_grid}"
        )
    num_t, num_h, num_w = (int(size) for size in video_grid)
    (bt, bh, bw), (rt, rh, rw) = VSA2_TILE, VSA2_WINDOW
    tiles_t, tiles_h, tiles_w = (math.ceil(n / b) for n, b in zip((num_t, num_h, num_w), VSA2_TILE))
    video_blocks = tiles_t * tiles_h * tiles_w
    prefix_blocks = math.ceil(prefix_len / VSA2_BLOCK_ROWS)

    t = torch.arange(num_t, device=device)
    if first_time_tile:
        t = num_t - 1 - t
    h = torch.arange(num_h, device=device)
    w = torch.arange(num_w, device=device)
    tile = (
        ((t // bt)[:, None, None] * tiles_h + (h // bh)[None, :, None]) * tiles_w + (w // bw)[None, None, :]
    ).reshape(-1)
    slot = (((t % bt)[:, None, None] * bh + (h % bh)[None, :, None]) * bw + (w % bw)[None, None, :]).reshape(-1)
    window = (
        (((t % bt) // rt)[:, None, None] * (bh // rh) + ((h % bh) // rh)[None, :, None]) * (bw // rw)
        + ((w % bw) // rw)[None, None, :]
    ).reshape(-1)

    order = torch.argsort(tile * VSA2_BLOCK_ROWS + slot)
    video_sizes = torch.bincount(tile, minlength=video_blocks)
    starts = torch.cumsum(video_sizes, 0) - video_sizes
    rank = torch.empty_like(tile)
    rank[order] = torch.arange(tile.numel(), device=device) - starts[tile[order]]
    video_rows = (prefix_blocks + tile) * VSA2_BLOCK_ROWS + rank
    video_windows = tile * VSA2_WINDOWS_PER_TILE + window
    window_counts = torch.bincount(video_windows, minlength=video_blocks * VSA2_WINDOWS_PER_TILE)
    live_windows = window_counts > 0
    slot_tokens = torch.full((video_blocks * VSA2_BLOCK_ROWS,), tile.numel(), dtype=torch.long, device=device)
    slot_tokens[tile * VSA2_BLOCK_ROWS + slot] = torch.arange(tile.numel(), device=device)
    window_sources = torch.arange(live_windows.numel(), device=device)
    window_sources = torch.where(
        live_windows, window_sources, window_sources // VSA2_WINDOWS_PER_TILE * VSA2_WINDOWS_PER_TILE
    )

    full, remainder = divmod(prefix_len, VSA2_BLOCK_ROWS)
    prefix_sizes = torch.tensor([VSA2_BLOCK_ROWS] * full + ([remainder] if remainder else []), device=device)
    block_sizes = torch.cat([prefix_sizes.to(video_sizes.dtype), video_sizes]).to(torch.int32)
    prefix_rows = torch.arange(prefix_len, device=device)
    return VSA2Geometry(
        prefix_blocks=prefix_blocks,
        video_blocks=video_blocks,
        block_sizes=block_sizes,
        prefix_rows=prefix_rows,
        video_rows=video_rows,
        video_windows=video_windows,
        live_windows=live_windows,
        slot_tokens=slot_tokens,
        window_sources=window_sources,
        window_counts=window_counts.clamp(min=1),
        dead_windows=(~live_windows).nonzero().flatten(),
        rows=torch.cat([prefix_rows, video_rows]),
        fused_rows=torch.cat([prefix_rows, (prefix_blocks + tile) * VSA2_BLOCK_ROWS + slot]),
    )


def _window_means(x: torch.Tensor, geometry: VSA2Geometry) -> torch.Tensor:
    """FP32 means of ``x`` [B, T * H * W, H, D] over each router window's tokens -> [B, H, N_v * 16, D].

    The tokens are gathered into their tiles' slots (empty slots read a zero row), where a window is a fixed
    2 x 2 x 2 group of slots, so the sums need no scatter.
    """
    batch, _, heads, head_dim = x.shape
    slots = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, 1)).index_select(1, geometry.slot_tokens)
    (bt, bh, bw), (rt, rh, rw) = VSA2_TILE, VSA2_WINDOW
    slots = slots.view(batch, geometry.video_blocks, bt // rt, rt, bh // rh, rh, bw // rw, rw, heads, head_dim)
    sums = slots.sum(dim=(3, 5, 7), dtype=torch.float32).reshape(batch, -1, heads, head_dim)
    return (sums / geometry.window_counts[None, :, None, None]).permute(0, 2, 1, 3)


@torch.no_grad()
def vsa2_router_scores(
    query_video: torch.Tensor, key_video: torch.Tensor, geometry: VSA2Geometry, softmax_scale: float
) -> torch.Tensor:
    """Pooled router score of every video tile pair: [B, T * H * W, H, D] queries and keys -> [B, H, N_v, N_v] FP32."""
    window_queries = (_window_means(query_video, geometry) * softmax_scale).half()
    window_keys = _window_means(key_video, geometry).index_select(2, geometry.window_sources).half()
    batch, heads, num_windows, head_dim = window_queries.shape
    per_tile = VSA2_WINDOWS_PER_TILE
    num_tiles = geometry.video_blocks
    window_queries = window_queries.reshape(batch * heads, num_windows, head_dim)
    window_keys_t = window_keys.reshape(batch * heads, num_windows, head_dim).transpose(1, 2)
    query_live = geometry.live_windows.to(torch.float32)

    scores = torch.empty(batch * heads, num_tiles, num_tiles, device=query_video.device, dtype=torch.float32)
    chunk_tiles = max(1, ROUTER_CHUNK_ELEMENTS // (batch * heads * per_tile * num_windows))
    for start in range(0, num_tiles, chunk_tiles):
        stop = min(start + chunk_tiles, num_tiles)
        rows = slice(start * per_tile, stop * per_tile)
        probs = torch.bmm(window_queries[:, rows], window_keys_t, out_dtype=torch.float32)
        probs.sub_(probs.amax(dim=-1, keepdim=True)).exp_()
        probs.index_fill_(-1, geometry.dead_windows, 0.0)
        key_tiles = probs.view(batch * heads, -1, num_tiles, per_tile).sum(dim=-1)
        key_tiles.mul_((query_live[rows] / key_tiles.sum(dim=-1))[..., None])
        scores[:, start:stop] = key_tiles.view(batch * heads, stop - start, per_tile, num_tiles).sum(dim=2)
    return scores.view(batch, heads, num_tiles, num_tiles).div_(per_tile * per_tile)


@torch.no_grad()
def vsa2_select(scores: torch.Tensor, topk: int) -> torch.Tensor:
    """Per head, the top ``N_v * topk`` tile pairs over all ``N_v^2`` plus every diagonal pair -> bool mask."""
    batch, heads, num_tiles, _ = scores.shape
    keep = min(max(int(topk), 0) * num_tiles, num_tiles * num_tiles)
    selection = torch.zeros(batch, heads, num_tiles * num_tiles, dtype=torch.bool, device=scores.device)
    if keep:
        selection.scatter_(-1, scores.reshape(batch, heads, -1).topk(keep, dim=-1).indices, True)
    selection = selection.view(batch, heads, num_tiles, num_tiles)
    diagonal = torch.arange(num_tiles, device=scores.device)
    selection[:, :, diagonal, diagonal] = True
    return selection


def _tile(x: torch.Tensor, rows: torch.Tensor, total_rows: int) -> torch.Tensor:
    """Scatter ``x`` [B, S, H, D] into a zeroed tiled [B, total_rows, H, D] tensor at ``rows``."""
    tiled = x.new_zeros((x.shape[0], total_rows, x.shape[2], x.shape[3]))
    tiled[:, rows] = x
    return tiled


def vsa2_attention(
    query_video: torch.Tensor,
    key_video: torch.Tensor,
    value_video: torch.Tensor,
    gate_video: torch.Tensor,
    query_prefix: torch.Tensor,
    key_prefix: torch.Tensor,
    value_prefix: torch.Tensor,
    *,
    video_grid: tuple[int, int, int],
    sparsity: float,
    first_time_tile: bool,
    softmax_scale: float,
    provider: str,
    precision: str = "bf16",
) -> tuple[torch.Tensor, torch.Tensor]:
    """VSA2 over ``[prefix; video]``: BSHD video rows in raster order and prefix rows -> (video out, prefix out).

    ``gate_video`` is the per-row, head and channel compression gate of the video rows.
    """
    if not 0.0 <= sparsity < 1.0:
        raise ValueError(f"VSA2 sparsity must be in [0, 1), got {sparsity}")
    if query_video.shape[1] != math.prod(video_grid) or gate_video.shape != query_video.shape:
        raise ValueError(
            f"VSA2 video rows {tuple(query_video.shape)} and gate {tuple(gate_video.shape)} "
            f"do not match grid {video_grid}"
        )
    geometry = vsa2_geometry(int(query_prefix.shape[1]), tuple(video_grid), first_time_tile, query_video.device)
    total_rows = geometry.blocks * VSA2_BLOCK_ROWS
    tiled = [
        _tile(torch.cat([prefix, video], dim=1), geometry.rows, total_rows)
        for prefix, video in ((query_prefix, query_video), (key_prefix, key_video), (value_prefix, value_video))
    ]
    query, key, value = tiled

    scores = vsa2_router_scores(query_video, key_video, geometry, softmax_scale)
    selection = vsa2_select(scores, vsa2_topk(sparsity, geometry.video_blocks))
    block_map = torch.ones(
        query.shape[0], query.shape[2], geometry.blocks, geometry.blocks, dtype=torch.bool, device=query.device
    )
    block_map[:, :, geometry.prefix_blocks :, geometry.prefix_blocks :] = selection
    fine = block_sparse_attn_bshd(
        query,
        key,
        value,
        block_map,
        geometry.block_sizes,
        softmax_scale,
        provider=provider,
        precision=precision,
        block_size=VSA2_BLOCK_ROWS,
    )

    pooled_query, pooled_key, pooled_value = (
        mean_pool_tiles(x, geometry.block_sizes, VSA2_BLOCK_ROWS) for x in (query, key, value)
    )
    coarse_weights = torch.softmax(torch.matmul(pooled_query, pooled_key.transpose(-1, -2)) * softmax_scale, dim=-1)
    coarse = torch.matmul(coarse_weights, pooled_value).permute(0, 2, 1, 3)
    video_blocks = geometry.video_rows // VSA2_BLOCK_ROWS

    video_out = fine[:, geometry.video_rows].float() + gate_video.float() * coarse[:, video_blocks]
    return video_out.to(query_video.dtype), fine[:, : query_prefix.shape[1]]


@functools.cache
def load_fused_vsa2(device: torch.device) -> Callable[..., tuple[torch.Tensor, ...]] | None:
    """FastVideo's fused VSA2 forward (``torch.ops.vsa2_train.forward``) for ``device``, or None when unavailable.

    The module is loaded once per process under the name ``vsa2_train``, as FastVideo loads it, and its extension is
    built here rather than in the first forward, so a toolchain or architecture problem falls back to the portable
    path instead of failing a request.
    """
    capability = current_omni_platform.get_device_capability(device.index) if device.type == "cuda" else None
    if capability is None or tuple(capability) not in VSA2_TRAIN_CAPABILITIES:
        return None
    module = sys.modules.get("vsa2_train")
    try:
        if module is None:
            root = os.environ.get(VSA2_TRAIN_DIR_ENV)
            if root:
                spec = importlib.util.spec_from_file_location("vsa2_train", os.path.join(root, "vsa2_train.py"))
                if spec is None or spec.loader is None:
                    raise ImportError(f"{VSA2_TRAIN_DIR_ENV}={root} holds no vsa2_train.py")
                module = importlib.util.module_from_spec(spec)
                sys.modules["vsa2_train"] = module
                try:
                    spec.loader.exec_module(module)
                except BaseException:
                    del sys.modules["vsa2_train"]
                    raise
            else:
                module = importlib.import_module("vsa2_train")
        module._module()
    except Exception as exc:
        logger.warning_once("FastVideo vsa2_train kernels are unavailable (%s); VSA2 runs its portable path.", exc)
        return None
    return torch.ops.vsa2_train.forward


def vsa2_attention_fused(
    fused_forward: Callable[..., tuple[torch.Tensor, ...]],
    query_video: torch.Tensor,
    key_video: torch.Tensor,
    value_video: torch.Tensor,
    gate_video: torch.Tensor,
    query_prefix: torch.Tensor,
    key_prefix: torch.Tensor,
    value_prefix: torch.Tensor,
    *,
    video_grid: tuple[int, int, int],
    sparsity: float,
    first_time_tile: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``vsa2_attention`` on FastVideo's fused kernels (router, both branches and the gated merge in one call).

    The kernels read heads-first BF16 tensors in their own layout, with zero padding rows and a zero gate on the
    prefix rows; the tensors are scattered into it and the output gathered back.
    """
    if not 0.0 <= sparsity < 1.0:
        raise ValueError(f"VSA2 sparsity must be in [0, 1), got {sparsity}")
    prefix_len = int(query_prefix.shape[1])
    geometry = vsa2_geometry(prefix_len, tuple(video_grid), first_time_tile, query_video.device)
    total_rows = geometry.blocks * VSA2_BLOCK_ROWS
    query, key, value, gate = (
        _tile(torch.cat([prefix, video], dim=1).to(torch.bfloat16), geometry.fused_rows, total_rows)
        .transpose(1, 2)
        .contiguous()
        for prefix, video in (
            (query_prefix, query_video),
            (key_prefix, key_video),
            (value_prefix, value_video),
            (torch.zeros_like(query_prefix), gate_video),
        )
    )
    num_t, num_h, num_w = video_grid
    output = fused_forward(
        query, key, value, gate, num_t, num_h, num_w, prefix_len, vsa2_topk(sparsity, geometry.video_blocks)
    )[0].transpose(1, 2)
    output = output[:, geometry.fused_rows].to(query_video.dtype)
    return output[:, prefix_len:], output[:, :prefix_len]

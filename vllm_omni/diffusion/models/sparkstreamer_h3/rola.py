# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import ceil
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn
from vllm.logger import init_logger

if TYPE_CHECKING:
    from .config import SparkStreamerConfig

_LOGGER = init_logger(__name__)

_LOWRANK_ENABLED: bool = True
_TILE_SIZES_MEMO: bool = True


def apply_runtime_config(cfg: SparkStreamerConfig) -> None:
    global _LOWRANK_ENABLED, _TILE_SIZES_MEMO
    _LOWRANK_ENABLED = cfg.rola_lowrank
    _TILE_SIZES_MEMO = cfg.tile_sizes_memo
    if not _LOWRANK_ENABLED:
        _LOGGER.warning(
            "sparkstreamer_rola_lowrank=False: RoLA runs without its low-rank branch (routed block-sparse "
            "attention only); this is correct only for checkpoints without trained RoLA parameters."
        )


_sparse_provider_warned = False
SPARKSTREAMER_ROLA_VERSIONS = frozenset({"h3-rola.v2-rank128-full-rope"})
_provider_calls: Counter[str] = Counter()


def rola_provider_calls() -> dict[str, int]:
    return dict(_provider_calls)


@dataclass(frozen=True)
class SparkARServingRoLaConfig:
    enabled: bool = False
    topk_ratio: float = 0.1
    rank: int = 128
    block_size: int = 64
    provider: str = "auto"
    force_current_block: bool = True
    fallback: str = "dense"
    dense_chunks: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.dense_chunks, bool) or not isinstance(self.dense_chunks, int) or self.dense_chunks < 1:
            raise ValueError(f"SparkStreamer RoLA dense_chunks must be an integer >= 1, got {self.dense_chunks!r}")
        if not 0.0 < self.topk_ratio <= 1.0:
            raise ValueError("SparkStreamer RoLA topk_ratio must be in (0,1]")
        if self.rank < 128 or self.block_size <= 0:
            raise ValueError("SparkStreamer RoLA rank must be at least 128 and block_size must be positive")
        if self.provider not in {"auto", "flashinfer", "torch", "triton"}:
            raise ValueError("SparkStreamer RoLA provider must be auto, flashinfer, triton or torch")
        if self.provider == "flashinfer" and self.block_size != 64:
            raise ValueError("SparkStreamer RoLA FlashInfer requires block_size=64")
        if self.fallback not in {"dense", "torch", "error"}:
            raise ValueError("SparkStreamer RoLA fallback must be dense, torch or error")


def _pad_rows(value: torch.Tensor, rows: int) -> torch.Tensor:
    if value.shape[2] == rows:
        return value.contiguous()
    return F.pad(value, (0, 0, 0, rows - value.shape[2])).contiguous()


def _tile_sizes(length: int, block_size: int, *, device: torch.device) -> torch.Tensor:
    key = (length, block_size, str(device))
    sizes = _TILE_SIZES.get(key) if _TILE_SIZES_MEMO else None
    if sizes is None:
        blocks = ceil(length / block_size)
        sizes = torch.full((blocks,), block_size, dtype=torch.int32, device=device)
        sizes[-1] = length - (blocks - 1) * block_size
        if _TILE_SIZES_MEMO:
            _TILE_SIZES[key] = sizes
    return sizes


_TILE_SIZES: dict[tuple[int, int, str], torch.Tensor] = {}


def _pool_blocks(hidden: torch.Tensor, block: int, blocks: int, sizes: torch.Tensor) -> torch.Tensor:
    rows = hidden.shape[2]
    full = rows // block
    parts = []
    if full:
        parts.append(
            hidden[:, :, : full * block]
            .view(hidden.shape[0], hidden.shape[1], full, block, hidden.shape[-1])
            .sum(3, dtype=torch.float32)
        )
    if full < blocks:
        parts.append(hidden[:, :, full * block :].sum(2, dtype=torch.float32).unsqueeze(2))
    pooled = parts[0] if len(parts) == 1 else torch.cat(parts, dim=2)
    return pooled / sizes.view(1, 1, blocks, 1).clamp_min(1)


def _apply_mm_rope_bhsd(hidden: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = rotary
    rotary_dim = cos.shape[-1]
    if cos.shape != sin.shape or cos.shape[0] != hidden.shape[2] or rotary_dim > hidden.shape[-1]:
        raise ValueError("SparkStreamer RoLA MM-RoPE shape does not match its BHSD tensor")
    if rotary_dim % 2:
        raise ValueError("SparkStreamer RoLA MM-RoPE requires an even rotary dimension")
    selected, passthrough = hidden[..., :rotary_dim], hidden[..., rotary_dim:]
    first, second = selected.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    cos = cos.to(device=hidden.device, dtype=hidden.dtype)[None, None, :, :]
    sin = sin.to(device=hidden.device, dtype=hidden.dtype)[None, None, :, :]
    return torch.cat((selected * cos + rotated * sin, passthrough), dim=-1).contiguous()


def _apply_rank_mm_rope(hidden: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = rotary
    rotary_dim = cos.shape[-1]
    if rotary_dim % 2 or rotary_dim > hidden.shape[-1] or cos.shape[0] != hidden.shape[2]:
        raise ValueError("SparkStreamer RoLA rank tensor is too narrow for the complete H3 MM-RoPE")
    selected, passthrough = hidden[..., :rotary_dim], hidden[..., rotary_dim:]
    first, second = selected.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    cos = cos.to(device=hidden.device, dtype=hidden.dtype)[None, None, :, :]
    sin = sin.to(device=hidden.device, dtype=hidden.dtype)[None, None, :, :]
    return torch.cat((selected * cos + rotated * sin, passthrough), dim=-1).contiguous()


_FORCED_OFFSETS_CACHE: dict[tuple[int, int, int, int, int, str, int | None], torch.Tensor] = {}


def _forced_offsets(
    q_blocks: int,
    k_blocks: int,
    current_key_start: int,
    query_rows: int,
    block: int,
    device: torch.device,
) -> torch.Tensor:
    key = (q_blocks, k_blocks, current_key_start, query_rows, block, device.type, device.index)
    cached = _FORCED_OFFSETS_CACHE.get(key)
    if cached is not None:
        return cached
    idx = torch.arange(q_blocks, device=device)
    query_starts = current_key_start + idx * block
    query_ends = (current_key_start + (idx + 1) * block).clamp_max(current_key_start + query_rows) - 1
    offsets = torch.stack((query_starts // block, query_ends // block), dim=-1).clamp_max(k_blocks - 1)
    if len(_FORCED_OFFSETS_CACHE) < 64:
        _FORCED_OFFSETS_CACHE[key] = offsets
    return offsets


def build_rola_block_map(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    prefix_rows: int,
    current_key_start: int,
    config: SparkARServingRoLaConfig,
    pad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if query.ndim != 4 or key.ndim != 4 or query.shape[0] != key.shape[0] or query.shape[1] != key.shape[1]:
        raise ValueError("SparkStreamer RoLA routing requires matching [B,H,*,D] batch/head dimensions")
    if query.shape[-1] != key.shape[-1] or query.shape[-1] <= 0:
        raise ValueError("SparkStreamer RoLA routing requires matching nonempty head dimensions")
    if min(query.shape) <= 0 or min(key.shape) <= 0:
        raise ValueError("SparkStreamer RoLA routing requires nonempty queries and keys")
    if not 0 <= prefix_rows <= key.shape[2] or not prefix_rows <= current_key_start <= key.shape[2]:
        raise ValueError("SparkStreamer RoLA prefix/current key boundaries are invalid")

    block = config.block_size
    q_blocks = ceil(query.shape[2] / block)
    k_blocks = ceil(key.shape[2] / block)
    if pad:
        q_padded = _pad_rows(query, q_blocks * block)
        k_padded = _pad_rows(key, k_blocks * block)
    else:
        q_padded = query
        k_padded = key

    q_sizes = _tile_sizes(query.shape[2], block, device=query.device)
    k_sizes = _tile_sizes(key.shape[2], block, device=key.device)
    q_pool = _pool_blocks(q_padded, block, q_blocks, q_sizes)
    k_pool = _pool_blocks(k_padded, block, k_blocks, k_sizes)
    scores = torch.matmul(q_pool, k_pool.transpose(-2, -1))

    prefix_blocks = ceil(prefix_rows / block)
    video_blocks = max(0, k_blocks - prefix_blocks)
    keep = min(video_blocks, max(1, int(config.topk_ratio * video_blocks))) if video_blocks else 0
    block_map = torch.zeros((query.shape[0], query.shape[1], q_blocks, k_blocks), dtype=torch.bool, device=query.device)
    if prefix_blocks:
        block_map[..., :prefix_blocks] = True
    if keep:
        selected = scores[..., prefix_blocks:].topk(keep, dim=-1, sorted=False).indices + prefix_blocks
        block_map.scatter_(-1, selected, True)
    if config.force_current_block and current_key_start < key.shape[2]:
        offsets = _forced_offsets(q_blocks, k_blocks, current_key_start, query.shape[2], block, query.device)
        forced = offsets.view(1, 1, q_blocks, 2).expand(query.shape[0], key.shape[1], q_blocks, 2)
        block_map.scatter_(-1, forced, True)
    return block_map.contiguous(), q_padded, k_padded, k_sizes


def _torch_block_sparse(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_map: torch.Tensor,
    *,
    block_size: int,
) -> torch.Tensor:
    outputs = []
    for query_block in range(block_map.shape[2]):
        q_start, q_stop = query_block * block_size, min(query.shape[2], (query_block + 1) * block_size)
        per_batch = []
        for batch in range(query.shape[0]):
            per_head = []
            for head in range(query.shape[1]):
                blocks = block_map[batch, head, query_block].nonzero(as_tuple=False).flatten()
                q_head = query[batch : batch + 1, head : head + 1, q_start:q_stop]
                if blocks.numel() == 0:
                    per_head.append(torch.zeros_like(q_head))
                    continue
                key_parts = [
                    key[batch : batch + 1, head : head + 1, b * block_size : min(key.shape[2], (b + 1) * block_size)]
                    for b in blocks
                ]
                value_parts = [
                    value[
                        batch : batch + 1,
                        head : head + 1,
                        b * block_size : min(value.shape[2], (b + 1) * block_size),
                    ]
                    for b in blocks
                ]
                out = F.scaled_dot_product_attention(
                    q_head, torch.cat(key_parts, 2), torch.cat(value_parts, 2), dropout_p=0.0
                )
                per_head.append(out)
            per_batch.append(torch.cat(per_head, 1))
        outputs.append(torch.cat(per_batch, 0))
    return torch.cat(outputs, 2)[:, :, : query.shape[2]]


def sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_map: torch.Tensor,
    key_sizes: torch.Tensor,
    *,
    config: SparkARServingRoLaConfig,
    query_padded: torch.Tensor,
    key_padded: torch.Tensor,
) -> torch.Tensor:
    global _sparse_provider_warned
    if query.dtype != torch.bfloat16 or config.provider == "torch" or config.block_size != 64:
        _provider_calls["torch"] += 1
        return _torch_block_sparse(query, key, value, block_map, block_size=config.block_size)
    try:
        from vllm_omni.diffusion.attention.ops.block_sparse import block_sparse_attn_bshd

        result = block_sparse_attn_bshd(
            query_padded.permute(0, 2, 1, 3),
            key_padded.permute(0, 2, 1, 3),
            F.pad(value, (0, 0, 0, key_padded.shape[2] - value.shape[2])).permute(0, 2, 1, 3),
            block_map,
            key_sizes,
            query.shape[-1] ** -0.5,
            provider="flashinfer",
            precision="bf16",
        )
        _provider_calls["flashinfer"] += 1
        return result.permute(0, 2, 1, 3)[:, :, : query.shape[2]].contiguous()
    except (torch.AcceleratorError, torch.OutOfMemoryError):
        raise
    except (ImportError, RuntimeError, ValueError) as error:
        if config.fallback == "error":
            raise RuntimeError(
                f"SparkStreamer RoLA sparse provider failed ({type(error).__name__}: {error})"
            ) from error
        _provider_calls[f"{config.fallback}_fallback"] += 1
        if not _sparse_provider_warned:
            _sparse_provider_warned = True
            _LOGGER.warning(
                "SparkStreamer RoLA sparse provider unavailable (%s: %s); attention falls back to %s",
                type(error).__name__,
                error,
                config.fallback,
            )
        if config.fallback == "torch":
            return _torch_block_sparse(query, key, value, block_map, block_size=config.block_size)
        return F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)


def triton_block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_map: torch.Tensor,
    *,
    config: SparkARServingRoLaConfig,
    prefix_rows: int,
    current_key_start: int,
) -> torch.Tensor:
    from .ops.block_sparse import block_map_to_compact_lut, block_sparse_attention_lut

    block = config.block_size
    key_blocks = block_map.shape[-1]
    prefix_blocks = ceil(prefix_rows / block)
    video_blocks = max(0, key_blocks - prefix_blocks)
    keep = min(video_blocks, max(1, int(config.topk_ratio * video_blocks))) if video_blocks else 0
    forced = 2 if config.force_current_block and current_key_start < key.shape[2] else 0
    maxk = max(1, min(key_blocks, prefix_blocks + keep + forced))
    lut = block_map_to_compact_lut(block_map, maxk=maxk)
    _provider_calls["triton"] += 1
    return block_sparse_attention_lut(query, key, value, lut, maxk=maxk, block_size=block)


def _use_triton(query: torch.Tensor, config: SparkARServingRoLaConfig) -> bool:
    return (
        query.is_cuda and query.dtype == torch.bfloat16 and query.shape[-1] in (64, 128) and config.provider == "triton"
    )


def dispatch_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_map: torch.Tensor,
    key_sizes: torch.Tensor,
    *,
    config: SparkARServingRoLaConfig,
    query_padded: torch.Tensor,
    key_padded: torch.Tensor,
    prefix_rows: int,
    current_key_start: int,
) -> torch.Tensor:
    if _use_triton(query, config):
        return triton_block_sparse_attention(
            query,
            key,
            value,
            block_map,
            config=config,
            prefix_rows=prefix_rows,
            current_key_start=current_key_start,
        )
    if config.provider == "triton" and config.fallback == "error":
        raise RuntimeError(
            "SparkStreamer RoLA has no sparse kernel for this input (dtype="
            f"{query.dtype}, head_dim={query.shape[-1]}, provider={config.provider}); "
            "refusing to fall back to dense"
        )
    if config.provider == "triton" and not query.is_cuda:
        _provider_calls[f"{config.fallback}_fallback"] += 1
        if config.fallback == "torch":
            return _torch_block_sparse(query, key, value, block_map, block_size=config.block_size)
        return F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)
    return sparse_attention(
        query,
        key,
        value,
        block_map,
        key_sizes,
        config=config,
        query_padded=query_padded,
        key_padded=key_padded,
    )


class SparkARServingRoLa(nn.Module):
    def __init__(
        self, head_dim: int, num_heads: int, config: SparkARServingRoLaConfig, *, device=None, dtype=None
    ) -> None:
        super().__init__()
        self.config = config
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.proj_q = nn.Linear(head_dim, config.rank, bias=False, device=device, dtype=dtype)
        self.proj_k = nn.Linear(head_dim, config.rank, bias=False, device=device, dtype=dtype)
        self.gate_proj = nn.Linear(head_dim, 1, bias=False, device=device, dtype=dtype)
        self.gate_bias = nn.Parameter(torch.full((num_heads,), -1.946, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.proj_q.weight, a=5**0.5)
        nn.init.kaiming_uniform_(self.proj_k.weight, a=5**0.5)
        nn.init.zeros_(self.gate_proj.weight)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        prefix_rows: int,
        current_key_start: int,
        head_offset: int = 0,
        query_rotary: tuple[torch.Tensor, torch.Tensor] | None = None,
        key_rotary: tuple[torch.Tensor, torch.Tensor] | None = None,
        query_viewmats: torch.Tensor | None = None,
        query_k: torch.Tensor | None = None,
        key_viewmats: torch.Tensor | None = None,
        key_k: torch.Tensor | None = None,
        matrices: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        pretransformed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        pretransformed_k_lr: torch.Tensor | None = None,
        pretransformed_kv_lr_frozen: tuple[torch.Tensor, int, int, int, int] | None = None,
    ) -> torch.Tensor:
        from .attention import can_fuse, fused_gate, fused_rope_prope

        config = self.config
        positional = (query_rotary, key_rotary, query_viewmats, query_k, key_viewmats, key_k)
        if any(item is None for item in positional) and any(item is not None for item in positional):
            raise ValueError("SparkStreamer RoLA positional inputs must be supplied together")

        output_basis = None
        fused_ok = (
            matrices is not None
            and query_rotary is not None
            and can_fuse(query, query_rotary, matrices[0])
            and (pretransformed_kv is not None or can_fuse(key, key_rotary, matrices[1]))
            and config.rank == self.head_dim
        )
        if query_rotary is None:
            sparse_query, sparse_key, sparse_value = query, key, value
        elif fused_ok:
            sparse_query = fused_rope_prope(query, query_rotary[0], query_rotary[1], matrices[0], rot=96)
            if pretransformed_kv is not None:
                sparse_key, sparse_value = pretransformed_kv
            else:
                sparse_key = fused_rope_prope(key, key_rotary[0], key_rotary[1], matrices[1], rot=96)
                sparse_value = fused_rope_prope(value, key_rotary[0], key_rotary[1], matrices[1], rot=96, rope=False)

            def output_basis(x):
                return fused_rope_prope(x, query_rotary[0], query_rotary[1], matrices[2], rot=96, rope=False)

        else:
            from .transformer import prope_qkv_separate, prope_rank_qk_separate

            sparse_query = _apply_mm_rope_bhsd(query, query_rotary)
            sparse_key = _apply_mm_rope_bhsd(key, key_rotary)
            sparse_query, sparse_key, sparse_value, output_basis = prope_qkv_separate(
                sparse_query,
                sparse_key,
                value,
                query_viewmats=query_viewmats,
                query_k=query_k,
                key_viewmats=key_viewmats,
                key_k=key_k,
            )
        triton_route = _use_triton(query, config)
        block_map, query_padded, key_padded, key_sizes = build_rola_block_map(
            sparse_query,
            sparse_key,
            prefix_rows=prefix_rows,
            current_key_start=current_key_start,
            config=config,
            pad=not triton_route,
        )
        sparse = dispatch_sparse_attention(
            sparse_query,
            sparse_key,
            sparse_value,
            block_map,
            key_sizes,
            config=config,
            query_padded=query_padded,
            key_padded=key_padded,
            prefix_rows=prefix_rows,
            current_key_start=current_key_start,
        )
        if not _LOWRANK_ENABLED:
            return output_basis(sparse) if output_basis is not None else sparse
        if fused_ok:
            q_lr = fused_rope_prope(
                self.proj_q(query),
                query_rotary[0],
                query_rotary[1],
                matrices[0],
                rot=96,
                silu=True,
            )
            if pretransformed_k_lr is not None:
                k_lr = pretransformed_k_lr
            else:
                k_lr = fused_rope_prope(
                    self.proj_k(key),
                    key_rotary[0],
                    key_rotary[1],
                    matrices[1],
                    rot=96,
                    silu=True,
                )
        elif query_rotary is not None:
            q_lr = F.silu(self.proj_q(query))
            k_lr = F.silu(self.proj_k(key))
            q_lr = _apply_rank_mm_rope(q_lr, query_rotary)
            k_lr = _apply_rank_mm_rope(k_lr, key_rotary)
            q_lr, k_lr = prope_rank_qk_separate(
                q_lr,
                k_lr,
                query_viewmats=query_viewmats,
                query_k=query_k,
                key_viewmats=key_viewmats,
                key_k=key_k,
            )
        else:
            q_lr = F.silu(self.proj_q(query))
            k_lr = F.silu(self.proj_k(key))
        if pretransformed_kv_lr_frozen is not None and fused_ok:
            kv_lr, own_start, own_rows, cur_start, cur_rows = pretransformed_kv_lr_frozen
            if own_rows:
                kv_lr = kv_lr + torch.matmul(
                    k_lr[:, :, own_start : own_start + own_rows].transpose(-2, -1),
                    sparse_value[:, :, own_start : own_start + own_rows],
                )
            if cur_rows:
                kv_lr = kv_lr + torch.matmul(
                    k_lr[:, :, cur_start : cur_start + cur_rows].transpose(-2, -1),
                    sparse_value[:, :, cur_start : cur_start + cur_rows],
                )
        else:
            kv_lr = torch.matmul(k_lr.transpose(-2, -1), sparse_value)
        lowrank = F.rms_norm(
            torch.matmul(q_lr, kv_lr),
            [self.head_dim],
        )
        if fused_ok:
            fused = fused_gate(sparse, lowrank, self.gate_proj(query), self.gate_bias, head_offset)
            return output_basis(fused) if output_basis is not None else fused
        local_heads = sparse_query.shape[1]
        bias = self.gate_bias[head_offset : head_offset + local_heads].view(1, local_heads, 1, 1)
        gate = torch.sigmoid(self.gate_proj(query) + bias)
        scale = torch.sqrt(sparse.pow(2).mean(-1, keepdim=True) + 1e-5)
        fused = ((sparse.float() / scale.float()) + gate.float() * lowrank.float()).mul(scale.float()).to(query.dtype)
        return output_basis(fused) if output_basis is not None else fused


__all__ = [
    "SparkARServingRoLa",
    "SparkARServingRoLaConfig",
    "build_rola_block_map",
    "sparse_attention",
    "dispatch_sparse_attention",
    "triton_block_sparse_attention",
    "SPARKSTREAMER_ROLA_VERSIONS",
    "rola_provider_calls",
]

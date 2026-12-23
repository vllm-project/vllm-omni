# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-local spatial block selection for MiniMax-H3-Image on Ascend."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.abstract import AttentionBackend, VideoTokenLayout
    from vllm_omni.diffusion.attention.layer import Attention

_BLOCK = 128
_GRID = (1, 128, 128)
_Operator = Callable[..., tuple[torch.Tensor, torch.Tensor]]


def parse_spatial_keep(value: object) -> float:
    """Return a keep fraction in (0, 1], where 1 disables spatial BSA.

    Raise ValueError for booleans, non-numeric values or values outside the interval.
    """
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not 0 < value <= 1:
        raise ValueError("npu_h3_image_spatial_keep must be a number in (0, 1]")
    return float(value)


def _indices(value: object, size: int, name: str) -> set[int]:
    """Parse a nonempty zero-based selector and bound ranges before expanding them."""
    from vllm_omni.diffusion.data import parse_kv_cache_skip_selector

    if isinstance(value, str):
        for token in value.split(","):
            ends = token.strip().split("-")
            if len(ends) > 2 or any(not x.strip().isdecimal() or int(x) >= size for x in ends):
                raise ValueError(f"Invalid spatial {name} selector for size {size}")
    elif not isinstance(value, list) or any(type(index) is not int or not 0 <= index < size for index in value):
        raise ValueError(f"Invalid spatial {name} selector for size {size}")
    chosen = parse_kv_cache_skip_selector(value)
    if not chosen:
        raise ValueError(f"Empty spatial {name} selector")
    return chosen


def parse_spatial_schedule(value: object, steps: int, layers: int) -> tuple[tuple[float, ...], ...]:
    """Expand disjoint step/layer rules to keep fractions. Unselected calls stay dense.

    Each rule requires zero-based steps and a keep fraction. Omitting layers selects
    all main DiT blocks. Raise ValueError on unknown fields, overlap or bad bounds.
    """
    if not isinstance(value, list) or not value:
        raise ValueError("npu_h3_image_spatial_schedule must be a nonempty list")
    table = [[1.0] * layers for _ in range(steps)]
    assigned = set()
    for rule in value:
        if not isinstance(rule, dict) or set(rule) not in ({"steps", "keep"}, {"steps", "layers", "keep"}):
            raise ValueError("Spatial rules require steps and keep, with optional layers")
        keep = parse_spatial_keep(rule["keep"])
        blocks = _indices(rule["layers"], layers, "layers") if "layers" in rule else range(layers)
        for step in _indices(rule["steps"], steps, "steps"):
            for layer in blocks:
                if (step, layer) in assigned:
                    raise ValueError("Overlapping spatial step and layer rules")
                table[step][layer] = keep
                assigned.add((step, layer))
    return tuple(tuple(row) for row in table)


def _resolve_op(device: torch.device) -> _Operator | None:
    """Return the native sparse operator on a supported NPU, or None for ordinary attention."""
    if device.type != "npu":
        return None
    try:
        import torch_npu
    except ImportError:
        return None
    op = getattr(torch_npu, "npu_block_sparse_attention", None)
    if not callable(op) or not torch_npu.npu.get_device_name(device).lower().startswith(("ascend910_93", "ascend910c")):
        return None
    return op


def _pool(x: torch.Tensor) -> torch.Tensor:
    """Average unpadded [tokens, heads, dim] rows into [heads, blocks, dim].

    The last block divides by its valid row count, even for a one-token tail.
    """
    stop = x.size(0) // _BLOCK * _BLOCK
    means = x[:stop].unflatten(0, (-1, _BLOCK)).mean(dim=1)
    if stop < x.size(0):
        means = torch.cat((means, x[stop:].mean(dim=0, keepdim=True)))
    return means.transpose(0, 1).contiguous()


def _block_mask(
    q: torch.Tensor, k: torch.Tensor, prefix: int, count: int, neighbors: torch.Tensor | None = None
) -> torch.Tensor:
    """Select keys per head from unpadded, tiled Q/K in token-major order.

    Return an int8 [1, heads, query blocks, key blocks] mask with 1 for kept pairs.
    The first `prefix` blocks, including any mixed text/image block, attend densely.
    Each other row's budget includes the prefix and its own diagonal. Optional
    neighbors protect the surrounding tiles inside the same rounded budget.
    """
    scores = torch.bmm(_pool(q), _pool(k).transpose(1, 2))
    heads, blocks, _ = scores.shape
    diagonal = torch.arange(blocks, device=q.device)
    scores[:, :, :prefix] = float("inf")
    scores[:, diagonal, diagonal] = float("inf")
    if neighbors is not None:
        scores.masked_fill_(neighbors, float("inf"))
    indices = scores.topk(count, sorted=False).indices
    mask = torch.zeros((1, heads, blocks, blocks), dtype=torch.int8, device=q.device)
    mask[0].scatter_(-1, indices, 1)
    mask[:, :, :prefix, :] = 1
    return mask


@dataclass(frozen=True, slots=True)
class ImageSpatialBSA:
    """Reuse only the permutation within a request. Q/K scores change every layer and step."""

    order: torch.Tensor
    inverse: torch.Tensor
    prefix_blocks: int
    keep_blocks: int
    op: _Operator
    layer_counts: tuple[int, ...] = ()
    neighbors: torch.Tensor | None = None

    @classmethod
    def prepare(
        cls, layout: VideoTokenLayout, text_len: int, keep: float, device: torch.device
    ) -> ImageSpatialBSA | None:
        """Build request-local token indices on `device` for a validated keep fraction.

        The valid layout must contain `text_len` prefix rows followed by one raster
        128x128 target. The last tile fills any partial prefix block so complete
        tiles start at block boundaries. Suffix padding is excluded from both maps.
        Return None for unsupported layouts or devices, a missing operator, or a
        budget that selects every block.
        """
        if (
            keep == 1
            or text_len <= 0
            or len(layout.video_spans) != 1
            or layout.image_spans
            or layout.pre_rearranged
            or layout.rf_permutation
        ):
            return None
        span = layout.video_spans[0]
        if (
            span.role != "target"
            or span.start != text_len
            or span.latent_grid != _GRID
            or layout.used_len != text_len + span.length
        ):
            return None

        op = _resolve_op(device)
        if op is None:
            return None
        used = text_len + span.length
        prefix = (text_len + _BLOCK - 1) // _BLOCK
        blocks = (used + _BLOCK - 1) // _BLOCK
        count = max(prefix + 1, round(blocks * keep))
        if count >= blocks:
            return None

        raster = torch.arange(used, device="cpu")
        tiles = raster[text_len:].reshape(16, 8, 8, 16).transpose(1, 2).reshape(-1)
        order = torch.cat((raster[:text_len], tiles.roll((-text_len) % _BLOCK)))
        inverse = torch.empty_like(order)
        inverse[order] = raster
        return cls(order.to(device), inverse.to(device), prefix, count, op)

    def with_neighbors(self) -> ImageSpatialBSA:
        """Protect the 3x3 tile neighborhood without wrapping at the grid boundaries.

        Build one mask per request. The final tile can have part of its rows in
        the protected prefix. Its remaining rows still occupy the last block.
        Reserve nine image keys so top-k cannot evict protected tiles on interior rows.
        """
        prefix = self.prefix_blocks
        total = (self.order.numel() + _BLOCK - 1) // _BLOCK
        tiles = torch.arange(total - prefix, device="cpu")
        columns = _GRID[-1] // 16
        y, x = tiles // columns, tiles % columns
        mask = torch.zeros((total, total), dtype=torch.bool, device="cpu")
        mask[prefix:, prefix:] = ((y[:, None] - y).abs() <= 1) & ((x[:, None] - x).abs() <= 1)
        return replace(self, keep_blocks=max(self.keep_blocks, prefix + 9), neighbors=mask.to(self.order.device))

    def for_step(self, row: tuple[float, ...]) -> ImageSpatialBSA | None:
        """Share the permutation and assign rounded budgets to this step's main blocks.

        Return None when all rows round to dense. Each active block still includes
        the protected prefix and diagonal. No plan survives the current request.
        """
        total = (self.order.numel() + _BLOCK - 1) // _BLOCK
        minimum = self.prefix_blocks + (9 if self.neighbors is not None else 1)
        counts = tuple(max(minimum, round(total * keep)) for keep in row)
        if min(counts) >= total:
            return None
        return replace(self, layer_counts=counts)

    def forward_kwargs(self, layer: int | None = None) -> dict[str, ImageSpatialBSA]:
        """Select one main layer's plan, or pass through the plan when no index is given."""
        if layer is None or not self.layer_counts:
            return {"image_spatial_bsa": self}
        count = self.layer_counts[layer]
        if count * _BLOCK >= self.order.numel():
            return {}
        return {"image_spatial_bsa": replace(self, keep_blocks=count, layer_counts=())}

    @staticmethod
    def supports_layer(
        attention: Attention,
        backend: type[AttentionBackend] | None,
        *,
        strategy: bool,
        use_ring: bool,
        ascend_vsa: bool,
        gated: bool,
    ) -> bool:
        """Allow only plain, unsharded FlashAttention without a custom KV path.

        Use the backend already resolved for this call. A strategy, schedule,
        custom executor or VSA gate retains control even if it selected FlashAttention.
        """
        return (
            not strategy
            and backend is FlashAttentionBackend
            and not use_ring
            and not attention._schedule_configured
            and not attention._has_custom_attention
            and not attention.is_paged_kv_active()
            and attention.parallel_strategy.name == "none"
            and attention._effective_kv_cache_dtype() is None
            and not ascend_vsa
            and not gated
        )

    def supports(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, used: int, total: int) -> bool:
        """Check BF16 Q/K/V shaped [1, total, heads, 128] on the plan's device.

        `used` counts valid text and image tokens and must match the permutation.
        `total` also counts suffix padding. False leaves the existing dispatch in control.
        """
        return (
            q.device == k.device == v.device == self.order.device
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.ndim == 4
            and q.shape == k.shape == v.shape == (1, total, q.size(2), 128)
            and self.order.numel() == used <= total
        )

    def run(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        """Apply sparse attention to BF16 [total, heads, 128] Q/K/V in raster order.

        Gather valid tokens, recompute the per-head mask and pass `scale` to the
        native operator. Return the original tensor layout with suffix padding zeroed.
        Operator errors propagate. An incompatible output shape, dtype or device
        raises RuntimeError without retrying dense attention.
        """
        total = q.size(0)
        q, k, v = (x.index_select(0, self.order) for x in (q, k, v))
        mask = _block_mask(q, k, self.prefix_blocks, self.keep_blocks, self.neighbors)
        used = self.order.numel()
        out, _ = self.op(
            q,
            k,
            v,
            mask,
            [_BLOCK, _BLOCK],
            q_input_layout="TND",
            kv_input_layout="TND",
            num_key_value_heads=q.size(1),
            scale_value=scale,
            inner_precise=0,
            actual_seq_lengths=[used],
            actual_seq_lengths_kv=[used],
        )
        if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
            raise RuntimeError("MiniMax-H3-Image spatial BSA returned an incompatible output")
        restored = out.index_select(0, self.inverse)
        if total > used:
            restored = torch.cat((restored, out.new_zeros((total - used, *out.shape[1:]))))
        return restored

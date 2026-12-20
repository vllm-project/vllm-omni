# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-local spatial block selection for MiniMax-H3-Image on Ascend."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.abstract import VideoTokenLayout

_BLOCK = 128
_GRID = (1, 128, 128)
_Operator = Callable[..., tuple[torch.Tensor, torch.Tensor]]


def parse_spatial_keep(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not 0 < value <= 1:
        raise ValueError("npu_h3_image_spatial_keep must be a number in (0, 1]")
    return float(value)


def _resolve_op(device: torch.device) -> _Operator | None:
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
    stop = x.size(0) // _BLOCK * _BLOCK
    means = x[:stop].unflatten(0, (-1, _BLOCK)).mean(dim=1)
    if stop < x.size(0):
        means = torch.cat((means, x[stop:].mean(dim=0, keepdim=True)))
    return means.transpose(0, 1).contiguous()


def _block_mask(q: torch.Tensor, k: torch.Tensor, prefix: int, count: int) -> torch.Tensor:
    scores = torch.bmm(_pool(q), _pool(k).transpose(1, 2))
    heads, blocks, _ = scores.shape
    diagonal = torch.arange(blocks, device=q.device)
    scores[:, :, :prefix] = float("inf")
    scores[:, diagonal, diagonal] = float("inf")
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

    @classmethod
    def prepare(
        cls, layout: VideoTokenLayout, text_len: int, keep: float, device: torch.device
    ) -> ImageSpatialBSA | None:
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

    def forward_kwargs(self) -> dict[str, ImageSpatialBSA]:
        return {"image_spatial_bsa": self}

    def supports(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, used: int, total: int) -> bool:
        return (
            q.device == k.device == v.device == self.order.device
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and q.ndim == 4
            and q.shape == k.shape == v.shape == (1, total, q.size(2), 128)
            and self.order.numel() == used <= total
        )

    def run(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
        total = q.size(0)
        q, k, v = (x.index_select(0, self.order) for x in (q, k, v))
        mask = _block_mask(q, k, self.prefix_blocks, self.keep_blocks)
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

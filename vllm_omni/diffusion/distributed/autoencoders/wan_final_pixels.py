# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in, lossless final pixel assembly for spatially-sharded Wan decode.

A pipeline enters ``final_pixel_gather_context`` around a decode to assemble
the decoder's final output on group rank zero only. Without it the decoder
keeps its installed floating-point gather. Halo/global-attention collectives
and every rank's temporal cache are unaffected either way.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Protocol

import torch
import torch.distributed as dist

from vllm_omni.diffusion.distributed.in_flight import retain_failure_owners

FINAL_PIXEL_MODES = ("root_float", "root_uint8_allgather", "root_uint8_p2p")
_MAX_PENDING_OWNERS = 32


class _CompletionEvent(Protocol):
    def query(self) -> bool: ...


_PENDING_PIXEL_OWNERS: list[tuple[_CompletionEvent, tuple[object, ...]]] = []


@dataclass(frozen=True)
class FinalPixelGather:
    """How one decode assembles its final shards on group rank zero."""

    mode: str
    group: object
    rank: int
    world_size: int

    def __post_init__(self) -> None:
        if self.mode not in FINAL_PIXEL_MODES:
            raise ValueError(f"Final pixel gather mode must be one of {FINAL_PIXEL_MODES}")
        if self.world_size < 2 or not 0 <= self.rank < self.world_size:
            raise ValueError("Final pixel gather requires a rank inside a multi-rank group")

    @property
    def planar_uint8(self) -> bool:
        return self.mode.startswith("root_uint8_")

    @property
    def produce_output(self) -> bool:
        return self.rank == 0


_GATHER: ContextVar[FinalPixelGather | None] = ContextVar("wan_final_pixel_gather", default=None)


@contextmanager
def final_pixel_gather_context(gather: FinalPixelGather) -> Iterator[None]:
    if _GATHER.get() is not None:
        raise RuntimeError("Nested pixel-output execution is not supported")
    token = _GATHER.set(gather)
    try:
        yield
    finally:
        _GATHER.reset(token)


def current_final_pixel_gather() -> FinalPixelGather | None:
    return _GATHER.get()


def planar_uint8_pixels(video: torch.Tensor) -> torch.Tensor:
    """Convert decoded ``[1,3,F,H,W]`` video to exact ``[3,F,H,W]`` uint8 on its device.

    The streaming decoder ordinarily clamps to [-1, 1] after the temporal
    concatenation. These elementwise operations run before the spatial and
    temporal concatenation instead, retaining every decoder-dtype and FP32
    rounding boundary.
    """
    if video.ndim != 5 or video.shape[:2] != (1, 3) or not video.is_floating_point():
        raise ValueError("Final pixel conversion expects floating-point [1,3,F,H,W] video")
    frames = (video.clamp(-1.0, 1.0)[0] / 2 + 0.5).clamp(0, 1)
    return frames.float().mul_(255).round_().to(torch.uint8)


def _retain_until_complete(owners: list[object], device: torch.device) -> None:
    """Hold ``owners`` until the device stream has finished using them.

    Work.wait installs a stream dependency and need not block the host. An
    event recorded after reassembly also covers all receive-buffer consumers.
    """
    if device.type != "npu":
        return
    _PENDING_PIXEL_OWNERS[:] = [(event, held) for event, held in _PENDING_PIXEL_OWNERS if not event.query()]
    if len(_PENDING_PIXEL_OWNERS) >= _MAX_PENDING_OWNERS:
        raise RuntimeError("Final-pixel completion owners failed to retire; restart the workers")
    event = torch.npu.Event()
    event.record(torch.npu.current_stream(device))
    _PENDING_PIXEL_OWNERS.append((event, tuple(owners)))


def gather_final_pixels(
    local_video: torch.Tensor,
    *,
    gather: FinalPixelGather,
    split_dim: str,
    expected_extent: int | None,
) -> torch.Tensor:
    """Collect planar uint8 shards. No fallback after cache writes/communication.

    The complete owners include the original decoder output and every send/recv
    allocation until Work.wait has installed the stream completion dependency.
    A failure retains them for the lifetime of the worker.
    """
    if split_dim not in ("width", "height"):
        raise ValueError("Pixel output requires a spatial split")
    if local_video.ndim != 5 or local_video.shape[:2] != (1, 3):
        raise ValueError("Final pixel shard must be floating [1,3,F,H,W]")
    if not local_video.is_floating_point() or expected_extent is None or expected_extent <= 0:
        raise ValueError("Final pixel shard has invalid dtype/extent metadata")
    owners: list[object] = [local_video]
    try:
        pixels = planar_uint8_pixels(local_video).contiguous()
        owners.append(pixels)
        dim = 3 if split_dim == "width" else 2
        if pixels.shape[dim] * gather.world_size < expected_extent:
            raise ValueError("Final pixel shards cannot cover the authoritative full extent")
        received: list[torch.Tensor] = []
        if gather.mode == "root_uint8_allgather":
            received = [torch.empty_like(pixels) for _ in range(gather.world_size)]
            owners.extend(received)
            dist.all_gather(received, pixels, group=gather.group)
        elif gather.mode == "root_uint8_p2p":
            ops = []
            if gather.produce_output:
                received.append(pixels)
                for peer in range(1, gather.world_size):
                    buffer = torch.empty_like(pixels)
                    received.append(buffer)
                    owners.append(buffer)
                    global_peer = dist.get_global_rank(gather.group, peer)
                    ops.append(dist.P2POp(dist.irecv, buffer, global_peer, gather.group))
            else:
                root = dist.get_global_rank(gather.group, 0)
                ops.append(dist.P2POp(dist.isend, pixels, root, gather.group))
            works = dist.batch_isend_irecv(ops)
            owners.extend(works)
            for work in works:
                work.wait()
        else:
            raise ValueError("Byte assembly requires an explicit uint8 mode")
        if not gather.produce_output:
            _retain_until_complete(owners, pixels.device)
            return pixels.new_empty(0)
        result = torch.cat(received, dim=dim)
        if result.shape[dim] != expected_extent:
            result = result.narrow(dim, 0, expected_extent).contiguous()
        owners.append(result)
        _retain_until_complete(owners, result.device)
        return result
    except BaseException:
        retain_failure_owners(owners)
        raise

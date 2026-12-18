# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frames-only callback coordination for MiniMax-H3 VAE decoding."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from .temporal_chunks import decode_temporal_chunks

if TYPE_CHECKING:
    from .vae import MiniMaxH3VideoVAE

MiniMaxH3VideoChunkCallback = Callable[[torch.Tensor], None]


def _decode_pair(model: torch.nn.Module, group: dist.ProcessGroup, clips: torch.Tensor) -> torch.Tensor:
    """Split two clips across equal halves of the group and let the checkpoint stitch both grids."""
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    clip, offset = divmod(rank, world // 2)

    def run_tiles(tiles, tile_indices, forward_fn, stack_tiling, cls_agg=None):
        count = len(tiles) * 2 // world
        start = offset * count
        local = torch.cat([tile[clip : clip + 1] for tile in tiles[start : start + count]])
        decoded = torch.cat([forward_fn(part) for part in local.split((count + 1) // 2)])
        gathered = decoded.new_empty((world * count, *decoded.shape[1:]))
        dist.all_gather_into_tensor(gathered, decoded, group=group)
        return gathered.unflatten(0, (2, len(tiles))).unbind(1)

    saved_runner = model.__dict__.get("_run_tile_tasks")
    saved_parallel = model.parallel_tiling
    model._run_tile_tasks = run_tiles
    model.parallel_tiling = False
    try:
        return model._adaptive_decode(clips)
    finally:
        model.parallel_tiling = saved_parallel
        if saved_runner is None:
            del model._run_tile_tasks
        else:
            model._run_tile_tasks = saved_runner


def decode_h3_chunks(
    host: MiniMaxH3VideoVAE,
    latent: torch.Tensor,
    callback: MiniMaxH3VideoChunkCallback | None,
    *,
    group: dist.ProcessGroup | None,
) -> torch.Tensor:
    """Run the local temporal loop, synchronizing callback errors across ranks."""
    streaming = callback is not None
    owner = streaming
    if group is not None:
        rank = dist.get_rank(group)
        world_size = dist.get_world_size(group)
        # Ownership is positional: every rank supplies the callback and rank 0
        # publishes. Reduce only whether the ranks agree that this decode
        # streams, so the verdict is identical everywhere -- a rank-local
        # verdict would let a peer fall through and enter the decoder
        # collectives alone, hanging the stage instead of failing it.
        census = torch.tensor([int(streaming)], dtype=torch.int64, device=latent.device)
        dist.all_reduce(census, group=group)
        supplied = int(census.item())
        if supplied not in (0, world_size):
            raise ValueError(
                "MiniMax-H3 chunk callback must be supplied on every rank of the VAE "
                f"group or on none of them; got {supplied} of {world_size}"
            )
        # No rank supplied a callback: every rank runs a plain full decode.
        streaming = supplied == world_size
        owner = streaming and rank == 0

    error: BaseException | None = None

    def publish(raw: torch.Tensor) -> None:
        nonlocal error
        if not owner or error is not None:
            return
        try:
            decoded = host._revert_decoded(raw)
            frames = host._normalize_decoded_frames(decoded).contiguous()
            assert callback is not None
            callback(frames)
        except BaseException as exc:  # noqa: BLE001
            error = exc

    # Peer ranks run the temporal loop without materializing a second video.
    sink = publish if owner else ((lambda _frames: None) if streaming else None)
    pair = None
    if streaming and group is not None and latent.device.type == "npu" and host.can_pair_decode_tiles(latent):
        pair = partial(_decode_pair, host.model, group)
    result = decode_temporal_chunks(
        host.model,
        host._denormalize_latent(latent),
        sink,
        decode_pair=pair,
    )

    if group is not None:
        failed = torch.tensor([int(rank == 0 and error is not None)], dtype=torch.int32, device=latent.device)
        dist.broadcast(failed, src=dist.get_global_rank(group, 0), group=group)
        if int(failed.item()):
            if rank == 0:
                assert error is not None
                raise error
            raise RuntimeError("MiniMax-H3 video chunk callback failed on rank zero")
    elif error is not None:
        raise error

    if not result.numel():
        return result
    decoded = host._revert_decoded(result)
    return host._normalize_decoded_frames(decoded)

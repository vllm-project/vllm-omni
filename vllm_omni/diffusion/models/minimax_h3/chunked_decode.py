# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Frames-only callback coordination for MiniMax-H3 VAE decoding."""

from contextlib import ExitStack

import torch
import torch.distributed as dist

from .temporal_chunks import decode_temporal_chunks
from .vae_reshape import prepare_decode_latent_with_tiling


def decode_h3_chunks(host, latent, callback, *, group):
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
        owner = streaming and rank == 0

    error = None

    def publish(raw):
        nonlocal error
        if error is not None:
            return
        try:
            decoded = host._revert_decoded(raw)
            frames = host._normalize_decoded_frames(decoded).contiguous()
            callback(frames)
        except BaseException as exc:  # noqa: BLE001
            error = exc

    # Peer ranks run the temporal loop without materializing a second video.
    sink = publish if owner else ((lambda _frames: None) if streaming else None)
    with ExitStack() as tiles:
        result = decode_temporal_chunks(
            host.model, prepare_decode_latent_with_tiling(host, latent, tiles, all_outputs=True), sink
        )

        if group is not None:
            failed = torch.tensor([int(error is not None)], dtype=torch.int32, device=latent.device)
            dist.broadcast(failed, src=dist.get_global_rank(group, 0), group=group)
            if failed.item() and error is None:
                raise RuntimeError("MiniMax-H3 video chunk callback failed on rank zero")
        if error is not None:
            raise error

        if not result.numel():
            return result
        decoded = host._revert_decoded(result)
        return host._normalize_decoded_frames(decoded)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Spatially sharded WinoVae: one rank per band of the frames along height or width.

WinoVae exchanges halo lines inside its fused paths (``WinoVae.set_shard``), so no module is replaced;
:class:`WinoVaeSharding` splits the input along the shard axis and gathers the output. The shards need not be
equal: the decoder takes any extent, the encoder extents are multiples of the spatial compression factor so every
downsampling stride lands the same on every rank.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from .wino_vae import WinoVae
from .wino_vae_shard import Shard


def shard_extents(size: int, world_size: int, align: int = 1) -> list[int]:
    """Per-rank extents of an axis of ``size`` split over ``world_size`` ranks: as even as ``align`` allows (every
    extent a multiple of it), the remainder on the first ranks."""
    if size % align:
        raise ValueError(f"an axis of {size} is not a multiple of the shard unit {align}")
    units = size // align
    if units < world_size:
        raise ValueError(f"an axis of {size} cannot be split {world_size} ways in units of {align}")
    base, rem = divmod(units, world_size)
    return [(base + (1 if r < rem else 0)) * align for r in range(world_size)]


def adjacent_groups(group: dist.ProcessGroup) -> list[dist.ProcessGroup | None]:
    """The process group of each neighbouring pair of ``group``'s ranks. A collective over the default group: every
    process creates every pair, in the same order; a process outside a pair gets a non-member handle for it."""
    ranks = dist.get_process_group_ranks(group)
    return [dist.new_group([ranks[i], ranks[i + 1]]) for i in range(len(ranks) - 1)]


class WinoVaeSharding:
    """``model`` (a WinoVae) sharded along ``split_dim`` ("height" / "width") over ``group``.

    Every rank of ``group`` calls :meth:`decode` / :meth:`encode` with the full input, at the same point; each
    returns the full output on every rank (decode: on one rank when asked). The border lines travel as direct
    stores into the neighbours' symmetric-memory buffers where the ranks can map each other's memory, else over
    NCCL (see :class:`~.wino_vae_shard.Shard`). The model stays sharded between calls; :meth:`release` returns it
    to whole frames.
    """

    def __init__(self, model: WinoVae, group: dist.ProcessGroup, split_dim: str, *, _halo: str = "auto") -> None:
        if split_dim not in ("height", "width"):
            raise ValueError(f"split_dim must be 'height' or 'width', got {split_dim!r}")
        self.model = model
        self.group = group
        self.split_dim = split_dim
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.shard = Shard(
            self.rank,
            self.world_size,
            "h" if split_dim == "height" else "w",
            group,
            adjacent_groups(group),
            halo=_halo,
        )
        # The (input shape, dtype) of the last call; the symmetric-memory buffers are laid out for it.
        self._layout: tuple | None = None

    def _split(self, x: torch.Tensor, align: int) -> torch.Tensor:
        """This rank's band of ``x`` (a view), the extents recorded on the shard in latent units."""
        dim = 3 if self.split_dim == "height" else 4
        extents = shard_extents(x.shape[dim], self.world_size, align)
        self.shard.set_extents([e // align for e in extents])
        return x.narrow(dim, sum(extents[: self.rank]), extents[self.rank])

    def _gather(self, x_local: torch.Tensor, dst: int | None = None) -> torch.Tensor:
        """The ``[N, C, T, H, W]`` channels-last bands of every rank, joined along the shard axis: on every rank, or
        with ``dst`` (a rank of the group) on that rank only, the others returning an empty tensor.

        The collective runs on the physical ``(N, T, H, W, C)`` layout, which is contiguous, into slots of one buffer,
        so NCCL writes the result in place. Unequal bands gather into slots of the widest band; a narrower band sends
        a padded copy of itself and only the valid part of each slot is concatenated.
        """
        phys = x_local.permute(0, 2, 3, 4, 1)
        if not phys.is_contiguous():
            phys = phys.contiguous()
        dim = 2 if self.split_dim == "height" else 3
        extents = self.shard.output_extents(phys.shape[dim])
        widest = max(extents)
        send = phys
        if extents[self.rank] != widest:
            shape = list(phys.shape)
            shape[dim] = widest
            send = torch.empty(shape, dtype=phys.dtype, device=phys.device)
            send.narrow(dim, 0, extents[self.rank]).copy_(phys)
        receives = dst is None or self.rank == dst
        parts = torch.empty((self.world_size, *send.shape), dtype=phys.dtype, device=phys.device) if receives else None
        if dst is None:
            dist.all_gather(list(parts.unbind(0)), send, group=self.group)
        else:
            gather_list = list(parts.unbind(0)) if parts is not None else None
            dist.gather(send, gather_list, dst=dist.get_global_rank(self.group, dst), group=self.group)
            if parts is None:
                return x_local.new_zeros(0)
        slots = parts.unbind(0)
        full = torch.cat([slot.narrow(dim, 0, extent) for slot, extent in zip(slots, extents)], dim=dim)
        return full.permute(0, 4, 1, 2, 3)

    def decode_supported(self, z: torch.Tensor) -> bool:
        """Whether :meth:`decode` takes ``z``: at least one latent line per rank on the split axis."""
        return z.shape[3 if self.split_dim == "height" else 4] >= self.world_size

    def encode_supported(self, x: torch.Tensor) -> bool:
        """Whether :meth:`encode` takes ``x``: its split axis a multiple of the spatial compression with at least one
        unit per rank."""
        size = x.shape[3 if self.split_dim == "height" else 4]
        unit = self.model.config.scale_factor_spatial
        return size % unit == 0 and size // unit >= self.world_size

    def _activate(self, x: torch.Tensor) -> None:
        if self.model.shard is not self.shard:
            self.model.set_shard(self.shard)
        # A new frame size: the symmetric-memory buffers of the previous one are not reused, free them.
        layout = (tuple(x.shape[1:]), x.dtype)
        if self._layout is not None and self._layout != layout:
            self.model.release_frame_buffers(direct=True)
            self.shard.release_direct()
        self._layout = layout

    def release(self) -> None:
        if self.model.shard is self.shard:
            self.model.set_shard(None)

    def decode(self, z: torch.Tensor, dst: int | None = None) -> torch.Tensor:
        """The video of ``z`` (one sample at a time): on every rank, or on rank ``dst`` of the group only (the
        others get an empty tensor)."""
        self._activate(z)
        videos = [
            self._gather(self.model.decode(self._split(z[i : i + 1], 1), return_dict=False)[0], dst)
            for i in range(z.shape[0])
        ]
        return videos[0] if len(videos) == 1 else torch.cat(videos)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """The posterior parameters ``[N, 2 z, T', H', W']`` of ``x`` (one sample at a time), on every rank."""
        self._activate(x)
        unit = self.model.config.scale_factor_spatial
        assert unit is not None
        latents = [self._gather(self.model._encode(self._split(x[i : i + 1], unit))) for i in range(x.shape[0])]
        return latents[0] if len(latents) == 1 else torch.cat(latents)


__all__ = ["WinoVaeSharding", "adjacent_groups", "shard_extents"]

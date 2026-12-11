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

from collections.abc import Callable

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


class WinoVaeSharding:
    """``model`` (a WinoVae) sharded along ``split_dim`` ("height" / "width") over ``group``.

    Every rank of ``group`` calls :meth:`decode` / :meth:`encode` with the full input, at the same point; each
    returns the full output on every rank (decode: on one rank when asked). The border lines travel as direct
    stores into the neighbours' symmetric-memory buffers where the ranks can map each other's memory, else over
    NCCL (see :class:`~.wino_vae_shard.Shard`). The model stays sharded between calls; :meth:`release` returns it
    to whole frames.

    A call can be captured as a CUDA graph on every rank once it has run with the same input shape; the ranks then
    agree that every capture succeeded before any of them replays (the votes inside a call are rank-local during a
    capture, see :func:`~.wino_vae_shard.all_ranks_agree`). A first call of a shape is refused inside a capture.
    The graphs read the communication buffers by address: destroy them on every rank before :meth:`free_buffers`
    and before a call with another input shape, which frees the buffers of the previous one (see also
    :class:`~.wino_vae.WinoVae`).
    """

    def __init__(self, model: WinoVae, group: dist.ProcessGroup, split_dim: str, *, _halo: str = "auto") -> None:
        if split_dim not in ("height", "width"):
            raise ValueError(f"split_dim must be 'height' or 'width', got {split_dim!r}")
        _refuse_setup_in_capture()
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
        dim = 2 if self.split_dim == "height" else 3
        extents = self.shard.output_extents(phys.shape[dim])
        widest = max(extents)
        receives = dst is None or self.rank == dst
        # The storage differs per rank (only a receiving rank holds every band): the ranks agree it exists before
        # any of them enters the collective.
        failure: BaseException | None = None
        parts = None
        try:
            if not phys.is_contiguous():
                phys = phys.contiguous()
            send = phys
            if extents[self.rank] != widest:
                shape = list(phys.shape)
                shape[dim] = widest
                send = torch.empty(shape, dtype=phys.dtype, device=phys.device)
                send.narrow(dim, 0, extents[self.rank]).copy_(phys)
            if receives:
                parts = torch.empty((self.world_size, *send.shape), dtype=phys.dtype, device=phys.device)
        except RuntimeError as exc:  # out of memory, typically
            failure = exc
        self.shard.allocated(failure, "the gather storage")
        if dst is None:
            assert parts is not None
            dist.all_gather(list(parts.unbind(0)), send, group=self.group)
        else:
            gather_list = list(parts.unbind(0)) if parts is not None else None
            dist.gather(send, gather_list, dst=dist.get_global_rank(self.group, dst), group=self.group)
        # The joined output is a receiving rank's alone, and the next sample's collectives follow: every rank votes
        # on it, the ranks that receive nothing included.
        full = None
        failure = None
        if parts is not None:
            try:
                slots = parts.unbind(0)
                full = torch.cat([slot.narrow(dim, 0, extent) for slot, extent in zip(slots, extents)], dim=dim)
            except RuntimeError as exc:  # out of memory, typically
                failure = exc
        del parts
        self.shard.allocated(failure, "the gathered output")
        if full is None:
            return x_local.new_zeros(0)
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
        layout = (tuple(x.shape[1:]), x.dtype)
        if self.model.shard is not self.shard or self._layout != layout:
            _refuse_setup_in_capture()
        if self.model.shard is not self.shard:
            self.model.set_shard(self.shard)
        # A new frame size: the symmetric-memory buffers of the previous one are not reused, free them.
        if self._layout is not None and self._layout != layout:
            self.model.release_frame_buffers(direct=True)
            self.shard.release_direct()
        self._layout = layout

    def release(self) -> None:
        if self.model.shard is self.shard:
            self.model.set_shard(None)

    def free_buffers(self) -> None:
        """Free the frame and communication buffers, symmetric memory included; the next call allocates them again
        (a collective, as on a new frame size)."""
        self.model.release_frame_buffers(direct=True)
        self.shard.free_direct()
        self._layout = None

    def decode(self, z: torch.Tensor, dst: int | None = None) -> torch.Tensor:
        """The video of ``z`` (one sample at a time): on every rank, or on rank ``dst`` of the group only (the
        others get an empty tensor)."""
        self._activate(z)
        return _batched(
            lambda i: self._gather(self.model.decode(self._split(z[i : i + 1], 1), return_dict=False)[0], dst),
            z.shape[0],
            self.shard.allocated,
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """The posterior parameters ``[N, 2 z, T', H', W']`` of ``x`` (one sample at a time), on every rank."""
        self._activate(x)
        unit = self.model.config.scale_factor_spatial
        assert unit is not None
        return _batched(
            lambda i: self._gather(self.model._encode(self._split(x[i : i + 1], unit))),
            x.shape[0],
            self.shard.allocated,
        )


def _refuse_setup_in_capture() -> None:
    """Raise while the current stream captures a CUDA graph. For the points that set up a call's communication
    buffers: the ranks exchange them on the host, guarded by votes a capture cannot hold, so the same call must
    have run once before it is captured. Every rank is at the same point, so every rank raises."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "a sharded WinoVae call can be captured as a CUDA graph only after it has run once with the same "
            "input shape (its communication buffers are set up by host exchanges between the ranks)"
        )


def _batched(
    sample: Callable[[int], torch.Tensor],
    batch: int,
    allocated: Callable[[BaseException | None, str], None],
) -> torch.Tensor:
    """``sample(0) .. sample(batch - 1)`` (each a ``[1, ...]`` result, or the empty placeholder on a rank that does
    not receive) as one ``[batch, ...]`` channels-last tensor, each written into it as it arrives: one sample is
    alive besides the result, not the whole batch twice. Every rank calls ``sample`` for every index, in order (each
    call runs collectives); a rank that receives nothing returns the first placeholder. ``allocated`` (the shard's)
    has the ranks agree the result exists before the next sample's collectives: only receiving ranks allocate it."""
    first = sample(0)
    if batch == 1:
        return first
    out = placeholder = None
    failure: BaseException | None = None
    if first.numel():
        layout = torch.channels_last_3d if first.dim() == 5 else torch.contiguous_format
        try:
            out = torch.empty((batch, *first.shape[1:]), dtype=first.dtype, device=first.device, memory_format=layout)
        except RuntimeError as exc:  # out of memory, typically
            failure = exc
    allocated(failure, "the batched result")
    if out is not None:
        out[:1].copy_(first)
    else:
        placeholder = first
    del first  # copied: not alive while the next sample decodes
    for i in range(1, batch):
        part = sample(i)
        if out is not None:
            out[i : i + 1].copy_(part)
        del part
    return placeholder if out is None else out


__all__ = ["WinoVaeSharding", "shard_extents"]

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-request reference ownership and latent exchange for MAGI-2."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.distributed as dist

from vllm_omni.diffusion.distributed.utils import sync_stage_errors

from .parallel import Magi2ParallelGroup


@dataclass(frozen=True)
class ReferenceTask:
    """One entry of the per-kind lists returned by split_groups, or the separate first frame."""

    kind: Literal["first_frame", "image", "video", "audio"]
    index: int
    owner: int


def plan_references(
    *,
    degree: int,
    images: int,
    videos: int,
    audios: int,
    first_frame: bool,
    video_seconds: Sequence[float | None] | None = None,
) -> tuple[ReferenceTask, ...]:
    """Place long clips first, preferring non-text groups on ties. Keep each modality's slot order."""
    if degree < 1 or min(images, videos, audios) < 0:
        raise ValueError("MAGI-2 reference degree must be positive and media counts non-negative")
    if video_seconds is not None and len(video_seconds) != videos:
        raise ValueError("MAGI-2 needs a duration for each video, or None for an unknown duration")
    loads = [0.0] * degree

    def assign(cost: float = 1.0) -> int:
        owner = min(range(degree), key=lambda i: (loads[i], i == 0))
        loads[owner] += cost
        return owner

    durations = [s if s is not None and math.isfinite(s) and s > 0 else 1.0 for s in video_seconds or [None] * videos]
    video_owners = {i: assign(durations[i]) for i in sorted(range(videos), key=durations.__getitem__, reverse=True)}
    tasks = [ReferenceTask("first_frame", 0, assign())] if first_frame else []
    tasks.extend(ReferenceTask("image", i, assign()) for i in range(images))
    tasks.extend(ReferenceTask("video", i, video_owners[i]) for i in range(videos))
    tasks.extend(ReferenceTask("audio", i, assign()) for i in range(audios))
    return tuple(tasks)


def exchange_conditions(
    tasks: Sequence[ReferenceTask],
    local: Mapping[ReferenceTask, torch.Tensor],
    *,
    text: torch.Tensor | None,
    audio_parents: Sequence[int],
    group: Magi2ParallelGroup,
    cpu_group: dist.ProcessGroup | None,
    group_size: int,
    device: str | torch.device,
) -> dict[str, Any]:
    """Publish one leader's tensor per slot to all denoising ranks.

    Group zero owns the text features. Each contiguous group of group_size
    ranks supplies its visual and audio tensors from its first rank only.
    All ranks finish local encoding and agree on errors before calling this
    function. Only plans and tensor descriptors travel over the CPU group.
    """
    distributed = group.world_size > 1
    status = torch.empty((), dtype=torch.int32, device="cpu")

    def agree(stage: str):
        if not distributed:
            return nullcontext()
        if cpu_group is None:
            raise RuntimeError("MAGI-2 reference exchange needs a CPU group")
        return sync_stage_errors(f"MAGI-2 reference {stage}", cpu_group, status)

    with agree("staging"):
        plan = (tuple(tasks), tuple(audio_parents), group_size)
        sources = [0, *(task.owner * group_size for task in tasks)]
        if group_size <= 0 or any(rank < 0 or rank + group_size > group.world_size for rank in sources):
            raise ValueError("invalid reference owner group")
        if set(local) != {task for task in tasks if task.owner * group_size == group.rank}:
            raise ValueError("reference tensors do not match their assigned slots")
        tensors: dict[int, torch.Tensor] = {}
        if group.rank == 0:
            if text is None:
                raise ValueError("missing text features")
            tensors[0] = text.to(device).contiguous()
        for slot, task in enumerate(tasks, start=1):
            if task in local:
                tensors[slot] = local[task].to(device).contiguous()
        descriptors = {i: (tuple(t.shape), t.dtype) for i, t in tensors.items()}

    if distributed:
        metadata: list[Any] = [None] * group.world_size
        with torch.inference_mode(False):
            dist.all_gather_object(metadata, (plan, group.rank, descriptors), group=cpu_group)
        with agree("allocation"):
            if any(remote != plan for remote, _, _ in metadata):
                raise ValueError("worker reference plans disagree")
            by_rank = {rank: specs for _, rank, specs in metadata}
            if group.group is None:
                raise RuntimeError("missing reference device group")
            ranks = dist.get_process_group_ranks(group.group)
            for slot, src in enumerate(sources):
                if src != group.rank:
                    shape, dtype = by_rank[src][slot]
                    tensors[slot] = torch.empty(shape, device=device, dtype=dtype)
        for slot, src in enumerate(sources):
            dist.broadcast(tensors[slot], src=ranks[src], group=group.group)

    first = None
    refs: dict[str, list[torch.Tensor]] = {"audio": [], "image": [], "video": []}
    for slot, task in enumerate(tasks, start=1):
        if task.kind == "first_frame":
            first = tensors[slot]
        else:
            refs[task.kind].append(tensors[slot])
    return {
        "text": tensors[0],
        "first_frame": first,
        "audio_parents": list(audio_parents),
        "ref_images": refs["image"],
        "ref_videos": refs["video"],
        "ref_audios": refs["audio"],
    }

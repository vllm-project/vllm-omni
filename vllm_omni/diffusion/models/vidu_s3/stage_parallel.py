# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage-parallel orchestration and topology layout for Vidu S3 Avatar streaming.

Splits a world group into a Refiner/VAE stage group and a Backbone stage group
described by an immutable :class:`StageParallelLayout`, overlapping Backbone
generation for window ``N + 1`` with Refiner and LightVAE decode of window ``N``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from vllm_omni.diffusion.data import DiffusionOutput, DiffusionRequestAbortedError
from vllm_omni.diffusion.distributed.errors import DistributedExecutionError
from vllm_omni.diffusion.distributed.group_coordinator import GroupCoordinator
from vllm_omni.diffusion.distributed.utils import sync_stage_errors
from vllm_omni.errors import OmniClientError
from vllm_omni.platforms import current_omni_platform

DEFAULT_STAGE_RANKS = 4


@dataclass(frozen=True)
class StageParallelLayout:
    """Immutable rank partition between Refiner/VAE and Backbone stage groups."""

    refiner_ranks: tuple[int, ...]
    backbone_ranks: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.refiner_ranks or not self.backbone_ranks:
            raise ValueError("StageParallelLayout requires non-empty refiner_ranks and backbone_ranks")
        if len(set(self.refiner_ranks) | set(self.backbone_ranks)) != self.world_size:
            raise ValueError("StageParallelLayout ranks must be unique and disjoint across stage groups")

    @classmethod
    def from_world_ranks(
        cls,
        ranks: Sequence[int],
        *,
        refiner_size: int | None = None,
    ) -> StageParallelLayout:
        """Partition ordered world ranks into contiguous Refiner and Backbone subgroups."""
        ordered = tuple(ranks)
        if len(ordered) < 2:
            raise ValueError(f"Stage-parallel streaming requires at least 2 ranks, got {len(ordered)}")
        split = len(ordered) // 2 if refiner_size is None else refiner_size
        if split <= 0 or split >= len(ordered):
            raise ValueError(f"Invalid stage-parallel split {split} for {len(ordered)} ranks")
        return cls(refiner_ranks=ordered[:split], backbone_ranks=ordered[split:])

    @property
    def world_size(self) -> int:
        return len(self.refiner_ranks) + len(self.backbone_ranks)

    @property
    def refiner_size(self) -> int:
        return len(self.refiner_ranks)

    @property
    def backbone_size(self) -> int:
        return len(self.backbone_ranks)

    @property
    def output_rank(self) -> int:
        return self.refiner_ranks[0]

    @property
    def source_rank(self) -> int:
        return self.backbone_ranks[0]

    @property
    def transfer_ranks(self) -> tuple[int, int]:
        return (self.output_rank, self.source_rank)

    def is_refiner(self, rank: int) -> bool:
        return rank in self.refiner_ranks

    def is_backbone(self, rank: int) -> bool:
        return rank in self.backbone_ranks


@contextmanager
def avatar_stage_transport() -> Iterator[None]:
    """Retire the worker group if another rank might be inside a stage collective."""
    try:
        yield
    except Exception as exc:
        raise DistributedExecutionError("Vidu S3 stage communication failed") from exc


def group_rank(group: Any) -> int:
    """Resolve the caller's global rank from ``group``."""
    rank = getattr(group, "rank", None)
    if rank is not None:
        return int(rank)
    ranks = getattr(group, "ranks", None)
    rank_in_group = int(group.rank_in_group)
    if ranks and 0 <= rank_in_group < len(ranks):
        return int(ranks[rank_in_group])
    return rank_in_group


def resolve_stage_layout(pipeline: Any, group: Any) -> StageParallelLayout:
    """Return the pipeline's configured stage layout or derive one from ``group.ranks``."""
    layout = getattr(pipeline, "stage_layout", None)
    if isinstance(layout, StageParallelLayout):
        return layout
    ranks = getattr(group, "ranks", None)
    if ranks and len(ranks) >= 2:
        return StageParallelLayout.from_world_ranks(ranks)
    return StageParallelLayout.from_world_ranks(range(2 * DEFAULT_STAGE_RANKS))


def init_stage_groups(
    pipeline: Any,
    group: GroupCoordinator,
    *,
    layout: StageParallelLayout | None = None,
) -> StageParallelLayout:
    """Create the Refiner, Backbone, and leader-transfer process groups once."""
    if pipeline.avatar_transfer_group is not None:
        return resolve_stage_layout(pipeline, group)
    resolved = layout if layout is not None else StageParallelLayout.from_world_ranks(group.ranks)
    world_ranks = tuple(group.ranks)
    if set(resolved.refiner_ranks) | set(resolved.backbone_ranks) != set(world_ranks):
        raise ValueError("StageParallelLayout must partition the world group ranks")
    if resolved.output_rank != world_ranks[0]:
        raise ValueError("StageParallelLayout output_rank must match rank 0 of the world group")
    backend = current_omni_platform.dist_backend
    refiner_group = dist.new_group(list(resolved.refiner_ranks), backend=backend)
    backbone_group = dist.new_group(list(resolved.backbone_ranks), backend=backend)
    transfer_group = dist.new_group(list(resolved.transfer_ranks), backend="gloo")
    pipeline.stage_layout = resolved
    pipeline.avatar_refiner_group = refiner_group
    pipeline.avatar_backbone_group = backbone_group
    pipeline.avatar_transfer_group = transfer_group
    return resolved


def stage_portrait(
    pipeline: Any,
    payload: dict,
    group: GroupCoordinator,
    w: int,
    h: int,
    *,
    encode_portrait_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    run_on_rank_zero_fn: Callable[..., Any],
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Encode the portrait on rank 0 and broadcast the HR reference within the Refiner group."""
    layout = resolve_stage_layout(pipeline, group)
    rank = group_rank(group)
    reference: torch.Tensor | None = None
    pipeline.stage_reached = True

    def encode() -> torch.Tensor:
        nonlocal reference
        portrait = payload.get("image", payload.get("image_path"))
        try:
            codec = pipeline.stage_model("vae")
        except OSError as exc:
            raise RuntimeError("Could not load the Vidu S3 VAE checkpoint") from exc
        try:
            low, high = pipeline.conditioning.get(
                "portrait",
                lambda: (payload["digests"]["portrait"], w, h),
                lambda: encode_portrait_fn(codec, portrait, (w, h), pipeline.device),
            )
        except OSError as exc:
            raise OmniClientError("Could not read the Vidu S3 portrait") from exc
        reference = high.contiguous()
        return low.contiguous()

    cond = run_on_rank_zero_fn(group, encode, client_error=OmniClientError, tensor_payload=True, transport_guard=True)
    if layout.is_refiner(rank):
        with avatar_stage_transport():
            if rank != layout.output_rank:
                reference = cond.new_empty((*cond.shape[:-2], 2 * cond.size(-2), 2 * cond.size(-1)))
            assert reference is not None
            dist.broadcast(reference, src=layout.output_rank, group=pipeline.avatar_refiner_group)
    return cond, reference


def stream_avatar_stages(
    pipeline: Any,
    payload: dict,
    group: GroupCoordinator,
    *,
    get_emit_chunk_fn: Callable[[], Callable[[DiffusionOutput], None] | None],
    check_cancellation_fn: Callable[[], None],
    frames_to_rgb_fn: Callable[[torch.Tensor], torch.Tensor],
    body_frames: int,
    samples_per_frame: int,
    audio_sample_rate: int,
) -> DiffusionOutput:
    """Overlap Backbone window ``N + 1`` with Refiner and LightVAE decode of window ``N``."""
    layout = resolve_stage_layout(pipeline, group)
    rank = group_rank(group)
    source_rank = layout.source_rank
    output_rank = layout.output_rank
    is_backbone = layout.is_backbone(rank)
    rollout = pipeline._prepare_rollout(payload, group)
    emit = get_emit_chunk_fn()
    pipeline.stage_reached = True
    upscaler = None
    status = torch.zeros((), dtype=torch.int32, device="cpu")
    try:
        with sync_stage_errors(
            "Vidu S3 stage loading",
            group.cpu_group,
            status,
            fatal_collective_error=DistributedExecutionError,
        ):
            if rank == output_rank and emit is None:
                raise RuntimeError("Vidu S3 requires a replying worker with request streaming")
            if is_backbone:
                pipeline.backbone = pipeline.stage_model("backbone")
                if rank == source_rank:
                    upscaler = pipeline.resident_models.get("upscaler")
                    if upscaler is None:
                        from .dense_refiner import LatentUpscaler

                        upscaler = LatentUpscaler.from_checkpoint(pipeline.checkpoint.refiner, pipeline.device)
                        pipeline.resident_models["upscaler"] = upscaler
            else:
                pipeline.refiner = pipeline.stage_model("refiner")

        total = (rollout.num_frames - 1) // (4 * body_frames)
        batch, channels, _, height, width = rollout.cond.shape
        upscaled_shape = (batch, channels, body_frames + 1, 2 * height, 2 * width)
        wire_size = math.prod(upscaled_shape)
        wire_device = wire_host = None
        with sync_stage_errors(
            "Vidu S3 latent receive buffers",
            group.cpu_group,
            status,
            fatal_collective_error=DistributedExecutionError,
        ):
            if not is_backbone:
                pipeline.vae = pipeline.stage_model("vae")
                wire_device = torch.empty(wire_size, dtype=torch.float32, device=pipeline.device)
            if rank == output_rank:
                wire_host = torch.empty(wire_size, dtype=torch.float32, device="cpu")

        upscaled = previous_lr = None
        for index in range(total + 1):
            try:
                check_cancellation_fn()
            except DiffusionRequestAbortedError:
                raise
            except Exception as exc:
                raise DistributedExecutionError("Vidu S3 cancellation synchronization failed") from exc
            transfer = None
            with sync_stage_errors(
                "Vidu S3 window generation",
                group.cpu_group,
                status,
                fatal_collective_error=DistributedExecutionError,
            ):
                if is_backbone and index < total:
                    with avatar_stage_transport():
                        next_latent = pipeline._denoise_window(rollout, index)
                    if upscaler is not None:
                        lr = next_latent.float()
                        window = lr if previous_lr is None else torch.cat((previous_lr, lr), dim=2)
                        with torch.autocast(pipeline.device.type, enabled=False):
                            prepared = upscaler(window)
                        previous_lr = lr[:, :, -1:].clone()
                        transfer = prepared.flatten().to(device="cpu", dtype=torch.float32).contiguous()
                elif not is_backbone and index:
                    if upscaled is None:
                        raise RuntimeError("Vidu S3 refinement requires an upscaled backbone window")
                    frame_start = rollout.emitted_frames
                    frames = pipeline._refine_window(
                        rollout,
                        None,
                        index - 1,
                        last=index == total,
                        upscaled_latent=upscaled,
                        transport_guard=True,
                    )
                    if rank == output_rank:
                        assert emit is not None and rollout.soundtrack is not None
                        audio_start = frame_start * samples_per_frame
                        audio_end = rollout.emitted_frames * samples_per_frame
                        audio = rollout.soundtrack[:, audio_start:audio_end].T.clone(
                            memory_format=torch.contiguous_format
                        )
                        emit(
                            DiffusionOutput(
                                output=(frames_to_rgb_fn(frames[0]), audio, audio_sample_rate),
                                chunk_index=index - 1,
                                total_chunks=total,
                                finished=False,
                                video_output_index=0,
                            )
                        )
            if index == total:
                break
            with avatar_stage_transport():
                if rank == source_rank:
                    assert transfer is not None
                    dist.send(transfer, dst=output_rank, group=pipeline.avatar_transfer_group)
                elif rank == output_rank:
                    assert wire_host is not None and wire_device is not None
                    dist.recv(wire_host, src=source_rank, group=pipeline.avatar_transfer_group)
                    wire_device.copy_(wire_host)
                if not is_backbone:
                    assert wire_device is not None
                    dist.broadcast(wire_device, src=output_rank, group=pipeline.avatar_refiner_group)
                    upscaled = wire_device.view(upscaled_shape)
    finally:
        if pipeline.backbone is not None:
            pipeline.backbone.reset()
        if pipeline.refiner is not None:
            pipeline.refiner.reset()
        if pipeline.vae is not None:
            pipeline.vae.reset_causal_state()
        pipeline.backbone = pipeline.refiner = pipeline.vae = None
    return DiffusionOutput(finished=True, chunk_index=total - 1, total_chunks=total)

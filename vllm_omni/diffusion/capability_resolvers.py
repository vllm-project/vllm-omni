# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Lightweight, model-owned declarations for checkpoint-dependent contracts.

These functions consume the resolved deployment fields already in memory.
Worker-only checkpoint facts are deliberately not reconstructed from model
names, paths, filesystem probes, or another Hugging Face configuration load.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace

from vllm_omni.model_executor.models.minimax_h3.continuation_request import (
    CONTINUATION_PINS,
    DEFAULT_CONTINUE_OVERLAP_FRAMES,
    DEFAULT_LATENT_CACHE_CLIPS,
    FRAME_GRID_OFFSET,
    GUIDE_CACHE_BACKENDS,
    LATENT_CACHE_CLIPS_CONFIG,
    NEW_FRAME_GROUP,
    latent_cache_dir,
)
from vllm_omni.model_executor.models.minimax_h3.long_video import (
    MINIMAX_H3_FPS,
    MINIMAX_H3_MAX_CONTINUATION_SECONDS,
    MINIMAX_H3_MAX_OUTPUT_SECONDS,
    MINIMAX_H3_MIN_OUTPUT_SECONDS,
    aligned_frame_limit,
)
from vllm_omni.request_capabilities import (
    ContinuationConstraint,
    FrameGrid,
    InputConstraint,
    LatentStore,
    RequestConstraints,
)
from vllm_omni.serving_capabilities import (
    IMAGE_RESPONSE,
    IMAGE_TO_VIDEO,
    TEXT_TO_IMAGE,
    TEXT_TO_VIDEO,
    VIDEO_TO_VIDEO,
    ServingCapabilities,
    declare_capabilities,
)

_H3_SOURCES = (
    "vllm_omni/diffusion/models/minimax_h3/pipeline_minimax_h3.py",
    "vllm_omni/model_executor/models/minimax_h3/checkpoint.py",
    "vllm_omni/model_executor/models/minimax_h3/encoder_processing.py",
    "vllm_omni/model_executor/models/minimax_h3/continuation_request.py",
    "vllm_omni/model_executor/models/minimax_h3/long_video.py",
    "vllm_omni/diffusion/models/minimax_h3/continuation.py",
    "vllm_omni/diffusion/models/minimax_h3/latent_cache.py",
)
_H3_FRAME_GRID = FrameGrid(step=NEW_FRAME_GROUP, offset=FRAME_GRID_OFFSET)
_H3_CONTINUATION = ContinuationConstraint(
    support="supported",
    fps=MINIMAX_H3_FPS,
    frame_grid=_H3_FRAME_GRID,
    min_seconds=MINIMAX_H3_MIN_OUTPUT_SECONDS,
    max_seconds=MINIMAX_H3_MAX_OUTPUT_SECONDS,
    max_frames=aligned_frame_limit(MINIMAX_H3_MAX_OUTPUT_SECONDS),
    max_timeline_seconds=MINIMAX_H3_MAX_CONTINUATION_SECONDS,
    continue_from_grid=FrameGrid(step=NEW_FRAME_GROUP),
    overlap_grid=_H3_FRAME_GRID,
    default_overlap_frames=DEFAULT_CONTINUE_OVERLAP_FRAMES,
    audio_grid_frames=3,
    pin_modes=CONTINUATION_PINS,
    return_overlap="supported",
    latent_store=LatentStore(capacity=DEFAULT_LATENT_CACHE_CLIPS, persistent=False),
)
MINIMAX_H3_CAPABILITIES = declare_capabilities(
    *(
        replace(
            profile,
            outputs=("video", "audio"),
            support="unknown",
            reason_code="worker_checkpoint_tasks_unavailable",
            request=RequestConstraints(
                inputs={
                    role: InputConstraint(support="supported", min_count=0, max_count=1)
                    for role in ("source_video", "video_noise_mask", "audio_noise_mask")
                },
                continuation=_H3_CONTINUATION,
            ),
        )
        for profile in (TEXT_TO_VIDEO, IMAGE_TO_VIDEO, VIDEO_TO_VIDEO)
    ),
    sources=_H3_SOURCES,
    unknown_reason="worker_checkpoint_tasks_unavailable",
)
MINIMAX_H3_CAPABILITIES_RESOLVER = "vllm_omni.diffusion.capability_resolvers.resolve_minimax_h3_capabilities"

COSMOS3_CAPABILITIES = declare_capabilities(
    IMAGE_RESPONSE,
    TEXT_TO_IMAGE,
    replace(IMAGE_TO_VIDEO, constraints=(("optional_outputs", ("audio",)),)),
    *(
        replace(
            profile,
            support="unknown",
            reason_code="worker_scheduler_mode_unavailable",
            constraints=(("optional_outputs", ("audio",)),),
        )
        for profile in (TEXT_TO_VIDEO, VIDEO_TO_VIDEO)
    ),
    sources=("vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py",),
    unknown_reason="worker_scheduler_mode_unavailable",
)


def _field(value: object, name: str) -> object:
    return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)


def _stage_task_type(stage: object) -> object:
    for owner in ("diffusion_config", "model_config", "engine_args"):
        task = _field(_field(stage, owner), "task_type")
        if task is not None:
            return task
    return None


def _stage_value(stage: object, name: str) -> object:
    value = _field(_field(stage, "diffusion_config"), name)
    return _field(_field(stage, "engine_args"), name) if value is None else value


def _stage_flag(stages: Sequence[object], name: str) -> bool | None:
    values = {bool(value) for stage in stages if (value := _stage_value(stage, name)) is not None}
    return values.pop() if len(values) == 1 else None if values else False


def _latent_cache_capacity(configs: Sequence[Mapping[str, object]]) -> int | None:
    values = [config[LATENT_CACHE_CLIPS_CONFIG] for config in configs if LATENT_CACHE_CLIPS_CONFIG in config]
    if not values:
        return DEFAULT_LATENT_CACHE_CLIPS
    if any(value != values[0] for value in values) or type(values[0]) is not int or values[0] < 0:
        return None
    return values[0]


def _latent_cache_persistent(configs: Sequence[Mapping[str, object] | None]) -> bool | None:
    try:
        persistent = {latent_cache_dir(config) is not None for config in configs or (None,)}
    except ValueError:
        return None
    return persistent.pop() if len(persistent) == 1 else None


def _refuses_timeline_guides(stages: Sequence[object]) -> bool | None:
    refused = set()
    for stage in stages:
        backend, application = _stage_value(stage, "cache_backend"), _stage_value(stage, "lora_application")
        if backend is None and application is None:
            continue
        startup_merge = application == "startup-merge" and bool(_stage_value(stage, "lora_path"))
        refused.add(
            str(backend or "none").lower() not in GUIDE_CACHE_BACKENDS
            or (startup_merge and _stage_value(stage, "lora_scale") != 0)
        )
    return refused.pop() if len(refused) == 1 else None


def _continuation_facts(stages: Sequence[object]) -> dict[str, object]:
    configs = [
        config
        for stage in stages
        for owner in ("diffusion_config", "engine_args")
        if isinstance(config := _field(_field(stage, owner), "additional_config"), Mapping)
    ]
    capacity = _latent_cache_capacity(configs)
    kv_isolate, step_execution = _stage_flag(stages, "kv_isolate"), _stage_flag(stages, "step_execution")
    facts: dict[str, object] = {
        "pin_modes": None if kv_isolate is None else ("none",) if kv_isolate else CONTINUATION_PINS,
        "continue_into": (
            "unsupported" if kv_isolate or step_execution or _refuses_timeline_guides(stages) else "unknown"
        ),
        "latent_store": LatentStore(capacity=capacity, persistent=capacity != 0 and _latent_cache_persistent(configs)),
    }
    if capacity == 0:
        facts["support"] = facts["continue_into"] = "unsupported"
    return facts


def _with_continuation(declaration: ServingCapabilities, facts: dict[str, object]) -> ServingCapabilities:
    operations = []
    for operation in declaration.operations:
        profiles = []
        for profile in operation.profiles:
            request = profile.request
            if request is not None and request.continuation is not None:
                continuation = request.continuation.model_copy(update=facts)
                profile = replace(profile, request=request.model_copy(update={"continuation": continuation}))
            profiles.append(profile)
        operations.append(replace(operation, profiles=tuple(profiles)))
    return replace(declaration, operations=tuple(operations))


def resolve_minimax_h3_capabilities(declaration: ServingCapabilities, stages: Sequence[object]) -> ServingCapabilities:
    """Apply explicit partition exclusions; release task lists stay unknown.

    ``task_type`` chooses FL2VA/Ref2VA components. The worker subsequently
    reads the release's task list, which can further narrow those components.
    Ref2VA excludes text-only generation. T2VA/FL2VA can still consume
    source_video with latent masks, so they do not exclude all V2V requests.
    """
    declaration = _with_continuation(declaration, _continuation_facts(stages))
    task_types = {str(task).lower() for stage in stages if (task := _stage_task_type(stage)) is not None}
    if len(task_types) != 1:
        return declaration
    task_type = task_types.pop()
    excluded = {"text_to_video"} if task_type == "ref2va" else set()
    profiles = [
        profile
        for operation in declaration.operations
        for profile in operation.profiles
        if profile.support != "unsupported"
    ]
    return declare_capabilities(
        *(
            replace(profile, support="unsupported", reason_code="startup_partition_excludes_profile")
            if profile.id in excluded
            else profile
            for profile in profiles
        ),
        sources=declaration.sources,
        unknown_reason="worker_checkpoint_tasks_unavailable",
    )

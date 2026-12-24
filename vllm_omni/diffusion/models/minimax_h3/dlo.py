# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 request compatibility for DLO weight collectives."""

from collections.abc import Callable, Mapping
from typing import Literal

from vllm_omni.diffusion.data import OmniDiffusionConfig, uses_rank_local_dp_concurrency
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.weight_management.startup import execution_offload_facts
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.minimax_h3.checkpoint import is_minimax_h3_modular, resolve_minimax_h3_partition
from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderConditioning
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import (
    resolve_minimax_h3_num_frames,
    resolve_minimax_h3_task,
)
from vllm_omni.model_executor.models.minimax_h3.long_video import validate_encoded_frame_limit

from .continuation import plan_continuation_windows, resolve_continuation


def _dlo_conditioning_layout(
    od_config: OmniDiffusionConfig,
) -> Literal["rank_local", "shared_single_rank_dit", "shared_multi_rank_dit"] | None:
    """Different requests can share a wave only if all conditioning work is local."""
    if not uses_rank_local_dp_concurrency(od_config) or od_config.parallel_config.hsdp_data_parallel:
        return None
    if od_config.step_execution or od_config.streaming_output:
        return None
    parallel = od_config.parallel_config
    if parallel.data_parallel_size != parallel.world_size:
        return "shared_multi_rank_dit"
    if od_config.model_loaded.get("text_encoder", True) and (
        parallel.text_encoder_tp_size != 1 or execution_offload_facts(od_config).text_encoder_allgather
    ):
        return "shared_single_rank_dit"
    if od_config.model_loaded.get("vae_decoder", True) and parallel.vae_patch_parallel_size != 1:
        return "shared_single_rank_dit"
    return "rank_local"


def _dit_partition(task: str) -> str:
    return "ref2va" if task == "ref2va" else "fl2va"


def _continuation_wave_plan(frames: int, continuation: tuple[int, int]) -> tuple[tuple[int, int], ...]:
    return tuple((window.start, window.end) for window in plan_continuation_windows(frames, *continuation))


def _inline_encoder_header(prompt: object) -> tuple[str, int] | None:
    additional = prompt.get("additional_information") if isinstance(prompt, Mapping) else None
    payload = additional.get("encoder_output") if isinstance(additional, Mapping) else None
    if not isinstance(payload, Mapping):
        return None
    try:
        return MiniMaxH3EncoderConditioning.admission_header(payload)
    except ValueError:
        return None


def get_minimax_h3_pre_process_func(
    od_config: OmniDiffusionConfig,
) -> Callable[[OmniDiffusionRequest], OmniDiffusionRequest] | None:
    """Group requests that use the same DiT and continuation windows."""
    layout = _dlo_conditioning_layout(od_config)
    if layout is None:
        return None
    model = str(od_config.model)
    partition = resolve_minimax_h3_partition(model, od_config.task_type, auto_partition="combined")
    modular = partition == "combined" and is_minimax_h3_modular(model, od_config.revision)
    combined = partition == "combined" and not modular
    local_media = od_config.model_loaded.get("vae_encoder", True)

    def wave_key(request: OmniDiffusionRequest) -> tuple[object, ...] | None:
        single = ("minimax_h3", "single_request", request.request_id)
        if layout != "rank_local":
            return single
        extra = request.sampling_params.extra_args or {}
        if extra.get("continue_from") is not None:
            raise OmniClientError(
                "MiniMax H3 continue_from is unavailable with DLO AllGather and rank-local request conditioning. "
                "Use in-request long-video continuation on this layout."
            )
        if not combined and not (extra.get("long_video") or extra.get("long_video_mode") == "continuation"):
            return None

        # Never read a single-consumer connector to build the scheduling key.
        task = extra.get("task")
        header = None
        if local_media:
            if task is None and modular:
                return single
            prompt = request.prompt
            media = (prompt.get("multi_modal_data") or {}) if isinstance(prompt, dict) else {}
            task = resolve_minimax_h3_task(
                task, media, partition=partition, audio_mode=extra.get("audio_mode", "native")
            )
        else:
            header = _inline_encoder_header(request.prompt)
            if task is None and header is not None:
                task = header[0]
        if task is None:
            return single
        task = str(task).lower()
        key = ("minimax_h3", _dit_partition(task))
        continuation = resolve_continuation(extra, task=task, step_execution=False)
        if continuation is None:
            return key
        if local_media:
            frames = resolve_minimax_h3_num_frames(task, request.sampling_params)
        elif header is not None:
            encoded_task, frames = header
            validate_encoded_frame_limit(extra, encoded_task, frames)
        else:
            return single
        try:
            return (*key, _continuation_wave_plan(frames, continuation))
        except ValueError as exc:
            raise OmniClientError(str(exc)) from exc

    def preprocess(request: OmniDiffusionRequest) -> OmniDiffusionRequest:
        request.batch_compatibility_key = wave_key(request)
        return request

    return preprocess

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""vLLM-Omni pipeline for MiniMax H3 FL2VA and Ref2VA partitions."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import time
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import fields, replace
from functools import partial
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, NoReturn, TypeVar

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from PIL import Image
from transformers import Qwen2TokenizerFast, Qwen3VLProcessor
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_omni.diffusion import envs
from vllm_omni.diffusion.attention.schedule import (
    InvalidAttentionScheduleError,
    require_request_attention_schedule_fits,
    resolve_request_attention_sigma_schedule,
)
from vllm_omni.diffusion.cache.cachedit import (
    CacheDiTBackend,
    RequestScopedCacheDiTRuntime,
)
from vllm_omni.diffusion.cache.prompt_embed_cache import PromptEmbedCache
from vllm_omni.diffusion.cache.teacache.hook import TeaCacheHook
from vllm_omni.diffusion.cancellation import check_request_cancellation
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig, uses_rank_local_dp_concurrency
from vllm_omni.diffusion.distributed.parallel_state import get_world_group, init_world_group
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.forward_context import (
    DenoiseProgressMixin,
)
from vllm_omni.diffusion.model_loader.diffusers_loader import (
    DiffusersPipelineLoader,
)
from vllm_omni.diffusion.models.interface import (
    SupportAudioInput,
    SupportAudioOutput,
    SupportImageInput,
    SupportsComponentDiscovery,
)
from vllm_omni.diffusion.models.progress_bar import ProgressBarMixin
from vllm_omni.diffusion.offloader import (
    BoundedAllocatorCache,
    OffloadPlan,
    apply_sequential_offload,
    remove_sequential_offload,
    sequential_offload_component,
)
from vllm_omni.diffusion.offloader.config import (
    DIT_COMPONENT,
    TEXT_ENCODER_COMPONENT,
    OffloadStrategy,
    ResolvedOffload,
    offload_enabled,
    offload_streams_blocks,
    resolve_offload,
    resolve_offload_strategy,
    should_offload_component,
)
from vllm_omni.diffusion.offloader.module_collector import ModuleDiscovery
from vllm_omni.diffusion.offloader.offload_plan import BackingKind
from vllm_omni.diffusion.profiler.diffusion_pipeline_profiler import (
    DiffusionPipelineProfilerMixin,
    _sync_if_useful,
)
from vllm_omni.diffusion.sampler import RENOISE_SAMPLER, SamplingState, resolve_sampler_name, sampler_object
from vllm_omni.diffusion.sched.sigma_schedule import DMD2SigmaSchedule
from vllm_omni.diffusion.utils.media_utils import normalize_preencode_batch_frames, normalize_video_codec_options
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError, client_error_from_metadata
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.lora.utils import filter_active_lora_adapters
from vllm_omni.model_executor.model_loader.weight_utils import (
    download_weights_from_hf_specific,
)
from vllm_omni.model_executor.models.minimax_h3.checkpoint import (
    EVERWORLD_OMNI_TURBO_BASE_SCHEDULE,
    EVERWORLD_OMNI_TURBO_MODEL_ID,
    is_fasth3_modular,
    is_minimax_h3_modular,
    read_minimax_h3_modular_index,
    resolve_minimax_h3_partition,
    resolve_modular_text_encoder_source,
    resolve_modular_transformer_contract,
    resolve_modular_vae_source,
)
from vllm_omni.model_executor.models.minimax_h3.conditioning import (
    MiniMaxH3EncoderConditioning,
    MiniMaxH3EncoderMediaConditioning,
    MiniMaxH3EncoderMediaInput,
    MiniMaxH3TextConditioning,
)
from vllm_omni.model_executor.models.minimax_h3.continuation_request import (
    CONTINUE_INTO,
    ContinuationRequest,
    latent_cache_dir,
    resolve_continuation_request,
    window_frame_index,
)
from vllm_omni.model_executor.models.minimax_h3.encoder_processing import (
    PreparedEncoderInputs,
    ReferenceAudioEncodings,
    continuation_inherits_source_canvas,
    encode_media,
    prepare_encoder_inputs,
    reference_order,
)
from vllm_omni.model_executor.models.minimax_h3.long_video import (
    check_continuation_conditions,
    validate_encoded_frame_limit,
)
from vllm_omni.model_executor.models.minimax_h3.preprocessing import (
    build_minimax_h3_presentation,
    load_minimax_h3_images,
)
from vllm_omni.model_executor.models.minimax_h3.reference_video import (
    MINIMAX_H3_PREPARED_REFERENCE_VIDEOS_KEY,
    deserialize_prepared_reference_videos,
)
from vllm_omni.model_executor.models.minimax_h3.timeline_guides import (
    MINIMAX_H3_TIMELINE_GUIDES_KEY,
    resolve_guide_start,
)
from vllm_omni.outputs.output_metadata import valid_frame_counts
from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization import (
    resolve_component_quant_config as _resolve_component_quant_config,
)
from vllm_omni.quantization.component_config import (
    ComponentQuantizationConfig,
)
from vllm_omni.quantization.component_config import (
    resolve_encoder_quant_config as _resolve_encoder_quant_config,
)

from .condition_noise import (
    minimax_h3_audio_cond_noise_aug_rows,
    minimax_h3_imgvid_cond_noise_aug_rows,
    minimax_h3_imgvid_cond_noise_rows,
)
from .continuation import (
    ContinuationWindow,
    LatentPrefix,
    LatentSuffix,
    _audio_t,
    check_suffix_guides,
    continuation_uses_timeline_guides,
    diffuse_continuation,
    later_windows_drop_text_images,
    plan_continuation_windows,
    resolve_continuation,
    resolve_continuation_pin,
    resolve_continue_return_overlap,
    window_args,
)
from .controlnet import (
    CONTROL_TYPES,
    MINIMAX_H3_CONTROL_MEDIA_KEY,
    build_control_rows,
    load_control_pixels,
    parse_control,
)
from .denoise_loop import (
    MiniMaxH3DenoiseBranch,
    minimax_h3_denoise_loop,
    minimax_h3_prepare_denoise_rows,
)
from .encoder import MiniMaxH3Qwen3VLEncoder
from .encoder_config import encoder_weight_transfer
from .fasth3 import FastH3WeightFusion, resolve_fasth3_fusion
from .fasth3_checkpoint import FastH3CheckpointSpec, FastH3OmniCheckpointSpec
from .latent_cache import (
    LATENT_CACHE_KEY,
    CachedClip,
    LatentClipCache,
    LatentContinuation,
    latent_cache_clips,
    plan_latent_continuation,
    plan_latent_suffix,
    trim_decoded_overlap,
)
from .latent_mask import (
    MiniMaxH3LatentEdit,
    minimax_h3_audio_edit_masks,
    minimax_h3_video_edit_masks,
)
from .latent_upscaler import (
    MiniMaxH3LatentRefineSpec,
    MiniMaxH3LatentUpscalerError,
    MiniMaxH3LatentUpscaleTarget,
    parse_minimax_h3_latent_refine_request,
    parse_minimax_h3_latent_upscale_request,
    resolve_minimax_h3_latent_upscale_target,
    resolve_minimax_h3_latent_upscaler,
)
from .lightvae import resolve_h3_lightvae_decoder_path
from .lora import (
    TurboSpec,
    load_minimax_h3_native_adapter,
    load_minimax_h3_turbo_lora,
    load_pika_h3_lora,
    parse_pika_turbo_filename,
)
from .minimax_h3_blocks import (
    MiniMaxH3Attention,
    _attention_isolates_packed_requests,
)
from .minimax_h3_transformer import MiniMaxH3DiTModel
from .npu.lora import (
    NativeDistilledLoRASpec,
    load_minimax_h3_native_distilled_lora,
)
from .offline_quantization import resolve_offline_components
from .packed_sequence import (
    MINIMAX_H3_MAX_PAD_SEQ_LEN,
    MINIMAX_H3_SEQ_ALIGN,
    minimax_h3_packed_sequence,
    minimax_h3_packed_sequence_ref2va_blocks,
)
from .packed_tokens import (
    minimax_h3_pack_audio_latent,
    minimax_h3_patchify_video_latent,
    minimax_h3_unpack_audio_tokens,
    minimax_h3_unpatchify_video_tokens,
)
from .pdd_lora import PDDSpec, load_minimax_h3_pdd_lora
from .pika import (
    PIKA_AUDIO_SHIFT,
    PIKA_AUGMENTATION_SEED_OFFSET,
    PIKA_BASE_REPO,
    PIKA_BASE_REVISION,
    PIKA_NOISE_VERSION,
    PIKA_RENOISE_SEED_OFFSET,
    PIKA_VIDEO_SHIFT,
    PikaNoise,
    PikaSpec,
    describe_pika_sigmas,
    mismatched_base_revision,
    pika_reference_sizing,
    read_pika_spec,
    read_startup_pika_spec,
)
from .quality_policy import MINIMAX_H3_GENERIC_CACHE_KEY, MiniMaxH3QualityPolicy
from .reference_isolation import reference_isolation_enabled
from .regenerate import (
    REGENERATE_DEFAULT_UPSCALE,
    REGENERATE_SUPPORTED_TASKS,
    REGENERATE_VIDEO_SHIFT,
    MiniMaxH3RegenerateAdapter,
    regenerate_schedule,
    resolve_regenerate_adapter,
)
from .sampling import MiniMaxH3Model, MiniMaxH3ModelBatch, X0Pin
from .startup_lora import MiniMaxH3StartupLoRA, load_startup_peft_adapter
from .time_request import (
    MINIMAX_H3_DEFAULT_NUM_INFERENCE_STEPS,
    MINIMAX_H3_SHAPE_PLANNER,
    minimax_h3_time_shift_sigmas,
)
from .vae import (
    MiniMaxH3AudioVAE,
    MiniMaxH3VideoVAE,
    _encoder_fastpath_enabled,
    _load_component_config,
    _VideoVAEPartProxy,
    resolve_minimax_h3_vae_build_fp32,
    vae_compile_allowed,
)
from .vae_mxfp8 import supports_h3_vae_mxfp8_cpu_load
from .variant import BASE_H3, FASTH3_PREVIEW, H3Variant, control_task
from .vdnh3 import VDNCheckpoint

if TYPE_CHECKING:
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.input_batch import InputBatch
    from vllm_omni.diffusion.worker.utils import StepRequestState

logger = init_logger(__name__)
_Rank0Result = TypeVar("_Rank0Result")

# A PDD adapter's fused heads are held per adapter ID, while a stack is cached
# under a composed ID without its sources; and no stacked output has been checked.
_PDD_NOT_COMPOSABLE = "MiniMax-H3 PDD adapters cannot be composed with other adapters"

if TYPE_CHECKING:
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.peft_helper import PEFTHelper

    from vllm_omni.lora.request import LoRARequest

MINIMAX_H3_FPS = 24
MINIMAX_H3_AUDIO_SAMPLE_RATE = 32000
MINIMAX_H3_IMGVID_COND_TIMESTEP = 0.999
MINIMAX_H3_AUDIO_REF_COND_TIMESTEP = 1.0
MINIMAX_H3_DOWNLOAD_PATTERNS = [
    "FL2VA/**",
    "Ref2VA/model_index.json",
    "Ref2VA/transformer/**",
]
MINIMAX_H3_TASK_DOWNLOAD_PATTERNS = {
    "fl2va": ["FL2VA/**"],
    "ref2va": ["Ref2VA/**"],
}
MINIMAX_H3_DIFFUSION_DOWNLOAD_PATTERNS = {
    "fl2va": [
        "FL2VA/model_index.json",
        "FL2VA/transformer/**",
        "FL2VA/video_vae/**",
        "FL2VA/audio_vae/**",
    ],
    "ref2va": [
        "Ref2VA/model_index.json",
        "Ref2VA/transformer/**",
        "Ref2VA/video_vae/**",
        "Ref2VA/audio_vae/**",
    ],
    "combined": [
        "FL2VA/model_index.json",
        "FL2VA/transformer/**",
        "FL2VA/video_vae/**",
        "FL2VA/audio_vae/**",
        "Ref2VA/model_index.json",
        "Ref2VA/transformer/**",
    ],
}


def _resolve_minimax_h3_text_encoder_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    resolved = _resolve_component_quant_config(quant_config, "text_encoder")
    return _resolve_encoder_quant_config(resolved)


def _minimax_h3_partition_for_task(
    task_type: str | None,
    model: str | None = None,
) -> str:
    return resolve_minimax_h3_partition(model or "", task_type, auto_partition="combined")


def _resolve_minimax_h3_model_root(
    model: str,
    revision: str | None,
    partition: str,
    *,
    load_text_encoder: bool,
) -> Path:
    path = Path(model)
    if path.is_dir():
        if path.name in {"FL2VA", "Ref2VA"}:
            return path.parent
        return path
    if is_minimax_h3_modular(model, revision):
        if is_fasth3_modular(model, revision):
            from vllm_omni.model_executor.models.minimax_h3.checkpoint import minimax_h3_transformer_subfolder

            component = minimax_h3_transformer_subfolder(model=model, revision=revision)
            allow_patterns = [
                "modular_model_index.json",
                "fastvideo_inference.json",
                "provenance.json",
                f"{component}/**",
            ]
            if component == "transformer_ref":
                allow_patterns += ["vae_decoder_nvfp4/**", "vae_decoder_nvfp4_fast/**"]
            if load_text_encoder:
                allow_patterns += ["text_encoder/**", "tokenizer/**", "processor/**"]
        else:
            index = read_minimax_h3_modular_index(model, revision)
            contract = resolve_modular_transformer_contract(
                model,
                revision,
                index,
                requested_partition=partition,
            )
            resolve_modular_vae_source(index)
            allow_patterns = [
                "model_index.json",
                "modular_model_index.json",
                "scheduler/**",
                "audio_scheduler/**",
                f"{contract.subfolder}/**",
            ]
            if load_text_encoder:
                te_source = resolve_modular_text_encoder_source(index)
                if te_source is None:
                    allow_patterns += ["text_encoder/**", "tokenizer/**", "processor/**"]
                elif te_source.repo.rstrip("/").lower() == model.rstrip("/").lower():
                    if te_source.revision is not None and te_source.revision != revision:
                        raise ValueError(
                            f"modular MiniMax-H3 checkpoint {model!r} pins text_encoder revision "
                            f"{te_source.revision!r}, which does not match requested revision {revision!r}"
                        )
                    allow_patterns += ["text_encoder/**", "tokenizer/**", "processor/**"]
    elif load_text_encoder:
        allow_patterns = (
            MINIMAX_H3_DOWNLOAD_PATTERNS if partition == "combined" else MINIMAX_H3_TASK_DOWNLOAD_PATTERNS[partition]
        )
    else:
        allow_patterns = MINIMAX_H3_DIFFUSION_DOWNLOAD_PATTERNS[partition]
    return Path(
        download_weights_from_hf_specific(
            model_name_or_path=model,
            cache_dir=None,
            allow_patterns=allow_patterns,
            revision=revision,
            require_all=True,
        )
    )


_MINIMAX_H3_DENOISE_INPUT_KEYS = (
    "task",
    "text_embeddings",
    "text_tags",
    "seed",
    "latent_t",
    "latent_h",
    "latent_w",
    "audio_t",
    "num_frames",
    "num_steps",
    "video_shift",
    "audio_shift",
    "base_schedule",
    "visual_condition",
    "visual_condition_shape",
    "audio_condition",
    "ref_audio_t",
    "ref_blocks",
    "visual_condition_shapes",
    "audio_condition_lengths",
    "keyframe_frame_indices",
    "control_rows",
    "control_context_scale",
    "guide_blocks",
    "pad_seq_len",
    "locked_audio_rows",
    "video_edit_clean_rows",
    "video_edit_mask_rows",
    "video_edit_restore_mask_rows",
    "audio_edit_clean_rows",
    "audio_edit_mask_rows",
    "audio_edit_restore_mask_rows",
)

# Request-context key for the FL2VA keyframes re-encoded at the refine size.
_REFINE_KEYFRAME_CONDITION = "minimax_h3_refine_keyframe_condition"

# ``StepRequestState.extra`` keys owned by the step-execution path.
_STEP_BRANCH = "minimax_h3_branch"
_STEP_AUDIO_ROWS = "minimax_h3_audio_rows"
_STEP_MODEL_ROWS = "minimax_h3_model_rows"
_STEP_SAMPLER = "minimax_h3_sampler"
_STEP_SAMPLING_STATE = "minimax_h3_sampling_state"
_STEP_SHAPE = "minimax_h3_shape"
_STEP_TRANSFORMER = "minimax_h3_transformer"
_STEP_VIDEO_EDIT = "minimax_h3_video_edit"
_STEP_AUDIO_EDIT = "minimax_h3_audio_edit"
_STEP_PINS = "minimax_h3_pins"


def _read_json_dict(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _is_diffusers_transformer_config(transformer_path: Path) -> bool:
    """Return True when ``transformer_path/config.json`` uses Diffusers H3 key naming."""
    return _read_json_dict(transformer_path / "config.json").get("_class_name") == "MiniMaxH3Transformer3DModel"


def _scheduler_shift(config: Mapping[str, object], default: float) -> float:
    raw = config.get("shift")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    return default


class _ModularCheckpointRelease(NamedTuple):
    release: dict[str, object]
    vae_model_path: Path
    encoder_model_path: Path
    partition: str
    transformer_component: str


def _resolve_modular_checkpoint_release(
    model_root: Path,
    *,
    requested_partition: str,
    load_text_encoder: bool,
    model: str | None = None,
    revision: str | None = None,
) -> _ModularCheckpointRelease:
    """Build release metadata and resolve shared base components for a Diffusers modular H3 checkpoint."""
    index = read_minimax_h3_modular_index(str(model_root))
    explicit = index.get("_minimax_h3")
    release: dict[str, object] = dict(explicit) if isinstance(explicit, Mapping) else {}

    contract = resolve_modular_transformer_contract(
        model or str(model_root),
        revision,
        index,
        requested_partition=requested_partition,
    )
    if not (model_root / contract.subfolder).is_dir():
        raise ValueError(
            f"modular MiniMax-H3 checkpoint at {model_root} is missing declared transformer subfolder "
            f"{contract.subfolder!r}"
        )
    resolved_partition = contract.partition
    release["partition"] = resolved_partition

    if not release.get("tasks"):
        if contract.unified_single_dit:
            release["tasks"] = ["t2va", "fl2va", "ref2va"]
        else:
            release["tasks"] = ["ref2va"] if resolved_partition == "ref2va" else ["t2va", "fl2va"]

    video_sched = _read_json_dict(model_root / "scheduler" / "scheduler_config.json")
    audio_sched = _read_json_dict(model_root / "audio_scheduler" / "scheduler_config.json")

    raw_shifts = release.get("sigma_shift_scales")
    shifts = dict(raw_shifts) if isinstance(raw_shifts, Mapping) else {}
    shifts.setdefault("video", _scheduler_shift(video_sched, 12.0))
    shifts.setdefault("audio", _scheduler_shift(audio_sched, 3.0))
    release["sigma_shift_scales"] = shifts

    if "stochastic_sampling" not in release:
        release["stochastic_sampling"] = bool(video_sched.get("stochastic_sampling", False))
    stochastic_sampling = bool(release["stochastic_sampling"])

    if "base_schedule" not in release:
        if "base_schedule" in video_sched:
            release["base_schedule"] = video_sched["base_schedule"]
        elif video_sched.get("shift_provided_sigmas"):
            if (
                stochastic_sampling
                and contract.source is not None
                and contract.source.repo.rstrip("/").lower() == EVERWORLD_OMNI_TURBO_MODEL_ID.lower()
            ):
                release["base_schedule"] = list(EVERWORLD_OMNI_TURBO_BASE_SCHEDULE)
            else:
                raise ValueError(
                    f"modular MiniMax-H3 checkpoint at {model_root} sets shift_provided_sigmas=True "
                    "without declaring a base_schedule in model_index.json (_minimax_h3) or scheduler_config.json"
                )

    has_local_vaes = (model_root / "video_vae").is_dir() and (model_root / "audio_vae").is_dir()
    vae_source = None if has_local_vaes else resolve_modular_vae_source(index)
    if not has_local_vaes:
        if vae_source is None:
            raise ValueError(
                f"modular MiniMax-H3 checkpoint at {model_root} has neither local video_vae/audio_vae "
                "nor a shared base repository in model_index.json"
            )
        if (
            model is not None
            and not Path(model).is_dir()
            and vae_source.repo.rstrip("/").lower() == model.rstrip("/").lower()
        ):
            raise ValueError(
                f"modular MiniMax-H3 checkpoint {model!r} declares same-repository VAEs "
                f"but video_vae/audio_vae are missing at {model_root}"
            )

    has_local_encoder = (model_root / "text_encoder" / "config.json").is_file()
    te_source = None
    if load_text_encoder and not has_local_encoder:
        te_source = resolve_modular_text_encoder_source(index)
        if te_source is None:
            raise ValueError(
                f"modular MiniMax-H3 checkpoint at {model_root} has neither local text_encoder "
                "nor a text_encoder source in model_index.json"
            )
        if (
            model is not None
            and not Path(model).is_dir()
            and te_source.repo.rstrip("/").lower() == model.rstrip("/").lower()
        ):
            raise ValueError(
                f"modular MiniMax-H3 checkpoint {model!r} declares a same-repository text_encoder "
                f"but {model_root / 'text_encoder' / 'config.json'} is missing"
            )

    if (
        vae_source is not None
        and te_source is not None
        and (vae_source.repo.rstrip("/").lower(), vae_source.revision)
        == (te_source.repo.rstrip("/").lower(), te_source.revision)
    ):
        snapshot = download_weights_from_hf_specific(
            model_name_or_path=vae_source.repo,
            cache_dir=None,
            allow_patterns=[
                "FL2VA/video_vae/**",
                "FL2VA/audio_vae/**",
                "FL2VA/text_encoder/**",
                "FL2VA/tokenizer/**",
                "FL2VA/processor/**",
            ],
            revision=vae_source.revision,
            require_all=True,
        )
        vae_model_path = Path(snapshot) / "FL2VA"
        encoder_model_path = vae_model_path
    else:
        if vae_source is not None:
            vae_snapshot = download_weights_from_hf_specific(
                model_name_or_path=vae_source.repo,
                cache_dir=None,
                allow_patterns=["FL2VA/video_vae/**", "FL2VA/audio_vae/**"],
                revision=vae_source.revision,
                require_all=True,
            )
            vae_model_path = Path(vae_snapshot) / "FL2VA"
        else:
            vae_model_path = model_root

        if te_source is not None:
            te_snapshot = download_weights_from_hf_specific(
                model_name_or_path=te_source.repo,
                cache_dir=None,
                allow_patterns=["FL2VA/text_encoder/**", "FL2VA/tokenizer/**", "FL2VA/processor/**"],
                revision=te_source.revision,
                require_all=True,
            )
            encoder_model_path = Path(te_snapshot) / "FL2VA"
        else:
            encoder_model_path = model_root

    return _ModularCheckpointRelease(
        release=release,
        vae_model_path=vae_model_path,
        encoder_model_path=encoder_model_path,
        partition=resolved_partition,
        transformer_component=contract.subfolder,
    )


def _read_base_schedule(release: Mapping[str, Any]) -> DMD2SigmaSchedule | None:
    """Read a partition's distilled schedule. An absent key means legacy uniform."""
    return DMD2SigmaSchedule.from_metadata(release)


def resolve_minimax_h3_diffusion_model_path(
    model: str,
    revision: str | None,
    task_type: str | None,
) -> str:
    """Resolve a repository root or Hub ID to its startup partition."""
    partition = (
        "combined"
        if str(task_type or "").lower() == "combined"
        else resolve_minimax_h3_partition(model, task_type, auto_partition="fl2va")
    )
    model_root = _resolve_minimax_h3_model_root(
        model,
        revision,
        partition,
        load_text_encoder=False,
    )
    if is_minimax_h3_modular(str(model_root), revision):
        return str(model_root)
    if partition == "combined":
        return str(model_root)
    subdir = "Ref2VA" if partition == "ref2va" else "FL2VA"
    return str(model_root / subdir)


def _minimax_h3_output_canvas(
    shape: Mapping[str, Any],
    target: MiniMaxH3LatentUpscaleTarget | None,
) -> tuple[int, int]:
    """The decoded frame size, which the upscaler moves when it runs."""
    height, width = (int(shape["height"]), int(shape["width"])) if target is None else (target.height, target.width)
    return height - 2 * shape.get("crop_top", 0), width


def _minimax_h3_execution_facts(height: int, width: int, context: Mapping[str, Any]) -> dict[str, Any]:
    """What the request ran with, for the execution summary; H3 is CFG-distilled, so no CFG."""
    return {
        "width": int(width),
        "height": int(height),
        "flow_shift": context.get("video_shift"),
        "audio_flow_shift": context.get("audio_shift"),
        "cfg": False,
    }


class _MiniMaxH3EncodedOutput(NamedTuple):
    video: bytes | list[bytes]
    frame_counts: list[int]


def _minimax_h3_post_process(output, output_type: str = "np"):
    """Convert the joint video/audio output without capturing worker state.

    The callable crosses the multiprocessing result queue, so it must remain a
    module-level function that the standard pickle module can resolve.

    ``_prepare_minimax_h3_video_output`` already quantises the video to uint8
    frames on the accelerator, so there is nothing left to scale or transpose
    here.
    """
    frame_counts = None
    if isinstance(output, _MiniMaxH3EncodedOutput):
        frame_counts = output.frame_counts
        output = (output.video, None)
    if not isinstance(output, tuple) or len(output) != 2:
        return output
    video, audio = output
    if isinstance(video, (bytes, bytearray, memoryview)):
        video = [video]
    if isinstance(video, list) and all(isinstance(item, (bytes, bytearray, memoryview)) for item in video):
        encoded_videos = [bytes(item) for item in video]
    else:
        encoded_videos = None
    if encoded_videos is not None:
        result = {
            "video": encoded_videos,
            "audio": [None] * len(encoded_videos),
            "audio_sample_rate": MINIMAX_H3_AUDIO_SAMPLE_RATE,
            "fps": MINIMAX_H3_FPS,
        }
        if frame_counts is not None:
            if not valid_frame_counts(frame_counts, len(encoded_videos)):
                logger.warning("Ignoring invalid encoded frame counts; falling back to MP4 metadata inspection")
                return result
            return {
                "payload": {
                    "video": encoded_videos,
                    "audio": [None] * len(encoded_videos),
                },
                "metadata": {
                    "video": {"fps": MINIMAX_H3_FPS, "frame_counts": frame_counts},
                    "audio": {"sample_rate": MINIMAX_H3_AUDIO_SAMPLE_RATE},
                },
            }
        return result
    if video.dtype != torch.uint8 or video.ndim != 5 or video.shape[-1] not in (3, 4):
        # Float or channel-first frames would reach the muxer as a black or
        # banded video rather than as an error.
        raise ValueError(
            f"MiniMax-H3 post-processing expects (B, T, H, W, C) uint8, got {tuple(video.shape)} {video.dtype}"
        )
    if output_type == "latent":
        return output
    if output_type == "np":
        video = video.detach().cpu().numpy()
        audio = audio.detach().float().cpu().numpy()
        video = [sample for sample in video]
    return {
        "video": video,
        "audio": audio,
        "audio_sample_rate": MINIMAX_H3_AUDIO_SAMPLE_RATE,
        "fps": MINIMAX_H3_FPS,
    }


def _prepare_minimax_h3_video_output(video: torch.Tensor) -> torch.Tensor:
    """Quantize decoded frames in place before worker-to-engine transfer."""
    video = video.detach()
    if video.dtype == torch.uint8:
        # Streaming decode already quantized and clamped; only the transfer
        # layout remains.
        return video.permute(0, 2, 3, 4, 1).contiguous()
    video = video.float()
    video.clamp_(0, 1).mul_(255).round_()
    permuted = video.permute(0, 2, 3, 4, 1)
    out = torch.empty(permuted.shape, dtype=torch.uint8, device=video.device)
    # copy_ fuses the layout change and the cast into one kernel;
    # ``.to(dtype=uint8, memory_format=contiguous_format)`` materializes a
    # contiguous FP32 intermediate first (~4.2GB for a 15s clip).
    out.copy_(permuted)
    return out


def _register_dlo_component_cache(cache: BoundedAllocatorCache, *components: Any) -> None:
    for component in components:
        if component is not None:
            component.set_omni_component_cache(cache)


def _device_prefix(continuation: LatentContinuation, device: torch.device) -> LatentPrefix:
    prefix = continuation.prefix
    return replace(prefix, video=prefix.video.to(device=device), audio=prefix.audio.to(device=device))


def _device_suffix(suffix: LatentSuffix, device: torch.device) -> LatentSuffix:
    """``suffix`` with its video and audio latents on ``device``."""
    return replace(suffix, video=suffix.video.to(device=device), audio=suffix.audio.to(device=device))


def _continuation_trim(continuation: LatentContinuation | None, return_overlap: bool = False) -> dict[str, Any] | None:
    """How much of the decoded window is a continuation's hidden overlap."""
    if continuation is None or return_overlap:
        return None
    return {
        "frames": continuation.prefix.overlap_frames,
        "audio_fraction": continuation.overlap_audio_t / continuation.audio_t,
    }


def _fit_audio_t(value: torch.Tensor, audio_t: int, *, fill: float) -> torch.Tensor:
    """Pad or crop the last (40-Hz latent) axis to ``audio_t``."""
    if value.shape[-1] >= audio_t:
        return value[..., :audio_t].contiguous()
    return torch.cat((value, value.new_full((*value.shape[:-1], audio_t - value.shape[-1]), fill)), dim=-1)


def get_minimax_h3_post_process_func(od_config: OmniDiffusionConfig):
    del od_config
    return _minimax_h3_post_process


def get_minimax_h3_pre_process_func(
    od_config: OmniDiffusionConfig,
) -> Callable[[OmniDiffusionRequest], OmniDiffusionRequest] | None:
    """Return the request pre-processor for this server, or ``None`` when it needs none.

    A Pika H3 Flex ``--lora-path`` installs :meth:`PikaSpec.fill_request_defaults`, so every request that omits
    ``num_inference_steps`` reaches admission with the release step count. The manifest is read in the engine
    process; an invalid Pika path raises the ``ValueError`` of :func:`read_startup_pika_spec`.
    """
    spec = read_startup_pika_spec(od_config.lora_path)
    return None if spec is None else spec.fill_request_defaults


def _expose_padded_audio_tail(
    source_audio_t: int,
    *,
    target_audio_t: int,
    mask_rows: torch.Tensor,
    restore_mask_rows: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mark the encoder-padded audio tail for generation."""
    if not 0 < source_audio_t <= target_audio_t:
        raise ValueError(f"source_audio_t must be in [1, {target_audio_t}]")
    expected_shape = (2 * target_audio_t,)
    if tuple(mask_rows.shape) != expected_shape or tuple(restore_mask_rows.shape) != expected_shape:
        raise ValueError(f"audio edit masks must have shape {expected_shape}")
    model_mask = mask_rows.reshape(2, target_audio_t).clone()
    restore_mask = restore_mask_rows.reshape(2, target_audio_t).clone()
    if source_audio_t < target_audio_t:
        model_mask[:, source_audio_t:] = 1.0
        restore_mask[:, source_audio_t:] = 1.0
    return model_mask.reshape(-1), restore_mask.reshape(-1)


def _resolve_minimax_h3_num_outputs(value: Any) -> int:
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise OmniClientError("MiniMax H3 num_outputs_per_prompt must be an integer in [1, 10]")
    value = int(value)
    if not 1 <= value <= 10:
        raise OmniClientError(f"MiniMax H3 num_outputs_per_prompt must be in [1, 10], got {value}")
    return value


def _resolve_pad_seq_len(value: object) -> int | None:
    """Validate the optional packed-length pin from ``extra_args``.

    The packer itself only needs a value that covers the used rows. A request
    field needs two more guards: an unaligned value would silently open yet
    another compiled shape, and an unbounded one would size every structural
    tensor the packer allocates.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise OmniClientError("MiniMax H3 pad_seq_len must be an integer")
    pinned = int(value)
    if pinned <= 0:
        raise OmniClientError(f"MiniMax H3 pad_seq_len must be positive, got {pinned}")
    if pinned % MINIMAX_H3_SEQ_ALIGN:
        raise OmniClientError(f"MiniMax H3 pad_seq_len must be a multiple of {MINIMAX_H3_SEQ_ALIGN}, got {pinned}")
    if pinned > MINIMAX_H3_MAX_PAD_SEQ_LEN:
        raise OmniClientError(f"MiniMax H3 pad_seq_len must be at most {MINIMAX_H3_MAX_PAD_SEQ_LEN}, got {pinned}")
    return pinned


def _minimax_h3_output_seeds(seed: int, num_outputs: int) -> list[int]:
    return [int(seed) + output_index for output_index in range(int(num_outputs))]


def _replication_fingerprint(*tensors: torch.Tensor) -> torch.Tensor | None:
    """Return per-tensor int64 sums of the float32 bit patterns of ``tensors``, or ``None`` on a single DiT rank."""
    if _dit_rank_world()[2] == 1:
        return None
    return torch.stack([tensor.float().contiguous().view(torch.int32).long().sum() for tensor in tensors])


def _check_replicated_across_dit_ranks(fingerprint: torch.Tensor | None, *, what: str) -> None:
    """Raise ``RuntimeError`` unless every DiT rank computed the same ``fingerprint``.

    A collective (MAX and MIN all-reduce over the DiT device group), so every rank must call it, after
    :func:`_publish_any_rank_exception` has ruled out a failed rank; a ``None`` fingerprint (single rank) skips it.
    ``what`` names the checked value in the error.
    """
    if fingerprint is None:
        return
    group, _, world_size = _dit_rank_world()
    high, low = fingerprint.clone(), fingerprint.clone()
    dist.all_reduce(high, op=dist.ReduceOp.MAX, group=group)
    dist.all_reduce(low, op=dist.ReduceOp.MIN, group=group)
    if not torch.equal(high, low):
        raise RuntimeError(
            f"{what} differs across {world_size} DiT ranks; device RNG streams must match "
            "(use identical GPU models in one SP group)"
        )


def _edit_pin(edit: MiniMaxH3LatentEdit | None) -> X0Pin | None:
    """Return the x0 pin of a latent ``edit`` that holds whole rows at clean values, or ``None`` without an edit.

    ``edit`` must noise every row (noise mask all ones) and have a 1-D restore mask of 0 and 1, as the
    ``continuation_pin`` and ``continue_into`` edits do. Returns ``(rows, held)``: the indices of the rows whose
    restore mask is 0 and their clean values. Raises ``RuntimeError`` for any other edit.
    """
    if edit is None:
        return None
    restore = edit.restore_mask_rows
    if (
        restore.ndim != 1
        or not bool(torch.all(edit.mask_rows == 1.0))
        or not bool(torch.all((restore == 0) | (restore == 1)))
    ):
        raise RuntimeError("Pika H3 Flex x0 pins take only edits that hold whole rows at clean values")
    rows = (restore == 0).nonzero().view(-1)
    return rows, edit.clean_rows.index_select(0, rows)


def _dit_rank_world() -> tuple[Any, int, int]:
    if not dist.is_initialized():
        return None, 0, 1
    group = get_world_group().device_group
    return group, dist.get_rank(group), dist.get_world_size(group)


def _dit_cpu_rank_world() -> tuple[Any, int, int]:
    """Return the CPU (gloo) group with the DiT ranks' view of rank and world size.

    ``broadcast_object_list`` serializes Python objects and runs two
    collectives, so it needs a group that can carry host buffers. On a device
    group it instead allocates device buffers and drives the device backend,
    which is what fails with ``EI0006 Communication_Error_Get_Socket`` on
    ``HcclBroadcast`` when the device backend has to reach across interconnect
    domains (issue #10645). The CPU group keeps the transfer host-side.

    The ranks and the world size are the same as the device group's; only the
    backend differs, so the two views stay consistent.
    """
    if not dist.is_initialized():
        # A single process has no gloo group at all, and the callers take their
        # world_size == 1 path, which is the same outcome a single-rank boot
        # reaches. The device view degrades the same way, so the two views
        # stay symmetric here.
        return None, 0, 1
    group = get_world_group().cpu_group
    return group, dist.get_rank(group), dist.get_world_size(group)


def _broadcast_rank0_result(result: _Rank0Result, exc: Exception | None) -> _Rank0Result:
    """Share rank-0 metadata or raise its exception on every DiT rank.

    H3 reference-video preparation runs only on rank 0; the other DiT ranks
    return ``None`` without touching disk. When rank 0 raises inside that
    path it exits :meth:`prepare_encode` before reaching the downstream
    ``dist.broadcast`` calls, and non-zero ranks then hang on those
    collectives forever. Every rank calls this helper right after the
    rank-0-only work, before any subsequent collective, so all ranks either
    raise the same error together or all continue.
    """
    group, rank, world_size = _dit_cpu_rank_world()
    if world_size == 1:
        if exc is not None:
            raise exc
        return result
    payload = [(result, _exception_metadata(exc) if rank == 0 else None)]
    dist.broadcast_object_list(payload, src=0, group=group)
    result, info = payload[0]
    if info is None:
        return result
    if rank == 0:
        assert exc is not None
        raise exc
    _raise_published_exception(info, source_rank=0)


def _exception_metadata(exc: Exception | None) -> dict[str, Any] | None:
    """Serialize an exception into a payload that can cross a process group."""
    if exc is None:
        return None
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "status_code": getattr(exc, "status_code", None),
        "error_type": getattr(exc, "error_type", None),
    }


def _raise_published_exception(info: dict[str, Any], source_rank: int) -> NoReturn:
    """Raise a failure that ``source_rank`` published to the other ranks.

    The failing rank raises its own exception, so the original traceback is
    kept there. The other ranks rebuild a matching client-facing error so the
    runner's per-request try/except records the same 4xx status. The exact
    subclass need not survive the wire; the message and status suffice.
    """
    status_code = info.get("status_code")
    error_type = info.get("error_type")
    message = f"[rank {source_rank}] {info['type']}: {info['message']}"
    if status_code is not None:
        raise client_error_from_metadata(
            message,
            status_code=int(status_code),
            error_type=error_type,
        )
    raise RuntimeError(message)


def _publish_any_rank_exception(exc: Exception | None) -> None:
    """Synchronize an exception raised by *any* DiT rank across every DiT rank.

    ``_broadcast_rank0_result`` can only carry rank 0's failure: the
    broadcast source is fixed at rank 0 and every other rank's payload is
    ignored. That is enough for the preparation step, which only runs on
    rank 0, but not for the text encoder forward, which runs on the first
    ``text_encoder_tp_size`` ranks. With more than one encoder rank a
    non-zero encoder rank can fail while rank 0 succeeds, and the rank-0
    broadcast drops that failure: the surviving ranks then enter the output
    broadcast, which every DiT rank has to join, without the failure - the
    same divergence as the rank-0 case.

    This helper all-gathers the per-rank failure status instead, so the
    lowest failing rank owns the error and every other rank raises the same
    failure. It is a collective like its rank-0 counterpart, so every rank
    has to call it before any subsequent collective.

    The publication reaches the peers only while every rank can still get to
    it. A rank that leaves the group strands the peers of the collective it
    was in - they block in it until the timeout and never reach this helper,
    so the failure stays unreported - and the same happens when the failing
    rank skips a collective its peers still have to run. Publishing a failure
    therefore requires that it happened after the peers completed their last
    collective, or that the peers have no collective left to run.
    """
    # The payload is a Python object, so it has to travel host-side over the
    # gloo group instead of the device group: a device-group object collective
    # allocates device buffers and drives the device backend, which is the
    # ``EI0006`` failure on ``HcclBroadcast`` that #10645 is about. Every
    # object collective of this file uses the CPU group view.
    group, rank, world_size = _dit_cpu_rank_world()
    if world_size == 1:
        if exc is not None:
            raise exc
        return
    gathered: list[Any] = [None] * world_size
    dist.all_gather_object(
        gathered,
        {"rank": rank, "error": _exception_metadata(exc)},
        group=group,
    )
    failures = [item for item in gathered if item is not None and item["error"] is not None]
    if not failures:
        return
    failure = min(failures, key=lambda item: item["rank"])
    source_rank = int(failure["rank"])
    info = failure["error"]
    if source_rank == rank:
        assert exc is not None
        raise exc
    _raise_published_exception(info, source_rank=source_rank)


def _broadcast_tensor(
    tensor: torch.Tensor | None,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    group, rank, world_size = _dit_rank_world()
    if world_size == 1:
        if tensor is None:
            raise ValueError("source tensor is required for single-rank execution")
        return tensor.to(device=device, dtype=dtype)

    shape = torch.zeros(5, dtype=torch.long, device=device)
    if rank == 0:
        if tensor is None:
            raise ValueError("rank 0 must provide a tensor to broadcast")
        shape[0] = tensor.ndim
        shape[1 : tensor.ndim + 1] = torch.tensor(
            tensor.shape,
            device=device,
        )
    dist.broadcast(shape, src=0, group=group)
    ndim = int(shape[0].item())
    tensor_shape = tuple(int(v) for v in shape[1 : ndim + 1].tolist())
    if rank == 0:
        output = tensor.to(device=device, dtype=dtype).contiguous()
    else:
        output = torch.empty(tensor_shape, device=device, dtype=dtype)
    dist.broadcast(output, src=0, group=group)
    return output


class _TimedMP4Session:
    """Profiler-only proxy that times the MP4 writer side of a chunked decode.

    ``push`` and ``finish`` synchronize the device first, so decode kernels
    still in flight are charged to the VAE rather than to the writer, and again
    after, so the writer's own device work stays on its side. These syncs
    serialize decode and writer, so a profiled request does not have the
    overlap of an unprofiled one.
    """

    def __init__(self, session: Any) -> None:
        self._session = session
        self.seconds = 0.0
        self.pushes = 0

    def _timed(self, method: Any, *args: Any) -> Any:
        _sync_if_useful()
        start = time.perf_counter()
        try:
            return method(*args)
        finally:
            _sync_if_useful()
            self.seconds += time.perf_counter() - start

    def push(self, chunk: torch.Tensor) -> None:
        self.pushes += 1
        self._timed(self._session.push, chunk)

    def finish(self) -> list[bytes]:
        return self._timed(self._session.finish)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


class _SingleRankEncoderGroup:
    """Lightweight encoder group for ``text_encoder_tp_size == 1``.

    Avoids creating a distributed ``GroupCoordinator`` with a single-member
    rank set, which would assert on every other DiT rank that is not part of
    the group.  The pipeline and encoder only use the attributes below, and
    all ``world_size == 1`` code paths short-circuit before any collective.
    """

    world_size: int = 1
    ranks: list[int] = [0]

    def __init__(self, rank: int) -> None:
        self.rank_in_group = 0 if rank == 0 else -1
        self.device_group = None


class MiniMaxH3Pipeline(
    nn.Module,
    DenoiseProgressMixin,
    ProgressBarMixin,
    DiffusionPipelineProfilerMixin,
    SupportImageInput,
    SupportAudioInput,
    SupportAudioOutput,
    SupportsComponentDiscovery,
):
    """CFG-distilled joint video/audio generation for MiniMax H3."""

    supports_step_execution: ClassVar[bool] = True
    supports_startup_lora_fusion: ClassVar[bool] = True
    denoise_step_updates_state: ClassVar[bool] = True
    manages_prompt_embed_cache: ClassVar[bool] = True
    _prompt_embed_cache: PromptEmbedCache | None = None
    _encoder_weight_transfer: bool = False
    # DiT implementation constructed for the primary ``transformer``.
    # ``None`` means this module's ``MiniMaxH3DiTModel`` (resolved at call time);
    # a derived pipeline may point this at a subclass.
    _transformer_cls: ClassVar[type[MiniMaxH3DiTModel] | None] = None
    load_vae_decoder: bool = True
    supports_request_cancellation: ClassVar[bool] = True
    supports_cpu_load_with_online_quantization = staticmethod(supports_h3_vae_mxfp8_cpu_load)

    attention_strategy_components = ("transformer", "transformers_ref")

    _dit_modules: ClassVar[list[str]] = ["transformer", "transformers_ref"]
    _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
    _vae_modules: ClassVar[list[str]] = ["video_vae", "audio_vae"]
    _offload_plan: ClassVar[OffloadPlan] = OffloadPlan(
        offload_submodules={"token_refiner": "blocks"},
        resident_dit_paths=frozenset({"transformer"}),
        encoder_component_types={"text_encoder": TEXT_ENCODER_COMPONENT},
        encoder_block_attrs={"text_encoder": ("vision.blocks", "text_model.layers")},
        on_demand_component_paths=frozenset({"text_encoder", "video_vae", "audio_vae"}),
        one_shot_component_paths=frozenset({TEXT_ENCODER_COMPONENT}),
        component_backing={TEXT_ENCODER_COMPONENT: BackingKind.CHECKPOINT_MMAP},
    )
    _PROFILER_TARGETS: ClassVar[list[str]] = [
        "encode_prompt",
        "_encode_local_media",
        "diffuse",
        "decode",
        "video_vae.decode_latent",
        "_decode_video_to_mp4",
        "audio_vae.decode_latent",
        "prepare_encode",
        "denoise_step",
        "post_decode",
    ]
    dummy_run_num_frames: ClassVar[int] = 0
    # Resolved from --task-type and the checkpoint during construction; the FL2VA default keeps
    # partially constructed pipelines on the released text-to-video path.
    partition: str = "fl2va"
    # The released checkpoint's flow shifts; a release that pins others replaces them during construction.
    default_video_shift: float = 12.0
    default_audio_shift: float = 3.0
    # Only distilled releases pin a schedule, so the default keeps the legacy
    # uniform path available to partially constructed pipelines.
    _base_schedule_by_partition: ClassVar[Mapping[str, DMD2SigmaSchedule | None]] = {}
    _stochastic_sampling_by_partition: ClassVar[Mapping[str, bool]] = {}
    # Set from --lora-path during construction; absent means no FastH3 adapter.
    _fasth3: FastH3WeightFusion | None = None
    # Set from --lora-path when it names a VDN-H3 checkpoint directory.
    _vdn: VDNCheckpoint | None = None
    _fasth3_checkpoint: FastH3CheckpointSpec | None = None
    # Set from --lora-path when it names an Open-H3-Regenerate release.
    _regenerate: MiniMaxH3RegenerateAdapter | None = None

    _fixed_startup_lora: tuple[LoRARequest, float] | None = None
    _pika_spec: PikaSpec | None = None
    _pika_lora_id: int | None = None
    _startup_lora_fusion: MiniMaxH3StartupLoRA | None = None

    def prepare_startup_lora(self) -> None:
        """Parse the fixed adapter before original floating weights are streamed."""
        if self._fixed_startup_lora is not None:
            return
        if self.partition == "combined":
            raise ValueError("startup-merge requires one MiniMax-H3 partition; set --task-type fl2va or ref2va")
        if self.lora_is_fused or self._fasth3_checkpoint is not None:
            raise ValueError("startup-merge cannot be combined with an already fused/distilled checkpoint")
        from vllm.lora.utils import get_adapter_absolute_path

        from vllm_omni.lora.request import LoRARequest
        from vllm_omni.lora.utils import stable_lora_int_id

        path = get_adapter_absolute_path(self.od_config.lora_path)
        request = LoRARequest("startup", stable_lora_int_id(path), path)
        loaded = self._load_diffusion_lora_adapter(lora_request=request, lora_path=path, dtype=torch.float32)
        if loaded is None:
            model = load_startup_peft_adapter(path, request)
        else:
            model, _ = loaded
        scale = self.od_config.lora_scale
        native_spec = self._native_lora_specs.get(request.lora_int_id)
        if native_spec is not None and scale != 0.0:
            if self._base_schedule_for_task(native_spec.task) is not None:
                raise ValueError(
                    f"startup-merge cannot activate a native LoRA because the {self.partition} checkpoint "
                    "already pins base_schedule"
                )
            if native_spec.video_shift is not None and scale != 1.0:
                raise ValueError("MiniMax-H3 native LoRA v2 requires lora_scale=1.0")
        turbo_spec = self._turbo_lora_specs.get(request.lora_int_id)
        if turbo_spec is not None and scale != 0.0:
            checkpoint_schedule = self._base_schedule_for_task(self.partition)
            if checkpoint_schedule is not None and checkpoint_schedule.num_inference_steps != turbo_spec.denoise_steps:
                raise ValueError(
                    f"startup-merge cannot activate {turbo_spec.filename}: the adapter requires "
                    f"{turbo_spec.denoise_steps} steps, but the {self.partition} checkpoint pins "
                    f"a {checkpoint_schedule.num_inference_steps}-step base_schedule"
                )
        self._startup_lora_fusion = MiniMaxH3StartupLoRA(model, scale)
        self._fixed_startup_lora = request, scale
        logger.info("MiniMax-H3 startup LoRA will be fused into floating checkpoint weights before TP/quantization")

    def _active_lora_adapters(self, sampling: OmniDiffusionSamplingParams) -> tuple[tuple[LoRARequest, float], ...]:
        fixed = self._fixed_startup_lora
        if fixed is None:
            return filter_active_lora_adapters(sampling.lora_request, getattr(sampling, "lora_scale", 1.0))
        if sampling.lora_request is not None:
            raise OmniClientError("startup-merge uses a fixed LoRA; omit the request lora field")
        return filter_active_lora_adapters(*fixed)

    def _validate_diffusion_lora_load(self) -> None:
        """Reject adapters before file/tensor loading or adapter-state mutation."""
        if getattr(self, "_transformer_checkpoint", None) is not None:
            raise OmniClientError("transformer_checkpoint contains merged adapters; remove runtime LoRA options")
        for name in ("transformer", "transformers_ref"):
            error = getattr(getattr(self, name, None), "_quantization_lora_error", None)
            if error is not None:
                raise OmniClientError(error)

    def _load_diffusion_lora_adapter(
        self,
        *,
        lora_request: LoRARequest,
        lora_path: str | Path,
        dtype: torch.dtype,
    ) -> tuple[LoRAModel, PEFTHelper] | None:
        """Load ``lora_path`` with the first MiniMax-H3 loader that claims it, or return ``None`` for the shared loader.

        Loaders run in order: the startup Pika H3 Flex adapter, Turbo, PDD, native distilled, then native-layout
        adapters. Every load first drops the specs recorded under ``lora_request.lora_int_id``, which a new adapter
        may reuse. A Pika adapter loads only as this server's startup ``--lora-path``; any other Pika path raises
        ``ValueError``, as does a loader that refuses the adapter or the active offload or execution mode.
        ``OmniClientError`` is raised when the DiT cannot take runtime LoRA.
        """
        self._validate_diffusion_lora_load()
        if getattr(self, "_offline_checkpoints", None):
            raise ValueError("offline H3 component overrides do not support LoRA or fused adapters")
        # A cache eviction may be followed by a different adapter reusing the
        # same client-supplied ID. Every real load replaces the classification.
        self._clear_adaln_caches()
        # Reclaim evicted specs even when adapters are loaded without inference.
        self._prune_lora_specs()
        self._turbo_lora_specs.pop(lora_request.lora_int_id, None)
        self._native_lora_specs.pop(lora_request.lora_int_id, None)
        if self._pika_lora_id == lora_request.lora_int_id:
            self._pika_lora_id = None
        od_config = getattr(self, "od_config", None)
        offload_modes = []
        if od_config is not None:
            resolved_offload = resolve_offload(od_config)
            if resolved_offload.offloads(DIT_COMPONENT):
                if resolved_offload.strategy is OffloadStrategy.MODEL_LEVEL:
                    offload_modes.append("model-level CPU offload")
                elif resolved_offload.strategy is OffloadStrategy.LAYER_WISE:
                    offload_modes.append("layerwise offload")
        requested_pika = read_pika_spec(lora_path)
        if requested_pika is not None:
            startup = self._pika_spec
            if startup is None or os.path.realpath(startup.weights_path) != os.path.realpath(
                requested_pika.weights_path
            ):
                raise ValueError(
                    "Pika H3 Flex adapters are served as the startup --lora-path of a dedicated server, "
                    "not as request-level LoRAs"
                )
            lora_model, peft_helper = load_pika_h3_lora(
                startup,
                lora_request=lora_request,
                dtype=dtype,
                unsupported_offload_mode=" or ".join(offload_modes) or None,
            )
            self._pika_lora_id = lora_request.lora_int_id
            return lora_model, peft_helper
        loaded = load_minimax_h3_turbo_lora(
            partition=self.partition,
            lora_request=lora_request,
            lora_path=lora_path,
            dtype=dtype,
            unsupported_offload_mode=" or ".join(offload_modes) or None,
        )
        if loaded is not None:
            lora_model, peft_helper, turbo_spec = loaded
            self._turbo_lora_specs[lora_request.lora_int_id] = turbo_spec
            return lora_model, peft_helper

        modes = list(offload_modes)
        if getattr(od_config, "step_execution", False):
            # The heads are bound to the DiT for one request at a time.
            modes.append("step execution")
        application = getattr(od_config, "lora_application", "runtime")
        if application in ("merged", "startup-merge"):
            # A merged adapter has no request to bind its heads for.
            modes.append(f"--lora-application {application}")
        cache_backend = str(getattr(od_config, "cache_backend", None) or "none").lower()
        if cache_backend not in ("none", "cache_dit"):
            # TeaCache replays the final layer without the step that selects a head.
            modes.append(f"--cache-backend {cache_backend}")
        pdd_loaded = load_minimax_h3_pdd_lora(
            partition=self.partition,
            lora_request=lora_request,
            lora_path=lora_path,
            dtype=dtype,
            video_shift=self.default_video_shift,
            audio_shift=self.default_audio_shift,
            unsupported_mode=" or ".join(modes) or None,
        )
        if pdd_loaded is not None:
            lora_model, peft_helper, pdd_spec = pdd_loaded
            final_layer = getattr(getattr(self, "transformer", None), "final_layer", None)
            if final_layer is not None and final_layer.pdd_steps is None:
                # A full PDD student refuses the adapter per request; every other DiT must fit the heads.
                final_layer.check_fused_pdd_heads(pdd_spec.pdd_heads)
            # Held to its step count and shifts like a Turbo artifact; its heads ride on the spec.
            self._turbo_lora_specs[lora_request.lora_int_id] = pdd_spec
            return lora_model, peft_helper

        # Selection is by the artifact's safetensors ``key_format``, not by the
        # running platform: the native loader is checkpoint-format parsing with
        # no ``torch_npu`` dependency, so it needs no ``current_omni_platform``
        # dispatch and binds the same adapter on NPU, CUDA and CPU.
        native_loaded = load_minimax_h3_native_distilled_lora(
            partition=self.partition,
            lora_request=lora_request,
            lora_path=lora_path,
            dtype=dtype,
            unsupported_offload_mode=" or ".join(offload_modes) or None,
            lora_application=getattr(od_config, "lora_application", "runtime"),
        )
        if native_loaded is not None:
            lora_model, peft_helper, spec = native_loaded
            self._native_lora_specs[lora_request.lora_int_id] = spec
            return lora_model, peft_helper
        loaded = load_minimax_h3_native_adapter(
            transformer=self.transformer,
            lora_request=lora_request,
            lora_path=lora_path,
            dtype=dtype,
            unsupported_offload_mode=" or ".join(offload_modes) or None,
        )
        # A few-step adapter in the native layout loads like any other; its name still pins how it samples.
        adapter_file = Path(lora_path)
        if adapter_file.is_dir():
            files = sorted(adapter_file.glob("*.safetensors"))
            adapter_file = files[0] if len(files) == 1 else adapter_file
        pika_spec = parse_pika_turbo_filename(adapter_file.name)
        if loaded is not None and pika_spec is not None:
            served = "ref2v" if self.partition == "ref2va" else "fl2v"
            if self.partition == "combined" or pika_spec.task_family != served:
                task_type = "ref2va" if pika_spec.task_family == "ref2v" else "fl2va"
                raise ValueError(
                    f"{pika_spec.filename} binds to the {task_type.upper()} DiT; start the server with "
                    f"--task-type {task_type} (task_type={self.partition!r})"
                )
            self._turbo_lora_specs[lora_request.lora_int_id] = pika_spec
        return loaded

    def _validate_diffusion_lora_composition(self, *, lora_model: LoRAModel) -> None:
        # Transient sources are not in the manager cache. Check each source
        # immediately after loading, before another load can prune its spec.
        if lora_model.id in self._native_lora_specs:
            raise OmniClientError("MiniMax-H3 native distilled LoRA cannot be composed with other adapters")
        if isinstance(self._turbo_lora_specs.get(lora_model.id), PDDSpec):
            raise OmniClientError(_PDD_NOT_COMPOSABLE)

    def _validate_diffusion_lora_binding(
        self,
        *,
        lora_model: LoRAModel,
        bound_lora_names: frozenset[str],
    ) -> None:
        """Require every factor of a Pika H3 Flex, Turbo, PDD or native distilled adapter to bind to a module.

        Other adapters are not checked. Raises ``ValueError`` listing up to five unbound modules.
        """
        if lora_model.id == self._pika_lora_id:
            missing = sorted(set(lora_model.loras) - bound_lora_names)
            if missing:
                raise ValueError(
                    "Pika H3 Flex LoRA binding is incomplete: "
                    f"bound={len(bound_lora_names)}/{len(lora_model.loras)}, missing={missing[:5]}"
                )
            logger.info(
                "Pika H3 Flex LoRA bound %d/%d modules (dynamic, scale 1.0)",
                len(bound_lora_names),
                len(lora_model.loras),
            )
            return
        if lora_model.id in self._turbo_lora_specs:
            missing = sorted(set(lora_model.loras) - bound_lora_names)
            if missing:
                raise ValueError(
                    "MiniMax-H3 Turbo LoRA binding is incomplete: "
                    f"bound={len(bound_lora_names)}/{len(lora_model.loras)}, missing={missing[:5]}"
                )
            return
        if lora_model.id not in self._native_lora_specs:
            return
        missing = sorted(set(lora_model.loras) - bound_lora_names)
        if missing:
            raise ValueError(
                "MiniMax-H3 native LoRA binding is incomplete: "
                f"bound={len(bound_lora_names)}/{len(lora_model.loras)}, missing={missing[:5]}"
            )

    def _resolve_startup_pika(
        self, od_config: OmniDiffusionConfig, *, modular: bool, model_root: Path | None = None
    ) -> PikaSpec | None:
        """Return the startup Pika H3 Flex spec after checking that this server can run it, or ``None`` without one.

        The adapter task (``ref2va`` or ``fl2va``) must match the partition; the server must load the original
        (non-distilled, non-modular) base, encode locally without the VAE encoder fast path, and run uncached with
        no ``latent_refine`` default and dynamic PEFT LoRA at scale 1. Anything else raises ``ValueError``.
        ``model_root`` is the base checkpoint directory the server loads (``od_config.model`` when omitted); a Hub
        snapshot of another commit, or otherwise another hex ``--revision``, only logs a warning
        (:func:`mismatched_base_revision`). On success it pins the startup adapter for every request
        (``diffusion_lora_fixed_adapter``) and sets the process-wide TF32 flags (matmul off, cuDNN on).
        """
        spec = read_startup_pika_spec(od_config.lora_path)
        if spec is None:
            return None
        if self.partition != spec.task:
            raise ValueError(
                f"Pika H3 Flex {spec.task} requires --task-type {spec.task}, got partition {self.partition!r}"
            )
        if not (self.load_vae_encoder and self.load_text_encoder):
            raise ValueError(
                "Pika H3 Flex runs its encoders in the diffusion stage under its numerics policy; "
                "a separate encoder stage (text_encoder=false or vae_encoder=false) is not supported"
            )
        if _encoder_fastpath_enabled():
            raise ValueError(
                "Pika H3 Flex does not support the VAE encoder fast path; unset VLLM_OMNI_H3_VAE_ENCODER_FASTPATH"
            )
        if (
            modular
            or self._fasth3_checkpoint is not None
            or any(schedule is not None for schedule in self._base_schedule_by_partition.values())
        ):
            raise ValueError("Pika H3 Flex requires the original MiniMax-H3 base checkpoint, not a distilled one")
        cache_backend = str(od_config.cache_backend or "none").lower()
        if cache_backend != "none":
            raise ValueError(
                f"Pika H3 Flex runs all six forwards uncached; start it with --cache-backend none, got {cache_backend}"
            )
        if parse_minimax_h3_latent_refine_request((od_config.additional_config or {}).get("latent_refine")) is not None:
            raise ValueError(
                "Pika H3 Flex runs its full released schedule; remove latent_refine from --additional-config"
            )
        lora_scale = od_config.lora_scale
        if isinstance(lora_scale, (list, tuple)):
            lora_scale = lora_scale[0] if len(lora_scale) == 1 else None
        if lora_scale is None or float(lora_scale) != 1.0:
            raise ValueError("Pika H3 Flex runs its adapter at scale 1; remove --lora-scale")
        if od_config.lora_application != "runtime":
            raise ValueError(
                "Pika H3 Flex requires dynamic (runtime) LoRA; merging into BF16 weights drops most of the update"
            )
        lora_backend = od_config.lora_backend
        if lora_backend is not None and str(getattr(lora_backend, "value", lora_backend)).lower() != "peft":
            raise ValueError("Pika H3 Flex requires lora_backend=peft (dynamic LoRA)")
        served_revision = mismatched_base_revision(
            od_config.revision, str(model_root) if model_root is not None else od_config.model
        )
        if served_revision is not None:
            logger.warning(
                "%s %s was released for %s@%s; this server loads revision %s",
                spec.name,
                spec.release_id,
                PIKA_BASE_REPO,
                PIKA_BASE_REVISION,
                served_revision,
            )
        previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = True
        self.diffusion_lora_fixed_adapter = True
        logger.info(
            "Pika H3 Flex server mode: %s %s (%s, %s), %d re-noising steps, sigmas %s, TF32 matmul/cudnn %s -> %s",
            spec.release_id,
            spec.weights_path,
            spec.numerics_policy,
            PIKA_NOISE_VERSION,
            spec.denoise_steps,
            describe_pika_sigmas(),
            previous,
            (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32),
        )
        return spec

    def _check_pika_is_exclusive(self) -> None:
        """Raise ``ValueError`` when a Pika server also loaded VDN, Open-H3-Regenerate or a FastH3 weight fusion."""
        if self._pika_spec is None:
            return
        claimed = [
            name
            for name, value in (
                ("VDN", self._vdn),
                ("Open-H3-Regenerate", self._regenerate),
                ("a FastH3 weight fusion", self._fasth3),
            )
            if value is not None
        ]
        if claimed:
            raise ValueError(f"Pika H3 Flex cannot be combined with {' or '.join(claimed)}")

    def _validate_pika_request(self, sampling: OmniDiffusionSamplingParams, task: str) -> PikaSpec | None:
        """Return the server's Pika spec once ``sampling`` passes its checks for ``task``, or ``None`` without one.

        Raises ``OmniClientError`` for a request the release does not serve.
        """
        spec = self._pika_spec
        if spec is None:
            return None
        try:
            spec.check_request(sampling, task)
        except (TypeError, ValueError) as exc:
            raise OmniClientError(str(exc)) from exc
        return spec

    def _active_turbo_spec(self, sampling: Any) -> TurboSpec | None:
        """Return the spec of the Turbo adapter this request actually applies.

        A recognized adapter at scale 0 contributes nothing, so it neither
        constrains the task nor imposes its sampler contract.
        """

        self._prune_lora_specs()
        adapters = self._active_lora_adapters(sampling)
        specs = [
            self._turbo_lora_specs[request.lora_int_id]
            for request, _ in adapters
            if request.lora_int_id in self._turbo_lora_specs
        ]
        if len(specs) > 1:
            raise OmniClientError("MiniMax-H3 supports at most one Turbo adapter in a composition")
        # Request-time fallback; the manager checks each source before composing.
        if len(adapters) > 1 and any(request.lora_int_id in self._native_lora_specs for request, _ in adapters):
            raise OmniClientError("MiniMax-H3 native distilled LoRA cannot be composed with other adapters")
        if len(adapters) > 1 and any(isinstance(spec, PDDSpec) for spec in specs):
            raise OmniClientError(_PDD_NOT_COMPOSABLE)
        return specs[0] if specs else None

    def _bind_diffusion_lora_manager(self, manager) -> None:
        self._lora_manager_ref = weakref.ref(manager) if manager is not None else None
        if manager is None:
            self._turbo_lora_specs.clear()
            self._native_lora_specs.clear()

    def _prune_lora_specs(self) -> None:
        """Drop native and PDD specs whose adapter is no longer in the manager's cache.

        Neither kind can be a source of a cached stack, so a spec is needed
        only while its own adapter is cached. A PDD spec owns its fused heads,
        so this is what releases them after eviction, removal or a failed
        registration. Other Turbo specs may be stack sources and hold no
        tensors; a reload under the same ID replaces them.
        """
        ref = getattr(self, "_lora_manager_ref", None)
        manager = ref() if ref is not None else None
        if manager is None:
            return
        cached = set(manager.list_adapters())
        for adapter_id in self._native_lora_specs.keys() - cached:
            self._native_lora_specs.pop(adapter_id)
        for adapter_id in self._turbo_lora_specs.keys() - cached:
            if isinstance(self._turbo_lora_specs[adapter_id], PDDSpec):
                self._turbo_lora_specs.pop(adapter_id)

    def _active_native_spec(self, sampling: Any) -> NativeDistilledLoRASpec | None:
        self._prune_lora_specs()
        for request, _ in self._active_lora_adapters(sampling):
            if (spec := self._native_lora_specs.get(request.lora_int_id)) is not None:
                return spec
        return None

    def _validate_native_sampling(self, sampling: Any, *, task: str) -> None:
        spec = self._active_native_spec(sampling)
        if spec is None:
            return
        if task != spec.task:
            raise OmniClientError(
                f"MiniMax-H3 native LoRA task mismatch: active adapter requires task={spec.task!r}, got task={task!r}"
            )
        if spec.video_shift is not None and spec.audio_shift is not None:
            for request, scale in self._active_lora_adapters(sampling):
                if self._native_lora_specs.get(request.lora_int_id) is spec and scale != 1.0:
                    raise OmniClientError("MiniMax-H3 native LoRA v2 requires lora_scale=1.0")
            extra = sampling.extra_args or {}
            for key, expected, default in (
                ("flow_shift", spec.video_shift, self.default_video_shift),
                ("audio_flow_shift", spec.audio_shift, self.default_audio_shift),
            ):
                try:
                    shift = float(extra.get(key, default))
                except (TypeError, ValueError, OverflowError) as exc:
                    raise OmniClientError(f"MiniMax-H3 native LoRA requires {key}={expected:g}") from exc
                if not math.isclose(shift, expected):
                    raise OmniClientError(f"MiniMax-H3 native LoRA requires {key}={expected:g}")
        expected_steps = spec.schedule.num_inference_steps
        # Only request mode can take the count from the adapter schedule: step
        # mode admits the request in ``StepScheduler``, which reads
        # ``num_inference_steps`` off it before any pipeline hook runs. Reject
        # omission there rather than advertise a contract that would either fail
        # admission or disagree with the denoise loop.
        od_config = getattr(self, "od_config", None)
        omission_allowed = od_config is None or not od_config.step_execution
        or_omitted = " or omitted" if omission_allowed else ""
        sigma_steps = sampling.num_inference_steps
        if sigma_steps is None:
            if omission_allowed:
                return
            raise OmniClientError(
                f"MiniMax-H3 native LoRA requires an explicit num_inference_steps={expected_steps} "
                "under step execution, because the step scheduler derives the total step count from "
                "the request before the adapter schedule is known"
            )
        if int(sigma_steps) == expected_steps + 1:
            raise OmniClientError(
                "MiniMax-H3 native LoRA uses the distilled interval-count contract; "
                f"num_inference_steps must be {expected_steps}{or_omitted}, not {expected_steps + 1}"
            )
        if int(sigma_steps) != expected_steps:
            raise OmniClientError(
                f"MiniMax-H3 native LoRA requires num_inference_steps={expected_steps} "
                f"(one denoiser evaluation per sigma interval){or_omitted}"
            )

    def _sigma_schedule_for_request(self, sampling: Any, task: str) -> DMD2SigmaSchedule | None:
        spec = self._active_native_spec(sampling)
        checkpoint_schedule = self._base_schedule_for_task(task)
        if spec is None:
            return checkpoint_schedule
        if checkpoint_schedule is not None:
            raise OmniClientError(
                "MiniMax-H3 native LoRA cannot be activated on a checkpoint that already pins base_schedule"
            )
        return spec.schedule

    def _validate_turbo_sampling(self, sampling: Any, spec: TurboSpec) -> None:
        """Hold a request to the contract of the artifact that is loaded.

        Denoiser count and both flow shifts vary across the Turbo family, so
        each is checked against the adapter's own spec rather than a single
        published configuration.
        """

        extra = sampling.extra_args or {}
        if sampling.num_inference_steps != spec.denoise_steps:
            raise OmniClientError(
                f"{spec.filename} is a {spec.denoise_steps}-step artifact and requires "
                f"num_inference_steps={spec.denoise_steps} "
                f"({spec.sigma_points} sigma points produce {spec.denoise_steps} denoiser evaluations)"
            )
        try:
            video_shift = float(extra.get("flow_shift", self.default_video_shift))
        except (TypeError, ValueError) as exc:
            raise OmniClientError(f"{spec.filename} requires flow_shift={spec.video_shift:g}") from exc
        if not math.isclose(video_shift, spec.video_shift):
            raise OmniClientError(f"{spec.filename} requires flow_shift={spec.video_shift:g}")
        try:
            audio_shift = float(extra.get("audio_flow_shift", self.default_audio_shift))
        except (TypeError, ValueError) as exc:
            raise OmniClientError(f"{spec.filename} requires audio_flow_shift={spec.audio_shift:g}") from exc
        if not math.isclose(audio_shift, spec.audio_shift):
            raise OmniClientError(f"{spec.filename} requires audio_flow_shift={spec.audio_shift:g}")

    def _validate_pdd_sampling(self, sampling: Any, spec: PDDSpec) -> None:
        """Hold a request to what a PDD adapter's fused heads were built for.

        Head ``k`` is the mean velocity of block ``k`` of the full schedule, so it is
        only right for the ``k``-th Euler step of that schedule with the LoRA at full strength.
        """

        extra = sampling.extra_args or {}
        for request, scale in filter_active_lora_adapters(sampling.lora_request, sampling.lora_scale):
            if self._turbo_lora_specs.get(request.lora_int_id) is spec and scale != 1.0:
                raise OmniClientError(f"{spec.filename} requires lora scale=1.0: its output heads cannot be scaled")
        sampler = resolve_sampler_name(extra.get("sampler"))
        if sampler != "euler":
            raise OmniClientError(
                f"{spec.filename} requires sampler='euler': its heads predict a block's mean velocity, got {sampler!r}"
            )
        if self._resolve_latent_refine(extra) is not None:
            raise OmniClientError(f"{spec.filename} does not support partial-schedule latent refinement")

    def adopt_cache_dit_backend(self, backend: CacheDiTBackend) -> None:
        """Adopt runner-installed generic Cache-DiT for request transitions."""

        self._cache_dit_runtime.adopt(
            backend,
            installation_key=MINIMAX_H3_GENERIC_CACHE_KEY,
        )

    def is_cache_dit_enabled(self) -> bool:
        """Return the request-scoped Cache-DiT installation state."""

        return self._cache_dit_runtime.is_enabled

    def __init__(
        self,
        *,
        od_config: OmniDiffusionConfig,
        prefix: str = "",
    ) -> None:
        del prefix
        super().__init__()
        self.od_config = od_config
        self.parallel_config = od_config.parallel_config
        if int(self.parallel_config.cfg_parallel_size) != 1:
            raise ValueError("MiniMax-H3 is CFG-distilled and has no negative branch; cfg_parallel_size must be 1")
        # A request that omits attention_schedule, attention_sigma_schedule and latent_refine inherits the
        # default step ranges and the latent_refine default, a pair _prepare_encoder_conditioning_inputs
        # rejects; fail here instead of on every such request.
        service_schedule = od_config.diffusion_attention_schedule
        additional_config = od_config.additional_config or {}
        self._encoder_weight_transfer = encoder_weight_transfer(additional_config)
        file_backed = additional_config.get("minimax_h3_file_backed_offload", False)
        if not isinstance(file_backed, bool):
            raise ValueError("minimax_h3_file_backed_offload must be a boolean")
        self._file_backed_offload = file_backed
        self._offline_checkpoints = resolve_offline_components(additional_config.get("offline_quantization"))
        if self._offline_checkpoints:
            if file_backed or getattr(od_config.parallel_config, "use_hsdp", False):
                raise ValueError("offline H3 component loading does not support file-backed offload or HSDP")
            if (
                getattr(od_config, "lora_path", None)
                or getattr(od_config, "enable_lora", False)
                or getattr(od_config, "lora_application", "runtime") in ("merged", "startup-merge")
            ):
                raise ValueError("offline H3 component overrides do not support LoRA or fused adapters")
            if getattr(od_config, "host_weight_runtime_mode", "disabled") != "disabled":
                raise ValueError("offline H3 component loading requires host_weight_runtime_mode='disabled'")
            if "video_vae" in self._offline_checkpoints and (
                additional_config.get("video_vae_decoder") or additional_config.get("lightvae_decoder_path")
            ):
                raise ValueError("offline video_vae weights cannot be combined with replacement decoders")
            if "transformer" in self._offline_checkpoints and additional_config.get("transformer_checkpoint"):
                raise ValueError("offline transformer overrides cannot be combined with transformer_checkpoint")
        if (
            service_schedule is not None
            and service_schedule.default
            and parse_minimax_h3_latent_refine_request(additional_config.get("latent_refine")) is not None
        ):
            raise ValueError(
                "MiniMax H3 cannot combine default diffusion_attention_schedule ranges with a latent_refine "
                "default in --additional-config: every request that omits attention_schedule, "
                "attention_sigma_schedule and latent_refine would be rejected. Remove the default ranges or the "
                "latent_refine default."
            )
        latent_directory = latent_cache_dir(additional_config)
        if latent_directory is not None and uses_rank_local_dp_concurrency(od_config):
            raise ValueError(
                "MiniMax H3 cannot combine latent_cache_dir with rank-local data parallelism (data_parallel_size > 1 "
                "with hsdp_data_parallel or an allgather layerwise offload): each DP rank runs its own request and "
                "only global rank 0 writes latents."
            )
        self._latent_clip_cache = LatentClipCache(latent_cache_clips(additional_config), directory=latent_directory)
        self.device = get_local_device()
        if file_backed:
            if (
                not current_omni_platform.is_cuda()
                or self.device.type != "cuda"
                or od_config.num_gpus != 1
                or self.parallel_config.use_hsdp
            ):
                raise ValueError("MiniMax H3 file-backed offload requires a single CUDA GPU without HSDP")
            if not od_config.enforce_eager or od_config.step_execution or od_config.streaming_output:
                raise ValueError("MiniMax H3 file-backed offload requires eager, non-streaming full-request execution")
            if (
                resolve_offload_strategy(od_config) is not OffloadStrategy.NONE
                or od_config.host_weight_runtime_mode != "disabled"
                or od_config.weight_transfer_config is not None
                or getattr(od_config, "weight_sharing", None) is not None
            ):
                raise ValueError("MiniMax H3 file-backed offload cannot be combined with other weight management modes")
        self.load_text_encoder = od_config.model_loaded.get("text_encoder", True)
        offload = resolve_offload(od_config)
        self._encoder_weight_transfer = (
            self._encoder_weight_transfer
            and self.device.type == "npu"
            and self.load_text_encoder
            and offload.strategy
            in (OffloadStrategy.MODEL_LEVEL, OffloadStrategy.LAYER_WISE, OffloadStrategy.DISTRIBUTED_LAYER_WISE)
            and (offload.public is None or offload.offloads(TEXT_ENCODER_COMPONENT))
        )
        self.load_vae_encoder = od_config.model_loaded.get("vae_encoder", True)
        self.load_vae_decoder = od_config.model_loaded.get("vae_decoder", True)
        if {"video_vae", "audio_vae"} & self._offline_checkpoints.keys() and not (
            self.load_vae_encoder and self.load_vae_decoder
        ):
            raise ValueError("offline VAE overrides require both vae_encoder and vae_decoder enabled")
        if not self.load_vae_decoder and self.load_vae_encoder:
            raise ValueError(
                "MiniMax H3 external decoding requires vae_encoder=false and external encoder conditioning"
            )
        if self.load_vae_encoder is False and self.load_text_encoder is True:
            raise ValueError(
                "MiniMax H3 does not support local text encoding with external media conditioning; "
                "set text_encoder=false or enable vae_encoder"
            )
        if file_backed:
            self._adopt_file_backed_offload(
                od_config,
                load_transformer=od_config.model_loaded.get("transformer", True),
                load_text_encoder=self.load_text_encoder,
            )
        self._encoder_modules = ["text_encoder"] if self.load_text_encoder else []
        self._PROFILER_TARGETS = list(type(self)._PROFILER_TARGETS)
        encoder_block_attrs = dict(self._offload_plan.encoder_block_attrs)
        one_shot_component_paths = set(self._offload_plan.one_shot_component_paths)
        component_backing = dict(self._offload_plan.component_backing)
        on_demand_component_paths = set(self._offload_plan.on_demand_component_paths)
        if not self.load_text_encoder:
            encoder_block_attrs.pop("text_encoder", None)
            one_shot_component_paths.discard(TEXT_ENCODER_COMPONENT)
            component_backing.pop(TEXT_ENCODER_COMPONENT, None)
            on_demand_component_paths.discard(TEXT_ENCODER_COMPONENT)
        if not self.load_vae_decoder:
            on_demand_component_paths.difference_update(("video_vae", "audio_vae"))
            self._vae_modules = []
            self._PROFILER_TARGETS = [
                name
                for name in self._PROFILER_TARGETS
                if name not in {"decode", "video_vae.decode_latent", "_decode_video_to_mp4", "audio_vae.decode_latent"}
            ]
        self._offload_plan = replace(
            self._offload_plan,
            encoder_block_attrs=encoder_block_attrs,
            on_demand_component_paths=frozenset(on_demand_component_paths),
            one_shot_component_paths=frozenset(one_shot_component_paths),
            component_backing=component_backing,
        )
        if not self.load_text_encoder:
            self._PROFILER_TARGETS.remove("encode_prompt")
        if not self.load_vae_encoder:
            self._PROFILER_TARGETS.remove("_encode_local_media")
        modular = is_minimax_h3_modular(str(od_config.model), od_config.revision)
        self.partition = _minimax_h3_partition_for_task(
            od_config.task_type,
            str(od_config.model),
        )
        control_path = od_config.controlnet_model_path
        if file_backed and (
            modular
            or self.partition != "fl2va"
            or od_config.quantization_config is not None
            or od_config.lora_path
            or control_path
        ):
            raise ValueError("MiniMax H3 file-backed offload requires native BF16 FL2VA without LoRA or ControlNet")
        if control_path:
            if not Path(control_path).is_file() or Path(control_path).suffix != ".safetensors":
                raise ValueError("--controlnet-model-path must be a local original .safetensors file")
            if not modular and control_task(self.partition) is None:
                raise ValueError(
                    "H3 control binds to one DiT; start the server with --task-type fl2va or --task-type ref2va"
                )
            unsupported = (
                not self.load_vae_encoder
                or int(self.parallel_config.ulysses_degree) != 1
                or int(self.parallel_config.ring_degree) != 1
                or int(self.parallel_config.allgather_degree) != 1
                or self.parallel_config.use_hsdp
                or od_config.step_execution
                or od_config.quantization_config
                or resolve_offload(od_config).strategy is not OffloadStrategy.NONE
                or od_config.host_weight_runtime_mode != "disabled"
                or od_config.cache_backend not in (None, "none")
                # Reference-KV offload compacts reference rows during the loop; the branch needs every row.
                or getattr(od_config, "kv_offload_config", None)
            )
            if unsupported:
                raise ValueError(
                    "H3 control requires request mode, local VAE encoding, dense weights, "
                    "and no cache/offload/SP/HSDP or reference-KV offload; TP is supported"
                )
        self._turbo_lora_specs: dict[int, TurboSpec] = {}
        self._native_lora_specs: dict[int, NativeDistilledLoRASpec] = {}
        self._lora_manager_ref = None
        model_root = _resolve_minimax_h3_model_root(
            str(od_config.model),
            od_config.revision,
            self.partition,
            load_text_encoder=self.load_text_encoder,
        )
        if modular:
            model_path = model_root
            if (model_root / "fastvideo_inference.json").is_file():
                self._fasth3_checkpoint = FastH3CheckpointSpec.from_metadata(
                    json.loads((model_root / "fastvideo_inference.json").read_text(encoding="utf-8"))
                )
                if str(od_config.task_type or "auto").lower() == "auto":
                    self.partition = self._fasth3_checkpoint.partition
                if control_path and self.partition != self._fasth3_checkpoint.partition:
                    # The branch hints the DiT this release ships; another partition has none to bind.
                    raise ValueError(
                        f"H3 control on {self._fasth3_checkpoint.name} requires "
                        f"--task-type {self._fasth3_checkpoint.partition}"
                    )
                if (
                    control_path
                    and (
                        model_root / self._fasth3_checkpoint.transformer_component / "nvfp4_weights.safetensors"
                    ).is_file()
                ):
                    # The packed NVFP4 DiT (FastH3 Omni QAD) is quantized without od_config.quantization_config.
                    raise ValueError("H3 control requires dense weights; this FastH3 checkpoint ships an NVFP4 DiT")
                self._fasth3_checkpoint.check_serving_contract(partition=self.partition, od_config=od_config)
                release = self._fasth3_checkpoint.release_metadata()
                if isinstance(self._fasth3_checkpoint, FastH3OmniCheckpointSpec):
                    vae_model_path = self._fasth3_checkpoint.resolve_base_components(
                        load_text_encoder=self.load_text_encoder
                        and not (model_root / "text_encoder/config.json").is_file()
                    )
                else:
                    vae_model_path = self._fasth3_checkpoint.resolve_native_vaes(model_root)
                encoder_model_path = (
                    vae_model_path
                    if vae_model_path != model_path and not (model_path / "text_encoder/config.json").is_file()
                    else model_path
                )
                transformer_component = self._fasth3_checkpoint.transformer_component
            else:
                modular_release = _resolve_modular_checkpoint_release(
                    model_root,
                    requested_partition=self.partition,
                    load_text_encoder=self.load_text_encoder,
                    model=str(od_config.model),
                    revision=od_config.revision,
                )
                release = modular_release.release
                vae_model_path = modular_release.vae_model_path
                encoder_model_path = modular_release.encoder_model_path
                self.partition = modular_release.partition
                transformer_component = modular_release.transformer_component
        else:
            model_path = model_root / ("Ref2VA" if self.partition == "ref2va" else "FL2VA")
            model_index = json.loads((model_path / "model_index.json").read_text(encoding="utf-8"))
            release = model_index.get("_minimax_h3") or {}
            vae_model_path = model_path
            encoder_model_path = model_path
            transformer_component = "transformer"
        partition = str(release.get("partition", "")).lower()
        expected_partition = "ref2va" if self.partition == "ref2va" else "fl2va"
        if partition != expected_partition:
            raise ValueError(f"invalid MiniMax-H3 {expected_partition} partition at {model_path}")

        from .qat import (
            h3_quantization_lora_error,
            read_transformer_quant_metadata,
            resolve_h3_transformer_checkpoint,
            resolve_h3_transformer_quant_config,
            validate_h3_transformer_offload,
        )

        tf_config = od_config.tf_model_config
        self._transformer_checkpoint = resolve_h3_transformer_checkpoint(
            additional_config.get("transformer_checkpoint"),
            partition=self.partition,
            modular=modular,
            runtime_lora=bool(od_config.lora_path),
            base_config=tf_config.to_dict() if hasattr(tf_config, "to_dict") else dict(tf_config),
        )
        if self._transformer_checkpoint is not None:
            if control_path:
                raise ValueError("transformer_checkpoint does not support H3 control adapters")
            release = self._transformer_checkpoint.release

        supported_tasks = {str(task).lower() for task in release.get("tasks", [])}
        if not supported_tasks:
            supported_tasks = {"ref2va"} if partition == "ref2va" else {"t2va", "fl2va"}
        ref2va_model_path = None
        if self.partition == "combined":
            ref2va_model_path = model_root / "Ref2VA"
            ref2va_index_path = ref2va_model_path / "model_index.json"
            if not ref2va_index_path.is_file():
                raise ValueError(f"Ref2VA partition not found at {ref2va_model_path}")
            ref2va_index = json.loads(ref2va_index_path.read_text(encoding="utf-8"))
            ref2va_release = ref2va_index.get("_minimax_h3") or {}
            if str(ref2va_release.get("partition", "")).lower() != "ref2va":
                raise ValueError(f"invalid MiniMax-H3 ref2va partition at {ref2va_model_path}")
            supported_tasks.update(str(task).lower() for task in ref2va_release.get("tasks", ["ref2va"]))

        self.supported_tasks = frozenset(supported_tasks)
        shifts = release.get("sigma_shift_scales") or {}
        self.default_video_shift = float(shifts.get("video", 12.0))
        self.default_audio_shift = float(shifts.get("audio", 3.0))
        # Distilled releases pin their own few-step rectified-flow positions; the
        # uniform schedule derived from num_inference_steps does not match what
        # such a checkpoint was trained on. Each partition carries its own
        # contract, so a distilled FL2VA must not drag Ref2VA onto its schedule.
        self._base_schedule_by_partition = {expected_partition: _read_base_schedule(release)}
        self._stochastic_sampling_by_partition = {
            expected_partition: bool(release.get("stochastic_sampling", False)),
        }
        if ref2va_model_path is not None:
            self._base_schedule_by_partition["ref2va"] = _read_base_schedule(ref2va_release)
            self._stochastic_sampling_by_partition["ref2va"] = bool(ref2va_release.get("stochastic_sampling", False))
        self._pika_spec = self._resolve_startup_pika(od_config, modular=modular, model_root=model_root)

        transformer_path = (
            self._transformer_checkpoint.path
            if self._transformer_checkpoint is not None
            else model_path / transformer_component
        )
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=str(transformer_path if self._transformer_checkpoint is not None else model_path),
                subfolder=None if self._transformer_checkpoint is not None else transformer_component,
                revision=None if self._transformer_checkpoint is not None else od_config.revision,
                prefix="transformer.",
                fall_back_to_pt=False,
            )
        ]
        if control_path:
            self.weights_sources.append(
                DiffusersPipelineLoader.ComponentSource(
                    model_or_path=str(Path(control_path).parent),
                    subfolder=None,
                    revision=None,
                    prefix="controlnet.",
                    fall_back_to_pt=False,
                    allow_patterns_overrides=[Path(control_path).name],
                )
            )
        self._dit_modules = ["transformer"]
        if ref2va_model_path is not None:
            self.weights_sources.append(
                DiffusersPipelineLoader.ComponentSource(
                    model_or_path=str(ref2va_model_path),
                    subfolder="transformer",
                    revision=od_config.revision,
                    prefix="transformers_ref.",
                    fall_back_to_pt=False,
                )
            )
            self._dit_modules.append("transformers_ref")
        requested_quant_config = _resolve_component_quant_config(od_config.quantization_config, "transformer")
        quantization_disabled = (
            isinstance(od_config.quantization_config, ComponentQuantizationConfig) and requested_quant_config is None
        )
        transformer_diffusers = modular or _is_diffusers_transformer_config(transformer_path)
        ref_diffusers = (
            modular or _is_diffusers_transformer_config(ref2va_model_path / "transformer")
            if ref2va_model_path is not None
            else False
        )
        transformer_quant_config = resolve_h3_transformer_quant_config(
            requested_quant_config,
            read_transformer_quant_metadata(transformer_path),
            diffusers_weights=transformer_diffusers,
            runtime_lora=bool(od_config.lora_path),
            require_dense=bool(control_path),
        )
        ref_quant_config = None
        if ref2va_model_path is not None:
            ref_quant_config = resolve_h3_transformer_quant_config(
                requested_quant_config,
                read_transformer_quant_metadata(ref2va_model_path / "transformer"),
                diffusers_weights=ref_diffusers,
                runtime_lora=bool(od_config.lora_path),
                require_dense=bool(control_path),
            )
        if quantization_disabled and (transformer_quant_config is not None or ref_quant_config is not None):
            raise ValueError(
                "Quantization is disabled for MiniMax-H3 transformer components, "
                "but a checkpoint declares quantization. "
                "Use BF16 checkpoints or enable the matching quantization method."
            )
        resolved_offload = resolve_offload(od_config)
        for quant_config in (transformer_quant_config, ref_quant_config):
            validate_h3_transformer_offload(quant_config, resolved_offload)
        offline_transformer = self._offline_checkpoints.get("transformer")
        native_config = None
        if self._offline_checkpoints and (modular or ref2va_model_path is not None or control_path):
            raise ValueError("offline component overrides currently require a standalone native H3 partition")
        if offline_transformer is not None:
            if transformer_quant_config is not None:
                raise ValueError("offline transformer loading requires transformer quantization_config=None")
            if offline_transformer.execution_mode == "native_int":
                from .native_int import H3NativeIntConfig

                native_config = H3NativeIntConfig.from_checkpoint(offline_transformer)
            elif offline_transformer.execution_mode == "native_mx":
                from .native_mx import H3NativeMXConfig

                native_config = H3NativeMXConfig.from_checkpoint(offline_transformer)
            if native_config is not None:
                transformer_quant_config = native_config
            self.weights_sources[0] = DiffusersPipelineLoader.ComponentSource(
                str(offline_transformer.path),
                None,
                None,
                "transformer.",
                fall_back_to_pt=False,
                weight_iterator_factory=offline_transformer.iter_weights,
            )
        from vllm_omni.quantization.fp8_config import SerializedPerChannelFp8Config

        if isinstance(transformer_quant_config, SerializedPerChannelFp8Config):
            from .checkpoint_quantization import fasth3_fp8_config

            transformer_quant_config = fasth3_fp8_config(model_path / transformer_component)
        packed_dit = model_path / transformer_component / "nvfp4_weights.safetensors"
        if offline_transformer is None and packed_dit.is_file():
            from vllm.distributed import get_tensor_model_parallel_rank

            from .checkpoint_quantization import FastH3NVFP4Config
            from .vae_nvfp4 import require_nvfp4_linear

            require_nvfp4_linear(self.device)
            if transformer_quant_config is not None:
                raise ValueError("FastH3 QAD already contains NVFP4 weights; remove the quantization override")
            transformer_quant_config = FastH3NVFP4Config.from_dit(packed_dit, rank=get_tensor_model_parallel_rank())
            self.weights_sources.insert(
                1,
                DiffusersPipelineLoader.ComponentSource(
                    model_or_path=str(model_path),
                    subfolder=transformer_component,
                    revision=od_config.revision,
                    prefix="transformer.",
                    fall_back_to_pt=False,
                    allow_patterns_overrides=["nvfp4_weights.safetensors"],
                ),
            )
        if control_path and (transformer_quant_config is not None or ref_quant_config is not None):
            raise ValueError("H3 control requires dense weights; checkpoint quantization is not supported")
        transformer_cls = type(self)._transformer_cls or MiniMaxH3DiTModel
        with torch.device("meta") if file_backed else nullcontext():
            self.transformer = transformer_cls(
                od_config,
                quant_config=self._record_component_quantization("transformer", transformer_quant_config),
                diffusers_weights=(
                    offline_transformer.diffusers_weights if offline_transformer is not None else transformer_diffusers
                ),
            )
        self.transformer._quantization_lora_error = h3_quantization_lora_error(transformer_quant_config)
        if offline_transformer is not None:
            self.transformer._strict_offline_loading = True
            if native_config is not None:
                native_config.validate_model_targets(self.transformer)
        if self._fasth3_checkpoint is not None:
            spec = self._fasth3_checkpoint
            if isinstance(spec, FastH3OmniCheckpointSpec) and self.transformer.arch.pdd_steps != 32:
                raise ValueError("FastH3 Omni transformer_ref/config.json must declare pdd_steps=32")
            self.transformer.enable_vsa_gates(
                sparsity=spec.vsa_sparsity,
                tile_size=spec.vsa_tile_size,
                ref_policy=spec.vsa_ref_policy,
                ref_keep_rate=spec.vsa_ref_keep_rate,
            )
            logger.info(
                "%s: 8 forwards, video/audio shifts %s/3, VSA sparsity=%s tile=%s",
                spec.name,
                spec.video_shift,
                spec.vsa_sparsity,
                spec.vsa_tile_size,
            )
        if ref2va_model_path is not None:
            self.transformers_ref = MiniMaxH3DiTModel(
                od_config,
                quant_config=ref_quant_config,
                diffusers_weights=ref_diffusers,
                attention_component="transformers_ref",
            )
            self.transformers_ref._quantization_lora_error = h3_quantization_lora_error(ref_quant_config)

        self._vdn = VDNCheckpoint.from_od_config(od_config, self.transformer)
        if self._vdn is not None:
            self._vdn.check_serving_contract(partition=self.partition, od_config=od_config)
            # The hybrid modules must exist before the branch tensors stream in.
            self.transformer.enable_vdn(self._vdn.config)
        if self._vdn is None and not modular:
            self._regenerate = self._load_refinement_adapter(od_config)
        if self._regenerate is not None:
            self._regenerate.check_serving_contract(partition=self.partition, od_config=od_config)
        self._fasth3 = (
            resolve_fasth3_fusion(od_config, self.transformer)
            if self._vdn is None and self._regenerate is None
            else None
        )
        if self._fasth3 is not None:
            self._fasth3.check_serving_contract(
                partition=self.partition,
                od_config=od_config,
                video_shift=self.default_video_shift,
                audio_shift=self.default_audio_shift,
            )
        self._check_pika_is_exclusive()
        if self._fasth3 is not None and self._fasth3.requires_vsa:
            # The artifact assigns a compression gate per DiT block, so those
            # modules have to exist before load_weights streams them in. Only
            # the ``transformer.`` stream is fused, and ``check_task`` admits
            # T2VA only, so the Ref2VA DiT would carry 50 gates that nothing
            # ever fills or reads.
            self.transformer.enable_vsa_gates()

        self._configure_enrc_partitions(od_config, transformer_quant_config)
        tile_expand = additional_config.get("minimax_h3_npu_lora_expand", True)
        if type(tile_expand) is not bool:
            raise ValueError("minimax_h3_npu_lora_expand must be a boolean")
        if (
            tile_expand
            and current_omni_platform.is_npu()
            and type(self) is MiniMaxH3Pipeline
            and self.partition == "fl2va"
            and od_config.dtype == torch.bfloat16
            and transformer_quant_config is None
            and self._fasth3_checkpoint is None
            and not self.lora_is_fused
        ):
            from .npu.lora_expand import configure

            configure(self.transformer, self.device, automatic="minimax_h3_npu_lora_expand" not in additional_config)

        self._configure_adaln_sidecar(
            self.transformer,
            "minimax_h3_adaln_cache_path",
            expected_partition,
            self._fasth3.source if self._fasth3 is not None else None,
            eligible=transformer_quant_config is None
            and offline_transformer is None
            and not transformer_diffusers
            and self._vdn is None
            and self._regenerate is None,
        )
        if ref2va_model_path is not None:
            self._configure_adaln_sidecar(
                self.transformers_ref,
                "minimax_h3_ref_adaln_cache_path",
                "ref2va",
                None,
                eligible=ref_quant_config is None and not ref_diffusers,
            )

        if self.load_text_encoder:
            self.tokenizer = Qwen2TokenizerFast.from_pretrained(
                str(encoder_model_path),
                subfolder="tokenizer",
                local_files_only=os.path.isdir(encoder_model_path),
            )
            self.processor = Qwen3VLProcessor.from_pretrained(
                str(encoder_model_path),
                subfolder="processor",
                local_files_only=os.path.isdir(encoder_model_path),
            )
        else:
            self.tokenizer = None
            self.processor = None

        _, rank, dit_world = _dit_rank_world()
        self._dit_rank = rank
        if self.load_text_encoder:
            text_encoder_tp_size = int(self.parallel_config.text_encoder_tp_size)
            if text_encoder_tp_size < 1:
                raise ValueError(f"text_encoder_tp_size must be >= 1, got {text_encoder_tp_size}")
            if text_encoder_tp_size > dit_world:
                raise ValueError(
                    f"text_encoder_tp_size must not exceed the DiT group size ({dit_world}), got {text_encoder_tp_size}"
                )
            # The Qwen3-VL text model uses 64 attention heads / 8 KV heads.
            if 64 % text_encoder_tp_size or 8 % text_encoder_tp_size:
                raise ValueError(
                    "text_encoder_tp_size must divide both Qwen3-VL "
                    f"num_attention_heads (64) and num_key_value_heads (8), "
                    f"got {text_encoder_tp_size}"
                )
            self.text_encoder_tp_size = text_encoder_tp_size
            self.text_encoder_group = self._build_text_encoder_group(text_encoder_tp_size)
            with torch.device("meta") if file_backed else nullcontext():
                self.text_encoder = MiniMaxH3Qwen3VLEncoder(
                    os.path.join(encoder_model_path, "text_encoder"),
                    device=self.device,
                    load_model=rank < text_encoder_tp_size,
                    encoder_group=self.text_encoder_group,
                    quant_config=self._record_component_quantization(
                        "text_encoder", _resolve_minimax_h3_text_encoder_quant_config(od_config.quantization_config)
                    ),
                )
            if rank < text_encoder_tp_size:
                self.weights_sources.append(
                    DiffusersPipelineLoader.ComponentSource(
                        model_or_path=str(encoder_model_path),
                        subfolder="text_encoder",
                        revision=None if encoder_model_path != model_path else od_config.revision,
                        prefix="text_encoder.",
                        fall_back_to_pt=False,
                    )
                )
        else:
            self.text_encoder_tp_size = 0
            self.text_encoder_group = None
            self.text_encoder = None
            self._encoder_modules = []
        legacy_manual_components = od_config.diffusion_offload_config is None and offload_streams_blocks(od_config)
        # Preserve the legacy MiniMax-H3 low-residency path. The compact API
        # deliberately limits explicit component selection to dit/text_encoder,
        # so VAEs stay resident for new configurations.
        component_load_device = torch.device("cpu") if file_backed or legacy_manual_components else self.device
        self.video_vae = None
        self.audio_vae = None
        if self.load_vae_decoder:
            lightvae_decoder_path = resolve_h3_lightvae_decoder_path(od_config.additional_config or {})
            vae_build_fp32 = resolve_minimax_h3_vae_build_fp32(od_config.additional_config)
            if vae_build_fp32:
                logger.info("MiniMax H3 VAE numerics: build_fp32=True")
            video_vae_factory = partial(
                MiniMaxH3VideoVAE,
                os.path.join(vae_model_path, "video_vae"),
                device=self.device,
                load_device=component_load_device,
                decode_only=not self.load_vae_encoder,
                trust_remote_code=od_config.trust_remote_code,
                decoder_source=(od_config.additional_config or {}).get(
                    "video_vae_decoder",
                    str(model_path / "vae_decoder_nvfp4/decoder-nvfp4.safetensors")
                    if lightvae_decoder_path is None
                    and "video_vae" not in self._offline_checkpoints
                    and (model_path / "vae_decoder_nvfp4/decoder-nvfp4.safetensors").is_file()
                    else None,
                ),
                keyframe_encode_cudnn_tf32=True if self._pika_spec is not None else None,
                lightvae_decoder_path=lightvae_decoder_path,
                stack_decode_tiles=od_config.vae_stack_tiles,
                quantization_config=od_config.quantization_config,
                allow_decoder_compile=vae_compile_allowed(
                    bool(od_config.enforce_eager),
                    current_omni_platform,
                ),
                build_fp32=vae_build_fp32,
                offline_checkpoint=self._offline_checkpoints.get("video_vae"),
            )
            audio_vae_factory = partial(
                MiniMaxH3AudioVAE,
                os.path.join(vae_model_path, "audio_vae"),
                device=self.device,
                load_device=component_load_device,
                decode_only=not self.load_vae_encoder,
                trust_remote_code=od_config.trust_remote_code,
                additional_config=od_config.additional_config,
                build_fp32=vae_build_fp32,
                offline_checkpoint=self._offline_checkpoints.get("audio_vae"),
            )
            if file_backed:
                self._file_backed_vae_factories = (video_vae_factory, audio_vae_factory)
            else:
                self.video_vae = video_vae_factory()
                self.audio_vae = audio_vae_factory()
        # Registry-side VAE patch-parallel discovery uses ``pipeline.vae``.
        self.vae = self.video_vae

        # Optional learned latent super-resolution, run between the denoise
        # loop and the VAE. Absent unless --additional-config names a
        # checkpoint, so a plain H3 deployment carries none of its weights.
        # The upscaler works one normalization below the pipeline latent, so it
        # needs the same per-channel statistics the VAE denormalizes with.
        def _upscaler_latent_stats() -> tuple[list[float], list[float]]:
            config = _load_component_config(os.path.join(vae_model_path, "video_vae"))
            return config["latents_mean"], config["latents_std"]

        self.latent_upscaler = resolve_minimax_h3_latent_upscaler(
            od_config,
            device=self.device,
            latent_stats=_upscaler_latent_stats,
            default_path=self._regenerate.upscaler_path if self._regenerate is not None else None,
        )

        self._dlo_component_cache = None
        offloads_text_encoder = should_offload_component(od_config, TEXT_ENCODER_COMPONENT)
        needs_component_cache = legacy_manual_components or offloads_text_encoder
        if (
            resolve_offload_strategy(od_config) in (OffloadStrategy.DISTRIBUTED_LAYER_WISE, OffloadStrategy.SUBMODULE)
            and needs_component_cache
        ):
            self._dlo_component_cache = BoundedAllocatorCache(self.device)
            if legacy_manual_components:
                _register_dlo_component_cache(
                    self._dlo_component_cache,
                    self.text_encoder,
                    self.video_vae,
                    self.audio_vae,
                )
            elif offloads_text_encoder:
                _register_dlo_component_cache(self._dlo_component_cache, self.text_encoder)

        self._quality_policy = MiniMaxH3QualityPolicy(od_config)
        self._cache_dit_runtime = RequestScopedCacheDiTRuntime(self)

        self.setup_diffusion_pipeline_profiler(
            enable_diffusion_pipeline_profiler=(od_config.enable_diffusion_pipeline_profiler)
        )

    @staticmethod
    def _file_backed_offload_selection(
        *, load_transformer: bool = True, load_text_encoder: bool = True
    ) -> dict[str, Any]:
        """Minimal shared-chain selection that replaces the file-backed switch.

        Rank-local transfer keeps each checkpoint-mmap source on the node, and
        one resident DiT layer is what selects the distributed backend: without
        it a rank-local selection degrades to plain layerwise offload and the
        loader stops building a checkpoint-mmap plan.
        """
        if not load_transformer:
            raise ValueError("MiniMax H3 file-backed offload requires the local transformer")
        components = [DIT_COMPONENT]
        if load_text_encoder:
            components.append(TEXT_ENCODER_COMPONENT)
        layer_options: dict[str, dict[str, Any]] = {DIT_COMPONENT: {"resident_layers": 1}}
        return {"mode": "layer", "components": components, "layer_options": layer_options}

    @classmethod
    def _adopt_file_backed_offload(
        cls,
        od_config: Any,
        *,
        load_transformer: bool = True,
        load_text_encoder: bool = True,
    ) -> ResolvedOffload:
        """Point the file-backed switch at the shared DLO chain."""
        od_config.diffusion_offload_config = cls._file_backed_offload_selection(
            load_transformer=load_transformer,
            load_text_encoder=load_text_encoder,
        )
        getattr(od_config, "__dict__", {}).pop("_resolved_diffusion_offload", None)
        resolved = resolve_offload(od_config)
        if resolved.strategy is not OffloadStrategy.DISTRIBUTED_LAYER_WISE:
            raise ValueError(
                f"MiniMax H3 file-backed offload resolved to {resolved.strategy.value}; "
                "it needs a distributed layerwise selection"
            )
        return resolved

    def prepare_file_backed_offload(self) -> None:
        """Claim checkpoint sources after their manifests have been validated."""
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase

        from .dit_offload import MiniMaxH3DiTOffloader

        dit_offloader: MiniMaxH3DiTOffloader | None = None
        covered_sources: set[str] = set()
        covered_weights: set[str] = set()
        for source in self.weights_sources:
            root = Path(source.model_or_path) / (source.subfolder or "")
            if source.prefix == "transformer.":
                component = self.transformer
                dit_offloader = MiniMaxH3DiTOffloader(component, root, self.device)
                entries = dit_offloader.entries
            elif source.prefix == "text_encoder.":
                component = self.text_encoder
                entries = component.enable_block_offload(root).entries
            else:
                continue
            names = {entry["runtime_name"] for entry in entries if not entry.get("buffer", False)}
            for module in component.modules():
                method = getattr(module, "quant_method", None)
                if not isinstance(method, QuantizeMethodBase):
                    continue
                if type(method) is not UnquantizedLinearMethod:
                    raise ValueError("MiniMax H3 file-backed offload requires native CUDA linear weights")
                # On CUDA this method needs no resident weights. Use the existing
                # completion marker so the loader never tries to move meta tensors.
                method.process_weights_after_loading(module)
                module._already_called_process_weights_after_loading = True
            covered_sources.add(source.prefix)
            covered_weights.update(source.prefix + name for name in names)

        if dit_offloader is None:
            raise ValueError("MiniMax H3 file-backed offload requires a native DiT checkpoint source")
        dit_offloader.install_hooks()
        self._file_backed_dit = dit_offloader
        self._file_backed_weight_names = covered_weights
        self.weights_sources = [source for source in self.weights_sources if source.prefix not in covered_sources]

    @staticmethod
    def _media_requires_audio_encoder(media: MiniMaxH3EncoderMediaInput | None) -> bool:
        return media is not None and (
            bool(media.audios)
            or any(audio is not None for audio in media.video_audios)
            or media.audio_edit is not None
            or any(guide.audio is not None for guide in media.timeline_guides)
        )

    @contextmanager
    def _file_backed_vaes(self, *, encode_only: bool = False, encode_audio: bool = False):
        """Load and release native VAEs per stage only for file-backed offload."""
        factories = getattr(self, "_file_backed_vae_factories", None)
        if factories is None:
            yield
            return
        video_factory, audio_factory = factories
        try:
            if encode_only:
                self.video_vae = video_factory(
                    encode_only=True,
                    decode_only=False,
                    decoder_source=None,
                    pin_memory=False,
                )
                if encode_audio:
                    self.audio_vae = audio_factory(encode_only=True, decode_only=False, pin_memory=False)
            else:
                # Reuse full native loading, including the unused video encoder.
                self.video_vae = video_factory(decode_only=False, pin_memory=False)
                self.audio_vae = audio_factory(decode_only=False, pin_memory=False)
            self.vae = self.video_vae
            yield
        finally:
            self.vae = self.video_vae = self.audio_vae = None
            # Part proxies retain their VAE owner; discard those cycles and CPU
            # staging snapshots before the next model allocates its weights.
            gc.collect()
            self._release_stage_cache()

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        def source_prefix(item: tuple[str, torch.Tensor]) -> str:
            name, _ = item
            prefix = name.partition(".")[0] + "."
            if prefix in {"transformer.", "transformers_ref.", "text_encoder.", "controlnet."}:
                return prefix
            raise ValueError(f"unexpected MiniMax-H3 weight {name!r}")

        loaded_with_prefix = set(getattr(self, "_file_backed_weight_names", ()))
        loaded_prefixes: set[str] = set()
        transformer_loaded: set[str] = set()
        for prefix, grouped_weights in groupby(weights, key=source_prefix):
            if prefix in loaded_prefixes:
                raise ValueError(f"MiniMax-H3 weight source {prefix!r} is not contiguous")
            loaded_prefixes.add(prefix)
            component = (
                self.transformer.controlnet if prefix == "controlnet." else getattr(self, prefix.removesuffix("."))
            )
            if component is None:
                raise ValueError(f"MiniMax-H3 component {prefix.removesuffix('.')!r} is disabled in this deployment")
            stream = ((name[len(prefix) :], tensor) for name, tensor in grouped_weights)
            if prefix == "transformer." and self._vdn is not None:
                stream = self._vdn.apply(stream)
            if prefix == "transformer." and self._regenerate is not None:
                stream = self._regenerate.apply(stream)
            if prefix == "transformer." and self._fasth3 is not None:
                # Fuse before the model shards anything, which is also the only
                # point where the checkpoint's fused QKV/MLP layouts are intact.
                stream = self._fasth3.apply(stream)
            if getattr(component, "_adaln_sidecar_candidate", None) is not None:
                stream = self._verify_adaln_weights(component, stream)
            if prefix == "transformer." and self._startup_lora_fusion is not None:
                loaded = component.load_weights(stream, startup_lora=self._startup_lora_fusion)
                self._startup_lora_fusion.validate()
                self._startup_lora_fusion = None
            else:
                loaded = component.load_weights(stream)
            if prefix == "transformer.":
                transformer_loaded = set(loaded)
            if prefix not in {"text_encoder.", "controlnet."}:
                component.post_load_weights()
                self._finish_adaln_sidecar(component)
            loaded_prefix = "transformer.controlnet." if prefix == "controlnet." else prefix
            loaded_with_prefix.update(loaded_prefix + name for name in loaded)
        # Native VAEs load outside ``weights_sources`` (per codec stage for
        # file-backed offload). The text encoder uses the shared component
        # loader so online quantization and offload processing follow the same
        # path as the DiT.
        for component_name in ("video_vae", "audio_vae", "latent_upscaler"):
            component = getattr(self, component_name, None)
            if component is None:
                continue
            loaded_with_prefix.update(f"{component_name}.{name}" for name, _ in component.named_parameters())
        if self._vdn is not None:
            self._vdn.validate(transformer_loaded, self.transformer.vdn_parameter_names())
        if self._fasth3 is not None:
            # load_weights only warns on a parameter the model does not have, so
            # close the adapter against what the DiT actually consumed.
            self._fasth3.validate_fully_applied(transformer_loaded)
        if self._regenerate is not None:
            self._regenerate.validate_fully_applied(transformer_loaded)
        if self._fasth3_checkpoint is not None and "transformer." in loaded_prefixes:
            # Only the streamed checkpoint is checked here. A DLO host-weight
            # plan owns the ``transformer.`` source and installs the DiT
            # without this method (the loader drops that source before calling
            # us), after binding every DiT parameter, gates included, and
            # restored final layouts were checked by the canonical load that
            # produced them. Checking an empty stream would blame a complete
            # checkpoint for all of its gates.
            parameter_names = set(dict(self.transformer.named_parameters()))
            required_gates = set()
            for i in range(self.transformer.arch.num_layers):
                prefix = f"blocks.{i}.attn.to_gate_compress."
                required_gates.update(
                    {name for name in parameter_names if name.startswith(prefix)} or {prefix + "weight"}
                )
            if missing_gates := required_gates - transformer_loaded:
                raise ValueError(f"FastH3 V2 checkpoint is missing compression gates: {sorted(missing_gates)}")
        return loaded_with_prefix

    @property
    def lora_is_fused(self) -> bool:
        """True when --lora-path was consumed as a load-time weight fusion."""
        return (
            self._fixed_startup_lora is not None
            or self._fasth3 is not None
            or self._vdn is not None
            or self._regenerate is not None
        )

    def _configure_enrc_partitions(
        self, od_config: OmniDiffusionConfig, quant_config: QuantizationConfig | None
    ) -> None:
        """Only the standard BF16 video DiT always executes inside the SP region."""
        if (
            not current_omni_platform.is_npu()
            or type(self) is not MiniMaxH3Pipeline
            or od_config.dtype != torch.bfloat16
            or quant_config is not None
            or od_config.diffusion_attention_schedule is not None
            or self.lora_is_fused
            or self._fasth3_checkpoint is not None
        ):
            return

        from vllm_omni.diffusion.layers.fused_qk_norm_rope import supports_eagle_head_partitions

        if supports_eagle_head_partitions():
            for block in self.transformer.blocks:
                block.attn.configure_enrc_partitions()

    def _configure_adaln_sidecar(
        self,
        transformer: MiniMaxH3DiTModel,
        key: str,
        variant: str,
        adapter_path: str | Path | None,
        *,
        eligible: bool,
    ) -> None:
        from safetensors import SafetensorError
        from vllm.distributed import get_tensor_model_parallel_world_size

        from .adaln_cache import MiniMaxH3AdalnCache, file_digest

        if getattr(self.od_config, "lora_application", "runtime") == "startup-merge":
            return
        config = self.od_config.cache_config
        path = config.get(key) if isinstance(config, Mapping) else getattr(config, key, None)
        if path is None or not transformer.adaln_cache.max_bytes:
            return
        try:
            if not eligible or get_tensor_model_parallel_world_size() != 1:
                raise ValueError("offline sidecar uses native BF16 TP1 math; use the default runtime cache here")
            sidecar = MiniMaxH3AdalnCache(transformer.arch, path=path, model_variant=variant)
            sidecar.bind_adapter(file_digest(adapter_path) if adapter_path is not None else None)
            # Keep optional CPU-derived data outside the registered model tree.
            object.__setattr__(transformer, "_adaln_sidecar_candidate", sidecar)
        except (OSError, RuntimeError, TypeError, ValueError, SafetensorError) as exc:
            logger.warning("Rejecting optional H3 AdaLN sidecar; runtime caching remains enabled: %s", exc)

    @staticmethod
    def _verify_adaln_weights(
        component: MiniMaxH3DiTModel, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        for name, tensor in weights:
            candidate = getattr(component, "_adaln_sidecar_candidate", None)
            if candidate is not None:
                try:
                    candidate.verify_weight(name, tensor)
                except ValueError as exc:
                    object.__setattr__(component, "_adaln_sidecar_candidate", None)
                    logger.warning("Rejecting optional H3 AdaLN sidecar: %s", exc)
            yield name, tensor

    @staticmethod
    def _finish_adaln_sidecar(component: nn.Module) -> None:
        from vllm.model_executor.layers.utils import default_unquantized_gemm

        candidate = getattr(component, "_adaln_sidecar_candidate", None)
        if candidate is None:
            return
        try:
            modules = {
                f"blocks.{i}.adaln_proj.linear": block.adaln_proj.linear for i, block in enumerate(component.blocks)
            }
            modules["final_layer.adaln_proj.linear"] = component.final_layer.adaln_proj.linear
            for module in (*modules.values(), component.time_embedder.proj_in, component.time_embedder.proj_out):
                if getattr(module.quant_method, "_gemm_impl", None) is not default_unquantized_gemm:
                    raise ValueError("offline sidecar requires the builder's torch linear backend")
            candidate.finish_loading(component.video_patch_proj.weight.device)
            component.adaln_cache.seed(candidate, modules)
        except (RuntimeError, ValueError) as exc:
            logger.warning("Rejecting optional H3 AdaLN sidecar; using runtime projections: %s", exc)
        finally:
            object.__setattr__(component, "_adaln_sidecar_candidate", None)

    def _clear_adaln_caches(self) -> None:
        for name in ("transformer", "transformers_ref"):
            cache = getattr(getattr(self, name, None), "adaln_cache", None)
            if cache is not None:
                cache.clear()

    def _prepare_adaln_adapter(self, sampling: OmniDiffusionSamplingParams) -> None:
        identity = tuple(
            (request.lora_int_id, request.lora_path, scale) for request, scale in self._active_lora_adapters(sampling)
        )
        if identity != getattr(self, "_adaln_adapter_identity", None):
            self._clear_adaln_caches()
            self._adaln_adapter_identity = identity

    def _transformer_for_task(self, task: str) -> MiniMaxH3DiTModel:
        if task == "ref2va" and hasattr(self, "transformers_ref"):
            return self.transformers_ref
        return self.transformer

    def _resolve_sigma_positions(self, task: str, sampling: Any) -> tuple[tuple[float, ...] | None, int]:
        """Pick the rectified-flow positions this request denoises on.

        Returns them explicitly, or ``None`` to leave the uniform ladder to be
        derived from the step count, together with the count the rest of the
        request speaks in.
        """
        if self._pika_spec is not None:
            return self._pika_spec.base_schedule, self._pika_spec.denoise_steps
        if self._fasth3 is not None:
            # A fused student carries its own positions; the checkpoint
            # underneath it is the many-step teacher, whose schedule does not
            # apply. Its five points bound four transformer forwards, and
            # forwards is the unit ``check_request``, the pinned-schedule branch
            # below and Cache-DiT all speak in.
            positions = self._fasth3.base_schedule
            return positions, len(positions) - 1
        sigma_schedule = self._sigma_schedule_for_request(sampling, task)
        if sigma_schedule is None:
            return None, int(sampling.num_inference_steps or MINIMAX_H3_DEFAULT_NUM_INFERENCE_STEPS)
        # The schedule lists sigma boundaries; the denoise loop runs one step
        # per interval, and that count is what requests and Cache-DiT speak in.
        num_steps = sigma_schedule.num_inference_steps
        requested_steps = sampling.num_inference_steps
        if requested_steps is not None and int(requested_steps) != num_steps:
            raise OmniClientError(
                "this MiniMax H3 checkpoint pins a distilled sigma schedule; num_inference_steps "
                f"must be {num_steps} or omitted, got {int(requested_steps)}"
            )
        return sigma_schedule.base_schedule, num_steps

    @property
    def _variant(self) -> H3Variant:
        """The weight set this server loaded; request-scoped adapters refine it per request."""
        if self._fasth3_checkpoint is not None:
            return self._fasth3_checkpoint.variant
        if self._fasth3 is not None:
            return FASTH3_PREVIEW
        return BASE_H3

    def _request_variant(
        self,
        turbo_spec: TurboSpec | None = None,
        native_spec: NativeDistilledLoRASpec | None = None,
    ) -> H3Variant:
        """The server's weights, once they are known to take this request's few-step adapter.

        An adapter changes the sampling contract, which its own spec enforces;
        it adds no conditioning restriction, so the variant itself is unchanged.
        """
        variant = self._variant
        if (turbo_spec is not None or native_spec is not None) and not variant.distilled_adapters:
            raise OmniClientError(f"{variant.name} supports ordinary LoRA adapters, not Turbo or distilled adapters")
        return variant

    def _bind_adapter_heads(self, turbo_spec: TurboSpec | None) -> None:
        """Project this request with its PDD adapter's per-step heads, or with the checkpoint's own."""
        final_layer = getattr(getattr(self, "transformer", None), "final_layer", None)
        if final_layer is None or final_layer.pdd_steps is not None:
            return
        final_layer.set_fused_pdd_heads(getattr(turbo_spec, "pdd_heads", None) or None)

    def _control_task(self) -> str:
        """The task control requests use: Ref2VA on a Ref2VA DiT, T2VA on an FL2VA one."""
        return control_task(self.partition) or "t2va"

    def _base_schedule_for_task(self, task: str) -> DMD2SigmaSchedule | None:
        """Return the distilled schedule of the partition that serves ``task``."""
        partition = "ref2va" if task == "ref2va" else "fl2va"
        if partition in self._base_schedule_by_partition:
            return self._base_schedule_by_partition[partition]
        if not hasattr(self, "transformers_ref"):
            return self._base_schedule_by_partition.get(getattr(self, "partition", "fl2va"))
        return None

    def _stochastic_sampling_for_task(self, task: str) -> bool:
        """Return True when the partition serving ``task`` requires stochastic re-noising."""
        partition = "ref2va" if task == "ref2va" else "fl2va"
        if partition in self._stochastic_sampling_by_partition:
            return self._stochastic_sampling_by_partition[partition]
        if not hasattr(self, "transformers_ref"):
            return bool(self._stochastic_sampling_by_partition.get(getattr(self, "partition", "fl2va"), False))
        return False

    def _resolve_task(
        self,
        requested: str | None,
        multi_modal_data: dict[str, Any] | None = None,
        *,
        audio_mode: str = "native",
        turbo_spec: TurboSpec | None = None,
        native_spec: NativeDistilledLoRASpec | None = None,
    ) -> str:
        multi_modal_data = multi_modal_data or {}
        if requested is None:
            # A Ref2VA-only startup has no FL2VA transformer; preserve its
            # historical implicit default even for image-only references.
            if self.partition == "ref2va":
                requested = "ref2va"
            elif multi_modal_data.get("video") is not None or (
                multi_modal_data.get("audio") is not None and audio_mode != "lock_source"
            ):
                requested = "ref2va"
            elif multi_modal_data.get("image") is not None:
                requested = "fl2va"
            else:
                requested = "t2va"
        task = str(requested).lower()
        if task not in self.supported_tasks:
            raise OmniClientError(
                f"checkpoint partition {self.partition!r} supports {sorted(self.supported_tasks)}, got task={task!r}"
            )
        if turbo_spec is not None and task not in turbo_spec.supported_tasks:
            raise OmniClientError(
                f"{turbo_spec.filename} is a {turbo_spec.task_family} Turbo artifact and serves "
                f"{sorted(turbo_spec.supported_tasks)}, got task={task!r}"
            )
        if native_spec is not None and task != native_spec.task:
            raise OmniClientError(
                "MiniMax-H3 native LoRA task mismatch: "
                f"active adapter requires task={native_spec.task!r}, got task={task!r}"
            )
        if self._fasth3 is not None:
            self._fasth3.check_task(task)
        return task

    def _build_text_encoder_group(self, text_encoder_tp_size: int) -> Any:
        """Create the encoder tensor-parallel process group.

        The encoder group covers the first ``text_encoder_tp_size`` DiT ranks
        (the DiT group is always global ranks ``[0, dit_world)``).  Every rank
        participates in ``new_group`` so the collective completes; ranks
        outside the group never run encoder collectives.  For a single-rank
        encoder we return a lightweight placeholder so non-encoder ranks do
        not need to join a ``GroupCoordinator`` that would assert on ranks
        outside the group.
        """
        if text_encoder_tp_size == 1:
            return _SingleRankEncoderGroup(rank=self._dit_rank)
        ranks = list(range(text_encoder_tp_size))
        if self._dit_rank >= text_encoder_tp_size:
            torch.distributed.new_group(ranks, backend=current_omni_platform.dist_backend)
            torch.distributed.new_group(ranks, backend="gloo")
            return _SingleRankEncoderGroup(rank=self._dit_rank)
        return init_world_group(
            ranks=ranks,
            local_rank=envs.LOCAL_RANK,
            backend=current_omni_platform.dist_backend,
        )

    def _encoder_group_broadcast_tensor(
        self,
        tensor: torch.Tensor | None,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Broadcast a tensor from encoder rank 0 over the encoder TP group."""
        group = self.text_encoder_group
        if group.world_size == 1:
            if tensor is None:
                raise ValueError("source tensor is required for single-rank execution")
            return tensor.to(device=device, dtype=dtype)

        shape = torch.zeros(8, dtype=torch.long, device=device)
        if group.rank_in_group == 0:
            if tensor is None:
                raise ValueError("encoder rank 0 must provide a tensor to broadcast")
            shape[0] = tensor.ndim
            shape[1 : tensor.ndim + 1] = torch.tensor(tensor.shape, device=device)
        torch.distributed.broadcast(shape, src=group.ranks[0], group=group.device_group)
        ndim = int(shape[0].item())
        tensor_shape = tuple(int(value) for value in shape[1 : ndim + 1].tolist())
        if group.rank_in_group == 0:
            output = tensor.to(device=device, dtype=dtype).contiguous()
        else:
            output = torch.empty(tensor_shape, device=device, dtype=dtype)
        torch.distributed.broadcast(output, src=group.ranks[0], group=group.device_group)
        return output

    def _distribute_encode_inputs(
        self,
        ids: torch.Tensor | None,
        vision_kwargs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Fan out encode inputs from encoder rank 0 to the encoder TP ranks.

        Mutates ``vision_kwargs`` in place so every encoder rank ends up with
        the same vision tensors, and returns the broadcast ``input_ids``.
        """
        keys = ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw")
        key_dtypes = {
            "pixel_values": torch.bfloat16,
            "pixel_values_videos": torch.bfloat16,
            "image_grid_thw": torch.long,
            "video_grid_thw": torch.long,
        }
        group = self.text_encoder_group
        device = self.device
        if group.world_size == 1:
            if ids is None:
                raise ValueError("encoder rank 0 must produce input ids")
            return ids.to(device=device, dtype=torch.long)

        mask = torch.zeros(len(keys), dtype=torch.long, device=device)
        if group.rank_in_group == 0:
            for index, key in enumerate(keys):
                mask[index] = 1 if key in vision_kwargs else 0
        torch.distributed.broadcast(mask, src=group.ranks[0], group=group.device_group)

        if group.rank_in_group == 0:
            ids = self._encoder_group_broadcast_tensor(ids, dtype=torch.long, device=device)
        else:
            ids = self._encoder_group_broadcast_tensor(None, dtype=torch.long, device=device)
        for index, key in enumerate(keys):
            if mask[index].item() == 0:
                continue
            source = vision_kwargs.get(key) if group.rank_in_group == 0 else None
            vision_kwargs[key] = self._encoder_group_broadcast_tensor(
                source,
                dtype=key_dtypes[key],
                device=device,
            )
        return ids

    def _encode_text_hidden(
        self,
        input_ids: torch.Tensor,
        vision_kwargs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        encode_kwargs = dict(vision_kwargs)
        if self.device.type == "npu":
            encode_kwargs["return_on_device"] = True
        sequential = bool(getattr(self, "_model_cpu_offload_modules", None))
        if sequential and not self._encoder_weight_transfer:
            return self.text_encoder(input_ids, **encode_kwargs)
        if sequential or self._uses_manual_component_offload(self.text_encoder):
            if not sequential and self._encoder_weight_transfer and self._dlo_component_cache is None:
                self._dlo_component_cache = BoundedAllocatorCache(self.device)
                self.text_encoder.set_omni_component_cache(self._dlo_component_cache)
            with self._component_on_device(self.text_encoder):
                return self.text_encoder.encode_ids(input_ids, **encode_kwargs)

        # Keep Qwen resident when it is not selected for layerwise offload.
        self.text_encoder.load_to_device()
        return self.text_encoder.encode_ids(input_ids, **encode_kwargs)

    def _uses_manual_component_offload(self, component: nn.Module) -> bool:
        od_config = getattr(self, "od_config", None)
        if od_config is None:
            return False
        if getattr(self, "_file_backed_vae_factories", None) is not None and isinstance(
            component, (MiniMaxH3VideoVAE, MiniMaxH3AudioVAE, _VideoVAEPartProxy)
        ):
            return True
        if od_config.diffusion_offload_config is None:
            # The compatibility topology stages every component it can.
            return offload_streams_blocks(od_config)
        return component is getattr(self, "text_encoder", None) and should_offload_component(
            od_config, TEXT_ENCODER_COMPONENT
        )

    def _text_encoder_uses_distributed_layerwise_offload(self) -> bool:
        text_encoder = getattr(self, "text_encoder", None)
        if text_encoder is None or not self._uses_manual_component_offload(text_encoder):
            return False
        return resolve_offload_strategy(self.od_config) is OffloadStrategy.DISTRIBUTED_LAYER_WISE

    def enable_omni_model_cpu_offload(
        self,
        *,
        device: torch.device,
        pin_memory: bool,
        use_hsdp: bool,
        offload_components: frozenset[str] | None = None,
    ) -> None:
        if getattr(self, "_model_cpu_offload_modules", None):
            return

        components = ModuleDiscovery.discover(self)
        dits = components.dits
        # This optional stage owns its own weight placement. Register it only
        # with model-level sequential offload; generic VAE discovery would
        # otherwise move it onto the GPU during unrelated layerwise setup.
        upscaler = getattr(self, "latent_upscaler", None)
        stages = [*components.encoders, *components.vaes]
        if upscaler is not None:
            stages.append(upscaler)
        modules = [*dits, *stages]
        # The upscaler normally parks its own weights on the host. Keep it as
        # an execution stage so activating it evicts the DiT, but do not scan
        # its parameters on every DiT step unless residency was requested.
        selected_stages = [stage for stage in stages if stage is not upscaler or upscaler.resident]
        selection_options: dict[str, Any] = {}
        if offload_components is not None:
            if DIT_COMPONENT in offload_components and not dits:
                raise ValueError("MiniMax-H3 has no loaded DiT for selected module offload")
            if TEXT_ENCODER_COMPONENT in offload_components and not components.encoders:
                raise ValueError("MiniMax-H3 has no loaded text encoder for selected module offload")
            selected_explicit_stages = [*components.encoders] if TEXT_ENCODER_COMPONENT in offload_components else []
            if upscaler is not None and upscaler.resident:
                selected_explicit_stages.append(upscaler)
            selection_options = {
                "offload_dit_modules": dits if DIT_COMPONENT in offload_components else (),
                "offload_encoder_modules": selected_explicit_stages,
            }
        elif upscaler is not None:
            selection_options["offload_encoder_modules"] = selected_stages
        if self._encoder_weight_transfer:
            selection_options["encoder_stager_factories"] = {
                self.text_encoder: partial(self.text_encoder.prepare_weight_offload, pin_memory=pin_memory)
            }
        apply_sequential_offload(
            dit_modules=dits,
            encoder_modules=stages,
            device=device,
            pin_memory=pin_memory,
            use_hsdp=use_hsdp,
            offload_initial_dits=offload_components is None or DIT_COMPONENT in offload_components,
            **selection_options,
        )

        self._model_cpu_offload_modules = modules
        logger.info(
            "MiniMax-H3 model-level CPU offload enabled for selected components: %s",
            sorted(offload_components) if offload_components is not None else "legacy full topology",
        )

    def disable_omni_model_cpu_offload(self) -> None:
        modules = getattr(self, "_model_cpu_offload_modules", None)
        if not modules:
            return
        remove_sequential_offload(modules)
        self._model_cpu_offload_modules = []

    @contextmanager
    def _component_on_device(self, component: nn.Module):
        if getattr(self, "_model_cpu_offload_modules", None):
            # Sequential offload hooks whole modules (enable_omni_model_cpu_offload
            # registers them on the discovered components, e.g. the real
            # video_vae). Split-residency proxies carry no hook, so unwrap to the
            # hooked module before entering the context — whole-module movement
            # has no half-residency benefit anyway. The check is a type check, not
            # getattr: Mock components auto-create any attribute, which would
            # unwrap them to a child mock and break scope tracking.
            if isinstance(component, _VideoVAEPartProxy):
                component = component.sequential_offload_target
            with sequential_offload_component(component):
                yield
            return
        staged = self._uses_manual_component_offload(component)
        try:
            if staged:
                component.load_to_device()
            yield
        except BaseException:
            if staged:
                try:
                    component.offload_to_cpu()
                except BaseException:
                    logger.exception("Failed to release %s after component failure", component.__class__.__name__)
                cache = getattr(self, "_dlo_component_cache", None)
                if cache is not None:
                    try:
                        cache.release_if_needed(force=True)
                    except BaseException:
                        logger.exception("Failed to release retained allocator cache after component failure")
            raise
        else:
            if staged:
                try:
                    component.offload_to_cpu()
                except BaseException:
                    cache = getattr(self, "_dlo_component_cache", None)
                    if cache is not None:
                        try:
                            cache.release_if_needed(force=True)
                        except BaseException:
                            logger.exception("Failed to release retained allocator cache after offload failure")
                    raise

    def _encoder_component_on_device(self, component: nn.Module):
        if isinstance(component, MiniMaxH3VideoVAE):
            component = component.encoder_component
        return self._component_on_device(component)

    @staticmethod
    def _is_output_owner_rank() -> bool:
        """Whether this rank's output is returned by the diffusion executor."""
        return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0

    def _encode_visual_conditions(
        self,
        images: list[Image.Image],
        prepared_videos: list[dict[str, Any]] | None,
        *,
        video_count: int,
    ) -> tuple[torch.Tensor | None, list[tuple[int, int, int]]]:
        rows: list[torch.Tensor] = []
        shapes: list[tuple[int, int, int]] = []
        _, rank, _ = _dit_rank_world()
        # encode_image retains parallel tiling when there are enough tiles.
        # Every VAE rank must finish its codec collectives before the latent
        # broadcast, including when refinement enlarges the keyframe images.
        encode_images = bool(images) and (rank == 0 or self.video_vae.is_distributed_enabled())
        # Keep image and video references in one residency window when both
        # appear in a request; otherwise the video branch would reload the VAE.
        # Encoding touches only the CNN encoder half, so the 9GB ViT decoder
        # stays off the device for the whole window.
        needs_video_vae = video_count > 0 or encode_images
        video_vae_context = (
            self._component_on_device(self.video_vae.encoder_component) if needs_video_vae else nullcontext()
        )
        with video_vae_context:
            if images:
                image_rows = None
                if encode_images:
                    image_rows = torch.cat([self.video_vae.encode_image(image) for image in images])
                rows.append(
                    _broadcast_tensor(
                        image_rows if rank == 0 else None,
                        dtype=torch.float32,
                        device=self.device,
                    )
                )
                shapes.extend((1, image.height // 16, image.width // 16) for image in images)
            if video_count:
                video_rows, video_shapes = self._encode_video_conditions_resident(
                    prepared_videos,
                    count=video_count,
                )
                rows.append(video_rows)
                shapes.extend(video_shapes)
        # The latents are extracted; the encode's input/staging pages are idle
        # and must not stay mapped through the denoise and decode peaks.
        if needs_video_vae:
            self._release_stage_cache()
        return (torch.cat(rows) if rows else None), shapes

    def _offload_model_cpu_stage_output(self, tensor: torch.Tensor) -> torch.Tensor:
        """Release a decoded output's storage before a later seed reloads the DiT.

        Model-level CPU offload makes the VAE hook evict the DiT before decode.
        For a multi-output request, however, the next seed reloads the DiT while
        the preceding decoded output would otherwise still occupy the device.
        The reply rank performs the D2H copy early; ranks whose outputs are not
        consumed retain only a metadata placeholder for the final concatenation.

        Call this on the tensor that is actually returned to the engine. Audio is
        released inside ``decode``; video is released by the callers of ``decode``
        only after ``_prepare_minimax_h3_video_output`` has quantized it, so the
        early D2H copy carries ``uint8`` frames rather than the decoded floats.
        """
        if not getattr(self, "_model_cpu_offload_modules", None):
            return tensor
        if self._is_output_owner_rank():
            return tensor.cpu()
        return torch.empty(tensor.shape, dtype=tensor.dtype, device="meta")

    def _initial_noise(
        self,
        *,
        seed: int,
        latent_t: int,
        latent_h: int,
        latent_w: int,
        audio_t: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        video_generator = torch.Generator(device="cpu").manual_seed(seed)
        video = torch.randn(
            1,
            24,
            latent_t,
            latent_h,
            latent_w,
            generator=video_generator,
            dtype=torch.float32,
        )
        video_rows = minimax_h3_patchify_video_latent(
            video,
            patch_size=(1, 2, 2),
        )
        audio_generator = torch.Generator(device="cpu").manual_seed(seed)
        audio_rows = torch.randn(
            audio_t * 2,
            32,
            generator=audio_generator,
            dtype=torch.float32,
        )
        return video_rows, audio_rows

    @staticmethod
    def _renoise_rows(
        init_latents: tuple[torch.Tensor, torch.Tensor],
        *,
        noise_video: torch.Tensor,
        noise_audio: torch.Tensor,
        sigma_video: float,
        sigma_audio: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Put finished latents back on the flow at the given sigmas.

        The rectified-flow forward process is ``x_s = (1 - s) * x0 + s * noise``
        -- the interpolation :func:`minimax_h3_euler_eta0_step` walks back down
        -- so this lands the latents exactly where a full pass would have been
        at that sigma, which is what makes resuming mid-schedule in-distribution.
        """
        video_latent, audio_latent = init_latents
        video_prior = minimax_h3_patchify_video_latent(
            video_latent.detach().to(device=noise_video.device, dtype=torch.float32),
            patch_size=(1, 2, 2),
        )
        audio_prior = minimax_h3_pack_audio_latent(
            audio_latent.detach().to(device=noise_audio.device, dtype=torch.float32)
        )
        if video_prior.shape != noise_video.shape:
            raise ValueError(
                f"refine video rows {tuple(video_prior.shape)} do not match the "
                f"target layout {tuple(noise_video.shape)}"
            )
        if audio_prior.shape != noise_audio.shape:
            raise ValueError(
                f"refine audio rows {tuple(audio_prior.shape)} do not match the "
                f"target layout {tuple(noise_audio.shape)}"
            )
        return (
            (1.0 - sigma_video) * video_prior + sigma_video * noise_video,
            (1.0 - sigma_audio) * audio_prior + sigma_audio * noise_audio,
        )

    @contextmanager
    def _resident_dit_layers_on_device(self, *, enabled: bool = True):
        offloader = getattr(self, "_file_backed_dit", None)
        if offloader is not None and enabled:
            try:
                offloader.activate()
                yield offloader
            finally:
                offloader.deactivate()
            return
        controller = getattr(self, "_dlo_residency_controller", None)
        if controller is not None and enabled:
            controller.load_resident_layers()
        try:
            yield
        finally:
            if controller is not None and enabled:
                controller.offload_resident_layers()

    def _load_refinement_adapter(self, od_config):
        return resolve_regenerate_adapter(od_config, self.transformer)

    def _refinement_noise(self, **kwargs):
        return None

    def _build_denoise_inputs(
        self,
        *,
        task: str,
        text_embeddings: torch.Tensor,
        text_tags: torch.Tensor,
        seed: int,
        latent_t: int,
        latent_h: int,
        latent_w: int,
        audio_t: int,
        num_frames: int,
        num_steps: int,
        video_shift: float,
        audio_shift: float,
        base_schedule: Sequence[float] | None,
        visual_condition: torch.Tensor | None,
        visual_condition_shape: tuple[int, int, int] | None,
        audio_condition: torch.Tensor | None,
        ref_audio_t: int | None,
        ref_blocks: list[dict[str, Any]] | None = None,
        visual_condition_shapes: list[tuple[int, int, int]] | None = None,
        audio_condition_lengths: list[int] | None = None,
        keyframe_frame_indices: list[int] | None = None,
        control_rows: torch.Tensor | None = None,
        control_context_scale: float = 1.0,
        guide_blocks: list[dict[str, Any]] | None = None,
        pad_seq_len: int | None = None,
        locked_audio_rows: torch.Tensor | None = None,
        temporal_offset: float = 0.0,
        media_time_origin: int | None = None,
        video_edit_clean_rows: torch.Tensor | None = None,
        video_edit_mask_rows: torch.Tensor | None = None,
        video_edit_restore_mask_rows: torch.Tensor | None = None,
        audio_edit_clean_rows: torch.Tensor | None = None,
        audio_edit_mask_rows: torch.Tensor | None = None,
        audio_edit_restore_mask_rows: torch.Tensor | None = None,
        keep_steps: int | None = None,
        base_text_embeddings: torch.Tensor | None = None,
        base_text_tags: torch.Tensor | None = None,
        sampler: str = "euler",
        init_latents: tuple[torch.Tensor, torch.Tensor] | None = None,
        refine: MiniMaxH3LatentRefineSpec | None = None,
        precomputed_initial_noise: tuple[torch.Tensor, torch.Tensor] | None = None,
        precomputed_visual_condition_noise: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Build the packed layout, initial rows, anchors, and sigma schedules.

        Shared by request-mode :meth:`diffuse` and step-mode
        :meth:`prepare_encode` so both paths start from identical state.

        ``init_latents`` and ``refine`` turn the pass into a second, partial
        one: the rows start from those latents re-noised to the schedule
        position ``refine`` selects, and the returned schedules begin there.

        On a Pika H3 Flex server the release sigmas, the re-noise sampler and a
        request :class:`PikaNoise` replace ``sampler``, ``num_steps``, the shifts,
        ``base_schedule``, the refinement noise and the precomputed noise; the noise
        source draws the initial rows and the visual condition augmentation and is
        returned as ``noise_source`` (``None`` elsewhere). Building it is collective
        over the DiT ranks: a rank that fails raises on every rank, and noise that
        differs across ranks raises ``RuntimeError``. There the latent edits that
        ``continuation_pin`` and ``continue_into`` build are returned as ``pins``
        (see :func:`_edit_pin`, which raises ``RuntimeError`` for any other edit)
        instead of ``video_edit`` and ``audio_edit``; ``pins`` is ``None`` otherwise.
        """
        pika = self._pika_spec
        use_stochastic_renoise = pika is not None or self._stochastic_sampling_for_task(task)
        noise_source: PikaNoise | None = None
        refinement_anchor = None
        refinement_noise = None
        if use_stochastic_renoise:
            sampler = RENOISE_SAMPLER
            if pika is not None:
                video_sigmas = pika.video_sigmas
                audio_sigmas = pika.audio_sigmas
                source_label = pika.name
            else:
                video_sigmas = minimax_h3_time_shift_sigmas(
                    num_steps=num_steps,
                    shift_scale=video_shift,
                    base_schedule=base_schedule,
                )
                audio_sigmas = minimax_h3_time_shift_sigmas(
                    num_steps=num_steps,
                    shift_scale=audio_shift,
                    base_schedule=base_schedule,
                )
                source_label = "MiniMax H3 stochastic re-noise"
            fingerprint: torch.Tensor | None = None
            noise_error: Exception | None = None
            try:
                noise_source = PikaNoise(
                    seed=seed,
                    device=self.device,
                    latent_t=latent_t,
                    latent_h=latent_h,
                    latent_w=latent_w,
                    audio_t=audio_t,
                )
                initial_video, initial_audio = noise_source.initial_rows()
                fingerprint = _replication_fingerprint(initial_video, initial_audio)
            except Exception as exc:
                noise_error = exc
            _publish_any_rank_exception(noise_error)
            _check_replicated_across_dit_ranks(fingerprint, what=f"{source_label} initial noise")
            logger.debug(
                "%s request: seed=%d noise=%s (initial %d, re-noise %d, augmentation %d), video rows %s, audio rows %s",
                source_label,
                seed,
                PIKA_NOISE_VERSION,
                noise_source.seed,
                noise_source.seed + PIKA_RENOISE_SEED_OFFSET,
                noise_source.seed + PIKA_AUGMENTATION_SEED_OFFSET,
                tuple(initial_video.shape),
                tuple(initial_audio.shape),
            )
        else:
            sampler = resolve_sampler_name(sampler)
            self._validate_sampler_cache(sampler)
            if sampler != "euler" and base_schedule is not None:
                raise ValueError(
                    f"MiniMax H3 {sampler} sampling with a fixed distilled sigma schedule has not been validated; "
                    "use sampler='euler' for this schedule."
                )
            video_sigmas = minimax_h3_time_shift_sigmas(
                num_steps=num_steps,
                shift_scale=video_shift,
                base_schedule=base_schedule,
            )
            audio_sigmas = minimax_h3_time_shift_sigmas(
                num_steps=num_steps,
                shift_scale=audio_shift,
                base_schedule=base_schedule,
            )
            refinement_noise = self._refinement_noise(
                visual_condition=visual_condition,
                init_latents=init_latents,
                locked_audio_rows=locked_audio_rows,
                num_steps=num_steps,
                rows=latent_t * (latent_h // 2) * (latent_w // 2),
                audio_t=audio_t,
                seed=seed,
            )
        if noise_source is None:
            if refinement_noise is not None:
                refinement_anchor, initial_video, initial_audio, video_sigmas = refinement_noise
            elif precomputed_initial_noise is None:
                initial_video, initial_audio = self._initial_noise(
                    seed=seed,
                    latent_t=latent_t,
                    latent_h=latent_h,
                    latent_w=latent_w,
                    audio_t=audio_t,
                )
            else:
                initial_video, initial_audio = precomputed_initial_noise
        if init_latents is not None:
            if refine is None:
                raise ValueError("init_latents needs a refine spec to place them on the schedule")
            # Video and audio are shifted apart (12.0 against 3.0 by default),
            # so the two schedules hold different sigmas at the same position.
            # The loop steps them by index, so the pass has to resume at one
            # index and re-noise each modality to its own sigma there.
            start = refine.start_index(len(video_sigmas))
            video_sigmas = video_sigmas[start:]
            audio_sigmas = audio_sigmas[start:]
            initial_video, initial_audio = self._renoise_rows(
                init_latents,
                noise_video=initial_video,
                noise_audio=initial_audio,
                sigma_video=video_sigmas[0],
                sigma_audio=audio_sigmas[0],
            )
        if task == "ref2va" or guide_blocks:
            # Timeline guides use the block layout for every task: guides pack
            # first, then any references, and only the guides carry frame_index.
            if ref_blocks is None and not guide_blocks:
                if visual_condition_shape is None or ref_audio_t is None:
                    raise ValueError("ref2va condition metadata is missing")
                _, ref_h, ref_w = visual_condition_shape
                ref_blocks = [
                    {"kind": "image", "latent_h": ref_h, "latent_w": ref_w},
                    {"kind": "audio", "ref_audio_t": ref_audio_t},
                ]
            packed = minimax_h3_packed_sequence_ref2va_blocks(
                text_len=int(text_embeddings.shape[0]),
                latent_t=latent_t,
                latent_h=latent_h,
                latent_w=latent_w,
                audio_t=audio_t,
                ref_blocks=ref_blocks or [],
                guide_blocks=guide_blocks,
                seq_len=pad_seq_len,
                temporal_offset=temporal_offset,
                media_time_origin=media_time_origin,
            )
        else:
            packed = minimax_h3_packed_sequence(
                text_len=int(text_embeddings.shape[0]),
                latent_t=latent_t,
                latent_h=latent_h,
                latent_w=latent_w,
                audio_t=audio_t,
                include_keyframe_cond=task == "fl2va",
                keyframe_frame_indices=keyframe_frame_indices if task == "fl2va" else None,
                frame_count=num_frames if task == "fl2va" else None,
                seq_len=pad_seq_len,
            )
        # Report the effective shape at info level exactly when a request pins
        # it, so a deployment can confirm the pin landed without raising the
        # log level for every request.
        log = logger.info if pad_seq_len is not None else logger.debug
        log(
            "MiniMax H3 packed sequence: task=%s pad_seq_len=%s used=%d seq_len=%d",
            task,
            pad_seq_len,
            int(packed["cu_seqlens"][1]),
            int(packed["seq_len"]),
        )

        tags = packed["token_tags"].clone()
        tags[packed["text_pos"]] = text_tags.cpu()
        branch = MiniMaxH3DenoiseBranch(
            packed=packed,
            text_embeddings=text_embeddings,
            token_tags=tags,
            device=self.device,
        )

        if control_rows is not None:
            branch.static_kwargs.update(
                control_rows=control_rows,
                control_context_scale=control_context_scale,
            )

        visual_anchor = visual_condition
        if visual_anchor is not None and refinement_anchor is None:
            condition_shapes = visual_condition_shapes
            if condition_shapes is None and visual_condition_shape is not None:
                condition_shapes = [visual_condition_shape]
            if not condition_shapes:
                raise ValueError("visual condition shape is missing")
            if noise_source is not None:
                cond_dtype = pika.conditioning_dtype if pika is not None else torch.float32
                visual_anchor = noise_source.visual_anchor(visual_anchor, condition_shapes, dtype=cond_dtype)
            else:
                visual_anchor = minimax_h3_imgvid_cond_noise_aug_rows(
                    visual_anchor,
                    condition_shapes=condition_shapes,
                    target_latent_t=latent_t,
                    imgvid_cond_num_frames=len(condition_shapes),
                    seed=seed,
                    noise_aug=MINIMAX_H3_IMGVID_COND_TIMESTEP,
                    precomputed_noise_rows=precomputed_visual_condition_noise,
                    guided=bool(guide_blocks),
                )
        if refinement_anchor is not None:
            visual_anchor = refinement_anchor
        if visual_anchor is not None:
            full_video = torch.zeros(
                branch.img_pos.shape[0],
                96,
                dtype=torch.float32,
                device=initial_video.device,
            )
            full_video[branch.update_mask] = initial_video
            initial_video = full_video

        base_branch = None
        base_cond_rows = None
        if keep_steps is not None:
            if task != "ref2va":
                raise ValueError("keep_steps requires task ref2va")
            if guide_blocks:
                raise ValueError("keep_steps does not support timeline guides")
            if control_rows is not None:
                # Control rows ride the branch's static kwargs and are indexed
                # against the full layout; the switch path is unvalidated.
                raise ValueError("keep_steps does not support control conditioning")
            if base_text_embeddings is None or base_text_tags is None:
                raise ValueError("keep_steps requires base text conditioning (image-only presentation)")
            kinds = [str(block.get("kind")) for block in (ref_blocks or [])]
            n_images = kinds.count("image")
            if (
                sorted(kinds) != ["image"] * n_images + ["video"]
                or not visual_condition_shapes
                or len(visual_condition_shapes) != len(kinds)
            ):
                raise ValueError("keep_steps expects image reference(s) plus exactly one silent video reference")
            video_index = kinds.index("video")
            shapes = [tuple(int(v) for v in shape) for shape in visual_condition_shapes]
            condition_rows = [shape[0] * (shape[1] // 2) * (shape[2] // 2) for shape in shapes]
            image_shapes = [shape for kind, shape in zip(kinds, shapes) if kind == "image"]
            video_start = sum(condition_rows[:video_index])
            video_stop = video_start + condition_rows[video_index]
            shape_image_rows = sum(condition_rows) - condition_rows[video_index]
            if visual_anchor is None or int(visual_anchor.shape[0]) <= shape_image_rows:
                raise ValueError("keep_steps found no video reference rows to drop")
            base_ref_blocks = [
                {"kind": "image", "latent_h": int(shape[1]), "latent_w": int(shape[2])} for shape in image_shapes
            ]
            base_packed = minimax_h3_packed_sequence_ref2va_blocks(
                text_len=int(base_text_embeddings.shape[0]),
                latent_t=latent_t,
                latent_h=latent_h,
                latent_w=latent_w,
                audio_t=audio_t,
                ref_blocks=base_ref_blocks,
                seq_len=None,
                temporal_offset=temporal_offset,
                media_time_origin=media_time_origin,
            )
            base_tags = base_packed["token_tags"].clone()
            base_tags[base_packed["text_pos"]] = base_text_tags.cpu()
            base_branch = MiniMaxH3DenoiseBranch(
                packed=base_packed,
                text_embeddings=base_text_embeddings,
                token_tags=base_tags,
                device=self.device,
            )
            if int(base_branch.update_mask.sum()) != int(branch.update_mask.sum()):
                raise ValueError("base branch target row count differs from the full branch")
            if int(base_branch.audio_pos.shape[0]) != int(branch.audio_pos.shape[0]):
                raise ValueError("keep_steps branches must share the same audio row layout")
            base_image_rows = int((~base_branch.update_mask).sum())
            if base_image_rows != shape_image_rows:
                raise ValueError("keep_steps image row count disagrees with the packed layout; the packer changed")
            base_cond_rows = torch.cat((visual_anchor[:video_start], visual_anchor[video_stop:])).to(
                device=self.device, dtype=torch.float32
            )

        if locked_audio_rows is not None:
            expected = (2 * audio_t, 32)
            if tuple(locked_audio_rows.shape) != expected:
                raise OmniClientError(f"MiniMax H3 driving audio rows must have shape {expected}")
            branch.locked_audio_rows = locked_audio_rows.to(device=self.device, dtype=torch.float32)
            initial_audio = branch.locked_audio_rows.cpu().clone()

        audio_anchor = audio_condition
        if audio_anchor is not None:
            condition_audio_t = audio_condition_lengths
            if condition_audio_t is None and ref_audio_t is not None:
                condition_audio_t = [ref_audio_t]
            if not condition_audio_t:
                raise ValueError("reference audio length is missing")
            audio_anchor = minimax_h3_audio_cond_noise_aug_rows(
                audio_anchor,
                condition_audio_t=condition_audio_t,
                seed=seed,
                noise_aug=MINIMAX_H3_AUDIO_REF_COND_TIMESTEP,
                guided=bool(guide_blocks),
            )
            full_audio = torch.zeros(
                branch.audio_pos.shape[0],
                32,
                dtype=torch.float32,
                device=initial_audio.device,
            )
            full_audio[branch.audio_update_mask] = initial_audio
            initial_audio = full_audio

        video_edit = None
        video_edit_values = (video_edit_clean_rows, video_edit_mask_rows, video_edit_restore_mask_rows)
        if any(value is None for value in video_edit_values) and any(value is not None for value in video_edit_values):
            raise ValueError("video edit clean, model-mask, and restore-mask rows must be provided together")
        if (
            video_edit_clean_rows is not None
            and video_edit_mask_rows is not None
            and video_edit_restore_mask_rows is not None
        ):
            target_noise = initial_video[branch.update_mask].to(device=self.device, dtype=torch.float32)
            clean = video_edit_clean_rows.to(device=self.device, dtype=torch.float32)
            video_edit = MiniMaxH3LatentEdit.from_rows(
                clean,
                MINIMAX_H3_IMGVID_COND_TIMESTEP * clean + (1.0 - MINIMAX_H3_IMGVID_COND_TIMESTEP) * target_noise,
                video_edit_mask_rows,
                video_edit_restore_mask_rows,
            )

        audio_edit = None
        audio_edit_values = (audio_edit_clean_rows, audio_edit_mask_rows, audio_edit_restore_mask_rows)
        if any(value is None for value in audio_edit_values) and any(value is not None for value in audio_edit_values):
            raise ValueError("audio edit clean, model-mask, and restore-mask rows must be provided together")
        if (
            audio_edit_clean_rows is not None
            and audio_edit_mask_rows is not None
            and audio_edit_restore_mask_rows is not None
        ):
            clean = audio_edit_clean_rows.to(device=self.device, dtype=torch.float32)
            audio_edit = MiniMaxH3LatentEdit.from_rows(
                clean,
                clean,
                audio_edit_mask_rows,
                audio_edit_restore_mask_rows,
            )

        pins = None
        if noise_source is not None and (video_edit is not None or audio_edit is not None):
            pins = (_edit_pin(video_edit), _edit_pin(audio_edit))
            video_edit = audio_edit = None
        if self._variant.pdd:
            from .pdd import pdd_sigmas

            video_sigmas, audio_sigmas = pdd_sigmas(video_shift), pdd_sigmas(audio_shift)
            # Only target rows are sampled from sigma_0 * N(0, I).
            initial_video[branch.update_mask] *= video_sigmas[0]
            initial_audio[branch.audio_update_mask] *= audio_sigmas[0]
        return {
            "branch": branch,
            "noise_source": noise_source,
            "pins": pins,
            # The request-mode loop moves these onto the device itself; step mode
            # keeps them resident across steps, so normalize once for both.
            "video_rows": initial_video.to(device=self.device, dtype=torch.float32),
            "audio_rows": initial_audio.to(device=self.device, dtype=torch.float32),
            "cond_anchor": (
                None if visual_anchor is None else visual_anchor.to(device=self.device, dtype=torch.float32)
            ),
            "audio_anchor": (
                None if audio_anchor is None else audio_anchor.to(device=self.device, dtype=torch.float32)
            ),
            "sampler": sampler,
            "sigmas_video": video_sigmas,
            "sigmas_audio": audio_sigmas,
            "video_edit": video_edit,
            "audio_edit": audio_edit,
            "base_branch": base_branch,
            "base_cond_rows": base_cond_rows,
            "keep_steps": keep_steps,
        }

    def _unpack_denoised_rows(
        self,
        branch: MiniMaxH3DenoiseBranch,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        *,
        latent_t: int,
        latent_h: int,
        latent_w: int,
        audio_t: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select the target rows and unpack them back into VAE latents."""
        target_video = video_rows[branch.update_mask_dev]
        video_latent = minimax_h3_unpatchify_video_tokens(
            target_video,
            latent_shape=(
                latent_t,
                latent_h // 2,
                latent_w // 2,
                24,
            ),
            patch_size=(1, 2, 2),
        )
        target_audio = audio_rows[branch.audio_update_mask_dev]
        audio_latent = minimax_h3_unpack_audio_tokens(
            target_audio,
            audio_t=audio_t * 2,
            audio_channel=2,
        )
        return video_latent, audio_latent

    def diffuse(
        self,
        *,
        task: str,
        text_embeddings: torch.Tensor,
        text_tags: torch.Tensor,
        seed: int,
        latent_t: int,
        latent_h: int,
        latent_w: int,
        audio_t: int,
        num_frames: int,
        num_steps: int,
        video_shift: float,
        audio_shift: float,
        base_schedule: Sequence[float] | None,
        visual_condition: torch.Tensor | None,
        visual_condition_shape: tuple[int, int, int] | None,
        audio_condition: torch.Tensor | None,
        ref_audio_t: int | None,
        ref_blocks: list[dict[str, Any]] | None = None,
        visual_condition_shapes: list[tuple[int, int, int]] | None = None,
        audio_condition_lengths: list[int] | None = None,
        keyframe_frame_indices: list[int] | None = None,
        control_rows: torch.Tensor | None = None,
        control_context_scale: float = 1.0,
        guide_blocks: list[dict[str, Any]] | None = None,
        pad_seq_len: int | None = None,
        locked_audio_rows: torch.Tensor | None = None,
        temporal_offset: float = 0.0,
        media_time_origin: int | None = None,
        video_edit_clean_rows: torch.Tensor | None = None,
        video_edit_mask_rows: torch.Tensor | None = None,
        video_edit_restore_mask_rows: torch.Tensor | None = None,
        audio_edit_clean_rows: torch.Tensor | None = None,
        audio_edit_mask_rows: torch.Tensor | None = None,
        audio_edit_restore_mask_rows: torch.Tensor | None = None,
        keep_steps: int | None = None,
        base_text_embeddings: torch.Tensor | None = None,
        base_text_tags: torch.Tensor | None = None,
        sampler: str = "euler",
        init_latents: tuple[torch.Tensor, torch.Tensor] | None = None,
        refine: MiniMaxH3LatentRefineSpec | None = None,
        request_context: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Consume request-owned noise here so caller keyword dictionaries cannot
        # keep the host buffers alive throughout denoising.
        inputs = self._build_denoise_inputs(
            sampler=sampler,
            task=task,
            text_embeddings=text_embeddings,
            text_tags=text_tags,
            seed=seed,
            latent_t=latent_t,
            latent_h=latent_h,
            latent_w=latent_w,
            audio_t=audio_t,
            num_frames=num_frames,
            num_steps=num_steps,
            video_shift=video_shift,
            audio_shift=audio_shift,
            base_schedule=base_schedule,
            visual_condition=visual_condition,
            visual_condition_shape=visual_condition_shape,
            audio_condition=audio_condition,
            ref_audio_t=ref_audio_t,
            ref_blocks=ref_blocks,
            visual_condition_shapes=visual_condition_shapes,
            audio_condition_lengths=audio_condition_lengths,
            keyframe_frame_indices=keyframe_frame_indices,
            control_rows=control_rows,
            control_context_scale=control_context_scale,
            guide_blocks=guide_blocks,
            pad_seq_len=pad_seq_len,
            locked_audio_rows=locked_audio_rows,
            temporal_offset=temporal_offset,
            media_time_origin=media_time_origin,
            video_edit_clean_rows=video_edit_clean_rows,
            video_edit_mask_rows=video_edit_mask_rows,
            video_edit_restore_mask_rows=video_edit_restore_mask_rows,
            audio_edit_clean_rows=audio_edit_clean_rows,
            audio_edit_mask_rows=audio_edit_mask_rows,
            audio_edit_restore_mask_rows=audio_edit_restore_mask_rows,
            keep_steps=keep_steps,
            base_text_embeddings=base_text_embeddings,
            base_text_tags=base_text_tags,
            init_latents=init_latents,
            refine=refine,
            precomputed_initial_noise=(
                None if request_context is None else request_context.pop("precomputed_initial_noise", None)
            ),
            precomputed_visual_condition_noise=(
                None if request_context is None else request_context.pop("precomputed_visual_condition_noise", None)
            ),
        )
        branch = inputs["branch"]
        transformer = self._transformer_for_task(task)
        # Each pass (including each output and hi-res refine) owns its cache.
        # Refine can change both the packed shape and the schedule length.
        registry = getattr(transformer, "_hook_registry", None)
        if registry is not None:
            registry.reset_hook(TeaCacheHook._HOOK_NAME)
        cache_runtime = getattr(self, "_cache_dit_runtime", None)
        if cache_runtime is not None:
            cache_runtime.refresh(len(inputs["sigmas_video"]) - 1)
        with self._resident_dit_layers_on_device(enabled=transformer is self.transformer) as offloader:
            workspaces = None
            if offloader is not None and request_context is not None:
                layout = (task, latent_t, latent_h, latent_w, audio_t, branch.seq_len, branch.used_len)
                workspaces = request_context.setdefault("dit_workspace_bytes", {})
                begin_step = partial(offloader.begin_step, workspace=workspaces.get(layout))
            else:
                begin_step = offloader.begin_step if offloader is not None else None
            with self.progress_bar(total=len(inputs["sigmas_video"]) - 1) as progress:
                video_rows, audio_rows = minimax_h3_denoise_loop(
                    sampler=inputs["sampler"],
                    model=transformer,
                    positive=branch,
                    initial_video_rows=inputs["video_rows"],
                    initial_audio_rows=inputs["audio_rows"],
                    keyframe_cond_rows=inputs["cond_anchor"],
                    audio_ref_rows=inputs["audio_anchor"],
                    sigmas_video=inputs["sigmas_video"],
                    sigmas_audio=inputs["sigmas_audio"],
                    device=self.device,
                    imgvid_cond_noise_aug_for_inference=(MINIMAX_H3_IMGVID_COND_TIMESTEP),
                    audio_cond_noise_aug_for_inference=(MINIMAX_H3_AUDIO_REF_COND_TIMESTEP),
                    video_edit=inputs["video_edit"],
                    audio_edit=inputs["audio_edit"],
                    base=inputs.get("base_branch"),
                    keep_steps=inputs.get("keep_steps"),
                    base_cond_rows=inputs.get("base_cond_rows"),
                    begin_step=begin_step,
                    update_progress=lambda step, video, audio: progress.update(),
                    noise_source=inputs["noise_source"],
                    pins=inputs["pins"],
                )
            if workspaces is not None and offloader.cache is not None:
                workspaces[layout] = offloader.cache.workspace

        # keep_steps: after the mid-loop switch the running rows live on the
        # image-only base layout, so unpack against the branch that was
        # active at loop exit (keep_steps < num_steps is enforced, so a
        # present base branch always means the switch already happened).
        final_branch = inputs.get("base_branch") if inputs.get("keep_steps") is not None else branch
        return self._unpack_denoised_rows(
            final_branch,
            video_rows,
            audio_rows,
            latent_t=latent_t,
            latent_h=latent_h,
            latent_w=latent_w,
            audio_t=audio_t,
        )

    def decode_to_mp4(
        self,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
        *,
        height: int,
        width: int,
        max_pending: int = 2,
        batch_frames: int = 17,
        crop_top: int = 0,
        video_codec_options: dict[str, str] | None = None,
        frame_counts: list[int] | None = None,
        trim: Mapping[str, Any] | None = None,
    ) -> bytes:
        """Decode and encode one output on the worker without full-video materialization.

        Audio is decoded first so the incremental mux session can attach its
        audio stream before temporal video chunks arrive. Everything after a
        chunk is committed -- crop, quantization, transfer, encoding -- is the
        shared consumer's job; this method only supplies what is specific to
        H3: the audio waveform, the requested-size crop, and the fixed rate.

        Every rank of a distributed VAE group drives the temporal collectives,
        but only the output owner receives chunks, so a peer rank returns empty
        bytes -- the pre-encoded counterpart of the empty tensor the full
        decode leaves there.
        """
        from vllm_omni.diffusion.utils.chunked_video import (
            ChunkedVideoMP4Session,
        )

        session = None
        decode_failed = False
        try:
            with self._component_on_device(self.audio_vae):
                audio = self.audio_vae.decode_latent(audio_latent)
                audio_np = audio.detach().float().cpu().numpy()
                if audio_np.ndim == 3 and audio_np.shape[0] == 1:
                    audio_np = audio_np[0]
                if trim is not None:
                    # A continuation's hidden overlap is decoded for causal context, never encoded.
                    audio_np = audio_np[..., round(audio_np.shape[-1] * trim["audio_fraction"]) :]
                session = ChunkedVideoMP4Session(
                    value_range=self.video_vae.chunk_value_range,
                    fps=MINIMAX_H3_FPS,
                    audio_waveforms=[audio_np],
                    audio_sample_rate=MINIMAX_H3_AUDIO_SAMPLE_RATE,
                    batch_frames=batch_frames,
                    max_pending=max_pending,
                    video_codec_options=video_codec_options,
                    crop=(height, width),
                    crop_top=crop_top,
                    skip_frames=0 if trim is None else int(trim["frames"]),
                )
                start_error: BaseException | None = None
                if self.video_vae.owns_chunk_output:
                    try:
                        session.start(width=width, height=height, batch_size=1)
                    except BaseException as exc:
                        start_error = exc
                if self.video_vae.is_distributed_enabled():
                    # Prestart runs only on the output owner, outside the chunk
                    # callback's error guard. Agree before any rank enters the
                    # VAE collectives, including when the owner is not global 0.
                    group = self.video_vae._native_parallel_state()["sp_process_group"]
                    # The current VAE SP group supports tensors on video_latent.device,
                    # matching the callback-failure broadcast in chunked_decode.
                    failed = torch.tensor([int(start_error is not None)], dtype=torch.int32, device=video_latent.device)
                    dist.broadcast(failed, src=dist.get_global_rank(group, 0), group=group)
                    if int(failed.item()) and start_error is None:
                        raise RuntimeError("MiniMax-H3 MP4 encoder startup failed on the output owner")
                if start_error is not None:
                    raise start_error

            videos = self._decode_video_to_mp4(video_latent, session=session, frame_counts=frame_counts)
        except BaseException:
            decode_failed = True
            if session is not None:
                session.abort()
            raise
        finally:
            if not decode_failed:
                self._release_stage_cache()
            else:
                try:
                    self._release_stage_cache()
                except BaseException:
                    logger.exception("Failed to release the stage cache after a failed MP4 decode")
        if not videos:
            return b""
        if len(videos) != 1:
            raise ValueError("MiniMax H3 chunked MP4 encoding currently expects one output per decoder")
        return videos[0]

    def _decode_video_to_mp4(
        self,
        video_latent: torch.Tensor,
        *,
        session: Any,
        frame_counts: list[int] | None,
    ) -> list[bytes]:
        """Decode the video latent chunk by chunk into ``session``.

        The profiler times this whole span, which also covers the MP4 writer
        (quantize, host copy, encoder backpressure and the ``finish`` tail).
        With the profiler on, the session is also timed on its own, and the
        remainder is recorded as ``video_vae.decode_chunks``, which is what
        ``vae_decode_s`` counts for this path.

        ``video_vae.decode_chunks`` is a profiler-on wall-clock residual, not
        kernel time: it is the span minus the writer calls, measured with the
        device synchronized around every writer call (which removes the
        decode/writer overlap of an unprofiled request), and it still includes
        the decoder residency transitions of ``_component_on_device``.
        """
        from vllm_omni.diffusion.utils.chunked_video import (
            decode_to_mp4 as decode_chunks_to_mp4,
        )

        timed = _TimedMP4Session(session) if getattr(self, "enable_diffusion_pipeline_profiler", False) else None
        if timed is not None:
            _sync_if_useful()
            start = time.perf_counter()
        with self._component_on_device(self.video_vae.decoder_component):
            with current_omni_platform.create_autocast_context(
                device_type=self.device.type,
                dtype=self.video_vae.decode_dtype,
                enabled=True,
            ):
                videos = decode_chunks_to_mp4(
                    self.video_vae,
                    video_latent,
                    session=session if timed is None else timed,
                    frame_counts=frame_counts,
                )
        if timed is not None:
            _sync_if_useful()
            decode_s = max(time.perf_counter() - start - timed.seconds, 0.0)
            metric_name = f"{type(self).__name__}.video_vae.decode_chunks"
            logger.info(
                "[DiffusionPipelineProfiler] %s took %.6fs (MP4 writer %.6fs over %d chunks excluded)",
                metric_name,
                decode_s,
                timed.seconds,
                timed.pushes,
            )
            with self._profiler_lock:
                self._stage_durations[metric_name] = self._stage_durations.get(metric_name, 0.0) + decode_s
        return videos

    def _release_stage_cache(self) -> None:
        """Return idle allocator pages to the device at stage boundaries.

        The bounded component cache releases only past its idle-cache bound
        (>25% of device capacity), which on large devices lets a finished
        stage's freed activations -- the DiT's denoise buffers, an encode
        input, a decoded frame tensor -- stay physically mapped across the
        next stage's peak. Forcing the release at a boundary is exact (only
        free pages are returned; live tensors are untouched) and costs one
        remap per later allocation.
        """
        cache = getattr(self, "_dlo_component_cache", None)
        if cache is not None:
            try:
                cache.release_if_needed(force=True)
            except BaseException:
                logger.exception("Failed to release retained allocator cache at stage boundary")
            return
        empty_cache = getattr(current_omni_platform, "empty_cache", None)
        if empty_cache is None and current_omni_platform.device_type == "cpu":
            return
        empty_cache()

    def decode(
        self,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
        *,
        height: int,
        width: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Denoise just ended: its freed activation pages must not stay mapped
        # through the VAE decode peak. Decoding needs only the ViT decoder
        # half of the VAE, so the CNN encoder stays off the device.
        self._release_stage_cache()
        with self._component_on_device(self.video_vae.decoder_component):
            with current_omni_platform.create_autocast_context(
                device_type=self.device.type,
                dtype=self.video_vae.decode_dtype,
                enabled=True,
            ):
                video = self.video_vae.decode_latent(video_latent)
        video = video[..., :height, :width].contiguous()
        with self._component_on_device(self.audio_vae):
            audio = self.audio_vae.decode_latent(audio_latent)
        audio = self._offload_model_cpu_stage_output(audio)
        return video, audio

    def _resolve_latent_upscale(
        self,
        extra: Mapping[str, Any],
        *,
        latent_h: int,
        latent_w: int,
    ) -> MiniMaxH3LatentUpscaleTarget | None:
        """Resolve the requested latent super-resolution target, if any.

        A request opts in with ``extra_args['latent_upscale']``; a deployment
        can set the same value under ``--additional-config`` to upscale every
        request, which a request then overrides (``false`` opts back out).
        Resolving here means an unserviceable size is rejected before the
        denoise loop rather than after it.
        """
        od_config = getattr(self, "od_config", None)
        additional = (od_config.additional_config if od_config is not None else None) or {}
        raw = extra["latent_upscale"] if "latent_upscale" in extra else additional.get("latent_upscale")
        try:
            spec = parse_minimax_h3_latent_upscale_request(raw)
            if spec is None:
                return None
            if self.latent_upscaler is None:
                raise MiniMaxH3LatentUpscalerError(
                    "latent_upscale needs a checkpoint: serve with "
                    '--additional-config \'{"latent_upscaler_path": "<path>"}\''
                )
            target = resolve_minimax_h3_latent_upscale_target(
                latent_height=latent_h,
                latent_width=latent_w,
                **spec,
            )
            if self._resolve_latent_refine(extra) is not None and (target.latent_height % 2 or target.latent_width % 2):
                raise MiniMaxH3LatentUpscalerError(
                    "latent_refine requires upscale latent height and width divisible by 2 "
                    "(32 pixels); use align=32 or a compatible target size"
                )
        except MiniMaxH3LatentUpscalerError as exc:
            raise OmniClientError(str(exc)) from exc
        if (target.latent_height, target.latent_width) == (latent_h, latent_w):
            return None
        logger.info(
            "MiniMax H3 latent upscale %dx%d -> %dx%d (scale %.3f)",
            latent_w * 16,
            latent_h * 16,
            target.width,
            target.height,
            target.scale,
        )
        return target

    def _resolve_latent_refine(self, extra: Mapping[str, Any]) -> MiniMaxH3LatentRefineSpec | None:
        """Resolve the requested second denoise pass, if any.

        Read like ``latent_upscale``: ``extra_args['latent_refine']`` wins over
        an ``--additional-config`` default, and ``false`` opts back out.
        """
        od_config = getattr(self, "od_config", None)
        additional = (od_config.additional_config if od_config is not None else None) or {}
        raw = extra["latent_refine"] if "latent_refine" in extra else additional.get("latent_refine")
        try:
            return parse_minimax_h3_latent_refine_request(raw)
        except MiniMaxH3LatentUpscalerError as exc:
            raise OmniClientError(str(exc)) from exc

    def _validate_refine_token_budget(
        self,
        *,
        task: str,
        target: MiniMaxH3LatentUpscaleTarget | None,
        latent_t: int,
        latent_h: int,
        latent_w: int,
        audio_t: int,
        text_len: int,
        keyframe_count: int,
        ref_blocks: list[dict[str, Any]] | None,
    ) -> None:
        """Reject refine layouts known to exceed the tested per-rank limit.

        Count the same rows as the packed layout without materializing its
        large position tensors before the first denoise pass.
        """
        od_config = getattr(self, "od_config", None)
        additional = (od_config.additional_config if od_config is not None else None) or {}
        limit = additional.get("latent_refine_max_tokens_per_rank", 65_536)
        if type(limit) is not int or limit < 0:
            raise OmniClientError("latent_refine_max_tokens_per_rank must be a non-negative integer")
        if limit == 0:
            return
        height = target.latent_height if target is not None else latent_h
        width = target.latent_width if target is not None else latent_w
        frame_rows = (height // 2) * (width // 2)
        used = text_len + 2 * audio_t + latent_t * frame_rows
        if task == "fl2va":
            used += keyframe_count * frame_rows
        elif task == "ref2va":
            for block in ref_blocks or ():
                kind = block["kind"]
                if kind == "image":
                    used += (block["latent_h"] // 2) * (block["latent_w"] // 2)
                elif kind == "audio":
                    used += 2 * block["ref_audio_t"]
                else:
                    used += 2 * block["ref_audio_t"]
                    used += block["latent_t"] * (block["latent_h"] // 2) * (block["latent_w"] // 2)
        padded = ((used + MINIMAX_H3_SEQ_ALIGN - 1) // MINIMAX_H3_SEQ_ALIGN) * MINIMAX_H3_SEQ_ALIGN
        parallel = getattr(self, "parallel_config", None)
        degree = int(parallel.ulysses_degree) if parallel is not None else 1
        per_rank = (padded + degree - 1) // degree
        if per_rank > limit:
            raise OmniClientError(
                f"MiniMax H3 latent_refine needs about {per_rank:,} packed tokens per Ulysses rank "
                f"(limit {limit:,}); reduce the target size or duration, increase --usp, "
                "or adjust latent_refine_max_tokens_per_rank for a validated deployment"
            )

    def _refine_keyframe_condition(
        self,
        context: dict[str, Any],
    ) -> tuple[torch.Tensor | None, list[tuple[int, int, int]]]:
        """Encode the FL2VA keyframes at the refine size, once per request.

        The encode broadcasts across the DiT group, so every rank has to reach
        it the same number of times; caching on the request context keeps that
        true while sparing the repeat for each additional output.
        """
        cached = context.get(_REFINE_KEYFRAME_CONDITION)
        if cached is None:
            target = context["latent_upscale"]
            with self._file_backed_vaes(encode_only=True):
                cached = self._encode_visual_conditions(
                    [
                        image.resize((target.width, target.height), Image.Resampling.LANCZOS)
                        for image in context["keyframe_images"]
                    ],
                    None,
                    video_count=0,
                )
            context[_REFINE_KEYFRAME_CONDITION] = cached
        return cached

    def _refined_latents(
        self,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
        *,
        context: dict[str, Any],
        seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Re-denoise finished latents at their current size.

        This is the second half of the hi-res route: the first pass generates
        at a cheap size, the upscaler moves the latent, and this pass resumes
        the schedule at the target size to put back the detail the upscaler can
        only approximate. Without an upscale it is an ordinary detail pass.
        """
        refine = context["latent_refine"]
        target = context["latent_upscale"]
        kwargs = dict(self._denoise_kwargs(context))
        kwargs["seed"] = seed
        if target is not None:
            kwargs["latent_h"] = target.latent_height
            kwargs["latent_w"] = target.latent_width
            # A pinned pad_seq_len sizes the first pass's layout. This pass packs
            # several times as many video rows, so carrying the pin over would
            # fail the seq_len >= used check with an error that names neither
            # the refine pass nor the size that outgrew it.
            kwargs["pad_seq_len"] = None
            if context["task"] == "fl2va":
                condition, shapes = self._refine_keyframe_condition(context)
                kwargs["visual_condition"] = condition
                kwargs["visual_condition_shapes"] = shapes
                kwargs["visual_condition_shape"] = shapes[0] if len(shapes) == 1 else None
        return self.diffuse(**kwargs, init_latents=(video_latent, audio_latent), refine=refine)

    def _upscaled_latent(
        self,
        video_latent: torch.Tensor,
        target: MiniMaxH3LatentUpscaleTarget | None,
    ) -> torch.Tensor:
        if target is None:
            return video_latent
        with self._component_on_device(self.latent_upscaler):
            return self.latent_upscaler.upscale(video_latent, target)

    @staticmethod
    def _extract_prompt(raw_prompt: Any) -> tuple[str, dict[str, Any]]:
        """Split a request prompt into its text and multimodal parts."""
        if isinstance(raw_prompt, str):
            prompt = raw_prompt
            multi_modal_data: dict[str, Any] = {}
        else:
            prompt = str(raw_prompt.get("prompt") or "")
            multi_modal_data = raw_prompt.get("multi_modal_data") or {}
        if not prompt:
            raise OmniClientError("MiniMax H3 requires a non-empty prompt")
        return prompt, multi_modal_data

    @staticmethod
    def _extract_text_conditioning(raw_prompt: Any) -> MiniMaxH3TextConditioning | None:
        if isinstance(raw_prompt, str):
            return None
        additional_information = raw_prompt.get("additional_information") or {}
        encoder_output = additional_information.get("encoder_output")
        if encoder_output is None:
            # Preserve main's text-only handoff for deployments that still
            # encode media locally; a supplied unified payload takes priority.
            encoder_output = additional_information.get("text_encoder_output")
        if encoder_output is None:
            return None
        if not isinstance(encoder_output, Mapping):
            raise OmniClientError("MiniMax H3 encoder output must be a mapping")
        try:
            if "hidden_states" in encoder_output and "token_tags" in encoder_output:
                return MiniMaxH3TextConditioning.from_payload(encoder_output)
            conditioning = MiniMaxH3EncoderConditioning.from_omni_payload(encoder_output)
            return MiniMaxH3TextConditioning(conditioning.hidden_states, conditioning.token_tags)
        except ValueError as exc:
            raise OmniClientError(str(exc)) from exc

    @staticmethod
    def _extract_prepared_reference_videos(raw_prompt: Any) -> list[dict[str, Any]] | None:
        if isinstance(raw_prompt, str):
            return None
        additional_information = raw_prompt.get("additional_information") or {}
        meta = additional_information.get("meta") or {}
        descriptor = meta.get(MINIMAX_H3_PREPARED_REFERENCE_VIDEOS_KEY)
        if descriptor is None:
            return None
        if not isinstance(descriptor, str):
            raise OmniClientError("MiniMax H3 prepared-reference-video descriptor must be a string")
        try:
            _, videos = deserialize_prepared_reference_videos(descriptor)
        except ValueError as exc:
            raise OmniClientError(str(exc)) from exc
        return videos

    @staticmethod
    def _prompt_embed_cache_key(prepared: PreparedEncoderInputs) -> tuple[object, ...]:
        return (
            prepared.prompt,
            prepared.media.task,
            tuple(prepared.condition_labels),
            tuple(tuple(group) for group in prepared.video_timestamps),
            tuple((image.mode, image.size, hashlib.sha256(image.tobytes()).digest()) for image in prepared.images),
            tuple(
                (frames.shape, frames.dtype.str, hashlib.sha256(memoryview(np.ascontiguousarray(frames))).digest())
                for frames, _ in prepared.qwen_videos
            ),
        )

    def encode_prompt(self, prepared: PreparedEncoderInputs | None) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the prompt on the encoder ranks and broadcast the result.

        Only rank 0 supplies the broadcast. On NPU, the other encoder ranks
        drop their local hidden states before allocating receive buffers.
        """
        _, rank, world_size = _dit_cpu_rank_world()
        cache = self._prompt_embed_cache
        if cache is not None and not cache.enabled:
            cache = None
        cache_key = None
        cached: tuple[torch.Tensor, torch.Tensor] | None = None
        ids = tags = hidden = None
        vision_kwargs: dict[str, torch.Tensor] = {}
        error = None
        if rank == 0:
            try:
                if prepared is None:
                    raise ValueError("rank 0 must prepare MiniMax H3 text inputs")
                if cache is not None:
                    if self._text_encoder_uses_distributed_layerwise_offload():
                        cache.record_bypass()
                    else:
                        cache_key = self._prompt_embed_cache_key(prepared)
                        cached = cache.get(cache_key, default=None)
                if cached is None:
                    if prepared.images:
                        vision = self.processor.image_processor(images=prepared.images, return_tensors="pt")
                        vision_kwargs.update(
                            pixel_values=vision["pixel_values"],
                            image_grid_thw=vision["image_grid_thw"],
                        )
                    if prepared.qwen_videos:
                        vision = self.processor.video_processor(
                            videos=[frames for frames, _ in prepared.qwen_videos],
                            do_sample_frames=False,
                            return_tensors="pt",
                        )
                        vision_kwargs.update(
                            pixel_values_videos=vision["pixel_values_videos"],
                            video_grid_thw=vision["video_grid_thw"],
                        )
                    ids, tags = build_minimax_h3_presentation(
                        self.tokenizer,
                        prompt=prepared.prompt,
                        task=prepared.media.task,
                        condition_labels=prepared.condition_labels,
                        image_grid_thw=vision_kwargs.get("image_grid_thw"),
                        video_grid_thw=vision_kwargs.get("video_grid_thw"),
                        video_timestamps=prepared.video_timestamps,
                        merge_size=int(self.processor.image_processor.merge_size),
                    )
                else:
                    hidden, tags = cached
            except Exception as exc:
                error = exc
        hit = _broadcast_rank0_result(cached is not None, error)
        if not hit:
            encode_error = None
            if rank < self.text_encoder_tp_size:
                # The encoder inputs and the encoder forward are rank-local work
                # that the other DiT ranks wait for through the broadcasts below.
                # An operator failure here (an Ascend tiling error, an OOM, a
                # shape mismatch) must reach every rank the same way a
                # preparation failure does: otherwise this rank leaves the
                # function while the peers block in ``_broadcast_tensor`` on a
                # collective nobody will join, and the whole worker wedges until
                # the collective times out.
                #
                # The publication below only reaches the peers while every
                # encoder rank can still get to the publication point: a rank
                # that leaves the encoder group strands the peers of the
                # collective it was in, and those peers never get there, so they
                # never learn the failure.
                #
                # With ``text_encoder_tp_size == 1`` the encoder group has no
                # peer, so every failure of this work is publishable. With more
                # than one encoder rank only a failure that happens after the
                # encoder ranks have completed their last internal collective is
                # publishable, and the input distribution is not part of that
                # window: a failure there skips the collectives its peers still
                # have to run, so they are stranded in the next one - an
                # allocation that fails between the shape broadcast and the
                # payload broadcast of ``_encoder_group_broadcast_tensor``, for
                # example. Publishing such a failure needs the encoder ranks to
                # exchange their status before they enter the collective they
                # would otherwise block in.
                try:
                    ids = self._distribute_encode_inputs(ids, vision_kwargs)
                    hidden = self._encode_text_hidden(ids, vision_kwargs)
                    if self.device.type == "npu" and world_size > 1:
                        current_omni_platform.current_stream().synchronize()
                except Exception as exc:
                    encode_error = exc
            # Every rank calls this helper, including the ranks that did not run
            # the encoder: it is a collective, and the ranks that skipped the
            # encoder are exactly the ones that would otherwise wait in the
            # broadcast below for a rank that failed.
            if self.text_encoder_tp_size > 1:
                # More than one rank runs the encoder, so the failure can come
                # from any of them and the rank-0-only broadcast would drop the
                # failure of a non-zero encoder rank.
                _publish_any_rank_exception(encode_error)
            else:
                _broadcast_rank0_result(None, encode_error)
            if self.device.type == "npu" and rank != 0:
                hidden = None
        result = (
            _broadcast_tensor(hidden, dtype=torch.bfloat16, device=self.device),
            _broadcast_tensor(tags, dtype=torch.long, device=self.device),
        )
        if cache is not None and cache_key is not None and not hit:
            cache.put(cache_key, result)
        return result

    def _distribute_media_inputs(self, media: MiniMaxH3EncoderMediaInput | None) -> MiniMaxH3EncoderMediaInput:
        group, rank, world_size = _dit_cpu_rank_world()
        if world_size == 1:
            assert media is not None
            return media
        tensors = media.to_mm_tensors() if media is not None else []
        header = [(media.to_metadata(), [value.dtype for value in tensors])] if media is not None else [None]
        dist.broadcast_object_list(header, src=0, group=group)
        metadata, dtypes = header[0]
        on_device = range(metadata["image_count"], metadata["image_count"] + metadata["video_count"])
        if offload_enabled(self.od_config):
            on_device = range(0)
        received = []
        for index, dtype in enumerate(dtypes):
            value = _broadcast_tensor(tensors[index] if rank == 0 else None, dtype=dtype, device=self.device)
            if rank != 0:
                received.append(value if index in on_device and dtype == torch.uint8 else value.cpu())
            del value
        if rank == 0:
            assert media is not None
            return media
        return MiniMaxH3EncoderMediaInput.from_mm_tensors(received, metadata)

    def _broadcast_media_conditioning(
        self, conditioning: MiniMaxH3EncoderMediaConditioning | None
    ) -> MiniMaxH3EncoderMediaConditioning:
        group, rank, world_size = _dit_cpu_rank_world()
        if world_size == 1:
            assert conditioning is not None
            return conditioning
        tensor_names = (
            "visual_condition",
            "audio_condition",
            "video_edit_clean_rows",
            "video_edit_mask",
            "audio_edit_clean_rows",
            "audio_edit_mask",
            "guide_visual_condition",
            "guide_audio_condition",
        )
        header = [None]
        if rank == 0:
            assert conditioning is not None
            metadata = {
                item.name: getattr(conditioning, item.name)
                for item in fields(conditioning)
                if item.name not in tensor_names
            }
            dtypes = {
                name: value.dtype if (value := getattr(conditioning, name)) is not None else None
                for name in tensor_names
            }
            header[0] = (metadata, dtypes)
        dist.broadcast_object_list(header, src=0, group=group)
        metadata, dtypes = header[0]
        tensors = {}
        for name, dtype in dtypes.items():
            source = getattr(conditioning, name) if rank == 0 else None
            tensors[name] = _broadcast_tensor(source, dtype=dtype, device=self.device) if dtype is not None else None
        return MiniMaxH3EncoderMediaConditioning(**metadata, **tensors)

    def _encode_local_media(
        self,
        media: MiniMaxH3EncoderMediaInput | None,
        reference_audio: ReferenceAudioEncodings | None = None,
    ) -> MiniMaxH3EncoderMediaConditioning:
        # The error-status gather moves Python objects, so it has to travel
        # host-side over the gloo group like every other object collective
        # here (issue #10645). The tensor broadcasts keep the device group.
        group, rank, world_size = _dit_cpu_rank_world()
        distributed_video = self.video_vae.is_distributed_enabled()
        if distributed_video:
            media = self._distribute_media_inputs(media)
        conditioning = None
        error = None
        try:
            if rank == 0 or distributed_video:
                assert media is not None
                conditioning = encode_media(
                    media,
                    video_vae=self.video_vae,
                    audio_vae=self.audio_vae,
                    emit_conditioning=rank == 0,
                    component_scope=self._encoder_component_on_device,
                    reference_audio=reference_audio,
                )
        except ValueError as exc:
            error = OmniClientError(str(exc))
        except Exception as exc:
            error = exc
        if world_size > 1:
            # All participants finish the codec phase before any latent broadcast.
            errors = [None] * world_size
            info = (str(error), isinstance(error, OmniClientError)) if error is not None else None
            dist.all_gather_object(errors, info, group=group)
            for info in errors:
                if info is not None:
                    if error is not None:
                        raise error
                    message, is_client_error = info
                    raise OmniClientError(message) if is_client_error else RuntimeError(message)
        elif error is not None:
            raise error
        return self._broadcast_media_conditioning(conditioning)

    def _predict_visual_condition_shapes(
        self,
        media: MiniMaxH3EncoderMediaInput,
    ) -> tuple[tuple[int, int, int], ...]:
        shapes = [(1, int(image.shape[0]) // 16, int(image.shape[1]) // 16) for image in media.images]
        for video in media.videos:
            frames = np.asarray(video.detach().cpu().to(torch.uint8).contiguous().numpy())
            shapes.append(self.video_vae.predict_video_latent_shape(frames))
        return tuple(
            shapes[index if kind == "image" else len(media.images) + index]
            for kind, index in reference_order(media)
            if kind != "audio"
        )

    def _normalize_keep_steps(
        self,
        sampling: Any,
        *,
        num_steps: int,
        base_schedule: Sequence[float] | None = None,
        task: str | None = None,
        condition_labels: Sequence[tuple[str, int]] | None = None,
        timeline_guides: bool = False,
        latent_hw: tuple[int, int] | None = None,
        continuation: Any | None = None,
    ) -> int | None:
        """Validate and normalize ``keep_steps`` before the second encoder pass.

        Shared by ``_prepare_local_conditioning`` (before the optional second
        Qwen pass over the image-only presentation) and
        ``_prepare_encoder_conditioning_inputs`` (the authoritative check), so
        requests that can never switch do not pay for that pass. Covered here:
        malformed ``keep_steps``, the degenerate ``== num_steps`` value, and
        every restriction decidable from the request config alone (pinned
        schedules -- including the fused FastH3 student, whose resolver branch
        returns a pinned ladder -- task, long-video continuation, audio
        labels, timeline guides, ``continue_from``, ``pad_seq_len``, step
        execution, reference-KV offload, turbo/native LoRA, latent
        refine/upscale, attention schedules). Still enforced
        only in the authoritative check, because they need encoded
        conditioning or runtime model state: audio-reference/guide tensors,
        latent-mask editing, control rows, the AdaLN sidecar, and cache_dit
        quality. Resolved latent continuations are covered up front as well:
        ``_resolve_latent_continuation`` resolves exclusively from
        ``extra["continue_from"]``, which the ``continue_from`` check rejects
        before any continuation resolution runs. Rejection here happens after
        media preparation
        (``prepare_encoder_inputs`` already decoded the references) but before
        any Qwen/VAE model encode. Returns the validated integer, or ``None``
        when ``keep_steps`` is absent or equals the step count (degenerate:
        the historical full-video path).

        ``num_steps`` and ``base_schedule`` must come from
        ``_resolve_sigma_positions``; both call sites resolve them that way,
        so a pinned sigma schedule or a fused checkpoint cannot make the
        early and authoritative checks disagree. Switch-specific restrictions
        only apply after the degenerate ``== num_steps`` value is normalized
        away, preserving the original semantics where such requests simply
        run full-video.
        """
        keep_steps = (getattr(sampling, "extra_args", None) or {}).get("keep_steps")
        if keep_steps is None:
            return None
        # 0 is rejected on purpose: the video reference would never condition
        # a single step, yet the request still pays for its VAE encode, the
        # full-presentation Qwen pass, and the full branch.
        if type(keep_steps) is not int or not 1 <= keep_steps <= num_steps:
            raise OmniClientError(f"MiniMax H3 keep_steps must be an integer in [1, {num_steps}]")
        if keep_steps == num_steps:
            # Degenerate request: keeping the video for every step is the
            # historical behaviour, so drop the switch entirely.
            logger.info("MiniMax H3 keep_steps equals the step count; using full-video conditioning")
            return None
        if base_schedule is not None:
            # Distilled checkpoints (and the fused FastH3 student, whose
            # resolver branch also returns a pinned schedule) pin the sigma
            # ladder; the switch has not been validated against them.
            raise OmniClientError(
                "MiniMax H3 keep_steps does not support pinned distilled sigma schedules in this revision"
            )
        if task is not None and task != "ref2va":
            raise OmniClientError("MiniMax H3 keep_steps requires task ref2va")
        extra = getattr(sampling, "extra_args", None) or {}
        if continuation is not None:
            raise OmniClientError("MiniMax H3 keep_steps does not support continuation")
        if condition_labels is not None and any(label[0] == "audio" for label in condition_labels):
            raise OmniClientError("MiniMax H3 keep_steps does not support audio references in this revision")
        if timeline_guides:
            raise OmniClientError("MiniMax H3 keep_steps does not support timeline guides")
        if extra.get("continue_from") is not None:
            # A continue_from prefix rides the layout as a frame-0 guide,
            # which changes the reference geometry the switch relies on.
            raise OmniClientError("MiniMax H3 keep_steps does not support continue_from")
        if extra.get("pad_seq_len") is not None:
            raise OmniClientError("MiniMax H3 keep_steps does not support pad_seq_len")
        if bool(getattr(self.od_config, "step_execution", False)):
            raise OmniClientError("MiniMax H3 keep_steps does not support step execution")
        if reference_isolation_enabled(self.od_config):
            raise OmniClientError("MiniMax H3 keep_steps does not support --kv-isolate")
        if getattr(self.od_config, "kv_offload_config", None):
            # The Tier-2 reference KV state is sized per branch at loop
            # start; the mid-loop switch changes the reference row count.
            raise OmniClientError("MiniMax H3 keep_steps does not support reference-KV offload")
        if self._active_turbo_spec(sampling) is not None or self._active_native_spec(sampling) is not None:
            raise OmniClientError("MiniMax H3 keep_steps does not support turbo or native LoRA sampling")
        if self._resolve_latent_refine(extra) is not None or (
            latent_hw is not None
            and self._resolve_latent_upscale(extra, latent_h=latent_hw[0], latent_w=latent_hw[1]) is not None
        ):
            # The hi-res route re-runs diffuse() over a second layout with
            # the same prepared kwargs; the base branch is built for the
            # first full schedule only.
            raise OmniClientError("MiniMax H3 keep_steps does not support latent refine/upscale passes")
        if require_request_attention_schedule_fits(
            sampling, getattr(self.od_config, "diffusion_attention_schedule", None), num_steps
        ):
            # The switch changes the packed layout mid-schedule; per-step
            # attention profiles have not been validated across it.
            raise OmniClientError("MiniMax H3 keep_steps does not support attention_schedule in this revision")
        return keep_steps

    def _prepare_local_conditioning(
        self,
        raw_prompt: Any,
        sampling: Any,
        *,
        require_external_text: bool = False,
        refine_source_video: bool = False,
        request_context: dict[str, Any] | None = None,
    ) -> tuple[MiniMaxH3EncoderConditioning, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        """Prepare media once and encode either shared text or each window's text.

        Returns initial conditioning and optional request-owned window embeddings.
        Invalid continuation prompts are broadcast before any encoder collective.
        On a Pika H3 Flex server, requests the release does not serve (its sampling
        checks, control, timeline guides, latent-mask sources, latent_refine) fail
        with ``OmniClientError`` before encoding, references are sized by the
        release tiers, and no base-model initial noise is precomputed.
        """
        _, rank, _ = _dit_cpu_rank_world()
        prompts = (sampling.extra_args or {}).get("continuation_prompts")
        prepared = text_conditioning = reference_audio = None
        initial_noise_params = None
        visual_noise_params = None
        base_encode_needed = False
        text_only_windows = 0
        later_prepared = None
        error = None
        if rank == 0:
            try:
                _, multi_modal_data = self._extract_prompt(raw_prompt)
                if multi_modal_data.get(MINIMAX_H3_TIMELINE_GUIDES_KEY) is not None and not self.load_vae_encoder:
                    raise OmniClientError("MiniMax H3 timeline guides require a VAE encoder in the diffusion stage")
                turbo_spec = self._active_turbo_spec(sampling)
                native_spec = self._active_native_spec(sampling)
                task = self._resolve_task(
                    (sampling.extra_args or {}).get("task"),
                    multi_modal_data,
                    audio_mode=(sampling.extra_args or {}).get("audio_mode", "native"),
                    turbo_spec=turbo_spec,
                    native_spec=native_spec,
                )
                if turbo_spec is not None:
                    self._validate_turbo_sampling(sampling, turbo_spec)
                if native_spec is not None:
                    self._validate_native_sampling(sampling, task=task)
                pika = self._validate_pika_request(sampling, task)
                if pika is not None and (
                    CONTROL_TYPES.intersection(sampling.extra_args or {})
                    or any(
                        multi_modal_data.get(key) is not None
                        for key in (MINIMAX_H3_TIMELINE_GUIDES_KEY, "source_video", "source_audio")
                    )
                ):
                    raise OmniClientError(
                        f"{pika.name} supports plain {'Ref2VA' if pika.task == 'ref2va' else 'T2VA'} requests and "
                        "continue_from/continue_into chains only: no control, timeline guides or latent-mask editing"
                    )
                if pika is not None and self._resolve_latent_refine(sampling.extra_args or {}) is not None:
                    raise OmniClientError(f"{pika.name} runs its full released schedule; latent_refine is unsupported")
                if self._fasth3 is not None:
                    self._fasth3.check_request(
                        sampling,
                        video_shift=self.default_video_shift,
                        audio_shift=self.default_audio_shift,
                    )
                if self._vdn is not None:
                    self._vdn.check_request(sampling, task)
                text_conditioning = self._extract_text_conditioning(raw_prompt)
                if require_external_text and text_conditioning is None:
                    raise OmniClientError(
                        "MiniMax H3 diffusion stage requires text encoder conditioning when text_encoder is not loaded"
                    )
                audio_vae = getattr(self, "audio_vae", None)
                if audio_vae is not None and not audio_vae.decode_only:
                    reference_audio = ReferenceAudioEncodings(audio_vae, component_scope=self._component_on_device)
                prepared = prepare_encoder_inputs(
                    raw_prompt,
                    sampling,
                    task=task,
                    reference_sizing_for_canvas=pika_reference_sizing if self._pika_spec is not None else None,
                    prepared_reference_videos=self._extract_prepared_reference_videos(raw_prompt),
                    refine_source_video=refine_source_video,
                    reference_audio=reference_audio,
                )
                # CodeVideoModel keep_steps: validate and normalize before any
                # encoder work, then encode the image-only presentation only
                # when the mid-loop switch will actually happen. The resolver
                # only runs for requests that carry keep_steps, so plain
                # requests keep their original error ordering; when it runs,
                # it is the same resolver the authoritative check uses, so
                # pinned schedules cannot make the two disagree. Long-video
                # continuation resolves before the normalize call so the
                # helper can reject the combination with zero encoder passes.
                continuation = None
                if prompts is not None or request_context is not None:
                    # Before any encoder collective, for every task that can window.
                    continuation = resolve_continuation(
                        sampling.extra_args or {},
                        task=task,
                        step_execution=bool(self.od_config.step_execution),
                    )
                if (sampling.extra_args or {}).get("keep_steps") is None:
                    keep_steps = None
                else:
                    early_base_schedule, early_num_steps = self._resolve_sigma_positions(task, sampling)
                    keep_steps = self._normalize_keep_steps(
                        sampling,
                        num_steps=early_num_steps,
                        base_schedule=early_base_schedule,
                        task=task,
                        condition_labels=prepared.condition_labels,
                        timeline_guides=bool(getattr(prepared.media, "timeline_guides", None)),
                        # MediaInput requires height/width, so this always
                        # matches the authoritative side's canvas-derived
                        # latent size (continue_from, which could rewrite
                        # it, is rejected above before this point matters).
                        latent_hw=(int(prepared.media.height) // 16, int(prepared.media.width) // 16),
                        continuation=continuation,
                    )
                base_encode_needed = keep_steps is not None and bool(prepared.qwen_videos) and bool(prepared.images)
                if prompts is not None:
                    if continuation is None or not self.load_text_encoder:
                        raise OmniClientError(
                            "continuation_prompts requires continuation mode with a local text encoder"
                        )
                    window, overlap = continuation
                    count = len(plan_continuation_windows(prepared.media.num_frames, window, overlap))
                    if (
                        not isinstance(prompts, list)
                        or len(prompts) != count
                        or any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts)
                    ):
                        raise OmniClientError(f"continuation_prompts must contain exactly {count} non-empty strings")
                    if (
                        count > 1
                        and continuation_uses_timeline_guides(task)
                        and self._text_encoder_uses_distributed_layerwise_offload()
                    ):
                        # These windows encode text only, one prompt after another. Under
                        # distributed layerwise offload a text-only pass that directly follows
                        # another does not re-fetch the group's first block and runs on
                        # released placeholders. Ref2VA prompts are separated by a vision pass.
                        raise OmniClientError(
                            "MiniMax H3 continuation_prompts for T2VA and FL2VA is not supported while the text "
                            "encoder uses distributed layerwise offload; send a single prompt"
                        )
                    prepared = replace(prepared, prompt=prompts[0])
                    # External text belongs to the main prompt, not the first window.
                    text_conditioning = None
                later_prepared = prepared
                if continuation is not None and later_windows_drop_text_images(task):
                    # Later windows drop the request's keyframes, so their text is the
                    # text-only presentation, without the images.
                    later_prepared = replace(
                        prepared, images=[], condition_labels=[], media=replace(prepared.media, task="t2va")
                    )
                    later_windows = len(plan_continuation_windows(prepared.media.num_frames, *continuation)) - 1
                    if prompts is None and later_windows and self.load_text_encoder:
                        text_only_windows = later_windows
                if (
                    request_context is not None
                    and task == "ref2va"
                    and self._pika_spec is None
                    and not self._stochastic_sampling_for_task(task)
                    and not refine_source_video
                    and continuation is None
                    and resolve_continuation_request(sampling.extra_args or {}) is None
                    and resolve_continuation_request(sampling.extra_args or {}, CONTINUE_INTO) is None
                ):
                    initial_noise_params = {
                        "seed": int(sampling.seed if sampling.seed is not None else 42),
                        "latent_t": prepared.media.latent_t,
                        "latent_h": prepared.media.height // 16,
                        "latent_w": prepared.media.width // 16,
                        "audio_t": prepared.media.audio_t,
                    }
                    # Guided requests draw per-condition noise over the merged
                    # guide + reference rows, so only the target noise is reused.
                    condition_shapes = (
                        self._predict_visual_condition_shapes(prepared.media)
                        if not prepared.media.timeline_guides
                        else ()
                    )
                    if condition_shapes:
                        visual_noise_params = {
                            "condition_shapes": condition_shapes,
                            "target_latent_t": prepared.media.latent_t,
                            "imgvid_cond_num_frames": len(condition_shapes),
                            "seed": initial_noise_params["seed"],
                        }
            except Exception as exc:
                error = exc
        header = (
            text_conditioning is not None,
            initial_noise_params,
            visual_noise_params,
            base_encode_needed,
            text_only_windows,
        )
        reuse_text, initial_noise_params, visual_noise_params, base_encode_needed, text_only_windows = (
            _broadcast_rank0_result(header, error)
        )
        executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="minimax_h3_initial_noise")
            if initial_noise_params is not None
            else None
        )
        # Independent CPU generators preserve sampling; join the worker on request exit.
        try:
            initial_noise = (
                executor.submit(self._initial_noise, **initial_noise_params)
                if initial_noise_params is not None
                else None
            )
            visual_noise = (
                executor.submit(minimax_h3_imgvid_cond_noise_rows, **visual_noise_params)
                if visual_noise_params is not None
                else None
            )
            later_text = None
            if text_only_windows:
                # Ahead of the request's own encode: its image pass then separates the two text passes.
                logger.info("MiniMax H3 encoding the text-only prompt of %d later windows", text_only_windows)
                later_text = self.encode_prompt(later_prepared)
            if reuse_text:
                hidden = _broadcast_tensor(
                    text_conditioning.hidden_states if rank == 0 else None,
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                tags = _broadcast_tensor(
                    text_conditioning.token_tags if rank == 0 else None, dtype=torch.long, device=self.device
                )
            else:
                hidden, tags = self.encode_prompt(prepared)
            base_text = None
            if base_encode_needed:
                base_prepared = (
                    replace(
                        prepared,
                        qwen_videos=[],
                        video_timestamps=[],
                        condition_labels=[label for label in prepared.condition_labels if label[0] != "video"],
                    )
                    if rank == 0
                    else None
                )
                logger.info("MiniMax H3 encoding image-only presentation for keep_steps")
                base_text = self.encode_prompt(base_prepared)
            window_text = None
            if prompts is not None:
                window_text = [(hidden, tags)]
                for index, prompt in enumerate(prompts[1:], start=2):
                    logger.info("MiniMax H3 encoding continuation prompt %d/%d", index, len(prompts))
                    window_text.append(
                        self.encode_prompt(replace(later_prepared, prompt=prompt) if rank == 0 else None)
                    )
            elif later_text is not None:
                window_text = [(hidden, tags), *([later_text] * text_only_windows)]
            media_input = prepared.media if prepared is not None else None
            # Only file-backed offload loads VAEs per stage; the resident path
            # keeps both VAEs and needs no audio inspection.
            file_backed_vaes = getattr(self, "_file_backed_vae_factories", None) is not None
            with self._file_backed_vaes(
                encode_only=True,
                encode_audio=file_backed_vaes and self._media_requires_audio_encoder(media_input),
            ):
                media = self._encode_local_media(media_input, reference_audio=reference_audio)
            if initial_noise is not None:
                assert request_context is not None
                request_context["precomputed_initial_noise"] = initial_noise.result()
            if visual_noise is not None:
                assert request_context is not None
                assert visual_noise_params is not None
                predicted_shapes = visual_noise_params["condition_shapes"]
                actual_shapes = tuple(media.visual_condition_shapes)
                if predicted_shapes != actual_shapes:
                    raise RuntimeError(
                        "MiniMax H3 predicted visual condition shapes do not match encoded shapes: "
                        f"predicted {predicted_shapes}, encoded {actual_shapes}"
                    )
                request_context["precomputed_visual_condition_noise"] = visual_noise.result()
            return MiniMaxH3EncoderConditioning.from_components(
                MiniMaxH3TextConditioning(hidden, tags),
                media,
                base_hidden_states=base_text[0] if base_text is not None else None,
                base_token_tags=base_text[1] if base_text is not None else None,
            ), window_text
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)

    def _prepare_request_inputs(self, raw_prompt: Any, sampling: Any) -> dict[str, Any]:
        if (getattr(sampling, "extra_args", None) or {}).get(
            "continuation_prompts"
        ) is not None and not self.load_text_encoder:
            raise OmniClientError("continuation_prompts requires continuation mode with a local text encoder")
        window_text = None
        context: dict[str, Any] = {}
        if self.load_text_encoder or self.load_vae_encoder:
            conditioning, window_text = self._prepare_local_conditioning(
                raw_prompt,
                sampling,
                require_external_text=not self.load_text_encoder,
                request_context=context,
            )
        else:
            conditioning = self._extract_encoder_conditioning(raw_prompt)
        prompt_media = raw_prompt.get("multi_modal_data") if isinstance(raw_prompt, Mapping) else None
        control_media = prompt_media.get(MINIMAX_H3_CONTROL_MEDIA_KEY) if isinstance(prompt_media, Mapping) else None
        context.update(self._prepare_encoder_conditioning_inputs(conditioning, sampling, control_media=control_media))
        if (
            context.get("latent_refine") is not None
            and context.get("latent_upscale") is not None
            and context["task"] == "fl2va"
        ):
            if not self.load_vae_encoder:
                raise OmniClientError("MiniMax H3 FL2VA latent_refine with upscale requires a local VAE encoder")
            _, media = self._extract_prompt(raw_prompt)
            images = media.get("image")
            images = list(images) if isinstance(images, (list, tuple)) else [images] if images is not None else []
            context["keyframe_images"] = load_minimax_h3_images(images)
            if len(context["keyframe_images"]) != len(context["keyframe_frame_indices"] or ()):
                raise OmniClientError("MiniMax H3 latent_refine requires the original FL2VA keyframe images")
        if window_text is not None:
            context["continuation_text_conditioning"] = window_text
        elif context.get("continuation") is not None and later_windows_drop_text_images(context["task"]):
            window, overlap = context["continuation"]
            if len(plan_continuation_windows(context["num_frames"], window, overlap)) > 1:
                raise OmniClientError(
                    "MiniMax H3 FL2VA continuation encodes the prompt again without the first frame for later "
                    "windows, which requires a local text encoder; use long_video_mode=full"
                )
        return context

    @staticmethod
    def _extract_encoder_conditioning(prompt: Any) -> MiniMaxH3EncoderConditioning:
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else None
        additional_information = prompt.get("additional_information") if isinstance(prompt, Mapping) else None
        payload = additional_information.get("encoder_output") if isinstance(additional_information, Mapping) else None
        if not isinstance(payload, Mapping) or not payload:
            raise OmniClientError("MiniMax H3 diffusion stage requires encoder conditioning from the encoder stage")
        try:
            return MiniMaxH3EncoderConditioning.from_omni_payload(payload)
        except ValueError as exc:
            raise OmniClientError(str(exc)) from exc

    def _prepare_encoder_conditioning_inputs(
        self,
        conditioning: MiniMaxH3EncoderConditioning,
        sampling: Any,
        control_media: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate one request against this server and build its denoise context from its encoder conditioning.

        The request's adapter heads are bound only once every check has passed; an Open-H3-Regenerate request
        returns the context of :meth:`_prepare_regenerate_inputs` instead.

        Raises:
            OmniClientError, InvalidAttentionScheduleError, ValueError: a request this server cannot serve, or
                invalid values or combinations.
        """
        # Adapter heads are bound once this request has passed every check below. Until then the
        # DiT projects with its own, so a rejected request or one that takes the Regenerate path
        # never leaves or inherits another request's heads.
        self._bind_adapter_heads(None)
        extra = sampling.extra_args or {}
        try:
            control = parse_control(extra, control_media)
        except ValueError as exc:
            raise OmniClientError(str(exc)) from exc
        if control is not None:
            if not self.od_config.controlnet_model_path:
                raise OmniClientError("Control request requires --controlnet-model-path")
            if sampling.quality == "high" or extra.get(MINIMAX_H3_GENERIC_CACHE_KEY):
                raise OmniClientError("H3 control does not support Cache-DiT quality profiles")
        continuation = resolve_continuation(
            extra, task=conditioning.task, step_execution=bool(self.od_config.step_execution)
        )
        continuation_pin = resolve_continuation_pin(extra, continuation=continuation)
        continue_return_overlap = resolve_continue_return_overlap(extra)
        continue_into = resolve_continuation_request(extra, CONTINUE_INTO)
        validate_encoded_frame_limit(extra, conditioning.task, conditioning.num_frames)
        if continuation is not None and (
            conditioning.video_edit_clean_rows is not None or conditioning.audio_edit_clean_rows is not None
        ):
            raise OmniClientError(
                "MiniMax H3 continuation does not support latent-mask editing; use long_video_mode=full"
            )
        if continuation_pin != "none" or continue_into is not None:
            if conditioning.video_edit_clean_rows is not None or conditioning.audio_edit_clean_rows is not None:
                raise OmniClientError(
                    "MiniMax H3 continuation_pin and continue_into cannot be combined with latent-mask editing"
                )
            if reference_isolation_enabled(self.od_config):
                raise OmniClientError("MiniMax H3 continuation_pin and continue_into do not support --kv-isolate")
        if continue_into is not None and (
            continuation is not None
            or control is not None
            or self.od_config.step_execution
            or extra.get("audio_mode") == "lock_source"
            or extra.get("keep_steps") is not None
            or extra.get("regenerate", False)
            or self._regenerate is not None
            or self._resolve_latent_refine(extra) is not None
        ):
            raise OmniClientError(
                "MiniMax H3 continue_into regenerates a single window in request execution; it cannot be "
                "combined with long_video_mode=continuation, control, step execution, audio_mode=lock_source, "
                "keep_steps, latent_refine or regenerate"
            )
        if continuation is not None:
            check_continuation_conditions(conditioning.task, conditioning.keyframe_frame_indices)
        if extra.get("audio_mode") == "lock_source" and conditioning.audio_edit_clean_rows is not None:
            raise OmniClientError("MiniMax H3 audio_mode=lock_source cannot be combined with audio latent-mask editing")
        requested_task = extra.get("task")
        if requested_task is not None and str(requested_task).lower() != conditioning.task:
            raise OmniClientError(
                f"MiniMax H3 encoder task {conditioning.task!r} does not match diffusion request {requested_task!r}"
            )
        if self._regenerate is not None or extra.get("regenerate", False):
            if continuation is not None:
                raise OmniClientError("Open-H3-Regenerate does not support latent-tail continuation")
            if control is not None:
                raise OmniClientError("Open-H3-Regenerate does not take control inputs")
            return self._prepare_regenerate_inputs(conditioning, sampling)
        turbo_spec = self._active_turbo_spec(sampling)
        native_spec = self._active_native_spec(sampling)
        variant = self._request_variant(turbo_spec, native_spec)
        task = self._resolve_task(
            conditioning.task,
            turbo_spec=turbo_spec,
            native_spec=native_spec,
        )
        if control is not None and task != self._control_task():
            unsupported = "keyframes" if self._control_task() == "ref2va" else "references and keyframes"
            raise OmniClientError(
                f"H3 control on this checkpoint supports {self._control_task()} only; "
                f"{unsupported} are unsupported with control"
            )
        if control is not None and continuation is not None:
            raise OmniClientError(
                "MiniMax H3 control does not support long-video continuation; use long_video_mode=full"
            )
        if control is not None and resolve_continuation_request(extra) is not None:
            raise OmniClientError(
                "MiniMax H3 control does not support continue_from: control rows describe the returned "
                "frames, not the hidden overlap that guides the continuation"
            )
        if turbo_spec is not None:
            self._validate_turbo_sampling(sampling, turbo_spec)
        if isinstance(turbo_spec, PDDSpec):
            self._validate_pdd_sampling(sampling, turbo_spec)
        if native_spec is not None:
            self._validate_native_sampling(sampling, task=task)
        if self._fasth3_checkpoint is not None:
            self._fasth3_checkpoint.check_request(
                sampling,
                step_execution=bool(self.od_config.step_execution),
            )
        if self._fasth3 is not None:
            self._fasth3.check_request(
                sampling,
                video_shift=self.default_video_shift,
                audio_shift=self.default_audio_shift,
            )
        if self._vdn is not None:
            self._vdn.check_request(sampling, task)
        pika = self._validate_pika_request(sampling, task)

        if conditioning.height % 32 or conditioning.width % 32:
            raise OmniClientError(
                f"MiniMax H3 encoder canvas must be divisible by 32, got {conditioning.width}x{conditioning.height}"
            )
        expected_latent_t = MINIMAX_H3_SHAPE_PLANNER.video_latent_t(conditioning.num_frames)
        expected_audio_t = MINIMAX_H3_SHAPE_PLANNER.audio_latent_t(conditioning.num_frames / MINIMAX_H3_FPS)
        if (conditioning.latent_t, conditioning.audio_t) != (expected_latent_t, expected_audio_t):
            raise OmniClientError(
                "MiniMax H3 encoder latent shape does not match its output frame count: "
                f"got ({conditioning.latent_t}, {conditioning.audio_t}), expected "
                f"({expected_latent_t}, {expected_audio_t})"
            )

        # keep_steps requests normalize before any continuation work: the
        # switch check front-loads in _normalize_keep_steps (which rejects
        # continue_from itself), so the resolver below never runs for a
        # keep_steps request. Opt-in requests only, with the schedule
        # resolved by the same resolver the authoritative block uses; the
        # default path keeps its original ordering. conditioning is still
        # the encoder's output here — continue_from, the one input that
        # could rewrite its canvas, is rejected inside the helper before it
        # is consumed.
        early_keep_steps = None
        if extra.get("keep_steps") is not None:
            early_base_schedule, early_num_steps = self._resolve_sigma_positions(task, sampling)
            early_keep_steps = self._normalize_keep_steps(
                sampling,
                num_steps=early_num_steps,
                base_schedule=early_base_schedule,
                task=task,
                latent_hw=(conditioning.height // 16, conditioning.width // 16),
                continuation=continuation,
            )
        conditioning, latent_continuation = self._resolve_latent_continuation(
            extra, conditioning, inherit_canvas=continuation_inherits_source_canvas(conditioning.task, sampling)
        )
        latent_suffix = self._resolve_latent_suffix(continue_into, conditioning, latent_continuation)
        # A continuation samples audio on the chain's global timeline, which may
        # differ by a rounding step from the encoder's standalone length.
        audio_t = latent_continuation.audio_t if latent_continuation is not None else conditioning.audio_t
        visual_shapes = list(conditioning.visual_condition_shapes) or None
        audio_lengths = list(conditioning.audio_condition_lengths) or None
        audio_condition = conditioning.audio_condition
        locked_audio_rows = None
        if extra.get("audio_mode", "native") == "lock_source":
            if audio_condition is None or not audio_lengths:
                raise OmniClientError("MiniMax H3 lock_source requires encoded driving audio")
            drive_t = audio_lengths[-1]
            drive = audio_condition[-2 * drive_t :].reshape(2, drive_t, 32)
            # Pad/crop each stereo channel independently; flattening first would
            # shift the right channel when the source and target lengths differ.
            fitted = drive.new_zeros((2, audio_t, 32))
            # The hidden overlap keeps the audio it continues; the driving audio starts after it.
            start = 0 if latent_continuation is None else latent_continuation.overlap_audio_t
            if latent_continuation is not None:
                fitted[:, :start] = latent_continuation.prefix.audio.permute(0, 2, 1).to(fitted)
            count = min(drive_t, audio_t - start)
            fitted[:, start : start + count] = drive[:, :count]
            locked_audio_rows = fitted.reshape(-1, 32).to(device=self.device)
            audio_condition = audio_condition[: -2 * drive_t]
            audio_condition = audio_condition if audio_condition.numel() else None
            audio_lengths = audio_lengths[:-1] or None

        latent_edit: dict[str, torch.Tensor | None] = {
            "video_edit_clean_rows": None,
            "video_edit_mask_rows": None,
            "video_edit_restore_mask_rows": None,
            "audio_edit_clean_rows": None,
            "audio_edit_mask_rows": None,
            "audio_edit_restore_mask_rows": None,
        }
        try:
            if conditioning.video_edit_clean_rows is not None:
                if conditioning.video_edit_mask is None:
                    raise ValueError("MiniMax H3 video edit rows require a mask")
                video_mask = minimax_h3_video_edit_masks(
                    conditioning.video_edit_mask,
                    latent_t=conditioning.latent_t,
                    latent_h=conditioning.height // 16,
                    latent_w=conditioning.width // 16,
                )
                latent_edit.update(
                    video_edit_clean_rows=conditioning.video_edit_clean_rows,
                    video_edit_mask_rows=video_mask.model_mask_rows,
                    video_edit_restore_mask_rows=video_mask.restore_mask_rows,
                )
            if conditioning.audio_edit_clean_rows is not None:
                if conditioning.audio_edit_mask is None:
                    raise ValueError("MiniMax H3 audio edit rows require a mask")
                audio_mask = minimax_h3_audio_edit_masks(
                    _fit_audio_t(conditioning.audio_edit_mask, audio_t, fill=1.0),
                    audio_t=audio_t,
                )
                model_mask, restore_mask = _expose_padded_audio_tail(
                    min(conditioning.audio_edit_source_t, audio_t),
                    target_audio_t=audio_t,
                    mask_rows=audio_mask.model_mask_rows,
                    restore_mask_rows=audio_mask.restore_mask_rows,
                )
                clean = conditioning.audio_edit_clean_rows.reshape(2, -1, 32)
                latent_edit.update(
                    audio_edit_clean_rows=_fit_audio_t(clean.permute(0, 2, 1), audio_t, fill=0.0)
                    .permute(0, 2, 1)
                    .reshape(-1, 32),
                    audio_edit_mask_rows=model_mask,
                    audio_edit_restore_mask_rows=restore_mask,
                )
        except ValueError as exc:
            raise OmniClientError(str(exc)) from exc

        control_rows = None
        control_scale = control["control_context_scale"] if control is not None else 1.0
        if control is not None and control_scale != 0:
            if any(block["kind"] in ("image", "video", "video_audio") for block in conditioning.guide_blocks):
                raise OmniClientError(
                    "H3 control does not support visual timeline guides; control rows cover only the target canvas"
                )
            try:
                media = {
                    role: load_control_pixels(
                        control[role],
                        height=conditioning.height,
                        width=conditioning.width,
                        num_frames=conditioning.num_frames,
                        mask=role == "mask_path",
                    )
                    if control.get(role)
                    else None
                    for role in ("control_path", "source_path", "mask_path")
                }
                with self._component_on_device(self.video_vae.encoder_component):
                    control_rows = build_control_rows(
                        media["control_path"],
                        media["source_path"],
                        media["mask_path"],
                        height=conditioning.height,
                        width=conditioning.width,
                        num_frames=conditioning.num_frames,
                        latent_shape=(
                            conditioning.latent_t,
                            conditioning.height // 16,
                            conditioning.width // 16,
                        ),
                        encode=self.video_vae.encode_control_latents,
                        device=self.device,
                    )
                self._release_stage_cache()
            except (ValueError, OSError) as exc:
                raise OmniClientError(f"Invalid H3 control media: {exc}") from exc

        self._prepare_adaln_adapter(sampling)
        base_schedule, num_steps = self._resolve_sigma_positions(task, sampling)
        use_stochastic_renoise = pika is not None or self._stochastic_sampling_for_task(task)
        if use_stochastic_renoise:
            requested_sampler = extra.get("sampler")
            if pika is None and requested_sampler not in (None, RENOISE_SAMPLER):
                raise OmniClientError(
                    f"this MiniMax H3 checkpoint uses stochastic re-noising; sampler must be "
                    f"{RENOISE_SAMPLER!r} or omitted, got {requested_sampler!r}"
                )
            sampler = RENOISE_SAMPLER
        else:
            sampler = resolve_sampler_name(extra.get("sampler"))
            if sampler != "euler" and base_schedule is not None:
                raise ValueError(
                    f"MiniMax H3 {sampler} sampling with a fixed distilled sigma schedule has not been validated; "
                    "use sampler='euler' for this schedule."
                )
        # CodeVideoModel-style early-only video conditioning: the video
        # reference conditions only the first ``keep_steps`` denoise steps;
        # the request then continues from an image-only presentation.
        # Normalization runs before the second encoder pass (see
        # _normalize_keep_steps); every restriction decidable from the
        # request config lives there, and keep_steps requests were normalized
        # before the continuation resolver above — requests without
        # keep_steps normalize to None there as well. The checks below need
        # the encoded conditioning or runtime model state and stay
        # authoritative here.
        keep_steps = early_keep_steps
        if keep_steps is not None:
            if control_rows is not None:
                raise OmniClientError("MiniMax H3 keep_steps does not support control conditioning")
            if conditioning.video_edit_clean_rows is not None or conditioning.audio_edit_clean_rows is not None:
                raise OmniClientError("MiniMax H3 keep_steps cannot be combined with latent-mask editing")
            if conditioning.audio_condition is not None or extra.get("audio_mode", "native") == "lock_source":
                raise OmniClientError("MiniMax H3 keep_steps does not support audio references in this revision")
            if conditioning.guide_blocks:
                raise OmniClientError("MiniMax H3 keep_steps does not support timeline guides")
            kinds = [str(block.get("kind")) for block in conditioning.ref_blocks]
            if sorted(kinds) != ["image"] * kinds.count("image") + ["video"]:
                raise OmniClientError(
                    "MiniMax H3 keep_steps expects image reference(s) plus exactly one silent video reference"
                )
            if conditioning.base_hidden_states is None or conditioning.base_token_tags is None:
                raise OmniClientError(
                    "MiniMax H3 keep_steps requires the encoder side to also return the image-only "
                    "presentation (base_hidden_states/base_token_tags); with a local text encoder this "
                    "is produced automatically, across a separate encoder stage see the TODO in "
                    "stage_input_processors/minimax_h3.py"
                )
        # num_steps is the length of the sequence this request denoises; FastH3 and pinned distilled
        # schedules can differ from num_inference_steps. A latent_refine pass has its own step count, which
        # this check does not cover, so step ranges together with latent_refine are rejected below; sigma
        # windows do not depend on the step count. Both execution modes reach this point before any denoise
        # forward. Step mode runs it outside the forward context, so the request's own schedule is resolved
        # against the service default; in request mode that is the schedule the runner bound.
        service = self.od_config.diffusion_attention_schedule
        attention_schedule = require_request_attention_schedule_fits(sampling, service, num_steps)
        sigma_schedule = resolve_request_attention_sigma_schedule(sampling, service)
        if (attention_schedule or sigma_schedule) and reference_isolation_enabled(self.od_config):
            raise InvalidAttentionScheduleError(
                "--kv-isolate requires a fixed attention backend; "
                "send attention_schedule=[] and attention_sigma_schedule=[]"
            )
        transformer = getattr(
            self, "transformers_ref" if task == "ref2va" and hasattr(self, "transformers_ref") else "transformer", None
        )
        cache = getattr(transformer, "adaln_cache", None)
        if keep_steps is not None and cache is not None and cache.sidecar is not None:
            raise OmniClientError("MiniMax H3 keep_steps does not support the AdaLN sidecar cache")
        if cache is not None and cache.sidecar is not None:
            mode = task
            if task == "ref2va":
                mode += "-mixed" if visual_shapes and audio_lengths else "-audio" if audio_lengths else "-image"
            try:
                cache.sidecar.check_request(
                    mode=mode,
                    num_steps=num_steps,
                    base_schedule=base_schedule,
                    flow_shift=float(extra.get("flow_shift", self.default_video_shift)),
                    audio_flow_shift=float(extra.get("audio_flow_shift", self.default_audio_shift)),
                )
            except ValueError as exc:
                logger.warning("Rejecting optional AdaLN sidecar for this schedule; using runtime cache: %s", exc)
                cache.clear()
        quality_plan = self._quality_policy.resolve(
            quality=sampling.quality,
            num_inference_steps=num_steps,
            extra_args=extra,
        )
        if quality_plan.cache_dit is not None and getattr(self, "_file_backed_offload", False):
            raise OmniClientError(
                "MiniMax H3 Cache-DiT cannot be combined with file-backed offload; use quality=lossless."
            )
        if sampler == "heun" and quality_plan.cache_dit is not None:
            raise OmniClientError("Heun requires uncached model runs; set quality=lossless")
        attention_config = getattr(self.od_config, "diffusion_attention_config", None)
        if quality_plan.cache_dit is not None and getattr(attention_config, "strategy", None) is not None:
            raise OmniClientError(
                "MiniMax H3 attention strategies do not support request cache acceleration; "
                "use quality=lossless or omit quality with cache_backend=none"
            )
        if continuation is not None and quality_plan.cache_dit is not None:
            raise OmniClientError("MiniMax H3 continuation requires uncached denoising; set quality=lossless")
        if continue_into is not None:
            self._validate_timeline_guide_sampling(sampling, task, cache_dit=quality_plan.cache_dit, variant=variant)
        if keep_steps is not None and quality_plan.cache_dit is not None:
            raise OmniClientError("MiniMax H3 keep_steps requires uncached denoising; set quality=lossless")
        if (attention_schedule or sigma_schedule) and quality_plan.cache_dit is not None:
            # Cache-DiT reuses transformer outputs across steps, so a cached residual can come from a step
            # that ran a different attention profile. Reject before its hooks are installed. An empty list
            # of one kind keeps the service default of the other, so the message names both fields.
            field = "attention_sigma_schedule" if sigma_schedule else "attention_schedule"
            raise InvalidAttentionScheduleError(
                f"{field} cannot be combined with MiniMax H3 Cache-DiT (quality=high); send quality=lossless, "
                "or attention_schedule=[] and attention_sigma_schedule=[]"
            )
        if attention_schedule and self._resolve_latent_refine(extra) is not None:
            # latent_refine runs a second denoise sequence over the tail of the sigma list. It publishes step
            # indexes from 0 and its own step count, and the schedule was checked against num_steps only. A
            # range could select a profile at another sigma position there, or fall outside the refine
            # sequence and fail in the attention layer after the first pass has run. An invalid latent_refine
            # value raises its own client error from the resolver.
            raise InvalidAttentionScheduleError(
                "attention_schedule cannot be combined with MiniMax H3 latent_refine (a latent_refine in the "
                "request, or an omitted latent_refine on a server that sets one in --additional-config): the "
                "refine pass is a second denoise sequence with its own step count; send attention_schedule=[] "
                "or latent_refine=false"
            )
        self._cache_dit_runtime.prepare(quality_plan.cache_dit)
        upscale_target = self._resolve_latent_upscale(
            extra, latent_h=conditioning.height // 16, latent_w=conditioning.width // 16
        )
        latent_refine = self._resolve_latent_refine(extra)
        if latent_refine is not None:
            if (
                control_rows is not None
                and upscale_target is not None
                and (upscale_target.height, upscale_target.width) != (conditioning.height, conditioning.width)
            ):
                raise OmniClientError(
                    "H3 control conditioning uses the first-pass canvas; latent_refine cannot change its resolution. "
                    "Disable latent_refine or keep the base canvas."
                )
            if continuation is not None:
                raise OmniClientError("MiniMax H3 latent_refine does not support latent-tail continuation")
            if latent_continuation is not None:
                # The refine pass re-denoises the whole window from the original
                # request, without the hidden prefix guide or its global offset.
                raise OmniClientError("MiniMax H3 latent_refine does not support continue_from")
            if conditioning.video_edit_clean_rows is not None or conditioning.audio_edit_clean_rows is not None:
                raise OmniClientError("MiniMax H3 latent_refine does not support latent-mask editing")
            self._validate_refine_token_budget(
                task=task,
                target=upscale_target,
                latent_t=conditioning.latent_t,
                latent_h=conditioning.height // 16,
                latent_w=conditioning.width // 16,
                audio_t=conditioning.audio_t,
                text_len=int(conditioning.hidden_states.shape[0]),
                keyframe_count=len(conditioning.keyframe_frame_indices),
                ref_blocks=list(conditioning.ref_blocks) or None,
            )
        visual_condition = conditioning.visual_condition
        ref_blocks = list(conditioning.ref_blocks) or None
        keyframe_frame_indices = list(conditioning.keyframe_frame_indices) or None
        guide_blocks = None
        frame_offset = latent_continuation.prefix.overlap_frames if latent_continuation is not None else 0
        if conditioning.guide_blocks or latent_continuation is not None or latent_suffix is not None:
            # Continuation, latent-mask editing and audio_mode=lock_source are
            # rejected by prepare_encoder_inputs before any guide is decoded;
            # guides are only produced there, from this request's extra_args.
            if conditioning.guide_blocks:
                if latent_refine is not None or upscale_target is not None:
                    raise OmniClientError("MiniMax H3 timeline guides do not support latent refine/upscale")
                self._validate_timeline_guide_sampling(
                    sampling,
                    task,
                    cache_dit=quality_plan.cache_dit,
                    variant=variant,
                )
            # A continuation's hidden prefix rides as a frame-0 guide, so its
            # request takes the guided layout; FL2VA keyframes then address the
            # returned frames after it.
            guide_blocks, visual_condition, visual_shapes, audio_condition, audio_lengths, ref_blocks = (
                self._merge_timeline_guides(
                    conditioning,
                    visual_condition,
                    visual_shapes,
                    audio_condition,
                    audio_lengths,
                    frame_offset=frame_offset,
                )
            )
            if latent_suffix is not None:
                check_suffix_guides(guide_blocks, conditioning.num_frames, latent_suffix, frame_offset=frame_offset)
        num_outputs = _resolve_minimax_h3_num_outputs(sampling.num_outputs_per_prompt)
        cache_key = extra.get(LATENT_CACHE_KEY)
        self._bind_adapter_heads(turbo_spec)
        return {
            "continuation": continuation,
            "continuation_pin": continuation_pin,
            "continue_return_overlap": continue_return_overlap,
            "latent_continuation": latent_continuation,
            "latent_suffix": latent_suffix,
            "latent_cache_key": cache_key if isinstance(cache_key, str) else None,
            "task": task,
            "control_rows": control_rows,
            "control_context_scale": control_scale,
            "latent_upscale": upscale_target,
            "latent_refine": latent_refine,
            "keyframe_images": [],
            "height": conditioning.height,
            "width": conditioning.width,
            "num_frames": conditioning.num_frames,
            "latent_t": conditioning.latent_t,
            "latent_h": conditioning.height // 16,
            "latent_w": conditioning.width // 16,
            "audio_t": audio_t,
            "text_embeddings": conditioning.hidden_states.to(device=self.device, dtype=torch.bfloat16),
            "text_tags": conditioning.token_tags.to(device=self.device, dtype=torch.long),
            "visual_condition": (visual_condition.to(device=self.device) if visual_condition is not None else None),
            "visual_condition_shape": visual_shapes[0] if visual_shapes and len(visual_shapes) == 1 else None,
            "audio_condition": (audio_condition.to(device=self.device) if audio_condition is not None else None),
            "ref_audio_t": audio_lengths[0] if audio_lengths and len(audio_lengths) == 1 else None,
            "ref_blocks": ref_blocks,
            "visual_condition_shapes": visual_shapes,
            "audio_condition_lengths": audio_lengths,
            "locked_audio_rows": locked_audio_rows,
            "keyframe_frame_indices": keyframe_frame_indices,
            "guide_blocks": guide_blocks,
            "pad_seq_len": _resolve_pad_seq_len(extra.get("pad_seq_len")),
            "seed": int(sampling.seed if sampling.seed is not None else 42),
            "sampler": sampler,
            "num_steps": num_steps,
            "video_shift": (
                PIKA_VIDEO_SHIFT if pika is not None else float(extra.get("flow_shift", self.default_video_shift))
            ),
            "audio_shift": (
                PIKA_AUDIO_SHIFT if pika is not None else float(extra.get("audio_flow_shift", self.default_audio_shift))
            ),
            "base_schedule": base_schedule,
            "keep_steps": keep_steps,
            "base_text_embeddings": (
                conditioning.base_hidden_states.to(device=self.device, dtype=torch.bfloat16)
                if keep_steps is not None and conditioning.base_hidden_states is not None
                else None
            ),
            "base_text_tags": (
                conditioning.base_token_tags.to(device=self.device, dtype=torch.long)
                if keep_steps is not None and conditioning.base_token_tags is not None
                else None
            ),
            "num_outputs": num_outputs,
            "preencode_mp4": bool(extra.get("preencode_mp4", False)),
            "preencode_batch_frames": (
                normalize_preencode_batch_frames(extra.get("preencode_batch_frames", 17))
                if extra.get("preencode_mp4", False)
                else 17
            ),
            "video_codec_options": normalize_video_codec_options(
                extra.get("video_codec_options", {"preset": "ultrafast", "threads": "0"})
                if extra.get("preencode_mp4", False)
                else None
            ),
            **latent_edit,
        }

    def _regenerate_silence_rows(self, num_frames: int, audio_t: int) -> torch.Tensor:
        """Encoded stereo silence, the audio the release's refiner conditions on.

        The last encoding is reused only for the same clip length; it is kept on
        the CPU in FP32, and callers place it where they need it.
        """
        key = (num_frames, audio_t)
        cached = getattr(self, "_regenerate_silence", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        samples_per_latent = MINIMAX_H3_AUDIO_SAMPLE_RATE // MINIMAX_H3_SHAPE_PLANNER.audio_latent_t(1.0)
        samples = audio_t * samples_per_latent
        with self._component_on_device(self.audio_vae):
            rows, encoded_t = self.audio_vae.encode_waveform(torch.zeros(2, samples), MINIMAX_H3_AUDIO_SAMPLE_RATE)
        if encoded_t != audio_t:
            raise RuntimeError(f"encoded silence has {encoded_t} audio latents, the canvas {audio_t}")
        self._regenerate_silence = (key, rows.to(device="cpu", dtype=torch.float32))
        return self._regenerate_silence[1]

    def _prepare_regenerate_inputs(
        self,
        conditioning: MiniMaxH3EncoderConditioning,
        sampling: Any,
    ) -> dict[str, Any]:
        """Turn an encoded draft into an Open-H3-Regenerate refine pass.

        The draft arrives as latent-edit source rows under an all-keep mask (see
        ``prepare_encoder_inputs``) and skips the first denoise pass: it is
        upscaled and refined directly. The refiner conditions on encoded
        silence, as the release does; the output keeps the draft's own audio
        when it has a track.
        """
        extra = sampling.extra_args or {}
        if self._regenerate is None:
            raise OmniClientError(
                "regenerate needs a server started with --lora-path pointing at an Open-H3-Regenerate release"
            )
        if extra.get("regenerate") is not True:
            raise OmniClientError(
                "this server regenerates drafts only; send the draft as source_video with regenerate=true "
                "(extra_params over HTTP)"
            )
        if self.od_config.step_execution:
            raise OmniClientError("Open-H3-Regenerate does not support step execution")
        if resolve_continuation_request(extra) is not None:
            raise OmniClientError("Open-H3-Regenerate does not support continue_from")
        if extra.get(LATENT_CACHE_KEY) is not None:
            # The 2K output leaves the base canvas a later continue_from would need.
            raise OmniClientError("Open-H3-Regenerate outputs are not cached for continue_from; drop latent_cache_key")
        if not self.load_vae_encoder:
            raise OmniClientError("Open-H3-Regenerate needs a local VAE encoder")
        num_steps = self._regenerate.check_request(sampling)
        if conditioning.task not in REGENERATE_SUPPORTED_TASKS:
            raise OmniClientError(f"Open-H3-Regenerate refines T2VA drafts, got task={conditioning.task!r}")
        return self._prepare_refinement_inputs(conditioning, sampling, num_steps=num_steps)

    def _prepare_refinement_inputs(
        self,
        conditioning: MiniMaxH3EncoderConditioning,
        sampling: Any,
        *,
        num_steps: int,
        output_size: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        extra = sampling.extra_args or {}
        source = conditioning.video_edit_clean_rows
        if source is None or conditioning.video_edit_mask is None or bool(conditioning.video_edit_mask.any()):
            raise OmniClientError("Open-H3-Regenerate needs the draft as source_video and no video_noise_mask")
        if conditioning.audio_edit_mask is not None and bool(conditioning.audio_edit_mask.any()):
            raise OmniClientError("Open-H3-Regenerate does not take an audio_noise_mask")
        if (
            conditioning.visual_condition is not None
            or conditioning.audio_condition is not None
            or conditioning.ref_blocks
            or conditioning.guide_blocks
        ):
            raise OmniClientError("Open-H3-Regenerate takes a prompt and the draft only")

        latent_t, latent_h, latent_w = conditioning.latent_t, conditioning.height // 16, conditioning.width // 16
        video_latent = minimax_h3_unpatchify_video_tokens(
            source.to(device=self.device, dtype=torch.float32),
            latent_shape=(latent_t, latent_h // 2, latent_w // 2, 24),
            patch_size=(1, 2, 2),
        )
        silence = self._regenerate_silence_rows(conditioning.num_frames, conditioning.audio_t)
        audio_latent = minimax_h3_unpack_audio_tokens(silence, audio_t=2 * conditioning.audio_t, audio_channel=2)
        draft_audio = conditioning.audio_edit_clean_rows
        if draft_audio is not None:
            draft_audio = minimax_h3_unpack_audio_tokens(
                draft_audio.float(), audio_t=2 * conditioning.audio_t, audio_channel=2
            )
        upscale_extra = (
            extra if extra.get("latent_upscale") is not None else {"latent_upscale": REGENERATE_DEFAULT_UPSCALE}
        )
        if output_size is not None:
            upscale_extra = {"latent_upscale": {"width": output_size[0], "height": output_size[1], "align": 32}}
        target = self._resolve_latent_upscale(upscale_extra, latent_h=latent_h, latent_w=latent_w)
        if target is not None and (target.latent_height % 2 or target.latent_width % 2):
            # Regenerate always refines the upscaled draft, which patchifies 2x2.
            raise OmniClientError(
                "Open-H3-Regenerate refines the upscaled draft, so latent_upscale must give a latent height and "
                "width divisible by 2 (32 pixels); use align=32 or a compatible target size"
            )
        blocks = None
        crop_top = 0
        if output_size is not None:
            width, height = output_size
            if target is None or target.width != width or target.height < height:
                raise OmniClientError("IC cannot prepare the requested output canvas")
            crop_top = (target.height - height) // 2
            blocks = [
                {"kind": "video", "latent_t": latent_t, "latent_h": latent_h, "latent_w": latent_w, "ref_audio_t": 0}
            ]
        self._validate_refine_token_budget(
            task=conditioning.task,
            target=target,
            latent_t=latent_t,
            latent_h=latent_h,
            latent_w=latent_w,
            audio_t=conditioning.audio_t,
            text_len=int(conditioning.hidden_states.shape[0]),
            keyframe_count=0,
            ref_blocks=blocks,
        )
        quality_plan = self._quality_policy.resolve(
            quality=sampling.quality,
            num_inference_steps=num_steps,
            extra_args=extra,
        )
        if quality_plan.cache_dit is not None:
            raise OmniClientError("Open-H3-Regenerate requires uncached denoising; set quality=lossless")
        cache_backend = str(self.od_config.cache_backend or "none").lower()
        if cache_backend not in ("none", "cache_dit"):
            raise OmniClientError(f"Open-H3-Regenerate does not support --cache-backend {cache_backend}")
        self._cache_dit_runtime.prepare(None)
        self._prepare_adaln_adapter(sampling)
        return {
            "continuation": None,
            "control_rows": None,
            "control_context_scale": 1.0,
            "regenerate_source": (video_latent, audio_latent),
            "regenerate_output_audio": draft_audio.to(device=self.device) if draft_audio is not None else None,
            "crop_top": crop_top,
            "task": conditioning.task,
            "latent_upscale": target,
            "latent_refine": MiniMaxH3LatentRefineSpec(strength=1.0),
            "keyframe_images": [],
            "height": conditioning.height,
            "width": conditioning.width,
            "num_frames": conditioning.num_frames,
            "latent_t": latent_t,
            "latent_h": latent_h,
            "latent_w": latent_w,
            "audio_t": conditioning.audio_t,
            "text_embeddings": conditioning.hidden_states.to(device=self.device, dtype=torch.bfloat16),
            "text_tags": conditioning.token_tags.to(device=self.device, dtype=torch.long),
            "visual_condition": source.to(device=self.device) if blocks else None,
            "visual_condition_shape": (latent_t, latent_h, latent_w) if blocks else None,
            "audio_condition": None,
            "ref_audio_t": None,
            "ref_blocks": blocks,
            "visual_condition_shapes": [(latent_t, latent_h, latent_w)] if blocks else None,
            "audio_condition_lengths": None,
            "locked_audio_rows": silence.to(device=self.device),
            "keyframe_frame_indices": None,
            "guide_blocks": None,
            "pad_seq_len": None,
            "seed": int(sampling.seed if sampling.seed is not None else 42),
            "sampler": "euler",
            "num_steps": num_steps,
            "video_shift": self._regenerate.video_shift if blocks else REGENERATE_VIDEO_SHIFT,
            "audio_shift": self.default_audio_shift,
            "base_schedule": (
                self._regenerate.schedule(num_steps) if blocks else regenerate_schedule(num_steps)
            ).base_schedule,
            "num_outputs": _resolve_minimax_h3_num_outputs(sampling.num_outputs_per_prompt),
            "preencode_mp4": bool(extra.get("preencode_mp4", False)),
            "preencode_batch_frames": (
                normalize_preencode_batch_frames(extra.get("preencode_batch_frames", 17))
                if extra.get("preencode_mp4", False)
                else 17
            ),
            "video_codec_options": normalize_video_codec_options(
                extra.get("video_codec_options", {"preset": "ultrafast", "threads": "0"})
                if extra.get("preencode_mp4", False)
                else None
            ),
            "video_edit_clean_rows": None,
            "video_edit_mask_rows": None,
            "video_edit_restore_mask_rows": None,
            "audio_edit_clean_rows": None,
            "audio_edit_mask_rows": None,
            "audio_edit_restore_mask_rows": None,
        }

    def _shared_cached_clip(self, key: str) -> CachedClip | None:
        clip = self._latent_clip_cache.get(key)
        group, _, world_size = _dit_cpu_rank_world()
        if world_size == 1 or self._latent_clip_cache.directory is None:
            return clip
        held = torch.tensor([clip is not None], dtype=torch.int32)
        dist.all_reduce(held, op=dist.ReduceOp.MIN, group=group)
        return clip if held.item() else None

    def _resolve_latent_continuation(
        self,
        extra: Mapping[str, Any],
        conditioning: MiniMaxH3EncoderConditioning,
        *,
        inherit_canvas: bool,
    ) -> tuple[MiniMaxH3EncoderConditioning, LatentContinuation | None]:
        """Hide the cached tail of ``extra['continue_from']`` in front of the encoded window.

        With ``inherit_canvas`` (an unsized T2VA continuation) the encoder's
        16:9 canvas is provisional and the source clip's replaces it. Of the
        encoder outputs only timeline-guide frames depend on that canvas: T2VA
        has no image references, and the text and the frame and audio lengths do
        not. Sequence lengths, RoPE grids and step chunks are all derived from
        the returned canvas.
        """
        request = resolve_continuation_request(extra)
        if request is None:
            return conditioning, None
        clip = self._shared_cached_clip(request.source)
        if clip is None:
            raise OmniClientError(
                f"MiniMax H3 has no cached latents for continue_from={request.source!r}; "
                "the video is unknown, was not generated by this server, or was evicted"
            )
        if inherit_canvas:
            height, width = (int(size) * 16 for size in clip.video.shape[-2:])
            if (height, width) != (conditioning.height, conditioning.width):
                if any(block["kind"] != "audio" for block in conditioning.guide_blocks):
                    raise OmniClientError(
                        "MiniMax H3 timeline guides with continue_from need a size or aspect_ratio "
                        "matching the source video"
                    )
                conditioning = replace(conditioning, height=height, width=width)
        return conditioning, plan_latent_continuation(
            clip,
            request,
            num_frames=conditioning.num_frames,
            latent_h=conditioning.height // 16,
            latent_w=conditioning.width // 16,
        )

    def _resolve_latent_suffix(
        self,
        request: ContinuationRequest | None,
        conditioning: MiniMaxH3EncoderConditioning,
        latent_continuation: LatentContinuation | None,
    ) -> LatentSuffix | None:
        """Plan the ``continue_into`` tail of this request's window, or ``None`` without ``request``.

        The next clip is looked up as a ``continue_from`` source is: every DiT
        rank must hold it or reload it from ``latent_cache_dir``. The window
        starts at ``latent_continuation``'s prefix, or at frame 0 for a chain's
        first clip.

        Raises:
            OmniClientError: a DiT rank lacks the clip, or ``plan_latent_suffix``
                refuses it.
        """
        if request is None:
            return None
        clip = self._shared_cached_clip(request.source)
        if clip is None:
            raise OmniClientError(
                f"MiniMax H3 has no cached latents for continue_into={request.source!r}; "
                "the video is unknown, was not generated by this server, or was evicted"
            )
        prefix = None if latent_continuation is None else latent_continuation.prefix
        return plan_latent_suffix(
            clip,
            request,
            start_frame=0 if prefix is None else prefix.start_frame,
            num_frames=conditioning.num_frames,
            head_frames=0 if prefix is None else prefix.overlap_frames,
            latent_h=conditioning.height // 16,
            latent_w=conditioning.width // 16,
        )

    def _validate_timeline_guide_sampling(
        self,
        sampling: Any,
        task: str,
        *,
        cache_dit: Any,
        variant: H3Variant,
    ) -> None:
        """Guides are clean rows, so they need uncached denoising and weights that take them."""
        if cache_dit is not None:
            raise OmniClientError("MiniMax H3 timeline guides require cache-free execution; use quality=lossless")
        cache_backend = str(self.od_config.cache_backend or "none").lower()
        if cache_backend not in ("none", "cache_dit"):
            raise OmniClientError("MiniMax H3 timeline guides do not support cache acceleration")
        if variant.guides_unsupported is not None:
            raise OmniClientError(variant.guides_unsupported)
        if self._fixed_startup_lora is not None and self._active_lora_adapters(sampling):
            raise OmniClientError("MiniMax H3 timeline guides do not support active LoRA with startup-merge")

    def _merge_timeline_guides(
        self,
        conditioning: MiniMaxH3EncoderConditioning,
        visual_condition: torch.Tensor | None,
        visual_shapes: list[tuple[int, int, int]] | None,
        audio_condition: torch.Tensor | None,
        audio_lengths: list[int] | None,
        *,
        frame_offset: int = 0,
    ) -> tuple[
        list[dict[str, Any]],
        torch.Tensor | None,
        list[tuple[int, int, int]] | None,
        torch.Tensor | None,
        list[int] | None,
        list[dict[str, Any]] | None,
    ]:
        """Put guide rows ahead of reference rows for each modality.

        FL2VA keyframes become trailing still-image guides, so a guided request
        packs every clean visual condition through one block layout. Their
        indices address the returned frames, after ``frame_offset`` hidden ones.
        """
        guide_blocks = [dict(block) for block in conditioning.guide_blocks]
        guide_shapes = [
            (int(block["latent_t"]), int(block["latent_h"]), int(block["latent_w"]))
            for block in guide_blocks
            if block["kind"] != "audio"
        ]
        guide_lengths = [
            int(block["ref_audio_t"]) for block in guide_blocks if block["kind"] in ("audio", "video_audio")
        ]
        ref_blocks = list(conditioning.ref_blocks)
        if conditioning.task == "fl2va":
            for index, shape in zip(conditioning.keyframe_frame_indices, visual_shapes or (), strict=True):
                guide_blocks.append(
                    {
                        "kind": "image",
                        "frame_index": resolve_guide_start(
                            window_frame_index(int(index), frame_offset), conditioning.num_frames
                        ),
                        "latent_h": shape[1],
                        "latent_w": shape[2],
                    }
                )
            ref_blocks = []
        visual_parts = [
            part.to(device=self.device)
            for part in (conditioning.guide_visual_condition, visual_condition)
            if part is not None
        ]
        audio_parts = [
            part.to(device=self.device)
            for part in (conditioning.guide_audio_condition, audio_condition)
            if part is not None
        ]
        return (
            guide_blocks,
            torch.cat(visual_parts) if visual_parts else None,
            (guide_shapes + list(visual_shapes or ())) or None,
            torch.cat(audio_parts) if audio_parts else None,
            (guide_lengths + list(audio_lengths or ())) or None,
            ref_blocks or None,
        )

    @staticmethod
    def _denoise_kwargs(context: dict[str, Any]) -> dict[str, Any]:
        """Select the denoise-input arguments from a prepared request context.

        The keep_steps family is optional by construction: the regenerate and
        controlnet paths build contexts without it, and `_build_denoise_inputs`
        reads a missing key the same as an explicit "no base branch", so those
        keys are fetched leniently while the required whitelist stays strict.
        """
        return {
            **{key: context[key] for key in _MINIMAX_H3_DENOISE_INPUT_KEYS},
            "keep_steps": context.get("keep_steps"),
            "base_text_embeddings": context.get("base_text_embeddings"),
            "base_text_tags": context.get("base_text_tags"),
            "sampler": context.get("sampler", "euler"),
        }

    def _record_component_quantization(
        self, component: str, quant_config: QuantizationConfig | None
    ) -> QuantizationConfig | None:
        name = None if quant_config is None else quant_config.get_name()
        self.__dict__.setdefault("_component_quantization", {})[component] = name
        return quant_config

    def execution_runtime_facts(self) -> dict[str, Any]:
        """Execution summary facts the config and weights do not show: checkpoint-shipped quantization
        (FastH3 FP8/NVFP4), the AdaLN cache (on by default), and the VAE decode precision."""
        facts: dict[str, Any] = {"component_quantization": dict(self.__dict__.get("_component_quantization", {}))}
        adaln_cache = getattr(getattr(self, "transformer", None), "adaln_cache", None)
        if adaln_cache is not None:
            facts["adaln_cache"] = adaln_cache.max_bytes > 0
        video_vae = getattr(self, "video_vae", None)
        if video_vae is not None:
            facts["compute_dtypes"] = {"video_vae_decode": str(video_vae.decode_dtype).removeprefix("torch.")}
            from vllm_omni.diffusion.models.minimax_h3.vae_nvfp4 import PackedNVFP4Linear

            if any(isinstance(module, PackedNVFP4Linear) for module in video_vae.modules()):
                facts["video_vae_decoder"] = "nvfp4"
        return facts

    @torch.no_grad()
    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        """Denoise and cache the batch's single request, then decode it or hand its latents to the decoder stage.

        Open-H3-Regenerate requests start from their encoded draft; requests
        with in-request windows, a ``continue_from`` prefix or a
        ``continue_into`` suffix are sampled by :func:`diffuse_continuation`,
        others by :meth:`diffuse`. The first output's latents are cached under
        ``latent_cache_key`` before any upscale.

        Raises:
            OmniClientError, ValueError: more than one prompt, or a request the
                pipeline refuses.
        """
        if len(request.prompts) != 1:
            raise OmniClientError("MiniMax H3 supports one request at a time")
        check_request_cancellation()
        context = self._prepare_request_inputs(
            request.prompts[0],
            request.sampling_params,
        )
        check_request_cancellation()
        denoise_kwargs = self._denoise_kwargs(context)
        num_outputs = context["num_outputs"]
        upscale_target = context.get("latent_upscale")
        latent_refine = context.get("latent_refine")
        height, width = _minimax_h3_output_canvas(context, upscale_target)
        crop_top = context.get("crop_top", 0)
        latent_continuation = context.get("latent_continuation")
        prefix = None if latent_continuation is None else _device_prefix(latent_continuation, self.device)
        latent_suffix = context.get("latent_suffix")
        suffix = None if latent_suffix is None else _device_suffix(latent_suffix, self.device)
        trim = _continuation_trim(latent_continuation, context.get("continue_return_overlap", False))
        videos = []
        audios = []
        # Each seed appends one count on the output owner and none on peers;
        # decode_to_mp4 rejects multiple MP4 outputs for a single seed.
        frame_counts = []
        regenerate_source = context.get("regenerate_source")
        if regenerate_source is not None and upscale_target is not None:
            # The draft is the same for every seed and the upscale deterministic:
            # upscale it once; only the refine pass below depends on the seed.
            regenerate_source = (self._upscaled_latent(regenerate_source[0], upscale_target), regenerate_source[1])
        for output_index, output_seed in enumerate(_minimax_h3_output_seeds(context["seed"], num_outputs)):
            check_request_cancellation()
            output_kwargs = {**denoise_kwargs, "seed": output_seed}
            if regenerate_source is not None:
                # Open-H3-Regenerate starts from the encoded draft, not noise.
                video_latent, audio_latent = regenerate_source
            elif context.get("continuation") is None and prefix is None and suffix is None:
                video_latent, audio_latent = self.diffuse(
                    **output_kwargs,
                    request_context=context,
                )
            else:
                # A continued request is one window behind its hidden prefix,
                # or long-video windows whose first one starts behind it.
                window_frames, overlap_frames = context.get("continuation") or (
                    context["num_frames"],
                    prefix.overlap_frames if prefix is not None else suffix.overlap_frames,
                )
                video_latent, audio_latent = diffuse_continuation(
                    self.diffuse,
                    output_kwargs,
                    window_frames=window_frames,
                    overlap_frames=overlap_frames,
                    text_conditioning=context.get("continuation_text_conditioning"),
                    prefix=prefix,
                    # Ref2VA appends each tail as a latent_guide reference.
                    timeline_guides=continuation_uses_timeline_guides(context["task"]),
                    pin=context.get("continuation_pin", "none"),
                    suffix=suffix,
                )
            check_request_cancellation()
            # Continuations stay on the base canvas, so an upscaled clip is cached
            # before the upscale; otherwise cache what the client receives.
            cache_clip = output_index == 0 and context.get("latent_cache_key") is not None
            if cache_clip and upscale_target is not None:
                self._cache_clip_latents(context, video_latent, audio_latent)
            if upscale_target is not None and regenerate_source is None:
                video_latent = self._upscaled_latent(video_latent, upscale_target)
            if latent_refine is not None:
                video_latent, audio_latent = self._refined_latents(
                    video_latent,
                    audio_latent,
                    context=context,
                    seed=output_seed,
                )
            if cache_clip and upscale_target is None:
                self._cache_clip_latents(context, video_latent, audio_latent)
            if context.get("regenerate_output_audio") is not None:
                audio_latent = context["regenerate_output_audio"]
            if not self.load_vae_decoder:
                videos.append(video_latent)
                audios.append(audio_latent)
                continue
            with self._file_backed_vaes():
                if context["preencode_mp4"]:
                    videos.append(
                        self.decode_to_mp4(
                            video_latent,
                            audio_latent,
                            height=height,
                            width=width,
                            crop_top=crop_top,
                            video_codec_options=context["video_codec_options"],
                            batch_frames=context["preencode_batch_frames"],
                            frame_counts=frame_counts,
                            trim=trim,
                        )
                    )
                    audios.append(None)
                else:
                    video, audio = self.decode(
                        video_latent,
                        audio_latent,
                        height=height + 2 * crop_top,
                        width=width,
                    )
                    if crop_top:
                        video = video[..., crop_top : crop_top + height, :]
                    if trim is not None:
                        # Decode keeps the real tail as causal context; return only new frames.
                        video, audio = trim_decoded_overlap(video, audio, **trim)
                    # Rebind rather than append the expression: the local would
                    # otherwise keep the decoded frames' device storage alive for the
                    # rest of the iteration, and the next seed's diffuse() -- the DiT
                    # reload this release exists to make room for -- runs before the
                    # loop rebinds it. post_decode() rebinds for the same reason.
                    video = self._offload_model_cpu_stage_output(_prepare_minimax_h3_video_output(video))
                    videos.append(video)
                    # The FP32 decoded frames are quantized into the appended uint8
                    # tensor; drop the reference and return the idle pages instead of
                    # holding them through the next output's denoise/decode.
                    del video
                    self._release_stage_cache()
                    audios.append(audio)
        if not self.load_vae_decoder:
            return self._decoder_stage_output(
                videos, audios, {**context, "height": height, "width": width, "trim": trim}
            )
        if videos and isinstance(videos[0], bytes):
            video = videos[0] if len(videos) == 1 else videos
            audio = None
        else:
            video = videos[0] if len(videos) == 1 else torch.cat(videos, dim=0)
            audio = audios[0] if len(audios) == 1 else torch.cat(audios, dim=0)
        return DiffusionOutput(
            output=(
                _MiniMaxH3EncodedOutput(video=video, frame_counts=frame_counts) if frame_counts else (video, audio)
            ),
            video_output_index=0 if isinstance(video, torch.Tensor) else None,
            post_process_func=get_minimax_h3_post_process_func(self.od_config),
            stage_durations=(self.stage_durations if hasattr(self, "_stage_durations") else {}),
            execution_facts=_minimax_h3_execution_facts(height, width, context),
        )

    def _cache_clip_latents(
        self,
        context: Mapping[str, Any],
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
    ) -> None:
        """Keep a finished clip's base-canvas latents for later continue_from and continue_into requests."""
        continuation = context.get("latent_continuation")
        self._latent_clip_cache.put(
            context["latent_cache_key"],
            CachedClip(
                video=video_latent.detach().to("cpu", copy=True),
                audio=audio_latent.detach().to("cpu", copy=True),
                # A continued clip starts with the tail it repeats.
                start_frame=continuation.prefix.start_frame if continuation is not None else 0,
                num_frames=context["num_frames"],
                overlap_frames=continuation.prefix.overlap_frames if continuation is not None else 0,
            ),
        )

    def _decoder_stage_output(
        self,
        video_latents: list[torch.Tensor],
        audio_latents: list[torch.Tensor],
        shape: dict[str, Any],
    ) -> DiffusionOutput:
        # Move latents to CPU at the process boundary; the decoder owns its parallel group.
        decode_options = {
            "height": shape["height"],
            "width": shape["width"],
            "preencode_mp4": shape.get("preencode_mp4", False),
            "video_codec_options": shape.get("video_codec_options"),
            "preencode_batch_frames": shape.get("preencode_batch_frames", 17),
            "trim": shape.get("trim"),
        }
        return DiffusionOutput(
            output={
                "payload": {"trajectory": {"latents": {"video": video_latents, "audio": audio_latents}}},
                "metadata": {"minimax_h3_decode": decode_options},
            },
            to_cpu=True,
            stage_durations=(self.stage_durations if hasattr(self, "_stage_durations") else {}),
        )

    # ------------------------------------------------------------------
    # Step-wise execution (continuous batching)
    # ------------------------------------------------------------------

    @staticmethod
    def _packed_batch_supported(transformer: MiniMaxH3DiTModel) -> bool:
        """Whether every attention in this DiT honors multi-document cu_seqlens.

        A packed batch is only isolated if *all* of them do: the token refiner
        runs under its own attention role and can resolve to a different backend
        from the DiT blocks. Ring sequence parallelism dispatches through
        ``RingParallelAttention``, whose kernels ignore the packed
        ``cu_seqlens`` metadata regardless of the configured backend; packing
        multiple requests under ring would let attention cross document
        boundaries, so any layer running ring disqualifies the batch.

        The gate probes a per-backend capability rather than a fixed backend
        name: FLASH_ATTN, for example, only isolates arbitrary N-document
        packed cu_seqlens on CUDA/ROCm/MUSA. Its NPU path only accepts a
        ``[real, pad]`` two-document layout and its XPU path ignores
        cu_seqlens outright — either would silently attend across request
        boundaries.
        """
        attentions = [module for module in transformer.modules() if isinstance(module, MiniMaxH3Attention)]
        if not attentions:
            return False
        # Each layer is checked against the backend it runs under the published progress: inside a
        # scheduled step that is the step's candidate, otherwise the baseline.
        return all(
            _attention_isolates_packed_requests(module.attention, module.attention.effective_attention()[1])
            for module in attentions
        )

    def prepare_encode(self, state: StepRequestState, **kwargs: Any) -> StepRequestState:
        """Run every request-level stage once and seed the per-request step state."""
        del kwargs
        # Two request-mode features have no place in the shared step contract:
        # a request state carries exactly one latent tensor, and distributed
        # layerwise offload streams the DiT around one whole denoise loop rather
        # than around a single scheduler-driven step.
        num_outputs = _resolve_minimax_h3_num_outputs(state.sampling.num_outputs_per_prompt)
        if num_outputs != 1:
            raise OmniClientError(
                f"MiniMax H3 step execution produces one output per request, got num_outputs_per_prompt={num_outputs}"
            )
        if getattr(self, "_dlo_residency_controller", None) is not None or (
            (od_config := getattr(self, "od_config", None)) is not None
            and resolve_offload_strategy(od_config)
            in (OffloadStrategy.DISTRIBUTED_LAYER_WISE, OffloadStrategy.SUBMODULE)
        ):
            raise ValueError(
                "MiniMax H3 step execution is not compatible with distributed layerwise offload or submodule offload; "
                "the offload residency window spans a whole denoise loop, so per-step streaming would "
                "reload the DiT every step. Drop --step-execution or the offload flag."
            )
        # Request-scoped Cache-DiT (quality=high) mutates hook state on the
        # shared transformer rather than on ``StepRequestState``. In step mode
        # two requests can interleave denoise steps, or be co-batched into a
        # single forward, and the second one would then re-enter the DiT with
        # cache buffers shaped for the first. Reject the profile here rather
        # than let it corrupt outputs at runtime; startup-configured Cache-DiT
        # is already blocked in ``DiffusionModelRunner.execute_stepwise``.
        if getattr(state.sampling, "quality", None) == "high":
            raise OmniClientError(
                "MiniMax H3 step execution does not support the high-quality Cache-DiT profile "
                "(quality=high); its hooks live on the shared transformer, so interleaved or "
                "co-batched requests would reuse incompatible cache state. Drop --step-execution "
                "or omit quality=high."
            )
        # A refine pass is a second denoise loop, at its own resolution and over
        # its own truncated schedule. The step contract gives the scheduler one
        # latent and one schedule per request, so there is nowhere to put it.
        # Latent upscaling alone has no such problem and stays supported: it
        # runs once in ``post_decode``.
        if self._resolve_latent_refine(getattr(state.sampling, "extra_args", None) or {}) is not None:
            raise OmniClientError(
                "MiniMax H3 step execution does not support latent_refine; it is a second denoise "
                "loop and the step contract carries one schedule per request. Drop --step-execution, "
                "or keep latent_upscale without latent_refine."
            )
        context = self._prepare_request_inputs(
            state.prompt,
            state.sampling,
        )
        denoise_kwargs = self._denoise_kwargs(context)
        continuation = context.get("latent_continuation")
        prefix = None if continuation is None else _device_prefix(continuation, self.device)
        if prefix is not None:
            # One window behind the hidden prefix, on the chain's global clock.
            denoise_kwargs = window_args(
                denoise_kwargs,
                ContinuationWindow(
                    prefix.start_frame, prefix.start_frame + context["num_frames"], prefix.overlap_frames
                ),
                video_tail=prefix.video,
                audio_tail=prefix.audio,
                timeline_guide=True,
                audio_origin=_audio_t(prefix.start_frame),
                pin=context.get("continuation_pin", "none"),
            )
        inputs = self._build_denoise_inputs(
            **denoise_kwargs,
            precomputed_initial_noise=context.pop("precomputed_initial_noise", None) if prefix is None else None,
            precomputed_visual_condition_noise=(
                context.pop("precomputed_visual_condition_noise", None) if prefix is None else None
            ),
        )

        sigmas_video = inputs["sigmas_video"]
        sigmas_audio = inputs["sigmas_audio"]
        if len(sigmas_video) < 2:
            raise OmniClientError(
                f"MiniMax H3 step execution needs at least one denoise step, got num_inference_steps="
                f"{len(sigmas_video) - 1}"
            )

        branch = inputs["branch"]
        video_rows, audio_rows = minimax_h3_prepare_denoise_rows(
            positive=branch,
            initial_video_rows=inputs["video_rows"],
            initial_audio_rows=inputs["audio_rows"],
            keyframe_cond_rows=inputs["cond_anchor"],
            audio_ref_rows=inputs["audio_anchor"],
            device=self.device,
        )

        # The denoise loop consumes sigma pairs, so the schedule carries one more
        # point than there are steps. ``timesteps`` holds the video branch because
        # the shared contract gives a request exactly one timestep sequence; the
        # audio schedule rides along in ``extra``.
        state.timesteps = torch.tensor(
            [1.0 - sigma for sigma in sigmas_video[:-1]],
            dtype=torch.float32,
            device=self.device,
        )
        state.step_index = 0
        # Video rows are the batched tensor the runner slices per request; audio
        # rows have a different width, so they stay request-private.
        state.latents = video_rows
        state.do_true_cfg = False  # H3 checkpoints are CFG-distilled.
        state.extra.update(
            {
                _STEP_BRANCH: branch,
                _STEP_TRANSFORMER: self._transformer_for_task(context["task"]),
                _STEP_AUDIO_ROWS: audio_rows,
                _STEP_SAMPLER: inputs.get("sampler", "euler"),
                _STEP_SAMPLING_STATE: SamplingState(
                    (video_rows[branch.update_mask_dev], audio_rows[branch.audio_update_mask_dev]),
                    (sigmas_video, sigmas_audio),
                    history=inputs.get("noise_source"),
                ),
                _STEP_VIDEO_EDIT: inputs.get("video_edit"),
                _STEP_AUDIO_EDIT: inputs.get("audio_edit"),
                _STEP_PINS: inputs.get("pins"),
                _STEP_SHAPE: {
                    "height": context["height"],
                    "width": context["width"],
                    "latent_t": context["latent_t"],
                    "latent_h": context["latent_h"],
                    "latent_w": context["latent_w"],
                    "audio_t": context["audio_t"],
                    "preencode_mp4": context.get("preencode_mp4", False),
                    "preencode_batch_frames": context.get("preencode_batch_frames", 17),
                    "video_codec_options": context.get("video_codec_options"),
                    "latent_upscale": context.get("latent_upscale"),
                    "latent_continuation": context.get("latent_continuation"),
                    "continue_return_overlap": context.get("continue_return_overlap", False),
                    "latent_cache_key": context.get("latent_cache_key"),
                    "num_frames": context["num_frames"],
                    "video_shift": context.get("video_shift"),
                    "audio_shift": context.get("audio_shift"),
                },
            }
        )
        return state

    def denoise_step(
        self,
        input_batch: InputBatch,
        *,
        states: Sequence[StepRequestState] | None = None,
    ) -> dict[str, Exception | None]:
        """Let each algorithm own all predictions for one complete sampler step.

        Compatible requests share packed model evaluations, including Heun's
        correction sub-batch. Failed groups do not commit latents or history.
        A packed evaluation keeps one attention document per request; backends
        that ignore ``cu_seqlens`` fall back to one forward per request. Under a
        bound attention schedule, requests pack only when they carry the same
        schedule and sit at the same progress, so all of them select one
        profile whose backends isolate packed requests; otherwise each request
        runs its own forward under its own step, sigma and total.
        """
        from copy import copy

        batch_states = list(states if states is not None else input_batch.states)
        groups: dict[str, list[StepRequestState]] = {}
        results: dict[str, Exception | None] = {}
        for state in batch_states:
            groups.setdefault(state.extra[_STEP_SAMPLER], []).append(state)
        for name, group in groups.items():
            try:
                self._validate_sampler_cache(name)
                models = {}
                pending = []
                for request in group:
                    sample = copy(request.extra[_STEP_SAMPLING_STATE])
                    if sample.step_index != request.step_index or sample.finished:
                        raise ValueError("H3 sampling state does not match the requested step")
                    branch = request.extra[_STEP_BRANCH]
                    rows = (request.latents, request.extra[_STEP_AUDIO_ROWS])
                    sample.latents = (rows[0][branch.update_mask_dev], rows[1][branch.audio_update_mask_dev])
                    adapter = MiniMaxH3Model(
                        request.extra[_STEP_TRANSFORMER],
                        branch,
                        rows,
                        (request.extra.get(_STEP_VIDEO_EDIT), request.extra.get(_STEP_AUDIO_EDIT)),
                        model_rows=request.extra.get(_STEP_MODEL_ROWS),
                        attention_schedule=request.attention_schedule,
                        attention_sigma_schedule=request.attention_sigma_schedule,
                        attention_schedule_trace=request.attention_schedule_trace,
                        grid_sigma_x0=name == RENOISE_SAMPLER,
                        pins=request.extra.get(_STEP_PINS),
                    )
                    request.extra[_STEP_MODEL_ROWS] = adapter.model_rows
                    models[sample] = adapter
                    pending.append(sample)
                sampler_object(name).sample(
                    MiniMaxH3ModelBatch(models, self._packed_batch_supported),
                    pending,
                    num_steps=1,
                )
                for sample in pending:
                    models[sample].validate_write_back(sample)
                for request, sample in zip(group, pending, strict=True):
                    models[sample].write_back(sample)
                    request.extra[_STEP_SAMPLING_STATE] = sample
                    request.step_index = sample.step_index
                    results[request.request_id] = None
            except Exception as exc:
                for request in group:
                    results[request.request_id] = exc
        return results

    def _validate_sampler_cache(self, sampler: str) -> None:
        # Heun's correction evaluates a proposal the cache never saw, so a cached
        # residual from the previous prediction would corrupt it.
        if sampler != "heun":
            return
        if self.od_config.cache_backend not in (None, "none") or self.is_cache_dit_enabled():
            raise OmniClientError("Heun requires uncached model runs")

    def post_decode(self, state: StepRequestState, **kwargs: Any) -> DiffusionOutput:
        """Unpack the denoised rows and run the joint video/audio VAE decode."""
        del kwargs
        shape = state.extra[_STEP_SHAPE]
        video_latent, audio_latent = self._unpack_denoised_rows(
            state.extra[_STEP_BRANCH],
            state.latents,
            state.extra[_STEP_AUDIO_ROWS],
            latent_t=shape["latent_t"],
            latent_h=shape["latent_h"],
            latent_w=shape["latent_w"],
            audio_t=shape["audio_t"],
        )
        continuation = shape.get("latent_continuation")
        prefix = None if continuation is None else _device_prefix(continuation, self.device)
        if prefix is not None:
            # Keep the real tail in front of the new frames, as in-request continuation does.
            kept = ContinuationWindow(
                prefix.start_frame, prefix.start_frame + shape["num_frames"], prefix.overlap_frames
            ).pinned_audio_t
            video_latent = torch.cat((prefix.video, video_latent[:, :, prefix.video.shape[2] :]), dim=2)
            audio_latent = torch.cat((prefix.audio[..., :kept], audio_latent[..., kept:]), dim=-1)
        if shape.get("latent_cache_key") is not None:
            self._cache_clip_latents(shape, video_latent, audio_latent)
        trim = _continuation_trim(continuation, shape.get("continue_return_overlap", False))
        upscale_target = shape.get("latent_upscale")
        if upscale_target is not None:
            video_latent = self._upscaled_latent(video_latent, upscale_target)
        height, width = _minimax_h3_output_canvas(shape, upscale_target)
        if not self.load_vae_decoder:
            return self._decoder_stage_output(
                [video_latent], [audio_latent], {**shape, "height": height, "width": width, "trim": trim}
            )
        frame_counts = []
        if shape.get("preencode_mp4", False):
            video = self.decode_to_mp4(
                video_latent,
                audio_latent,
                height=height,
                width=width,
                video_codec_options=shape.get("video_codec_options"),
                batch_frames=shape.get("preencode_batch_frames", 17),
                frame_counts=frame_counts,
                trim=trim,
            )
            audio = None
        else:
            video, audio = self.decode(
                video_latent,
                audio_latent,
                height=height,
                width=width,
            )
            if trim is not None:
                video, audio = trim_decoded_overlap(video, audio, **trim)
            video = self._offload_model_cpu_stage_output(_prepare_minimax_h3_video_output(video))
            self._release_stage_cache()
        return DiffusionOutput(
            output=(
                _MiniMaxH3EncodedOutput(video=video, frame_counts=frame_counts) if frame_counts else (video, audio)
            ),
            video_output_index=0 if isinstance(video, torch.Tensor) else None,
            post_process_func=get_minimax_h3_post_process_func(self.od_config),
            stage_durations=(self.stage_durations if hasattr(self, "_stage_durations") else {}),
            execution_facts=_minimax_h3_execution_facts(height, width, shape),
        )


__all__ = [
    "MiniMaxH3Pipeline",
    "get_minimax_h3_post_process_func",
]

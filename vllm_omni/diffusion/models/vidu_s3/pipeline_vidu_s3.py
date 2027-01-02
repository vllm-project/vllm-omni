# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 pipeline for vLLM-Omni.

Supports Avatar (audio-driven talking-head) and Editing (reference-guided
video editing) for both the Mini (Dense INT8, 1/2/4/8 GPUs via Ulysses) and Pro
(MoE W4A8, TP4) variants.

Supports offline requests and AR-Diffusion realtime streaming. Avatar runs
three denoise steps per body window; Editing runs two.

Model directory layout (from ``model_index.json``)::

    <root>/
    ├── model_index.json               # _class_name: "ViduS3Pipeline"
    ├── <variant>/backbone/quantized/  # DiT weights (Mini INT8 or Pro W4A8)
    ├── refiner/<task>/quantized/      # Refiner weights
    ├── local/video_vae/Wan2.2_VAE.pth # optional local copy; otherwise fetched from Wan-AI
    ├── lightvae/decoder.safetensors   # LightVAE EMA decoder (student)
    ├── audio_vae/                     # DAC audio VAE
    └── local/
        ├── text_encoder/              # T5Gemma-9B (optional; falls back to HF)
        └── wav2vec/                   # Wav2Vec2 (optional; falls back to HF)

Request extra_args
------------------
Avatar:
  image_path (str):  portrait image for the talking head.
  audio_path (str):  driving audio; resampled to 48 kHz if needed.
  reference_image_paths (list[str], optional):  0-3 reference images (objects/outfits/backgrounds).
  reference_timeline (str | list[dict], optional):  timed reference changes ``[{"start": float, "images": [...]}]``.
  backbone_resolution (str):  "384", "512", "768", "360p", "480p", … (default "512")
Editing:
  video_path (str):  source video to edit.
  reference_image_paths (list[str]):  1-2 reference images.
  backbone_resolution (str):  same presets as above.

Registry (vllm_omni/diffusion/registry.py)::

    "ViduS3Pipeline": ("vidu_s3", "pipeline_vidu_s3", "ViduS3Pipeline")
    "ViduS3Pipeline": "get_vidu_s3_post_process_func"
"""

from __future__ import annotations

import gc
import hashlib
import io
import json
import os
import subprocess
import threading
import time
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import ClassVar

import numpy as np
import pybase64
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from transformers import AutoConfig, AutoTokenizer
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import get_sp_group, get_world_group
from vllm_omni.diffusion.distributed.utils import get_local_device, sync_stage_errors, sync_world_stage_errors
from vllm_omni.diffusion.interaction.mixin import InteractionMixin
from vllm_omni.diffusion.interaction.modality_handlers.prompt import PromptSession
from vllm_omni.diffusion.interaction.types import ChunkMediaSpec
from vllm_omni.diffusion.models.interface import (
    SupportAudioInput,
    SupportAudioOutput,
    SupportImageInput,
)
from vllm_omni.diffusion.module_residency import (
    BoundedAllocatorCache,
    PinnedHostAllocationError,
    PinnedModuleStager,
    resolve_host_pin_memory,
)
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.utils.media_utils import ChunkedMP4Encoder
from vllm_omni.diffusion.vae_fast_path import apply_vae_fast_paths
from vllm_omni.diffusion.worker.input_batch import InputBatch
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.errors import OmniClientError
from vllm_omni.experimental.ar_diffusion.capability import (
    ARDiffusionKVBranchSpec,
    ARDiffusionKVCacheSpec,
    ARDiffusionSegmentedKVSpec,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.segmented import ARDiffusionSegmentedKVState
from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific
from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization import ComponentQuantizationConfig

from .conditioning import (
    DacAudioVAE,
    Wav2Vec2Encoder,
    avatar_reference_size,
    build_avatar_audio,
    canvas_size,
    editing_canvas_size,
    image_size,
    load_avatar_reference,
    load_editing_reference,
    load_image,
    load_video,
    open_local_image,
    probe_editing_source,
)
from .interaction import ReferenceSession
from .kv_history import BODY_AUDIO, BODY_FRAMES, CACHE_FRAME_LIMITS, HEAD_AUDIO
from .layers import enable_fp8_linear, enable_sm90_int8, validate_online_mxfp8
from .utils import (
    MAX_AVATAR_REFERENCES,
    ViduS3AvatarBackboneRequest,
    ViduS3AvatarRefinerRequest,
    ViduS3EditingBackboneRequest,
    ViduS3EditingRefinerRequest,
    empty_device_cache,
    is_accelerator_device,
    is_gpu_device,
    out_of_memory,
    parse_avatar_reference_timeline,
    parse_prompt_timeline,
    resolve_moe_backend,
    same_device,
    watermark_frames,
)
from .vae import ViduS3VideoCodec
from .weights import ViduS3Checkpoint, export_shards, resolve_checkpoint

logger = init_logger(__name__)

HF_TEXT_ENCODER = "google/t5gemma-9b-9b-prefixlm-it"
HF_WAV2VEC = "facebook/wav2vec2-base-960h"
HF_VIDEO_VAE = "Wan-AI/Wan2.2-TI2V-5B"
VIDEO_VAE_FILE = "Wan2.2_VAE.pth"
MAX_TEXT_TOKENS = 4096
VIDEO_FPS = 24
AUDIO_SAMPLE_RATE = 48_000
SAMPLES_PER_FRAME = AUDIO_SAMPLE_RATE // VIDEO_FPS
MAX_REALTIME_FRAMES = 1441
AR_ENGINE = "vllm_omni.experimental.ar_diffusion.engine.ARDiffusionEngine"
AR_KV_BRANCH = "vidu"

# Reading a request's media can fail on the client's side: unreadable files, or
# ffmpeg refusing a stream. Every rank must hear about it, so rank 0 turns these
# into a client error before the other ranks block waiting for the payload.
INPUT_ERRORS = (OSError, subprocess.CalledProcessError)

RESOLUTION_PRESETS: dict[str, int] = {
    "384": 384,
    "512": 512,
    "768": 768,
    "360p": 480,
    "480p": 640,
    "540p": 720,
    "720p": 960,
    "1080p": 1440,
}
MODEL_VARIANTS = ("avatar-pro", "avatar-mini", "editing-pro", "editing-mini")


@dataclass
class _ViduS3Rollout:
    seed: int
    num_frames: int
    duration: float
    cond: torch.Tensor
    prompt_embeds: list[torch.Tensor]
    prompt_masks: list[torch.Tensor]
    prompt_starts: list[float]
    output_rank: bool
    resolution: str = "512"
    reference: torch.Tensor | None = None
    ref_latents: tuple[torch.Tensor, ...] = ()
    ref_timeline_starts: list[float] = field(default_factory=list)
    ref_timeline_specs: list[tuple[tuple[str, tuple[int, int]], ...]] = field(default_factory=list)
    ref_timeline_digests: dict[str, str] = field(default_factory=dict)
    ref_timeline_latents: list[tuple[torch.Tensor, ...]] = field(default_factory=list)
    ref_timeline_index: int = -1
    audio_ref: torch.Tensor | None = None
    speech_cond: torch.Tensor | None = None
    soundtrack: torch.Tensor | None = None
    latent_start: int = 0
    emitted_frames: int = 0
    timeline_index: int = 0
    prompt_version: int = 0
    reference_version: int = 0
    pending_window: torch.Tensor | None = None


# ---------------------------------------------------------------------------
# Post-process hook (registered in registry.py)
# ---------------------------------------------------------------------------


def vidu_s3_post_process(output: tuple[bytes, int | None] | dict, output_type: str = "np") -> dict:
    """Convert (mp4_bytes, sample_rate|None) to a standard DiffusionOutput payload."""
    del output_type
    if isinstance(output, dict):
        return output
    video_bytes, sample_rate = output
    result: dict = {"video": [video_bytes], "fps": VIDEO_FPS}
    if sample_rate is not None:
        result.update(audio=[None], audio_sample_rate=sample_rate)
    return result


def _projection_quant_config(
    config: QuantizationConfig | None, component: str, device: torch.device
) -> QuantizationConfig | None:
    """Scope layer overrides to a stage. Only the backbone inherits global defaults."""
    children = {}
    if isinstance(config, ComponentQuantizationConfig):
        root = config.resolve(component) if component == "transformer" else config.component_configs.get(component)
        children = {k: v for k, v in config.component_configs.items() if k.startswith(f"{component}.")}
    else:
        root = config if component == "transformer" else None
    if root is None and all(value is None for value in children.values()):
        return None

    scoped = ComponentQuantizationConfig(children, default_config=root) if children else root
    validate_online_mxfp8(scoped, device, component)
    return scoped


def resolve_avatar_dac_device(
    *,
    device: torch.device,
    text_encoder_device: torch.device,
    dac_device: torch.device | None = None,
    step_execution: bool = False,
) -> torch.device:
    """Resolve the initial target device for Avatar's DAC audio encoder."""
    if dac_device is not None:
        return dac_device
    if device.type == "npu" and text_encoder_device.type == "npu":
        from vllm_omni.platforms.npu import is_a5
        from vllm_omni.platforms.npu.models.vidu_s3 import supports_avatar_acceleration

        if is_a5(device) or (not step_execution and supports_avatar_acceleration(device)):
            return text_encoder_device
    if (
        is_gpu_device(text_encoder_device)
        and text_encoder_device.type == device.type
        and not same_device(text_encoder_device, device)
    ):
        return text_encoder_device
    return torch.device("cpu")


def _default_enable_vae_fast_path(variant: str, od_config: OmniDiffusionConfig) -> bool:
    if current_omni_platform.is_npu():
        return False
    return variant == "mini" and od_config.parallel_config.world_size == 1


def get_vidu_s3_post_process_func(od_config: OmniDiffusionConfig):
    del od_config
    return vidu_s3_post_process


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class ViduS3Pipeline(nn.Module, InteractionMixin, SupportImageInput, SupportAudioInput, SupportAudioOutput):
    """Vidu S3 Avatar / Editing pipeline.

    **Loading.**  ``__init__`` only validates the configuration and reads
    ``model_index.json`` to resolve the task/variant, so the pipeline can be
    constructed from a local snapshot without tensor files. A Hub model resolves
    its selected partition during construction. :meth:`ensure_loaded` builds the
    text encoder and the Avatar audio stack. Offline loads the VAE, backbone
    and refiner inside a request one stage at a time. On a card that cannot
    hold them together each is released after its stage, so only the largest
    stage is resident; on a card that can, they stay loaded for later requests
    (see :meth:`stage_model`). Realtime loads them during worker startup and can
    alternate the backbone and refiner between CPU and GPU.

    **Weight loading.**  Every component reads its own checkpoint and every
    parameter is marked ``is_checkpoint_optional = True``, so the loader's
    strict missing-weight check passes with an empty ``weights_sources``.

    Registered as ``ViduS3Pipeline`` in ``_DIFFUSION_MODELS``.

    Configuration via ``model_config`` (the ``Omni(model_config=...)`` field)::

        model_variant (str):
            "avatar-pro" | "avatar-mini" | "editing-pro" | "editing-mini"
            (default: "avatar-pro")
        text_encoder_device (str | torch.device):
            Where rank 0 keeps the 17 GiB T5Gemma encoder when
            tensor_parallel_size=1; defaults to rank 0's device. "cpu", or a GPU
            that no rank uses, keeps it off the video GPUs. With TP every rank
            keeps its shard on its own device, so the option is rejected.
        dac_device (str | torch.device):
            Optional explicit device for Avatar's DAC audio encoder (e.g.
            ``"cpu"``, ``"cuda:0"``, ``"npu:0"``). Defaults to ``None`` (auto:
            resident on the text encoder device for split GPUs, A5 and offline
            910B4, otherwise CPU with on-demand staging on GPUs only).
            Setting ``"cpu"`` keeps DAC on CPU without moving T5 or Wav2Vec2.
        keep_models_resident (bool):
            Keep the VAE, backbone and refiner loaded between stages and
            requests. Mini defaults to whether every rank's device has room for
            all three beside the conditioning encoders; Pro defaults to False.
            A rank on that default returns to one stage at a time after it runs
            out of memory. The fallback is best-effort: it is local to the
            rank, an explicit True is kept, and an out-of-memory error inside a
            collective can still leave the other ranks waiting.
        conditioning_cache_size (int):
            How many recent prompts, soundtracks, portraits, Editing sources
            and reference images keep their conditioning, per kind, so that an
            offline request repeating one skips its encoder. 0 keeps none and
            hashes no media. Defaults to 4 for Mini and 0 for Pro; realtime
            keeps none. Under tensor parallelism the text encoder runs on every
            rank and is not cached, so on Pro the option covers media only.
        expert_int8_weights (bool):
            On NVIDIA CUDA, expand Pro MoE expert weights from packed W4 to
            INT8 when stage_residency is "resident" (default: True). This
            skips per-product unpacking and costs about 12 GiB per rank.
            Realtime resolves "auto" before loading the backbone. Offline
            leaves "auto" unresolved, so experts stay packed unless you set
            stage_residency="resident" explicitly. "cpu_offload" always
            keeps experts packed. This flag does not control the separate
            INT8 expansion of the video projections x_qkv and x_proj.
        refiner_cuda_graph (bool):
            Capture and replay the refiner transformer blocks with
            GraphedForward; incompatible with stage_residency="cpu_offload"
            (default: False).
        enable_vae_fast_path (bool):
            Apply vLLM-Omni's ``vae_fast_path`` and ``vae_encode_fast_path``
            hooks when loading the video VAE codec. Defaults to True for
            single-GPU Mini (offline and realtime stepwise execution) and
            False for multi-GPU Mini and Pro, keeping unvalidated multi-rank
            paths opt-in.
    """

    supports_request_batch: ClassVar[bool] = False
    supports_step_execution: ClassVar[bool] = True
    denoise_step_updates_state: ClassVar[bool] = True
    dummy_run_num_frames: ClassVar[int] = 0
    support_image_input: ClassVar[bool] = True
    support_audio_input: ClassVar[bool] = True
    # load_vae wires vae_patch_parallel_size into ViduS3VideoCodec itself, so the
    # registry must not warn that the knob is ignored.
    handles_vae_patch_parallel: ClassVar[bool] = True

    # Empty: all weights loaded lazily; loader skips the strict check.
    weights_sources: ClassVar[list] = []

    def _validate_cuda_graph_residency(self) -> None:
        if self.stage_residency != "cpu_offload":
            return
        for option in ("avatar_cuda_graph", "refiner_cuda_graph"):
            if getattr(self, option):
                raise ValueError(f"model_config.{option} cannot be combined with stage_residency='cpu_offload'")

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        del prefix
        super().__init__()
        self.od_config = od_config
        validate_configuration(od_config)

        cfg = getattr(od_config, "model_config", None) or {}
        if "enable_a5_dac" in cfg:
            raise ValueError(
                'model_config.enable_a5_dac was removed. Set dac_device="cpu" to keep DAC on CPU '
                "or omit dac_device for automatic placement."
            )
        variant_str = str(cfg.get("model_variant", "avatar-pro"))
        if variant_str not in MODEL_VARIANTS:
            raise ValueError(f"model_variant must be one of {', '.join(MODEL_VARIANTS)}")
        expected_task = variant_str.split("-", 1)[0]
        if od_config.task_type is not None and od_config.task_type != expected_task:
            raise ValueError(f"task_type={od_config.task_type!r} does not match model_variant={variant_str!r}")
        # T5Gemma splits only over TP ranks. With TP every rank keeps its shard on
        # its own device; one shared device would stack every shard on one card.
        # Without TP it is a single 17 GiB copy on rank 0, which does not fit
        # beside the Mini backbone on a 32 GiB card and may move elsewhere.
        self.text_encoder_sharded = od_config.parallel_config.tensor_parallel_size > 1
        if self.text_encoder_sharded and cfg.get("text_encoder_device") is not None:
            raise ValueError("text_encoder_device requires tensor_parallel_size=1")
        self.device = get_local_device()
        self.text_encoder_device = torch.device(cfg.get("text_encoder_device") or self.device)
        self.revision = od_config.revision
        quant_config = od_config.quantization_config
        if isinstance(quant_config, ComponentQuantizationConfig):
            for key, value in quant_config.component_configs.items():
                if value is not None and key.partition(".")[0] not in ("transformer", "refiner"):
                    raise ValueError(f"Unsupported Vidu S3 quantization component {key!r}. Use transformer or refiner.")
        self.backbone_quant_config = _projection_quant_config(quant_config, "transformer", self.device)
        self.refiner_quant_config = _projection_quant_config(quant_config, "refiner", self.device)
        backbone_precision = cfg.get("backbone_precision")
        self.moe_parallel_mode = cfg.get("moe_parallel_mode", "tp")
        if ("moe_parallel_mode" in cfg or "moe_backend" in cfg) and not variant_str.endswith("-pro"):
            raise ValueError("Vidu S3 MoE configuration is only supported by Pro")
        self.moe_backend = resolve_moe_backend(self.moe_parallel_mode, cfg.get("moe_backend"))
        if self.refiner_quant_config is not None and cfg.get("refiner_precision", "int8") != "int8":
            raise ValueError("Vidu S3 online MXFP8 refiner requires refiner_precision='int8'")
        if self.moe_backend == "fused" or self.backbone_quant_config is not None:
            if backbone_precision not in (None, "bf16"):
                source = "FusedMoE" if self.moe_backend == "fused" else "Vidu S3 online quantization"
                raise ValueError(f"{source} requires backbone_precision='bf16'")
            backbone_precision = "bf16"
        if self.moe_backend == "fused":
            current_omni_platform.validate_diffusion_moe_local_weights(activation="gelu_no_mul")
        self.model_root = resolve_model_root(str(od_config.model), self.revision, variant_str)

        # Cheap metadata read (no tensor load) so task/variant are available
        # without touching checkpoint files.
        self.checkpoint = ViduS3Checkpoint.from_snapshot(
            self.model_root,
            variant_str,
            backbone_precision=backbone_precision,
            refiner_precision=cfg.get("refiner_precision", "int8"),
            validate=False,
        )
        self.task = self.checkpoint.task  # "avatar" | "editing"
        self.variant = self.checkpoint.variant  # "pro" | "mini"
        validate_parallelism(od_config, self.variant)

        raw_dac_device = cfg.get("dac_device")
        if raw_dac_device is None:
            self.dac_device: torch.device | None = None
        elif isinstance(raw_dac_device, (str, torch.device)):
            try:
                self.dac_device = torch.device(raw_dac_device)
            except RuntimeError as exc:
                raise ValueError(f"Invalid model_config.dac_device: {raw_dac_device!r}") from exc
            if self.dac_device.type != "cpu" and not is_accelerator_device(self.dac_device):
                raise ValueError("model_config.dac_device must be 'cpu' or a supported accelerator device")
        else:
            raise ValueError("model_config.dac_device must be a device string or torch.device")
        self.loaded = False
        resident = cfg.get("keep_models_resident", None if self.variant == "mini" else False)
        if resident is not None and not isinstance(resident, bool):
            raise ValueError("keep_models_resident must be a boolean")
        self.keep_models_resident: bool | None = resident
        self.resident_by_default = resident is None
        self.resident_models: dict[str, nn.Module] = {}
        self.stage_reached = False
        capacity = cfg.get("conditioning_cache_size", 4 if self.variant == "mini" else 0)
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 0:
            raise ValueError("conditioning_cache_size must be a non-negative integer")
        self.conditioning = ConditioningCache(0 if od_config.step_execution else capacity)
        self.ar_grid_tokens = cfg.get("ar_diffusion_max_grid_tokens", 1152)
        if od_config.step_execution and (type(self.ar_grid_tokens) is not int or self.ar_grid_tokens <= 0):
            raise ValueError("ar_diffusion_max_grid_tokens must be a positive integer")
        self.stage_residency = cfg.get("stage_residency", "auto")
        if self.stage_residency not in ("auto", "resident", "cpu_offload"):
            raise ValueError("Vidu S3 stage_residency must be auto, resident or cpu_offload")
        self.avatar_cuda_graph = cfg.get("avatar_cuda_graph", False)
        if type(self.avatar_cuda_graph) is not bool:
            raise ValueError("model_config.avatar_cuda_graph must be a boolean")
        if self.avatar_cuda_graph and (self.variant != "mini" or self.task != "avatar"):
            raise ValueError("model_config.avatar_cuda_graph is only supported for avatar-mini")
        self.expert_int8_weights = cfg.get("expert_int8_weights", True)
        if type(self.expert_int8_weights) is not bool:
            raise ValueError("model_config.expert_int8_weights must be a boolean")
        self.refiner_cuda_graph = cfg.get("refiner_cuda_graph", False)
        if type(self.refiner_cuda_graph) is not bool:
            raise ValueError("model_config.refiner_cuda_graph must be a boolean")
        self._validate_cuda_graph_residency()
        self.fp8_linear = str(cfg.get("fp8_linear", "off"))
        if self.fp8_linear not in ("off", "refiner", "all"):
            raise ValueError(f"Vidu S3 fp8_linear must be 'off', 'refiner' or 'all', got {self.fp8_linear!r}")
        if self.fp8_linear != "off":
            from .kernels.int8_sm90 import fp8_linear_supported

            if not fp8_linear_supported(self.device):
                raise ValueError("Vidu S3 fp8_linear requires an NVIDIA SM89+ CUDA GPU")
            if self.checkpoint.refiner_precision != "int8":
                raise ValueError(
                    f"Vidu S3 fp8_linear={self.fp8_linear!r} requires refiner_precision='int8'. "
                    "Use fp8_linear='off' with a BF16 refiner."
                )
            if self.fp8_linear == "all" and self.checkpoint.backbone_precision != "int8":
                raise ValueError(
                    "Vidu S3 fp8_linear='all' requires a Mini backbone with backbone_precision='int8'. "
                    "Use fp8_linear='refiner' to convert only the INT8 refiner."
                )
        sm90_int8_kernel = cfg.get("sm90_int8_kernel", False)
        if not isinstance(sm90_int8_kernel, bool):
            raise ValueError("sm90_int8_kernel must be a boolean")
        if sm90_int8_kernel:
            from .kernels.int8_sm90 import sm90_int8_supported

            if not sm90_int8_supported(self.device):
                raise ValueError("Vidu S3 sm90_int8_kernel requires an NVIDIA SM90 CUDA GPU")
            backbone_uses_int8 = self.checkpoint.backbone_precision == "int8" and self.fp8_linear != "all"
            refiner_uses_int8 = self.checkpoint.refiner_precision == "int8" and self.fp8_linear == "off"
            if not (backbone_uses_int8 or refiner_uses_int8):
                raise ValueError("Vidu S3 sm90_int8_kernel=True requires an INT8 stage not overridden by fp8_linear")
        self.sm90_int8_kernel = sm90_int8_kernel
        enable_vae_fast_path = cfg.get(
            "enable_vae_fast_path",
            _default_enable_vae_fast_path(self.variant, od_config),
        )
        if type(enable_vae_fast_path) is not bool:
            raise ValueError("model_config.enable_vae_fast_path must be a boolean")
        self.enable_vae_fast_path = enable_vae_fast_path
        if not enable_vae_fast_path and "channels_last" in (
            od_config.vae_fast_path,
            od_config.vae_encode_fast_path,
        ):
            logger.warning(
                "Vidu S3 skips Wan VAE fast paths when model_config.enable_vae_fast_path is False; "
                "set model_config={'enable_vae_fast_path': True} to opt in"
            )
        pin_realtime_offload_memory = cfg.get("pin_realtime_offload_memory")
        if pin_realtime_offload_memory is not None and type(pin_realtime_offload_memory) is not bool:
            raise ValueError("model_config.pin_realtime_offload_memory must be a boolean")
        self.pin_realtime_offload_memory_override: bool | None = pin_realtime_offload_memory
        self._realtime_stagers: dict[nn.Module, PinnedModuleStager] = {}
        self._pin_realtime_masters = resolve_host_pin_memory(
            self.od_config,
            override=self.pin_realtime_offload_memory_override,
        )
        self._offloaded_stage_bytes = 0
        self._audio_stage_lock = threading.Lock()
        self._active_session: str | None = None
        self._bound_ar_kv: ARDiffusionSegmentedKVState | None = None

        # Component holders; populated by ensure_loaded().
        self.backbone: nn.Module | None = None
        self.refiner: nn.Module | None = None
        self.vae: ViduS3VideoCodec | None = None
        self.tokenizer = None
        self.text_encoder: nn.Module | None = None
        self.audio_vae: DacAudioVAE | None = None
        self.speech_encoder: Wav2Vec2Encoder | None = None

    # ── lazy component loading ───────────────────────────────────────────────

    def wan_vae_path(self) -> Path:
        """Resolve the Wan2.2 teacher VAE the released snapshot leaves out.

        A downloaded snapshot keeps it at ``local/video_vae/Wan2.2_VAE.pth``, or
        flat at the root; a Hub snapshot resolves the file from its own repository.
        """
        candidates = (
            self.model_root / "local" / "video_vae" / VIDEO_VAE_FILE,
            self.model_root / VIDEO_VAE_FILE,
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        folder = download_weights_from_hf_specific(
            HF_VIDEO_VAE,
            cache_dir=None,
            allow_patterns=[VIDEO_VAE_FILE],
            require_all=True,
        )
        return Path(folder) / VIDEO_VAE_FILE

    def stage_model(self, name: str, group=None) -> nn.Module:
        """Return the ``vae``, ``backbone`` or ``refiner``, loading it when it is not resident.

        A resident model serves every later stage and request and is reset to
        the state of a freshly built one, so results do not depend on residency.
        """
        self.stage_reached = True
        cpu_group = getattr(group, "cpu_group", None) if getattr(group, "world_size", 1) > 1 else None
        guard = (
            sync_stage_errors(f"Vidu S3 {name} load", cpu_group, torch.zeros(1, dtype=torch.int32, device="cpu"))
            if cpu_group is not None
            else nullcontext()
        )
        with guard:
            model = self.resident_models.get(name)
            if model is not None:
                if name == "vae":
                    model.reset_causal_state()
                else:
                    model.reset()
                return model
            model = {"vae": self.load_vae, "backbone": self.load_backbone, "refiner": self.load_refiner}[name]()
            if self.keep_models_resident:
                self.resident_models[name] = model
            return model

    def release(self) -> None:
        """Return a stage's memory to the driver.

        Without resident models, requests run one stage at a time (encode,
        backbone, refine) and release each model before loading the next, so
        two stages never share a card and only the largest stage is loaded.
        Resident models keep their memory, so there is nothing to return.
        """
        if self.resident_models:
            return
        gc.collect()
        if torch.accelerator.is_available():
            torch.accelerator.synchronize()
            torch.accelerator.empty_cache()

    def _load_avatar_audio(self) -> None:
        target_device = resolve_avatar_dac_device(
            device=self.device,
            text_encoder_device=self.text_encoder_device,
            dac_device=self.dac_device,
            step_execution=self.od_config.step_execution,
        )
        speech_first = target_device.type != "cpu" and same_device(target_device, self.device)

        def load_dac() -> None:
            path = self.model_root / "audio_vae"
            try:
                self.audio_vae = DacAudioVAE(path, device=target_device)
                return
            except RuntimeError as exc:
                if target_device.type == "cpu" or not out_of_memory(exc):
                    raise
                logger.warning(
                    "Vidu S3 DAC load failed with OOM (phase=load, target_device=%s, final_device=cpu); "
                    "loading DAC on CPU",
                    target_device,
                )
            empty_device_cache(target_device)
            self.audio_vae = DacAudioVAE(path, device=torch.device("cpu"))
            self.audio_vae._cpu_fallback = True

        def load_speech() -> None:
            local_w2v = self.model_root / "local" / "wav2vec"
            w2v_path = str(local_w2v) if local_w2v.is_dir() else HF_WAV2VEC
            self.speech_encoder = Wav2Vec2Encoder(w2v_path, device=self.device)

        for load in (load_speech, load_dac) if speech_first else (load_dac, load_speech):
            load()

        logger.info(
            "Vidu S3 Avatar DAC loaded (target_device=%s, final_device=%s, speech_first=%s)",
            target_device,
            self.audio_vae.device,
            speech_first,
        )

    def ensure_loaded(self) -> None:
        """Build the conditioning encoders (idempotent).

        With TP every rank builds its T5Gemma shard, because the shards encode
        together. Otherwise rank 0 alone builds T5Gemma; it alone builds the
        Avatar audio encoders in either case, and :meth:`run` broadcasts their
        outputs. The video stack (VAE, backbone, refiner) loads inside
        :meth:`run`: per stage, or once when ``keep_models_resident`` holds.
        """
        if self.loaded:
            return
        self.checkpoint.validate()  # check shard files now that we need them
        conditioning_rank = get_world_group().rank_in_group == 0

        # ── text encoder (T5Gemma-9B, reuses vllm_omni t5_gemma_encoder) ──────
        if self.text_encoder_sharded or conditioning_rank:
            te_path = text_encoder_path(self.model_root)
            self.tokenizer = AutoTokenizer.from_pretrained(te_path)
            from vllm_omni.diffusion.models.t5_encoder.t5_gemma_encoder import T5GemmaEncoderModelTP

            # T5Gemma ships an encoder/decoder pair; only the encoder sub-config
            # describes the stack we build.
            te_config = AutoConfig.from_pretrained(te_path).encoder
            self.text_encoder = (
                T5GemmaEncoderModelTP(te_config)
                .to(device=self.text_encoder_device, dtype=torch.bfloat16)
                .eval()
                .requires_grad_(False)
            )
            load_t5gemma_weights(self.text_encoder, te_path)

        # ── audio components (Avatar only) ────────────────────────────────────
        if self.task == "avatar" and conditioning_rank:
            self._load_avatar_audio()

        self.loaded = True

    def agree_on_residency(self, group) -> bool:
        """Whether every rank's device has room for the resident stage models.

        The ranks run their collectives together, so one rank that reloads each
        stage sets the pace for all of them: residency is all or none. Only
        accelerator devices are measured; every rank shares the device type, so
        on CPU all of them answer False without a collective. A rank that cannot
        measure its room votes False, so every rank still reaches the reduction.
        """
        if not is_accelerator_device(self.device):
            return False
        try:
            extra_working_bytes = (AVATAR_GRAPH_POOL_BYTES if self.avatar_cuda_graph else 0) + (
                REFINER_GRAPH_POOL_BYTES if self.refiner_cuda_graph else 0
            )
            if extra_working_bytes:
                fits = models_fit_resident(
                    self.checkpoint,
                    self.device,
                    self.wan_vae_path(),
                    extra_working_bytes=extra_working_bytes,
                )
            else:
                fits = models_fit_resident(self.checkpoint, self.device, self.wan_vae_path())
        except Exception:
            logger.warning("Vidu S3 could not measure room for resident stage models on %s", self.device, exc_info=True)
            fits = False
        if group.world_size > 1:
            local = torch.tensor([int(fits)], device=self.device)
            fits = bool(group.all_reduce(local, op=torch.distributed.ReduceOp.MIN).item())
        logger.info("Vidu S3 stage models stay resident on %s: %s", self.device, fits)
        return fits

    def load_vae(self) -> ViduS3VideoCodec:
        """Construct the video VAE codec and apply configured Wan VAE fast paths when enabled."""
        group = None
        if self.variant == "pro" or self.od_config.parallel_config.vae_patch_parallel_size > 1:
            # Only a sharded VAE needs the world group; single-rank Mini never initializes it.
            world_group = get_world_group()
            if world_group.world_size > 1:
                group = world_group.device_group
        codec = ViduS3VideoCodec(
            self.wan_vae_path(),
            self.model_root / "lightvae" / "decoder.safetensors",
            group=group,
            device=self.device,
        )
        if self.enable_vae_fast_path:
            if self.device.type == "npu" and (self.od_config.model_config or {}).get("enable_vae_fast_path") is True:
                if self.variant == "mini" and self.task == "avatar":
                    codec.vae._vllm_omni_wan_npu_fast_path = True
                else:
                    logger.warning(
                        "Vidu S3 Ascend VAE fast paths are only supported for avatar-mini; "
                        "skipping opt-in for variant=%s task=%s",
                        self.variant,
                        self.task,
                    )
            apply_vae_fast_paths(codec, self.od_config, platform=current_omni_platform)
        return codec

    def load_backbone(self) -> nn.Module:
        if self.variant == "pro":
            from .moe_backbone import ViduS3MoEBackbone

            with set_current_diffusion_config(self.od_config):
                backbone = ViduS3MoEBackbone(
                    path=self.checkpoint.backbone,
                    quant_config=self.backbone_quant_config,
                    device=self.device,
                    task=self.task,
                    tp_group=get_world_group().device_group,
                    moe_parallel_mode=self.moe_parallel_mode,
                    moe_backend=self.moe_backend,
                )
            if (
                self.expert_int8_weights
                and self.checkpoint.backbone_precision == "w4a8"
                and current_omni_platform.is_cuda()
                and self.stage_residency == "resident"
            ):
                backbone.use_int8_expert_weights()
                current_omni_platform.empty_cache()
            return backbone
        from .dense_backbone import ViduS3DenseBackbone

        sp_group = get_sp_group()
        cp_group = sp_group.device_group if sp_group.world_size > 1 else None
        with set_current_diffusion_config(self.od_config):
            backbone = ViduS3DenseBackbone(
                path=self.checkpoint.backbone,
                quant_config=self.backbone_quant_config,
                gemm_backend=self.checkpoint.backbone_precision,
                device=self.device,
                task=self.task,
                cp_group=cp_group,
            )
        if self.fp8_linear == "all":
            enable_fp8_linear(backbone)
            current_omni_platform.empty_cache()
        elif self.sm90_int8_kernel:
            enable_sm90_int8(backbone, self.device)
        if self.avatar_cuda_graph:
            backbone.enable_avatar_graph()
        return backbone

    def load_refiner(self) -> nn.Module:
        from .dense_refiner import ViduS3DenseRefiner

        # A full Dense INT8 model (6.5-12.9 B) per rank does not fit beside a
        # Pro backbone shard, so the refiner always shards its token sequence
        # over the whole world.
        with set_current_diffusion_config(self.od_config):
            refiner = ViduS3DenseRefiner(
                path=self.checkpoint.refiner,
                gemm_backend=self.checkpoint.refiner_precision,
                quant_config=self.refiner_quant_config,
                device=self.device,
                task=self.task,
                cp_group=get_world_group().device_group,
            )
        if self.fp8_linear in ("refiner", "all"):
            enable_fp8_linear(refiner)
            current_omni_platform.empty_cache()
        elif self.sm90_int8_kernel:
            enable_sm90_int8(refiner, self.device)
        elif self.variant == "pro" and current_omni_platform.is_cuda():
            refiner.enable_int8_autotune()
        if self.refiner_cuda_graph:
            refiner.enable_refiner_graph()
        return refiner

    def _prepare_realtime_stage(self, stage: nn.Module) -> nn.Module:
        """Evict this stage before constructing the next one.

        FP8 views and SM90 scale caches can hold device storage across a rebind.
        """
        if self.stage_residency != "cpu_offload":
            return stage
        if (
            current_omni_platform.is_cuda()
            and self.od_config.parallel_config.world_size == 1
            and self.fp8_linear == "off"
            and not self.sm90_int8_kernel
        ):
            pin_memory = self._pin_realtime_masters
            cache_retention = BoundedAllocatorCache(self.device)
            try:
                self._realtime_stagers[stage] = PinnedModuleStager(
                    stage,
                    self.device,
                    pin_memory=pin_memory,
                    cache_retention=cache_retention,
                    optional_pinning=pin_memory,
                )
            except PinnedHostAllocationError as exc:
                logger.warning(
                    "Vidu S3 realtime cpu_offload host pinning failed; falling back to pageable CPU masters "
                    "(set pin_cpu_memory: false or model_config.pin_realtime_offload_memory: false to skip pinning): "
                    "%s",
                    exc,
                )
                self._pin_realtime_masters = False
                for existing in self._realtime_stagers.values():
                    existing.unpin_masters()
                self._realtime_stagers[stage] = PinnedModuleStager(
                    stage,
                    self.device,
                    pin_memory=False,
                    cache_retention=cache_retention,
                )
        else:
            stage.to("cpu")
        return stage

    def _activate_realtime_stage(self, active: nn.Module | None) -> None:
        """Release the previous stage before loading its replacement, or both on close."""
        if self.stage_residency != "cpu_offload":
            return
        for stage in (self.backbone, self.refiner):
            if stage is None or stage is active:
                continue
            if stager := self._realtime_stagers.get(stage):
                stager.offload()
            else:
                stage.to("cpu")
        if active is not None:
            if stager := self._realtime_stagers.get(active):
                stager.load()
            else:
                active.to(self.device)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Trigger lazy loading and drain the (empty) weight iterator."""
        self.ensure_loaded()
        for weight in weights:
            del weight
        if self.od_config.step_execution:
            if self.stage_residency == "auto":
                _, total_bytes = current_omni_platform.get_device_memory(self.device)
                self.stage_residency = "resident" if total_bytes >= 64 * 1024**3 else "cpu_offload"
            self._validate_cuda_graph_residency()
            self._realtime_stagers.clear()
            self._pin_realtime_masters = resolve_host_pin_memory(
                self.od_config,
                override=self.pin_realtime_offload_memory_override,
            )
            self.vae = self.load_vae()
            self.backbone = self.load_backbone()
            if self.checkpoint.backbone_precision == "w4a8" and current_omni_platform.is_cuda():
                # The first avatar chunk carries one latent frame more than the
                # body chunks; editing chunks and conditions are smaller.
                chunk_tokens = (BODY_FRAMES + 1) * self.ar_grid_tokens
                started = time.perf_counter()
                self.backbone.warm_up_gemm_tiles(
                    dense_rows=max(chunk_tokens, MAX_TEXT_TOKENS),
                    expert_tokens=chunk_tokens,
                )
                logger.info("Vidu S3 tuned the Pro W4A8 tiles in %.1f s", time.perf_counter() - started)
            self.backbone = self._prepare_realtime_stage(self.backbone)
            self.refiner = self._prepare_realtime_stage(self.load_refiner())
            if self.stage_residency == "cpu_offload":
                self._offloaded_stage_bytes = max(
                    sum(tensor.nbytes for tensor in (*module.parameters(), *module.buffers()))
                    for module in (self.backbone, self.refiner)
                )
                self.release()
        for param in self.parameters():
            param.is_checkpoint_optional = True
        return set()

    def ar_diffusion_kv_cache_spec(self) -> ARDiffusionKVCacheSpec:
        config, _ = resolve_checkpoint(self.checkpoint.backbone, None)
        heads = config["num_attention_heads"]
        head_size = config["hidden_size"] // heads
        divisor = (
            self.od_config.parallel_config.ulysses_degree
            if self.variant == "mini"
            else self.od_config.parallel_config.tensor_parallel_size
        )
        if heads % divisor:
            raise ValueError(f"Attention heads ({heads}) must be divisible by parallel degree ({divisor})")
        heads //= divisor
        layers = config["num_layers"]
        sink, limit = CACHE_FRAME_LIMITS[self.task]
        avatar = self.task == "avatar"
        frames = BODY_FRAMES if avatar else 1
        segments = 1 + (limit - 1) // frames
        retained = limit * self.ar_grid_tokens + (HEAD_AUDIO + (segments - 1) * BODY_AUDIO if avatar else 0)
        pending = frames * self.ar_grid_tokens + (BODY_AUDIO if avatar else 0)
        static_tokens = MAX_TEXT_TOKENS + (
            MAX_AVATAR_REFERENCES * self.ar_grid_tokens if avatar else 2 * self.ar_grid_tokens
        )
        condition_bytes = 4 * layers * heads * head_size * static_tokens
        media_bytes = self.ar_grid_tokens * (2 * 1024**2 + 4 * 48 * ((MAX_REALTIME_FRAMES + 3) // 4))
        graph_kv_bytes = 0
        if self.avatar_cuda_graph:
            static_kv_tokens = (
                (limit + frames + MAX_AVATAR_REFERENCES) * self.ar_grid_tokens + BODY_AUDIO + MAX_TEXT_TOKENS
            )
            cond_kv_tokens = HEAD_AUDIO + segments * BODY_AUDIO + MAX_TEXT_TOKENS
            graph_kv_bytes = (
                4 * layers * heads * head_size * (static_kv_tokens + cond_kv_tokens) + AVATAR_GRAPH_POOL_BYTES
            )
        elif avatar and self.variant == "mini" and self.device.type == "musa":
            static_kv_tokens = (
                (limit + frames + MAX_AVATAR_REFERENCES) * self.ar_grid_tokens + BODY_AUDIO + MAX_TEXT_TOKENS
            )
            graph_kv_bytes = 4 * layers * heads * head_size * static_kv_tokens
        refiner_graph_bytes = REFINER_GRAPH_POOL_BYTES if self.refiner_cuda_graph else 0
        return ARDiffusionKVCacheSpec(
            num_layers=layers,
            num_kv_heads=heads,
            head_size=head_size,
            tokens_per_frame=self.ar_grid_tokens,
            frames_per_block=frames,
            window_frames=limit - sink,
            sink_frames=sink,
            kv_branches=(ARDiffusionKVBranchSpec(AR_KV_BRANCH, 0),),
            session_capacity=1,
            model_owned_state_bytes_per_session=(
                condition_bytes + media_bytes + self._offloaded_stage_bytes + graph_kv_bytes + refiner_graph_bytes
            ),
            segmented=ARDiffusionSegmentedKVSpec(
                block_size=128,
                max_retained_tokens=retained,
                max_retained_segments=segments,
                max_pending_tokens=pending,
                max_pending_segments=1,
                initial_staging_tokens=retained + pending,
            ),
        )

    @contextmanager
    def bind_ar_diffusion_state(self, session_id: str, state: ARDiffusionKVState) -> Iterator[None]:
        if self._active_session not in (None, session_id) or self._bound_ar_kv is not None:
            raise RuntimeError("Vidu S3 can bind only one AR Diffusion session at a time")
        self._bound_ar_kv = state.segmented(AR_KV_BRANCH)
        try:
            yield
        finally:
            self._bound_ar_kv = None

    def close_ar_diffusion_session(self, session_id: str) -> None:
        if self._active_session != session_id:
            return
        self._active_session = None
        if self.backbone is not None:
            self.backbone.reset()
        if self.refiner is not None:
            self.refiner.reset()
        if self.vae is not None:
            self.vae.reset_causal_state()
        self._activate_realtime_stage(None)

    def reset_ar_diffusion_session(self, session_id: str) -> None:
        self.close_ar_diffusion_session(session_id)

    # ── forward ──────────────────────────────────────────────────────────────

    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        self.ensure_loaded()
        if request.is_dummy_run():
            return DiffusionOutput(output=None)
        if self.od_config.step_execution:
            raise OmniClientError("Use /v1/realtime/video with the Vidu S3 AR Diffusion deployment")

        group = get_world_group()
        try:
            payload = run_on_rank_zero(
                group, lambda: build_payload(request, self.task, cache=self.conditioning), client_error=OmniClientError
            )
        except INPUT_ERRORS as exc:
            raise OmniClientError(str(exc)) from exc

        if self.keep_models_resident is None:
            self.keep_models_resident = self.agree_on_residency(group)
        self.stage_reached = False
        try:
            result = self.run(payload, group)
        except Exception as exc:
            exhausted = out_of_memory(exc)
            if self.stage_reached or exhausted:
                self.resident_models.clear()
            if exhausted and self.keep_models_resident and self.resident_by_default:
                self.keep_models_resident = False
                logger.warning("Vidu S3 ran out of memory on %s: stage models now load one at a time", self.device)
            self.release()
            raise RuntimeError(f"Vidu S3 inference failed: {exc}") from exc

        return DiffusionOutput(output=result, post_process_func=vidu_s3_post_process)

    # ── inference ────────────────────────────────────────────────────────────

    def _encode_text(self, prompts: list[str], group) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        if self.text_encoder_sharded:
            return encode_prompts(self.tokenizer, self.text_encoder, prompts)
        return run_on_rank_zero(
            group,
            lambda: self.conditioning.get(
                "text", lambda: tuple(prompts), lambda: encode_prompts(self.tokenizer, self.text_encoder, prompts)
            ),
        )

    def encode_prompt(self, prompt: str, **_kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        embeds, masks = self._encode_text([prompt], get_world_group())
        return embeds[0], masks[0]

    def _encode_avatar_audio(self, wave: torch.Tensor, duration: float) -> torch.Tensor:
        def encode() -> torch.Tensor:
            return build_avatar_audio(wave, duration, self.audio_vae, self.speech_encoder, device=self.device).cpu()

        with self._audio_stage_lock:
            dac = self.audio_vae
            if (
                dac is None
                or dac.device.type != "cpu"
                or self.dac_device is not None
                or getattr(dac, "_cpu_fallback", False)
                or not is_gpu_device(self.device)
            ):
                return encode()

            try:
                free_bytes = current_omni_platform.get_free_memory(self.device)
            except (RuntimeError, OSError):
                logger.warning("Vidu S3 could not query memory on %s, keeping DAC on CPU", self.device, exc_info=True)
                free_bytes = 0
            dac_bytes = sum(t.nbytes for t in (*dac.parameters(), *dac.buffers()))
            if free_bytes < dac_bytes + DAC_WORKING_BYTES:
                return encode()

            try:
                dac.to(self.device)
                dac.device = self.device
            except RuntimeError as exc:
                if not out_of_memory(exc):
                    raise
                logger.warning("Vidu S3 ran out of memory staging DAC on %s, retrying on CPU", self.device)
            else:
                return encode()
            finally:
                cpu = torch.device("cpu")
                dac.to(cpu)
                dac.device = cpu
                dac._cpu_fallback = False
            empty_device_cache(self.device)
            return encode()

    def _check_avatar_reference_args(
        self,
        references: Sequence[str | Path | Image.Image],
        *,
        resolution: str,
        check_resolution: bool = True,
    ) -> None:
        if self.task != "avatar":
            raise ValueError("Avatar reference images are only supported for Vidu S3 Avatar")
        if check_resolution and resolution not in RESOLUTION_PRESETS:
            raise ValueError(
                f"Unknown backbone_resolution {resolution!r}; expected one of {', '.join(RESOLUTION_PRESETS)}"
            )
        if len(references) > MAX_AVATAR_REFERENCES:
            raise ValueError(f"Avatar accepts at most {MAX_AVATAR_REFERENCES} reference images")

    def _check_avatar_reference_grid(self, target_sizes: Sequence[tuple[int, int]]) -> None:
        for width, height in target_sizes:
            if (width // 16) * (height // 16) > self.ar_grid_tokens:
                raise ValueError(
                    "Avatar reference exceeds the deployed ar_diffusion_max_grid_tokens; "
                    "use a smaller backbone_resolution"
                )

    def validate_avatar_references(
        self,
        references: Sequence[str | Path | Image.Image],
        *,
        resolution: str = "512",
        check_ar_grid: bool = False,
    ) -> list[tuple[str | Path | Image.Image, tuple[int, int]]]:
        self._check_avatar_reference_args(references, resolution=resolution)
        side = float(RESOLUTION_PRESETS[resolution])
        prepared: list[tuple[str | Path | Image.Image, tuple[int, int]]] = []
        for reference in references:
            if isinstance(reference, Image.Image):
                image = ImageOps.exif_transpose(reference)
                width, height = image.size
                source: str | Path | Image.Image = image
            elif isinstance(reference, (str, Path)) and str(reference).strip():
                path = Path(reference).resolve()
                image = open_local_image(path, "Avatar reference")
                width, height = image.size
                source = image
            else:
                raise ValueError("Avatar reference must be a local image path or PIL image")
            prepared.append((source, avatar_reference_size(side, width, height)))
        if check_ar_grid:
            self._check_avatar_reference_grid([size for _, size in prepared])
        return prepared

    def encode_avatar_references(
        self,
        references: Sequence[str | Path | Image.Image],
        *,
        resolution: str = "512",
        vae: ViduS3VideoCodec | None = None,
        target_sizes: Sequence[tuple[int, int]] | None = None,
        check_ar_grid: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        # Deferred timelines bypass the interaction coordinator's preparation and enqueue votes.
        with sync_world_stage_errors("Vidu S3 Avatar reference preparation"):
            if not references or target_sizes is None:
                prepared = self.validate_avatar_references(
                    references, resolution=resolution, check_ar_grid=check_ar_grid
                )
            else:
                self._check_avatar_reference_args(references, resolution=resolution, check_resolution=False)
                if len(target_sizes) != len(references):
                    raise ValueError("target_sizes must match references length")
                if check_ar_grid:
                    self._check_avatar_reference_grid(target_sizes)
                prepared = list(zip(references, target_sizes, strict=True))
            encode = self.prepare_avatar_reference_encode(prepared, vae=vae)
        with sync_world_stage_errors("Vidu S3 Avatar reference encode"):
            return encode()

    def prepare_avatar_reference_encode(
        self,
        prepared: Sequence[tuple[str | Path | Image.Image, tuple[int, int]]],
        *,
        vae: ViduS3VideoCodec | None = None,
    ) -> Callable[[], tuple[torch.Tensor, ...]]:
        """Finish rank-local image work before a composite event can enter model collectives."""
        if not prepared:
            return tuple
        codec = vae if vae is not None else self.vae
        if codec is None:
            raise RuntimeError("Vidu S3 VAE is not loaded")
        pixel_batches = [load_avatar_reference(source, size).to(self.device) for source, size in prepared]
        return lambda: tuple(codec.encode(pixels, image=True) for pixels in pixel_batches)

    def _get_cached_avatar_reference(
        self,
        codec: ViduS3VideoCodec | None,
        source: str | Path | Image.Image,
        size: tuple[int, int],
        digest: str | None,
    ) -> torch.Tensor:
        def compute() -> torch.Tensor:
            with sync_world_stage_errors("Vidu S3 Avatar reference preparation"):
                if codec is None:
                    raise RuntimeError("Vidu S3 VAE is not loaded")
                try:
                    pixels = load_avatar_reference(source, size, expected_digest=digest)
                except ValueError as exc:
                    raise OmniClientError(str(exc)) from exc
                pixels = pixels.to(self.device)
            # Publish the same cache entries on all ranks, including after a failed request.
            with sync_world_stage_errors("Vidu S3 Avatar reference encode"):
                return codec.encode(pixels, image=True).detach().cpu()

        if digest is None:
            return compute()
        return self.conditioning.get(
            "avatar_reference",
            lambda: (digest, size),
            compute,
        )

    def _encode_timeline_entry(
        self,
        spec: tuple[tuple[str, tuple[int, int]], ...],
        digests: dict[str, str],
        resolution: str,
    ) -> tuple[torch.Tensor, ...]:
        if not spec:
            return ()
        codec = self.vae if self.vae is not None else self.resident_models.get("vae")
        if not self.conditioning.capacity:
            return self.encode_avatar_references(
                [path for path, _ in spec],
                resolution=resolution,
                vae=codec,
                target_sizes=[size for _, size in spec],
            )
        return tuple(self._get_cached_avatar_reference(codec, path, size, digests[path]) for path, size in spec)

    def _prepare_rollout(self, payload: dict, group) -> _ViduS3Rollout:
        task = payload["task"]
        num_frames = payload["num_frames"]
        duration = (num_frames - 1 if task == "avatar" else num_frames) / VIDEO_FPS

        # The preset names the backbone area. The refiner doubles both axes, and
        # every canvas dimension is rounded to a 16-pixel grid.
        side = float(RESOLUTION_PRESETS[payload["resolution"]])
        timeline_sizes: dict[str, tuple[int, int]] = {}
        if task == "avatar":
            w, h = canvas_size(side, payload["aspect"])
            try:
                ref_sizes = [avatar_reference_size(side, *size) for size in payload.get("reference_sizes", ())]
                timeline_sizes = {
                    path: avatar_reference_size(side, *size)
                    for path, size in payload.get("reference_timeline_sizes", {}).items()
                }
            except ValueError as exc:
                raise OmniClientError(str(exc)) from exc
        else:
            w, h = editing_canvas_size(side, *payload["source_size"])
            ref_sizes = [editing_canvas_size(side, *size) for size in payload["reference_sizes"]]
        if self.od_config.step_execution:
            if num_frames > MAX_REALTIME_FRAMES:
                raise OmniClientError(f"Vidu S3 realtime supports at most {MAX_REALTIME_FRAMES} frames")
            if any(
                (width // 16) * (height // 16) > self.ar_grid_tokens
                for width, height in [(w, h), *ref_sizes, *timeline_sizes.values()]
            ):
                raise OmniClientError(
                    "Vidu S3 canvas exceeds the deployed ar_diffusion_max_grid_tokens; "
                    "use a smaller backbone_resolution"
                )

        try:
            segments = parse_prompt_timeline(payload["text"], duration=max(1.0, duration + 0.5))
        except ValueError as exc:
            raise OmniClientError(str(exc)) from exc
        if task == "editing" and len(segments) != 1:
            raise OmniClientError("Editing accepts one static prompt segment")
        prompt_embeds, prompt_masks = self._encode_text([segment.prompt for segment in segments], group)
        vae = self.vae if self.od_config.step_execution else self.stage_model("vae", group=group)
        if vae is None:
            raise RuntimeError("Vidu S3 realtime VAE is not loaded")
        ref_latents = ()
        ref_timeline_starts: list[float] = []
        ref_timeline_specs: list[tuple[tuple[str, tuple[int, int]], ...]] = []
        ref_timeline_digests: dict[str, str] = {}
        ref_timeline_latents: list[tuple[torch.Tensor, ...]] = []
        reference = audio_ref = speech_cond = soundtrack = None
        try:
            if task == "avatar":
                portrait = payload.get("image", payload.get("image_path"))
                cond_latent, reference = self.conditioning.get(
                    "portrait",
                    lambda: (payload["digests"]["portrait"], w, h),
                    lambda codec=vae: encode_portrait(codec, portrait, (w, h), self.device),
                )
                references = payload.get("reference_images", payload.get("reference_image_paths"))
                if references:
                    ref_digests = payload["digests"].get("references", [])
                    ref_latents = tuple(
                        self._get_cached_avatar_reference(
                            vae,
                            image,
                            size,
                            ref_digests[index] if index < len(ref_digests) else None,
                        )
                        for index, (image, size) in enumerate(zip(references, ref_sizes, strict=True))
                    )
                elif raw_timeline := payload.get("reference_timeline"):
                    timeline_digests = payload["digests"].get("reference_timeline", {})
                    ref_timeline_starts = [start for start, _ in raw_timeline]
                    if self.od_config.step_execution or self.resident_models.get("vae") is not None:
                        ref_timeline_specs = [
                            tuple((path, timeline_sizes[path]) for path in paths) for _, paths in raw_timeline
                        ]
                        ref_timeline_digests = dict(timeline_digests)
                    else:
                        encoded_refs: dict[str, torch.Tensor] = {
                            path: self._get_cached_avatar_reference(vae, path, size, timeline_digests.get(path))
                            for path, size in timeline_sizes.items()
                        }
                        ref_timeline_latents = [
                            tuple(encoded_refs[path] for path in paths) for _, paths in raw_timeline
                        ]

                # Keep driving audio on rank 0 only; other ranks do not emit audio.
                soundtrack_holder: list[torch.Tensor] = []

                def encode_audio():
                    wave = load_request_audio(payload, duration)
                    conditions = self.conditioning.get(
                        "audio",
                        lambda: (duration, hashlib.sha256(wave.numpy().tobytes()).hexdigest()),
                        lambda: self._encode_avatar_audio(wave, duration),
                    )
                    soundtrack_holder.append(F.pad(wave[0], (SAMPLES_PER_FRAME, 0)))
                    return conditions

                conditions = run_on_rank_zero(group, encode_audio, client_error=OmniClientError)
                soundtrack = soundtrack_holder[0] if soundtrack_holder else None
                audio_ref, speech_cond = conditions.to(self.device).split((64, conditions.shape[1] - 64), dim=1)
            else:
                cond_latent = self.conditioning.get(
                    "source",
                    lambda: (payload["digests"]["source"], w, h, num_frames, tuple(payload["source_size"])),
                    lambda codec=vae: encode_source(
                        codec, payload["video_path"], (w, h), num_frames, payload["source_size"], self.device
                    ),
                )
                # Each reference covers backbone area at its own aspect ratio, like a
                # source frame. The refiner's 2x canvas belongs to Avatar's HR
                # portrait only: a reference encoded at that size quadruples its
                # token count and pushes the backbone prefill out of distribution.
                references = payload.get("reference_images", payload.get("reference_image_paths"))
                ref_latents = tuple(
                    self.conditioning.get(
                        "reference",
                        lambda index=index, size=size: (payload["digests"]["references"][index], size),
                        lambda codec=vae, image=image, size=size: codec.encode(
                            load_editing_reference(image, size).to(self.device), image=True
                        ),
                    )
                    for index, (image, size) in enumerate(zip(references, ref_sizes, strict=True))
                )
        finally:
            if not self.od_config.step_execution:
                del vae
                self.release()

        return _ViduS3Rollout(
            seed=payload["seed"],
            num_frames=num_frames,
            duration=duration,
            cond=cond_latent,
            prompt_embeds=prompt_embeds,
            prompt_masks=prompt_masks,
            prompt_starts=[segment.start for segment in segments],
            output_rank=group.rank_in_group == 0,
            resolution=payload["resolution"],
            reference=reference,
            ref_latents=ref_latents,
            ref_timeline_starts=ref_timeline_starts,
            ref_timeline_specs=ref_timeline_specs,
            ref_timeline_digests=ref_timeline_digests,
            ref_timeline_latents=ref_timeline_latents,
            audio_ref=audio_ref,
            speech_cond=speech_cond,
            soundtrack=soundtrack,
        )

    def run(self, payload: dict, group) -> tuple[bytes, int | None]:
        rollout = self._prepare_rollout(payload, group)
        self.backbone = self.stage_model("backbone", group=group)
        try:
            windows = self.run_backbone(rollout=rollout)
        finally:
            self.backbone = None
            self.release()

        mp4_bytes = self.refine_to_mp4(windows=windows, rollout=rollout, group=group)
        if mp4_bytes is None:
            return None, None
        return mp4_bytes, AUDIO_SAMPLE_RATE if self.task == "avatar" else None

    def refine_to_mp4(self, *, windows: list[torch.Tensor], rollout: _ViduS3Rollout, group=None) -> bytes | None:
        """Refine every backbone window and return the output rank's MP4, ``None`` elsewhere.

        The output rank encodes each window while later ones are refined. An
        encoder that fails to start is raised only after the last window, like a
        failure while encoding, so the output rank stays in every collective.
        """
        encoder: ChunkedMP4Encoder | None = None
        setup_error: Exception | None = None
        if rollout.output_rank:
            soundtrack = rollout.soundtrack
            try:
                height, width = (2 * 16 * n for n in rollout.cond.shape[-2:])
                encoder = ChunkedMP4Encoder(
                    width=width,
                    height=height,
                    fps=VIDEO_FPS,
                    crf="18",
                    audio_waveform=None if soundtrack is None else soundtrack.cpu().float().numpy(),
                    audio_sample_rate=None if soundtrack is None else AUDIO_SAMPLE_RATE,
                )
            except Exception as error:
                setup_error = error
        try:
            self.refine_and_decode(windows=windows, rollout=rollout, encoder=encoder, group=group)
            if setup_error is not None:
                raise setup_error
            return None if encoder is None else encoder.finish()
        finally:
            if encoder is not None:
                encoder.abort()

    def refine_and_decode(
        self,
        *,
        windows: list[torch.Tensor],
        rollout: _ViduS3Rollout,
        encoder: ChunkedMP4Encoder | None,
        group=None,
    ) -> None:
        """Refine and causally decode every backbone window.

        The output rank hands the watermarked frames of each window to
        *encoder*, which encodes them while later windows are refined; the
        other ranks pass ``None``. An encoder failure is raised only after the
        last window, so the output rank stays in every collective of the loop.
        The refiner and the VAE load inside the guarded region, so a failure
        while loading either still releases whatever is already resident.
        """
        encode_error: Exception | None = None
        try:
            self.refiner = self.stage_model("refiner", group=group)
            self.vae = self.stage_model("vae", group=group)
            for index, lr in enumerate(windows):
                frames = self._refine_window(rollout, lr, index, last=index + 1 == len(windows))
                if encoder is not None and encode_error is None and frames.size(2):
                    try:
                        encoder.push(frames_to_host_rgb(frames[0]))
                    except Exception as error:
                        encode_error = error
        finally:
            self.refiner = self.vae = None
            self.release()
        if encode_error is not None:
            raise encode_error

    def run_backbone(self, *, rollout: _ViduS3Rollout) -> list[torch.Tensor]:
        self.backbone.reset()
        try:
            chunks = round(rollout.duration * 2) if self.task == "avatar" else rollout.cond.size(2)
            return [self._denoise_window(rollout, index).cpu() for index in range(chunks)]
        finally:
            rollout.ref_latents = ()
            rollout.ref_timeline_latents.clear()
            rollout.ref_timeline_specs.clear()
            rollout.ref_timeline_digests.clear()
            self.backbone.reset()

    def _denoise_window(
        self, rollout: _ViduS3Rollout, index: int, live_prompt: torch.Tensor | None = None
    ) -> torch.Tensor:
        if self.task == "editing":
            return self.backbone.infer(
                ViduS3EditingBackboneRequest(
                    source_latent=rollout.cond,
                    reference_latents=rollout.ref_latents,
                    seed=rollout.seed,
                    mode="prefill" if index == 0 else "decode",
                    prompt=rollout.prompt_embeds[0],
                    prompt_mask=rollout.prompt_masks[0],
                ),
                ar_kv=self._bound_ar_kv,
            )

        t = index * 0.5
        if not rollout.reference_version and rollout.ref_timeline_starts:
            previous_ref = rollout.ref_timeline_index
            next_ref = bisect_right(rollout.ref_timeline_starts, t, lo=previous_ref + 1) - 1
            if next_ref != previous_ref:
                if rollout.ref_timeline_specs:
                    spec = rollout.ref_timeline_specs[next_ref]
                    rollout.ref_latents = self._encode_timeline_entry(
                        spec, rollout.ref_timeline_digests, rollout.resolution
                    )
                    for consumed in range(max(0, previous_ref), next_ref + 1):
                        rollout.ref_timeline_specs[consumed] = ()
                    if next_ref + 1 == len(rollout.ref_timeline_starts):
                        rollout.ref_timeline_specs.clear()
                        rollout.ref_timeline_digests.clear()
                elif rollout.ref_timeline_latents:
                    rollout.ref_latents = rollout.ref_timeline_latents[next_ref]
                    for consumed in range(max(0, previous_ref), next_ref + 1):
                        rollout.ref_timeline_latents[consumed] = ()
                    if next_ref + 1 == len(rollout.ref_timeline_starts):
                        rollout.ref_timeline_latents.clear()
                rollout.ref_timeline_index = next_ref
        previous = rollout.timeline_index
        if not rollout.prompt_version:
            while rollout.timeline_index + 1 < len(rollout.prompt_starts):
                if rollout.prompt_starts[rollout.timeline_index + 1] > t:
                    break
                rollout.timeline_index += 1
        prompt, mask = live_prompt, None
        if prompt is None and (index == 0 or rollout.timeline_index != previous):
            prompt = rollout.prompt_embeds[rollout.timeline_index]
            mask = rollout.prompt_masks[rollout.timeline_index]
        request = ViduS3AvatarBackboneRequest(
            resolution=(rollout.cond.size(-2) * 16, rollout.cond.size(-1) * 16),
            duration=rollout.duration,
            seed=rollout.seed,
            cond_video_latent=rollout.cond,
            audio_ref=rollout.audio_ref,
            speech_cond=rollout.speech_cond,
            references=rollout.ref_latents,
            cache_references=True,
            mode="decode",
            prompt=prompt,
            prompt_mask=mask,
        )
        if index == 0:
            head = self.backbone.infer(replace(request, mode="prefill"), ar_kv=self._bound_ar_kv)
            body = self.backbone.infer(replace(request, prompt=None, prompt_mask=None), ar_kv=self._bound_ar_kv)
            return torch.cat((head, body), dim=2)
        return self.backbone.infer(request, ar_kv=self._bound_ar_kv)

    def _refine_window(self, rollout: _ViduS3Rollout, lr: torch.Tensor, index: int, *, last: bool) -> torch.Tensor:
        lr = lr.to(self.device)
        if self.task == "avatar":
            a = HEAD_AUDIO + BODY_AUDIO * index
            request = ViduS3AvatarRefinerRequest(
                video_latent=lr,
                audio_ref=rollout.audio_ref[..., a : a + BODY_AUDIO],
                reference_latent=rollout.reference,
                latent_start=rollout.latent_start,
                seed=rollout.seed,
            )
        else:
            request = ViduS3EditingRefinerRequest(
                video_latent=lr,
                reference_latent=rollout.reference,
                latent_start=rollout.latent_start,
                seed=rollout.seed,
            )
        frames = self.vae.decode_chunk(self.refiner.infer(request))
        if not last:
            rollout.reference = self.vae.encode(frames[:, :, -1:], image=True)
        frames = frames[:, :, : rollout.num_frames - rollout.emitted_frames]
        rollout.latent_start += lr.size(2)
        rollout.emitted_frames += frames.size(2)
        return watermark_frames(frames) if rollout.output_rank and frames.size(2) else frames

    def prepare_encode(self, state: StepRequestState, **_kwargs) -> StepRequestState:
        if self._bound_ar_kv is None:
            raise RuntimeError("Vidu S3 realtime requires an AR Diffusion session binding")
        group = get_world_group()
        batch = DiffusionRequestBatch(
            requests=[OmniDiffusionRequest(state.prompt, state.sampling, request_id=state.request_id)]
        )
        try:
            payload = run_on_rank_zero(
                group,
                lambda: build_payload(batch, self.task, max_frames=MAX_REALTIME_FRAMES),
                client_error=OmniClientError,
            )
            rollout = self._prepare_rollout(payload, group)
        except INPUT_ERRORS as exc:
            raise OmniClientError(str(exc)) from exc
        self._active_session = state.request_id
        state.extra["vidu_s3"] = rollout
        state.prompt_embeds = rollout.prompt_embeds[0]
        state.prompt_embeds_mask = rollout.prompt_masks[0]
        state.txt_seq_lens = [state.prompt_embeds.size(-2)]
        state.total_chunks = round(rollout.duration * 2) if self.task == "avatar" else 1 + (rollout.num_frames + 2) // 4
        state.chunk_num_steps = 1
        state.timesteps = torch.arange(state.total_chunks, dtype=torch.float32)
        state.latents = torch.zeros((1, 1), device=self.device, dtype=torch.bfloat16)
        return state

    def peek_chunk_media(self, state: StepRequestState) -> ChunkMediaSpec:
        rollout: _ViduS3Rollout = state.extra["vidu_s3"]
        first = state.chunk_index == 0
        latent_frames = BODY_FRAMES + int(first) if self.task == "avatar" else 1
        pixels = 4 * latent_frames - (3 if first else 0)
        return ChunkMediaSpec(
            num_media_frames=min(pixels, rollout.num_frames - rollout.emitted_frames),
            num_latent_frames=latent_frames,
            fps=float(VIDEO_FPS),
        )

    def prepare_next_chunk(self, state: StepRequestState) -> None:
        state.step_in_chunk = 0
        prompt = state.interaction_sessions.get("prompt")
        rollout: _ViduS3Rollout = state.extra["vidu_s3"]
        if isinstance(prompt, PromptSession) and prompt.version != rollout.prompt_version:
            state.prompt_embeds_mask = None
            state.txt_seq_lens = [state.prompt_embeds.size(-2)]

    def denoise_step(
        self, input_batch: InputBatch, *, states: Sequence[StepRequestState] | None = None
    ) -> dict[str, Exception | None]:
        del input_batch
        if self._bound_ar_kv is None or states is None or len(states) != 1:
            raise RuntimeError("Vidu S3 realtime requires one bound AR Diffusion session")
        state = states[0]
        rollout: _ViduS3Rollout = state.extra["vidu_s3"]
        prompt = state.interaction_sessions.get("prompt")
        live_prompt = None
        if isinstance(prompt, PromptSession) and prompt.version != rollout.prompt_version:
            rollout.prompt_version = prompt.version
            live_prompt = state.prompt_embeds
        reference = state.interaction_sessions.get("reference")
        if isinstance(reference, ReferenceSession) and reference.version != rollout.reference_version:
            rollout.reference_version = reference.version
            rollout.ref_latents = reference.active_latents
            rollout.ref_timeline_starts.clear()
            rollout.ref_timeline_specs.clear()
            rollout.ref_timeline_digests.clear()
            rollout.ref_timeline_latents.clear()
        self._activate_realtime_stage(self.backbone)
        rollout.pending_window = self._denoise_window(rollout, state.chunk_index, live_prompt)
        state.step_index += 1
        state.step_in_chunk += 1
        return {state.request_id: None}

    def post_decode(self, state: StepRequestState, **_kwargs) -> DiffusionOutput:
        rollout: _ViduS3Rollout = state.extra["vidu_s3"]
        lr = rollout.pending_window
        if lr is None:
            raise RuntimeError("Vidu S3 post_decode requires a denoised window")
        rollout.pending_window = None
        self._activate_realtime_stage(self.refiner)
        index = state.chunk_index
        frame_start = rollout.emitted_frames
        finished = index + 1 == state.total_chunks
        expected_frames = self.peek_chunk_media(state).num_media_frames
        frames = self._refine_window(rollout, lr, index, last=finished)
        if frames.size(2) != expected_frames:
            raise RuntimeError(f"Vidu S3 decoded {frames.size(2)} frames; expected {expected_frames}")
        n = expected_frames if rollout.output_rank else 0
        rgb = frames_to_host_rgb(frames[0, :, :n])
        payload = {"video": rgb}
        metadata = {
            "video": {"fps": float(VIDEO_FPS)},
            "vidu_s3": {
                "task": self.task,
                "variant": self.variant,
                "chunk_index": index,
                "frame_start": frame_start,
                "num_frames": n,
            },
        }
        if rollout.soundtrack is not None:
            start = frame_start * SAMPLES_PER_FRAME
            audio = rollout.soundtrack[:, start : start + n * SAMPLES_PER_FRAME].T.contiguous().numpy()
            payload["audio"] = audio
            metadata["audio"] = {"sample_rate": AUDIO_SAMPLE_RATE}
            metadata["vidu_s3"]["audio_samples"] = len(audio)
        state.chunk_index += 1
        return DiffusionOutput(
            output={"payload": payload, "metadata": metadata},
            post_process_func=vidu_s3_post_process,
            chunk_index=index,
            total_chunks=state.total_chunks,
            finished=finished,
        )


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def validate_configuration(od_config: OmniDiffusionConfig) -> None:
    if od_config.dtype != torch.bfloat16:
        raise ValueError("Vidu S3 requires BF16")
    if od_config.task_type not in (None, "avatar", "editing"):
        raise ValueError("Vidu S3 task_type must be 'avatar' or 'editing'")
    if od_config.step_execution or od_config.streaming_output:
        engine = od_config.engine_backend
        if isinstance(engine, type):
            engine = f"{engine.__module__}.{engine.__qualname__}"
        if engine != AR_ENGINE or not (od_config.step_execution and od_config.streaming_output):
            raise ValueError("Vidu S3 step execution requires ARDiffusionEngine and streaming_output=True")
    unsupported = {
        "batching (max_num_seqs > 1)": od_config.max_num_seqs != 1,
        "LoRA": od_config.lora_path is not None,
        "CFG batching": od_config.enable_cfg_batching,
        "graph compilation": not od_config.enforce_eager or od_config.diffusion_use_graph,
        "generic offloading": od_config.offload_enabled,
    }
    if bad := [k for k, v in unsupported.items() if v]:
        raise ValueError(f"Vidu S3 does not support: {', '.join(bad)}")


RESIDENT_WORKING_BYTES = 16 << 30
AVATAR_GRAPH_POOL_BYTES = 12 << 30
REFINER_GRAPH_POOL_BYTES = 4 << 30
DAC_WORKING_BYTES = 1 << 30


def models_fit_resident(
    checkpoint: ViduS3Checkpoint,
    device: torch.device,
    wan_vae: Path,
    *,
    extra_working_bytes: int = 0,
) -> bool:
    """Whether *device* can hold this rank's VAE, backbone and refiner at once.

    Measured after the conditioning encoders are loaded, so their share of the
    card is already taken. ``RESIDENT_WORKING_BYTES`` stands for the activations,
    KV windows and allocator slack a request needs beside the weights.
    """
    if not is_accelerator_device(device):
        return False
    weights = wan_vae.stat().st_size
    for directory in (checkpoint.backbone, checkpoint.refiner):
        manifest = json.loads((directory / "export_manifest.json").read_text())
        weights += sum((directory / name).stat().st_size for name in export_shards(directory, manifest))
    return current_omni_platform.get_free_memory(device) >= weights + RESIDENT_WORKING_BYTES + extra_working_bytes


def resolve_model_root(model: str, revision: str | None, model_variant: str) -> Path:
    """Return the snapshot root, fetching what *model_variant* needs from the Hub.

    A local directory is used as it is. Otherwise *model* names a Hub repository,
    and only the requested variant's partition, its refiner and the shared
    decoder are downloaded; the four partitions total hundreds of gibibytes.
    """
    path = Path(model).expanduser()
    if path.is_dir():
        return path.resolve()
    task = model_variant.split("-", 1)[0]
    patterns = ["model_index.json", "lightvae/*", f"{model_variant}/*", f"refiner/{task}/*"]
    if task == "avatar":
        patterns.append("audio_vae/*")
    return Path(
        download_weights_from_hf_specific(
            model,
            cache_dir=None,
            allow_patterns=patterns,
            revision=revision,
            require_all=True,
        )
    )


def validate_parallelism(od_config: OmniDiffusionConfig, variant: str) -> None:
    """Reject a launch whose world group is not the group this variant shards over.

    Every request spreads one clip across all ranks: Mini over the sequence
    group, Pro over the tensor-parallel group. A launch that adds another axis
    (TP beside Ulysses, CFG, pipeline or data parallelism) leaves those groups
    smaller than the world, so ranks would shard over a group the pipeline does
    not use and the backbone would reject the size mid-request.
    """
    parallel = od_config.parallel_config
    if variant == "pro":
        if parallel.tensor_parallel_size != 4 or parallel.world_size != 4:
            raise ValueError(
                "Vidu S3 Pro shards a request over its tensor-parallel group: run it with "
                f"tensor_parallel_size=4 on 4 devices, got tensor_parallel_size="
                f"{parallel.tensor_parallel_size} over {parallel.world_size} devices"
            )
        if parallel.vae_patch_parallel_size != 1:
            raise ValueError(
                "Vidu S3 Pro always shards its VAE over its four TP ranks; leave vae_patch_parallel_size "
                f"at 1, got {parallel.vae_patch_parallel_size}"
            )
        return
    if parallel.world_size != parallel.sequence_parallel_size:
        raise ValueError(
            "Vidu S3 Mini shards a request over its sequence-parallel group: keep tensor_parallel_size, "
            "pipeline_parallel_size, cfg_parallel_size and data_parallel_size at 1 and pass every GPU "
            f"to ulysses_degree, got a sequence group of {parallel.sequence_parallel_size} over "
            f"{parallel.world_size} devices"
        )
    if parallel.ring_degree != 1 or parallel.allgather_degree != 1:
        raise ValueError("Vidu S3 Mini supports ulysses_degree only: leave ring_degree and allgather_degree at 1")
    if parallel.ulysses_degree not in (1, 2, 4, 8):
        raise ValueError(f"Vidu S3 Mini supports ulysses_degree 1, 2, 4 or 8, got {parallel.ulysses_degree}")
    if parallel.vae_patch_parallel_size not in (1, parallel.world_size):
        raise ValueError(
            "Vidu S3 Mini supports vae_patch_parallel_size 1 or matching ulysses_degree "
            f"({parallel.world_size}), got {parallel.vae_patch_parallel_size}"
        )


def build_payload(
    request: DiffusionRequestBatch,
    task: str,
    *,
    max_frames: int | None = None,
    cache: ConditioningCache | None = None,
) -> dict:
    """Validate a request into the payload every rank runs.

    With a *cache* that keeps entries, the payload carries a digest of each
    media input, so it is hashed once and every rank builds the same cache
    keys, and a recent Editing source skips its probe.
    """
    cache = cache or ConditioningCache(0)
    if len(request.prompts) != 1:
        raise OmniClientError("Vidu S3 supports one request at a time")
    prompt_obj = request.prompts[0]
    text: str = prompt_obj if isinstance(prompt_obj, str) else (prompt_obj.get("prompt") or "")
    media = {} if isinstance(prompt_obj, str) else (prompt_obj.get("multi_modal_data") or {})
    if not text.strip():
        raise OmniClientError("Vidu S3 requires a non-empty text prompt")
    sp = request.sampling_params
    if sp.num_outputs_per_prompt != 1:
        raise OmniClientError("Vidu S3 supports one output per request")
    if sp.fps not in (None, VIDEO_FPS) or sp.frame_rate not in (None, VIDEO_FPS):
        raise OmniClientError("Vidu S3 runs at 24 FPS")
    if sp.watermarking is False:
        raise OmniClientError("Vidu S3 requires the AI-generated watermark")

    extra = getattr(sp, "extra_args", {}) or {}
    seed = sp.seed if sp.seed is not None else 42
    if task == "avatar":
        # The framework's image-model default is one frame. Treat it as unset
        # here because Avatar requires the initial portrait plus body chunks.
        num_frames = sp.num_frames if sp.num_frames not in (None, 1) else 25
    else:
        num_frames = sp.num_frames or 1
    resolution = str(extra.get("backbone_resolution", "512"))
    if resolution not in RESOLUTION_PRESETS:
        raise OmniClientError(
            f"Unknown backbone_resolution {resolution!r}; expected one of {', '.join(RESOLUTION_PRESETS)}"
        )

    if task == "avatar":
        if not 25 <= num_frames <= 1441:
            raise OmniClientError("Avatar: 25..1441 frames (1..60 s plus reference frame)")
        if (num_frames - 1) % 12:
            raise OmniClientError("Avatar num_frames must be 1 + 12*N at 24 FPS")
        image = media.get("image")
        if extra.get("image_path"):
            image_path = Path(extra["image_path"]).resolve()
            width, height = image_size(image_path, "Avatar portrait")
            image_input = {"image_path": str(image_path)}
        elif isinstance(image, Image.Image):
            image = ImageOps.exif_transpose(image).convert("RGB")
            width, height = image.size
            image_input = {"image": image}
        else:
            raise OmniClientError("Avatar requires extra_args.image_path or a portrait image")
        if extra.get("audio_path"):
            audio_input = {"audio_path": str(Path(extra["audio_path"]).resolve())}
        elif extra.get("audio_base64"):
            audio_input = {"audio_base64": extra["audio_base64"]}
        elif isinstance(media.get("audio"), tuple) and len(media["audio"]) == 2:
            audio_input = {"audio_waveform": media["audio"]}
        else:
            raise OmniClientError("Avatar requires extra_args.audio_path, audio_base64 or an audio waveform")

        has_ref_paths = extra.get("reference_image_paths") is not None
        has_ref_images = media.get("reference_images") is not None
        has_ref_timeline = extra.get("reference_timeline") is not None
        if sum((has_ref_paths, has_ref_images, has_ref_timeline)) > 1:
            raise OmniClientError(
                "Avatar accepts at most one of reference_image_paths, reference_images, or reference_timeline"
            )

        side = float(RESOLUTION_PRESETS[resolution])
        digests = {"portrait": media_digest(next(iter(image_input.values())))} if cache.capacity else {}
        reference_input: dict = {}
        if has_ref_paths:
            raw_paths = extra["reference_image_paths"]
            if not isinstance(raw_paths, (list, tuple)) or len(raw_paths) > MAX_AVATAR_REFERENCES:
                raise OmniClientError(f"Avatar accepts 0..{MAX_AVATAR_REFERENCES} reference_image_paths")
            reference_paths: list[str] = []
            ref_sizes: list[tuple[int, int]] = []
            for raw_path in raw_paths:
                if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
                    raise OmniClientError("Avatar reference_image_paths entries must be non-empty paths")
                resolved_path = str(Path(raw_path).resolve())
                try:
                    rw, rh = image_size(resolved_path, "Avatar reference")
                    avatar_reference_size(side, rw, rh)
                except ValueError as exc:
                    raise OmniClientError(str(exc)) from exc
                reference_paths.append(resolved_path)
                ref_sizes.append((rw, rh))
            if reference_paths:
                reference_input = {"reference_image_paths": reference_paths, "reference_sizes": ref_sizes}
                if cache.capacity:
                    digests["references"] = [media_digest(path) for path in reference_paths]
        elif has_ref_images:
            inline_refs = media["reference_images"]
            images = [inline_refs] if isinstance(inline_refs, Image.Image) else inline_refs
            if (
                not isinstance(images, (list, tuple))
                or len(images) > MAX_AVATAR_REFERENCES
                or not all(isinstance(img, Image.Image) for img in images)
            ):
                raise OmniClientError(f"Avatar accepts 0..{MAX_AVATAR_REFERENCES} reference_images")
            normalized_images: list[Image.Image] = []
            ref_sizes = []
            for img in images:
                transposed = ImageOps.exif_transpose(img).convert("RGB")
                try:
                    avatar_reference_size(side, *transposed.size)
                except ValueError as exc:
                    raise OmniClientError(str(exc)) from exc
                normalized_images.append(transposed)
                ref_sizes.append(transposed.size)
            if normalized_images:
                reference_input = {"reference_images": normalized_images, "reference_sizes": ref_sizes}
                if cache.capacity:
                    digests["references"] = [media_digest(img) for img in normalized_images]
        elif has_ref_timeline:
            duration = (num_frames - 1) / VIDEO_FPS
            try:
                changes = parse_avatar_reference_timeline(extra["reference_timeline"], duration=duration)
            except ValueError as exc:
                raise OmniClientError(str(exc)) from exc
            timeline_sizes: dict[str, tuple[int, int]] = {}
            for change in changes:
                for path in change.images:
                    if path not in timeline_sizes:
                        try:
                            rw, rh = image_size(path, "Avatar reference")
                            avatar_reference_size(side, rw, rh)
                        except ValueError as exc:
                            raise OmniClientError(str(exc)) from exc
                        timeline_sizes[path] = (rw, rh)
            if changes:
                reference_input = {
                    "reference_timeline": [(change.start, list(change.images)) for change in changes],
                    "reference_timeline_sizes": timeline_sizes,
                }
                if cache.capacity:
                    digests["reference_timeline"] = {path: media_digest(path) for path in timeline_sizes}

        return {
            "task": "avatar",
            "text": text,
            "seed": seed,
            "num_frames": num_frames,
            "resolution": resolution,
            "aspect": width / height,
            "digests": digests,
            **image_input,
            **audio_input,
            **reference_input,
        }
    else:
        if extra.get("reference_timeline") is not None:
            raise OmniClientError("Editing does not support extra_args.reference_timeline")
        if media.get("reference_images") is not None:
            raise OmniClientError(
                "Editing does not support multi_modal_data.reference_images; "
                "pass reference_image_paths or multi_modal_data.image"
            )
        if not extra.get("video_path"):
            raise OmniClientError("Editing requires extra_args.video_path")
        video_path = Path(extra["video_path"]).resolve()
        paths = extra.get("reference_image_paths") or []
        inline = media.get("image")
        if paths:
            if not isinstance(paths, (list, tuple)) or not 1 <= len(paths) <= 2:
                raise OmniClientError("Editing requires 1 or 2 reference_image_paths")
            reference_paths = [str(Path(path).resolve()) for path in paths]
            ref_sizes = [image_size(path, "Editing reference") for path in reference_paths]
            reference_input = {"reference_image_paths": reference_paths}
        else:
            images = inline if isinstance(inline, list) else [inline]
            if not 1 <= len(images) <= 2 or not all(isinstance(image, Image.Image) for image in images):
                raise OmniClientError("Editing requires 1 or 2 reference_image_paths or reference images")
            images = [ImageOps.exif_transpose(image) for image in images]
            ref_sizes = [image.size for image in images]
            reference_input = {"reference_images": images}
        if max_frames is not None and num_frames > max_frames:
            raise OmniClientError(f"Vidu S3 realtime supports at most {max_frames} frames")
        digests = {}
        if cache.capacity:
            references = reference_input.get("reference_images", reference_input.get("reference_image_paths"))
            digests = {"source": media_digest(video_path), "references": [media_digest(image) for image in references]}
        # num_frames above 1 edits that many leading source frames; the default edits the whole source.
        frame_limit = num_frames if num_frames > 1 else None
        width, height, num_frames = cache.get(
            "probe",
            lambda: (digests["source"], frame_limit, max_frames),
            lambda: probe_editing_source(video_path, frame_limit, max_frames=max_frames),
        )
        if max_frames is not None and num_frames > max_frames:
            raise OmniClientError(f"Vidu S3 realtime supports at most {max_frames} frames")
        return {
            "task": "editing",
            "text": text,
            "seed": seed,
            "num_frames": num_frames,
            "resolution": resolution,
            "aspect": width / height,
            "video_path": str(video_path),
            "source_size": (width, height),
            "reference_sizes": ref_sizes,
            "digests": digests,
            **reference_input,
        }


def load_request_audio(payload: dict, duration: float) -> torch.Tensor:
    import soundfile as sf

    try:
        if "audio_waveform" in payload:
            samples, sample_rate = payload["audio_waveform"]
            wave = torch.as_tensor(samples, dtype=torch.float32)
            if wave.ndim == 1:
                wave = wave.unsqueeze(0)
            elif wave.ndim == 2 and wave.size(0) > 2 and wave.size(1) in (1, 2):
                wave = wave.T
        else:
            source = payload.get("audio_path")
            if source is None:
                source = io.BytesIO(pybase64.b64decode(payload["audio_base64"], validate=True))
            samples, sample_rate = sf.read(source, always_2d=True, dtype="float32")
            wave = torch.from_numpy(samples.T)
        if (
            isinstance(sample_rate, bool)
            or not isinstance(sample_rate, int)
            or sample_rate <= 0
            or wave.ndim != 2
            or wave.size(0) not in (1, 2)
            or not wave.size(1)
            or not torch.isfinite(wave).all()
        ):
            raise ValueError("Audio must contain finite mono or stereo samples at a positive sample rate")
        wave = wave.unsqueeze(0)
        if sample_rate != AUDIO_SAMPLE_RATE:
            wave = F.interpolate(
                wave,
                size=max(1, round(wave.size(-1) * AUDIO_SAMPLE_RATE / sample_rate)),
                mode="linear",
                align_corners=False,
            )
    except (OSError, sf.SoundFileError, TypeError, ValueError) as exc:
        raise OmniClientError(f"Invalid Vidu S3 driving audio: {exc}") from exc
    count = round(duration * AUDIO_SAMPLE_RATE)
    if wave.size(-1) < count:
        raise OmniClientError("Audio shorter than requested video duration")
    return wave[..., :count]


def run_on_rank_zero(group, callback, *, client_error: type[Exception] | None = None):
    """Run ``callback`` on rank 0 only and broadcast its CPU result to every rank.

    A failure on rank 0 reaches the other ranks instead of leaving them waiting
    in the broadcast: rank 0 always re-raises the original, and the other ranks
    raise ``client_error`` when the caller names one, else a ``RuntimeError``.
    """
    if group.world_size == 1:
        return callback()
    result = None
    if group.rank_in_group == 0:
        try:
            result = callback()
        except Exception as exc:
            group.broadcast_object((None, f"{type(exc).__name__}: {exc}"), src=0)
            raise
    result, error = group.broadcast_object((result, None), src=0)
    if error is not None:
        raise (client_error or RuntimeError)(error)
    return result


def text_encoder_path(model_root: Path) -> str:
    """Return the snapshot's T5Gemma directory, or the downloaded Hugging Face snapshot."""
    local = model_root / "local" / "text_encoder"
    if local.is_dir():
        return str(local)
    return download_weights_from_hf_specific(
        HF_TEXT_ENCODER,
        cache_dir=None,
        allow_patterns=["*.json", "*.model", "*.safetensors"],
        require_all=True,
    )


@torch.inference_mode()
def load_t5gemma_weights(model: nn.Module, path: str) -> None:
    """Stream T5Gemma weights from safetensors shards into *model*.

    Uses ``T5GemmaEncoderModelTP.load_weights`` which handles the
    QKV/gate_up merging and ``encoder.*`` prefix stripping.
    """
    import glob

    from safetensors import safe_open

    # Locate all safetensors shards in the checkpoint directory.
    shard_glob = os.path.join(path, "*.safetensors")
    shards = sorted(glob.glob(shard_glob))
    if not shards:
        raise FileNotFoundError(f"No safetensors found at {path}")

    def iter_weights():
        for shard in shards:
            with safe_open(shard, framework="pt") as f:
                for key in f.keys():
                    yield key, f.get_tensor(key).to(torch.bfloat16)

    model.load_weights(iter_weights())


@torch.inference_mode()
def encode_prompts(
    tokenizer,
    text_encoder: nn.Module,
    prompts: list[str],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Tokenise and T5Gemma-encode *prompts*; returns per-prompt (embed, mask)."""
    tokens = tokenizer(
        prompts,
        padding=len(prompts) > 1,
        truncation=True,
        max_length=MAX_TEXT_TOKENS,
        return_tensors="pt",
    )
    device = next(text_encoder.parameters()).device
    tokens = {k: v.to(device) for k, v in tokens.items()}
    hidden = text_encoder(
        input_ids=tokens["input_ids"],
        attention_mask=tokens["attention_mask"],
    ).cpu()  # T5GemmaEncoderModelTP returns last_hidden_state directly
    lengths = tokens["attention_mask"].sum(1).tolist()
    embeds = [hidden[i : i + 1, :n].contiguous() for i, n in enumerate(lengths)]
    masks = [tokens["attention_mask"][i : i + 1, :n].cpu() for i, n in enumerate(lengths)]
    return embeds, masks


def media_digest(media: str | Path | Image.Image) -> str:
    """SHA-256 of a media file, or of an inline image's pixels: the cache key that follows its content."""
    digest = hashlib.sha256()
    if isinstance(media, Image.Image):
        digest.update(f"{media.mode} {media.size}".encode())
        digest.update(media.tobytes())
        return digest.hexdigest()
    with open(media, "rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def encode_source(
    vae: ViduS3VideoCodec,
    path: str,
    size: tuple[int, int],
    num_frames: int,
    source_size: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """Encode the first *num_frames* frames of an Editing source at the backbone canvas *size*.

    The causal VAE decodes a head frame plus groups of four, so the source is
    padded to (at least 9 frames, then 1+4N) by repeating its last frame;
    ``num_frames`` crops the padding off the output.
    """
    src = load_video(path, size=size, limit=num_frames, source_size=source_size).to(device)
    inference_frames = max(9, num_frames)
    inference_frames += (1 - inference_frames) % 4
    if padding := inference_frames - num_frames:
        src = torch.cat((src, src[:, :, -1:].expand(-1, -1, padding, -1, -1)), dim=2)
    return vae.encode(src)


def encode_portrait(
    vae: ViduS3VideoCodec, portrait: str | Image.Image, size: tuple[int, int], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode the Avatar portrait at the backbone canvas *size* and at the refiner's doubled canvas."""
    width, height = size
    low = load_image(portrait, (width, height)).to(device)
    high = load_image(portrait, (2 * width, 2 * height)).to(device)
    return vae.encode(low, image=True), vae.encode(high, image=True)


def frames_to_host_rgb(frames: torch.Tensor) -> np.ndarray:
    """Return ``[C, T, H, W]`` frames in ``[-1, 1]`` as a contiguous ``[T, H, W, C]`` uint8 host array.

    The layout change happens on the device, so the host receives one dense
    block it can hand on without another copy. On CUDA the copy lands in pinned
    memory, which the device writes at full bus speed.
    """
    rgb = frames.permute(1, 2, 3, 0).clamp(-1, 1).add(1).mul(127.5).round().byte().contiguous()
    if rgb.device.type != "cuda":
        return rgb.cpu().numpy()
    host = torch.empty(rgb.shape, dtype=torch.uint8, pin_memory=True)
    host.copy_(rgb, non_blocking=True)
    torch.accelerator.current_stream(rgb.device).synchronize()
    return host.numpy()


class ConditioningCache:
    """Recent conditioning results, by their kind and the inputs that determine them.

    Entries are tensors the pipeline reads and never modifies. Each kind keeps
    its *capacity* most recently used entries, so a prompt does not push out a
    soundtrack. With a capacity of zero nothing is kept and no key is built, so
    no media is hashed.
    """

    def __init__(self, capacity: int = 4) -> None:
        self.capacity = capacity
        self.entries: dict[str, OrderedDict[tuple, object]] = {}

    def get(self, kind: str, key: Callable[[], tuple], compute: Callable[[], object]):
        """Return the *kind* entry for the inputs *key* gives, computing it on a miss.

        *key* is called only when entries are kept.
        """
        if not self.capacity:
            return compute()
        entries = self.entries.setdefault(kind, OrderedDict())
        inputs = key()
        if inputs in entries:
            entries.move_to_end(inputs)
            return entries[inputs]
        value = entries[inputs] = compute()
        while len(entries) > self.capacity:
            entries.popitem(last=False)
        return value

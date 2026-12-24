# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 pipeline for vLLM-Omni.

Supports Avatar (audio-driven talking-head) and Editing (reference-guided
video editing) for both the Mini (Dense INT8, 1 GPU or CP4) and Pro
(MoE W4A8, TP4) variants.

Scope: offline, one request at a time, no batching, no step execution, no CFG,
no LoRA, no offload, no CUDA graphs. Avatar runs 3 denoise steps; Editing 2.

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
import math
import os
import subprocess
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, nullcontext
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from time import perf_counter
from typing import ClassVar

import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from torch import nn
from transformers import AutoConfig, AutoTokenizer
from vllm.logger import init_logger

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import get_sp_group, get_world_group
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.models.interface import SupportAudioInput, SupportAudioOutput, SupportImageInput
from vllm_omni.diffusion.request_streaming import get_emit_chunk
from vllm_omni.diffusion.utils.media_utils import ChunkedMP4Encoder
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

from .conditioning import (
    DacAudioVAE,
    Wav2Vec2Encoder,
    build_avatar_audio,
    canvas_size,
    encode_avatar_dac_shard,
    encode_avatar_speech,
    image_size,
    join_avatar_audio,
    load_image,
    load_video,
    prepare_avatar_audio,
    probe_editing_source,
)
from .utils import (
    ViduS3AvatarBackboneRequest,
    ViduS3AvatarRefinerRequest,
    ViduS3EditingBackboneRequest,
    ViduS3EditingRefinerRequest,
    ascend_avatar_acceleration,
    pack_rgb_frames,
    parse_prompt_timeline,
    watermark_frames,
    watermark_mask,
)
from .vae import ViduS3VideoCodec
from .weights import ViduS3Checkpoint

logger = init_logger(__name__)

HF_TEXT_ENCODER = "google/t5gemma-9b-9b-prefixlm-it"
HF_WAV2VEC = "facebook/wav2vec2-base-960h"
HF_VIDEO_VAE = "Wan-AI/Wan2.2-TI2V-5B"
VIDEO_VAE_FILE = "Wan2.2_VAE.pth"
MAX_TEXT_TOKENS = 4096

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
# The head is FP32 and the body is BF16. Refiner consumes FP32; enforce the
# same wire dtype at both ends, including body-only windows.
AVATAR_LATENT_WIRE_DTYPE = torch.float32


@dataclass(frozen=True)
class AvatarStageWindow:
    low_resolution: torch.Tensor
    upscaled: torch.Tensor


# ---------------------------------------------------------------------------
# Post-process hook (registered in registry.py)
# ---------------------------------------------------------------------------


def vidu_s3_post_process(
    output: tuple[bytes, int | None] | tuple[torch.Tensor, torch.Tensor, int], output_type: str = "np"
) -> dict:
    """Expose a whole MP4 or a decoded Avatar window and its audio."""
    del output_type
    if len(output) == 3:
        frames, audio, sample_rate = output
        return {"video": [frames], "fps": 24, "audio": [audio], "audio_sample_rate": sample_rate}
    video_bytes, sample_rate = output
    result: dict = {"video": [video_bytes], "fps": 24}
    if sample_rate is not None:
        result.update(audio=[None], audio_sample_rate=sample_rate)
    return result


def get_vidu_s3_post_process_func(od_config: OmniDiffusionConfig):
    del od_config
    return vidu_s3_post_process


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class ViduS3Pipeline(nn.Module, SupportImageInput, SupportAudioInput, SupportAudioOutput):
    """Vidu S3 Avatar / Editing pipeline.

    **Loading.**  ``__init__`` only validates the configuration and reads
    ``model_index.json`` to resolve the task/variant, so the pipeline can be
    constructed from a local snapshot without tensor files. A Hub model resolves
    its selected partition during construction. :meth:`ensure_loaded` builds the
    text encoder and the Avatar audio stack.  The VAE, backbone and refiner
    load inside each request one stage at a time by default. Avatar Mini can
    retain the video weights across stages and requests on Ascend.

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
        keep_video_models_resident (bool):
            Reuse Avatar Mini's video weights on Ascend. Move the text encoder
            off the video NPUs and leave capacity for all three models and
            their activations. Off by default.
        allow_shared_conditioning_device (bool):
            Allow conditioning on a video NPU with resident weights. Check
            free device memory for the intended resolution before enabling.
        experimental_avatar_stage_mode (str):
            On eight 910B2C devices, dedicate ranks 0–3 to refinement and
            ranks 4–7 to the backbone. ``overlap`` hands off each window;
            ``serial`` uses the same placement but collects all windows
            before refining, for a controlled comparison.
    """

    supports_request_batch: ClassVar[bool] = False
    supports_step_execution: ClassVar[bool] = False
    dummy_run_num_frames: ClassVar[int] = 0
    support_image_input: ClassVar[bool] = True
    support_audio_input: ClassVar[bool] = True

    # Empty: all weights loaded lazily; loader skips the strict check.
    weights_sources: ClassVar[list] = []

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        del prefix
        super().__init__()
        self.od_config = od_config
        validate_configuration(od_config)

        cfg = getattr(od_config, "model_config", None) or {}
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
        self.text_encoder_device = torch.device(cfg.get("text_encoder_device") or get_local_device())
        self.revision = od_config.revision
        self.model_root = resolve_model_root(str(od_config.model), self.revision, variant_str)

        # Cheap metadata read (no tensor load) so task/variant are available
        # without touching checkpoint files.
        self.checkpoint = ViduS3Checkpoint.from_snapshot(self.model_root, variant_str, validate=False)
        self.task = self.checkpoint.task  # "avatar" | "editing"
        self.variant = self.checkpoint.variant  # "pro" | "mini"
        validate_parallelism(od_config, self.variant)

        self.device = get_local_device()
        self.avatar_stage_mode = cfg.get("experimental_avatar_stage_mode")
        staged_pro = variant_str == "avatar-pro" and self.avatar_stage_mode is not None
        avatar_staged_variant = variant_str == "avatar-mini" or staged_pro
        self.experimental_spatial_lightvae = cfg.get("experimental_spatial_lightvae", False)
        world_size = od_config.parallel_config.world_size
        if self.experimental_spatial_lightvae and (
            not avatar_staged_variant or self.device.type != "npu" or world_size == 1
        ):
            raise ValueError("experimental_spatial_lightvae requires Avatar Mini or staged Avatar Pro on Ascend")
        self.keep_video_models_resident = cfg.get("keep_video_models_resident", False)
        if self.keep_video_models_resident:
            if not avatar_staged_variant or self.device.type != "npu":
                raise ValueError("keep_video_models_resident requires Avatar Mini or staged Avatar Pro on Ascend")
            shares_video_device = self.text_encoder_device.type == "npu" and (
                self.text_encoder_device.index is None or self.text_encoder_device.index < world_size
            )
            if shares_video_device and not cfg.get("allow_shared_conditioning_device", False):
                raise ValueError("Sharing resident video and conditioning weights requires allow_shared_conditioning_device")
        self.ascend_avatar_fast = False
        if self.task == "avatar" and self.device.type == "npu":
            from vllm_omni.platforms.npu.models.vidu_s3 import supports_avatar_acceleration

            self.ascend_avatar_fast = supports_avatar_acceleration(self.device)
        self.experimental_910b2c_int8 = cfg.get("experimental_910b2c_int8", False)
        experimental_fast = cfg.get("experimental_910b2c_fast", False)
        if self.experimental_910b2c_int8 or experimental_fast:
            if (
                not avatar_staged_variant or self.device.type != "npu"
                or (self.experimental_910b2c_int8 and staged_pro)
            ):
                raise ValueError("This experimental 910B2C path is unavailable for the selected Avatar variant")
            import torch_npu

            if torch_npu.npu.get_device_name(self.device) != "Ascend910B2C":
                raise ValueError("Experimental 910B2C kernels require Ascend910B2C")
        self.ascend_avatar_fast |= experimental_fast
        self.avatar_pro_expert_matmul = cfg.get("experimental_avatar_pro_expert_matmul", False)
        self.avatar_pro_fused_linear = cfg.get("experimental_avatar_pro_fused_linear", False)
        self.avatar_pro_fused_combine = cfg.get("experimental_avatar_pro_fused_combine", False)
        self.avatar_pro_native_routes = cfg.get("experimental_avatar_pro_native_routes", False)
        if self.avatar_pro_expert_matmul and not (staged_pro and experimental_fast):
            raise ValueError("experimental_avatar_pro_expert_matmul requires staged Avatar Pro on 910B2C")
        if self.avatar_pro_fused_linear and not self.avatar_pro_expert_matmul:
            raise ValueError("experimental_avatar_pro_fused_linear requires Pro expert matmul")
        if (self.avatar_pro_fused_combine or self.avatar_pro_native_routes) and not self.avatar_pro_fused_linear:
            raise ValueError("Pro fused combine and native routing require Pro fused linear")
        self.avatar_reuse_history = cfg.get("experimental_avatar_reuse_history", False)
        self.avatar_reuse_caption = cfg.get("experimental_avatar_reuse_caption", False)
        self.avatar_pack_history = cfg.get("experimental_avatar_pack_history", False)
        self.avatar_compact_modulation = cfg.get("experimental_avatar_compact_modulation", False)
        self.avatar_native_norm = cfg.get("experimental_avatar_native_norm", False)
        self.avatar_tiled_rope = cfg.get("experimental_avatar_tiled_rope", False)
        self.avatar_lossless_vae = cfg.get("experimental_avatar_lossless_vae", False)
        self.avatar_fused_vae_norm = cfg.get("experimental_avatar_fused_vae_norm", False)
        self.avatar_sharded_feedback = cfg.get("experimental_avatar_sharded_feedback", False)
        self.avatar_parallel_conditioning = cfg.get("experimental_avatar_parallel_conditioning", False)
        self.avatar_sharded_dac = cfg.get("experimental_avatar_sharded_dac", False)
        self.avatar_parallel_portraits = cfg.get("experimental_avatar_parallel_portraits", False)
        self.avatar_deferred_rgb = cfg.get("experimental_avatar_deferred_rgb", False)
        self.avatar_refiner_cache_positions = cfg.get("experimental_avatar_refiner_cache_positions", False)
        self.avatar_split_media_gather = cfg.get("experimental_avatar_split_media_gather", False)
        self.avatar_packed_media_gather = cfg.get("experimental_avatar_packed_media_gather", False)
        self.avatar_implicit_vae_padding = cfg.get("experimental_avatar_implicit_vae_padding", False)
        self.avatar_image_conv2d = cfg.get("experimental_avatar_image_conv2d", False)
        self.avatar_compact_decode_gather = cfg.get("experimental_avatar_compact_decode_gather", False)
        self.avatar_trim_decode_halo = cfg.get("experimental_avatar_trim_decode_halo", False)
        self.avatar_overlap_decode_stages = cfg.get("experimental_avatar_overlap_decode_stages", False)
        self.avatar_async_rgb = cfg.get("experimental_avatar_async_rgb", False)
        self.avatar_backbone_tiled_rope = cfg.get("experimental_avatar_backbone_tiled_rope", False)
        self.avatar_fast_conditioning_transfer = cfg.get("experimental_avatar_fast_conditioning_transfer", False)
        self.avatar_precompute_upscale = cfg.get("experimental_avatar_precompute_upscale", False)
        self.avatar_precompute_refiner_noise = cfg.get("experimental_avatar_precompute_refiner_noise", False)
        self.avatar_transposed_int8 = cfg.get("experimental_avatar_transposed_int8", False)
        self.avatar_overlap_refiner_video_values = cfg.get("experimental_avatar_overlap_refiner_video_values", False)
        self.avatar_implicit_feedback_padding = cfg.get("experimental_avatar_implicit_feedback_padding", False)
        self.avatar_prefetch_latents = cfg.get("experimental_avatar_prefetch_latents", False)
        self.avatar_device_latent_bridge = cfg.get("experimental_avatar_device_latent_bridge", False)
        self.avatar_refiner_bsnd = cfg.get("experimental_avatar_refiner_bsnd", False)
        self.avatar_refiner_joint_qkv = cfg.get("experimental_avatar_refiner_joint_qkv", False)
        self.avatar_refiner_predequant_fc2 = cfg.get("experimental_avatar_refiner_predequant_fc2", False)
        if self.avatar_implicit_feedback_padding and not self.avatar_image_conv2d:
            raise ValueError("Avatar implicit feedback padding requires single-frame Conv2D")
        if self.avatar_prefetch_latents and self.avatar_stage_mode != "overlap":
            raise ValueError("Avatar latent prefetch requires experimental_avatar_stage_mode='overlap'")
        if self.avatar_device_latent_bridge and not self.avatar_prefetch_latents:
            raise ValueError("Avatar device latent bridge requires ordered latent prefetch")
        if self.avatar_refiner_bsnd and (
            self.avatar_stage_mode != "overlap" or not self.avatar_native_norm or not self.avatar_tiled_rope
        ):
            raise ValueError("Avatar Refiner BSND requires overlap, native norm and tiled RoPE")
        if self.avatar_refiner_joint_qkv and not (self.avatar_refiner_bsnd and self.avatar_overlap_refiner_video_values):
            raise ValueError("Avatar Refiner joint QKV requires BSND and video V exchange overlap")
        if self.avatar_refiner_predequant_fc2 and (
            self.avatar_stage_mode != "overlap" or not self.avatar_transposed_int8
        ):
            raise ValueError("Avatar Refiner predequantized FC2 requires overlap and transposed INT8")
        if self.avatar_overlap_refiner_video_values and self.avatar_stage_mode != "overlap":
            raise ValueError("Refiner video V exchange overlap requires experimental_avatar_stage_mode='overlap'")
        if self.avatar_precompute_upscale and self.avatar_stage_mode != "overlap":
            raise ValueError("Avatar upscaler overlap requires experimental_avatar_stage_mode='overlap'")
        if self.avatar_precompute_refiner_noise and not self.avatar_precompute_upscale:
            raise ValueError("Avatar Refiner noise precompute requires the producer upscaler")
        if self.avatar_image_conv2d and not self.avatar_lossless_vae:
            raise ValueError("Avatar single-frame Conv2D requires the lossless VAE fast path")
        if self.avatar_implicit_vae_padding and not self.avatar_lossless_vae:
            raise ValueError("Avatar decoder implicit padding requires the lossless VAE fast path")
        if self.avatar_fused_vae_norm and not self.avatar_lossless_vae:
            raise ValueError("Avatar fused VAE normalization requires the lossless VAE fast path")
        if self.avatar_sharded_feedback and not (
            self.avatar_stage_mode == "overlap" and self.experimental_spatial_lightvae
            and self.avatar_implicit_feedback_padding and self.avatar_fused_vae_norm
        ):
            raise ValueError("Avatar sharded feedback requires staged spatial LightVAE, implicit Conv2D and fused VAE norm")
        if self.avatar_parallel_conditioning and not (
            self.avatar_stage_mode == "overlap" and self.avatar_fast_conditioning_transfer
        ):
            raise ValueError("Avatar parallel conditioning requires overlap and device tensor transfer")
        if self.avatar_sharded_dac and not self.avatar_parallel_conditioning:
            raise ValueError("Avatar sharded DAC requires parallel conditioning")
        if self.avatar_parallel_portraits and not self.avatar_parallel_conditioning:
            raise ValueError("Avatar parallel portraits require parallel conditioning")
        if self.avatar_deferred_rgb and not (
            self.avatar_stage_mode == "overlap" and self.avatar_async_rgb and self.avatar_compact_decode_gather
        ):
            raise ValueError("Avatar deferred RGB requires overlap, compact decode gather and async RGB transport")
        if self.avatar_compact_decode_gather and not self.experimental_spatial_lightvae:
            raise ValueError("Avatar compact decode gather requires spatial LightVAE")
        if self.avatar_trim_decode_halo and not (
            self.avatar_stage_mode == "overlap" and self.avatar_lossless_vae and self.avatar_compact_decode_gather
        ):
            raise ValueError("Avatar decode halo trim requires overlap, lossless VAE and compact decode gather")
        if self.avatar_overlap_decode_stages and not self.avatar_trim_decode_halo:
            raise ValueError("Avatar decode stage overlap requires decode halo trim")
        if self.avatar_split_media_gather and not (
            self.avatar_sharded_feedback and self.avatar_deferred_rgb and od_config.streaming_output
        ):
            raise ValueError("Avatar split media gather requires sharded feedback and streaming RGB")
        if self.avatar_packed_media_gather and not self.avatar_split_media_gather:
            raise ValueError("Avatar packed media gather requires separate feedback and media collectives")
        optimization_flags = (
            self.avatar_reuse_history,
            self.avatar_reuse_caption,
            self.avatar_pack_history,
            self.avatar_compact_modulation,
            self.avatar_native_norm,
            self.avatar_tiled_rope,
            self.avatar_lossless_vae,
            self.avatar_fused_vae_norm,
            self.avatar_sharded_feedback,
            self.avatar_parallel_conditioning,
            self.avatar_deferred_rgb,
            self.avatar_refiner_cache_positions,
            self.avatar_split_media_gather,
            self.avatar_packed_media_gather,
            self.avatar_implicit_vae_padding,
            self.avatar_compact_decode_gather,
            self.avatar_trim_decode_halo,
            self.avatar_overlap_decode_stages,
            self.avatar_async_rgb,
            self.avatar_backbone_tiled_rope,
            self.avatar_fast_conditioning_transfer,
            self.avatar_precompute_upscale,
            self.avatar_precompute_refiner_noise,
            self.avatar_transposed_int8,
            self.avatar_overlap_refiner_video_values,
            self.avatar_implicit_feedback_padding,
            self.avatar_prefetch_latents,
            self.avatar_device_latent_bridge,
            self.avatar_refiner_bsnd,
            self.avatar_refiner_joint_qkv,
            self.avatar_refiner_predequant_fc2,
        )
        if any(optimization_flags) and (not avatar_staged_variant or not experimental_fast):
            raise ValueError("Avatar optimization experiments require a supported Avatar variant and the 910B2C fast path")
        if staged_pro and any((
            self.avatar_reuse_caption, self.avatar_pack_history, self.avatar_backbone_tiled_rope,
        )):
            raise ValueError("The Dense caption, packed history and backbone RoPE switches do not apply to Avatar Pro")
        self.avatar_backbone_group = self.avatar_refiner_group = self.avatar_bridge = None
        self.avatar_media_group = None
        self.avatar_decode_group = None
        self.euler_groups = None
        self.euler_model = None
        self.text_source_rank = 0
        if staged_pro and self.avatar_fast_conditioning_transfer and not self.text_encoder_sharded and (
            os.environ.get("VIDU_PRO_TEXT_RANK3") == "1" or os.environ.get("VIDU_PRO_TEXT_RANK7") == "1"
        ):
            self.text_source_rank = 7 if os.environ.get("VIDU_PRO_TEXT_RANK7") == "1" else 3
            self.text_encoder_device = self.device
        self.avatar_caption_prepass = os.environ.get("VIDU_PRO_CAPTION_PREPASS", "") if staged_pro else ""
        if self.avatar_caption_prepass not in ("", "verify", "sliced"):
            raise ValueError("VIDU_PRO_CAPTION_PREPASS must be empty, verify, or sliced")
        self.avatar_backbone_rank = self.avatar_refiner_rank = None
        if self.avatar_stage_mode is not None:
            if (
                self.avatar_stage_mode not in ("serial", "overlap")
                or not experimental_fast
                or not self.keep_video_models_resident
                or world_size != 8
            ):
                raise ValueError("Avatar stage splitting requires serial/overlap, the 910B2C fast path, CP8 and residency")
            ranks = get_world_group().ranks
            self.avatar_refiner_rank, self.avatar_backbone_rank = ranks[0], ranks[4]
            # Create the groups in the same order on all ranks.
            timeout = timedelta(seconds=300 if staged_pro else 90)
            self.avatar_refiner_group = dist.new_group(ranks[:4], backend="hccl", timeout=timeout)
            self.avatar_backbone_group = dist.new_group(ranks[4:], backend="hccl", timeout=timeout)
            if staged_pro and os.environ.get("VIDU_PRO_EULER_TAIL") == "1":
                from datetime import timedelta as delta
                lane = get_world_group().rank_in_group % 4
                self.euler_tp = dist.new_group(ranks[:4], backend="hccl", timeout=timeout)
                self.euler_peer = ranks[get_world_group().rank_in_group ^ 4]
                self.euler_groups = tuple(
                    [dist.new_group([ranks[i], ranks[i+4]], backend=backend, timeout=delta(seconds=90))
                     for i in range(4)][lane] for backend in ("hccl", "hccl", "gloo")
                )
            if self.avatar_split_media_gather:
                self.avatar_media_group = dist.new_group(ranks[:4], backend="hccl", timeout=timeout)
                if os.getenv("VIDU_PRO_DECODE_SIDE") == "1":
                    self.avatar_decode_group = dist.new_group(ranks[:4], backend="hccl", timeout=timeout)
            self.avatar_bridge = dist.new_group(
                [self.avatar_refiner_rank, self.avatar_backbone_rank],
                backend="hccl" if self.avatar_device_latent_bridge else "gloo",
                timeout=timeout,
            )
        if od_config.streaming_output and self.avatar_stage_mode is None:
            raise ValueError("Vidu S3 streaming_output requires experimental_avatar_stage_mode")
        self.loaded = False
        self.profile_stages = os.environ.get("VLLM_OMNI_VIDU_S3_PROFILE") == "1"
        self.time_stages = os.environ.get("VLLM_OMNI_VIDU_S3_STAGE_TIMINGS") == "1"
        self.deferred_trace = os.environ.get("VIDU_PRO_DEFER_FIRST_TRACE") == "1"
        self.first_samples = {}
        self.trace_avatar = self.deferred_trace or os.environ.get("VIDU_PRO_TRACE_TENSORS") == "1"
        self.trace_avatar_text = self.trace_avatar or os.environ.get("VIDU_PRO_TRACE_TEXT") == "1"

        # Component holders; populated by ensure_loaded().
        self.backbone: nn.Module | None = None
        self.avatar_upscaler: nn.Module | None = None
        self.refiner: nn.Module | None = None
        self.vae: ViduS3VideoCodec | None = None
        self.tokenizer = None
        self.text_encoder: nn.Module | None = None
        self.audio_vae: DacAudioVAE | None = None
        self.speech_encoder: Wav2Vec2Encoder | None = None

    def _span(self, name: str):
        if self.profile_stages:
            return torch.profiler.record_function(f"vidu_s3::{name}")
        return nullcontext()

    def _fingerprint(self, name: str, tensor: torch.Tensor, *, rank: int, text_only: bool = False) -> None:
        enabled = self.trace_avatar_text if text_only else self.trace_avatar
        if enabled and get_world_group().rank == rank:
            if self.deferred_trace:
                if name in ("text_source_0", "text_0", "input_portrait", "audio_dac", "audio_speech",
                            "backbone_0", "sent_0", "received_0", "refiner_0"):
                    self.first_samples[name] = tensor.detach().clone()
                return
            raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
            logger.info("Vidu Pro fingerprint rank=%d %s=%s", rank, name, hashlib.sha256(raw).hexdigest())

    def _stage(self, name: str, callback, *args, **kwargs):
        with self._span(name):
            if not self.time_stages:
                return callback(*args, **kwargs)
            world = get_world_group()
            rank = world.rank
            if rank not in (world.ranks[0], self.avatar_backbone_rank) and name != "dac_shard" and not (
                name == "t5gemma" and rank == world.ranks[self.text_source_rank]
            ):
                return callback(*args, **kwargs)
            devices = {self.device}
            if rank == world.ranks[self.text_source_rank] and self.text_encoder_device.type != "cpu":
                devices.add(self.text_encoder_device)

            for device in devices:
                torch.accelerator.synchronize(device)
            start = perf_counter()
            result = callback(*args, **kwargs)
            for device in devices:
                torch.accelerator.synchronize(device)
            end = perf_counter()
            print(f"Vidu S3 stage {name}: {end - start:.6f} s rank={rank} start={start:.6f} end={end:.6f}", flush=True)
            return result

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

    def release(self) -> None:
        """Return a stage's memory to the driver.

        Requests run one stage at a time (encode, backbone, refine) and release
        each model before loading the next, so two stages never share a card.
        Only the largest single stage stays resident.
        """
        gc.collect()
        if torch.accelerator.is_available():
            torch.accelerator.synchronize()
            torch.accelerator.empty_cache()

    def ensure_loaded(self) -> None:
        """Build the conditioning encoders (idempotent).

        With TP every rank builds its T5Gemma shard, because the shards encode
        together. Otherwise rank 0 alone builds T5Gemma. The Avatar audio
        encoders are built on rank 0, or on the Backbone leader when parallel
        conditioning is enabled. :meth:`run` broadcasts their outputs and
        loads the video stack (VAE, Backbone, Refiner) on demand.
        """
        if self.loaded:
            return
        self.checkpoint.validate()  # check shard files now that we need them
        group = get_world_group()
        conditioning_rank = group.rank_in_group == 0

        # ── text encoder (T5Gemma-9B, reuses vllm_omni t5_gemma_encoder) ──────
        if self.text_encoder_sharded or group.rank_in_group == self.text_source_rank:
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
            if os.getenv("VIDU_PRO_CPU_TEXT_ROPE") == "1":
                seen = set()
                for layer in self.text_encoder.layers:
                    rope = layer.self_attn.rotary_emb
                    if id(rope) in seen:
                        continue
                    seen.add(id(rope))
                    cache = rope.cos_sin_cache
                    dim = rope.rotary_dim
                    pos = torch.arange(cache.size(0), dtype=torch.float32, device="cpu")
                    band = torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim
                    phase = torch.outer(pos, 1.0 / (rope.base ** band))
                    table = torch.cat((phase.cos(), phase.sin()), dim=-1).to(cache.dtype)
                    def fingerprint(t):
                        return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()
                    logger.info("Vidu text RoPE init %s -> %s", fingerprint(cache), fingerprint(table))
                    cache.copy_(table)

        # ── audio components (Avatar only) ────────────────────────────────────
        audio_rank = group.rank == self.avatar_backbone_rank if self.avatar_parallel_conditioning else conditioning_rank
        dac_rank = group.rank_in_group >= 5 if self.avatar_sharded_dac else audio_rank
        if self.task == "avatar" and dac_rank:
            audio_device = self.device if self.avatar_parallel_conditioning else (
                self.text_encoder_device if self.ascend_avatar_fast else torch.device("cpu")
            )
            self.audio_vae = DacAudioVAE(self.model_root / "audio_vae", device=audio_device)
        if self.task == "avatar" and audio_rank:
            local_w2v = self.model_root / "local" / "wav2vec"
            w2v_path = str(local_w2v) if local_w2v.is_dir() else HF_WAV2VEC
            self.speech_encoder = Wav2Vec2Encoder(w2v_path, device=self.device)

        # Mark every parameter optional so the loader skips the strict check.
        for param in self.parameters():
            param.is_checkpoint_optional = True

        self.loaded = True

    def load_vae(self) -> ViduS3VideoCodec:
        decode_group = None
        if self.experimental_spatial_lightvae:
            if self.avatar_stage_mode is None:
                decode_group = get_world_group().device_group
            elif get_world_group().rank_in_group < 4:
                decode_group = self.avatar_decode_group if self.avatar_decode_group is not None else self.avatar_refiner_group
        codec = ViduS3VideoCodec(
            self.wan_vae_path(),
            self.model_root / "lightvae" / "decoder.safetensors",
            group=get_world_group().device_group if self.variant == "pro" and self.avatar_stage_mode is None else None,
            device=self.device,
            decode_group=decode_group,
            compact_decode_gather=self.avatar_compact_decode_gather,
            trim_decode_halo=self.avatar_trim_decode_halo,
            overlap_decode_stages=self.avatar_overlap_decode_stages,
        )
        if self.avatar_lossless_vae:
            from vllm_omni.diffusion.distributed.autoencoders.wan_vae_fastpath import (
                install_wan_vae_encoder_fastpath,
                install_wan_vae_fastpath,
            )

            encoder = install_wan_vae_encoder_fastpath(codec.vae, level="lossless")
            decoder = install_wan_vae_fastpath(codec.vae, level="lossless")
            if not encoder.installed or not decoder.installed:
                raise RuntimeError(f"Vidu Wan VAE fast path was not installed: {encoder}, {decoder}")
            if self.avatar_image_conv2d:
                from .vae import install_image_conv2d

                if not install_image_conv2d(codec.vae, implicit_padding=self.avatar_implicit_feedback_padding):
                    raise RuntimeError("Vidu single-frame Conv2D fast path found no eligible convolutions")
            if self.avatar_implicit_vae_padding:
                from .vae import install_decoder_implicit_spatial_padding

                if not install_decoder_implicit_spatial_padding(codec.vae):
                    raise RuntimeError("Vidu implicit padding found no eligible decoder convolutions")
            if self.avatar_fused_vae_norm:
                from .vae import install_ascend_norm_epilogue

                if not install_ascend_norm_epilogue(codec.vae):
                    raise RuntimeError("Vidu fused normalization found no eligible VAE norms")
        return codec

    def request_vae(self) -> ViduS3VideoCodec:
        if self.vae is not None:
            return self.vae
        vae = self.load_vae()
        if self.keep_video_models_resident:
            self.vae = vae
        return vae

    def load_backbone(self) -> nn.Module:
        if self.variant == "pro":
            from .moe_backbone import ViduS3MoEBackbone

            return ViduS3MoEBackbone(
                path=self.checkpoint.backbone,
                device=self.device,
                task=self.task,
                tp_group=self.avatar_backbone_group if self.avatar_stage_mode else get_world_group().device_group,
                avatar_expert_matmul=self.avatar_pro_expert_matmul,
                avatar_fused_linear=self.avatar_pro_fused_linear,
                avatar_fused_combine=self.avatar_pro_fused_combine,
                avatar_native_routes=self.avatar_pro_native_routes,
                avatar_reuse_history=self.avatar_reuse_history,
            )
        from .dense_backbone import ViduS3DenseBackbone

        sp_group = get_sp_group()
        cp_group = sp_group.device_group if sp_group.world_size > 1 else None
        if self.avatar_stage_mode is not None:
            cp_group = self.avatar_backbone_group
        backbone = ViduS3DenseBackbone(
            path=self.checkpoint.backbone,
            device=self.device,
            task=self.task,
            cp_group=cp_group,
            reuse_avatar_history=self.avatar_reuse_history,
            reuse_avatar_caption=self.avatar_reuse_caption,
            pack_avatar_history=self.avatar_pack_history,
            tiled_avatar_rope=self.avatar_backbone_tiled_rope,
        )
        if self.experimental_910b2c_int8:
            from .layers import Int8Linear

            # Limit the opt-in to the two projection layouts measured on 910B2C.
            targets = {"self_attention.x_qkv": ((12288, 4096), 64), "x_mlp.linear_fc1": ((21760, 4096), 128)}
            enabled = 0
            for name, module in backbone.named_modules():
                if isinstance(module, Int8Linear) and targets.get(".".join(name.split(".")[-2:])) == (
                    tuple(module.weight.shape),
                    module.group_size,
                ):
                    module.experimental_native_int8 = True
                    enabled += 1
            if not enabled:
                raise RuntimeError("No measured Avatar Mini INT8 projection layouts were found")
            logger.info("Vidu S3: enabled experimental 910B2C INT8 on %d backbone projections", enabled)
        return backbone

    def load_refiner(self) -> nn.Module:
        from .dense_refiner import ViduS3DenseRefiner

        # Refine on the video ranks assigned to this stage.
        return ViduS3DenseRefiner(
            path=self.checkpoint.refiner,
            device=self.device,
            task=self.task,
            cp_group=self.avatar_refiner_group if self.avatar_stage_mode else get_world_group().device_group,
            compact_avatar_modulation=self.avatar_compact_modulation,
            native_avatar_norm=self.avatar_native_norm,
            tiled_avatar_rope=self.avatar_tiled_rope,
            transposed_avatar_int8=self.avatar_transposed_int8,
            overlap_avatar_video_values=self.avatar_overlap_refiner_video_values,
            sequence_major_avatar_attention=self.avatar_refiner_bsnd,
            joint_avatar_qkv_buffer=self.avatar_refiner_joint_qkv,
            predequant_avatar_fc2=self.avatar_refiner_predequant_fc2,
            cache_avatar_positions=self.avatar_refiner_cache_positions,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Trigger lazy loading and drain the (empty) weight iterator."""
        self.ensure_loaded()
        for weight in weights:
            del weight
        return set()

    # ── forward ──────────────────────────────────────────────────────────────

    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        if self.ascend_avatar_fast:
            from vllm_omni.platforms.npu.models.vidu_s3 import fast_runtime_settings

            with ascend_avatar_acceleration(), fast_runtime_settings():
                return self._forward(request)
        return self._forward(request)

    def _forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        self.ensure_loaded()
        if request.is_dummy_run():
            return DiffusionOutput(output=None)

        group = get_world_group()
        try:
            payload = run_on_rank_zero(group, lambda: build_payload(request, self.task), client_error=OmniClientError)
        except INPUT_ERRORS as exc:
            raise OmniClientError(str(exc)) from exc

        try:
            if self.time_stages:
                torch.accelerator.reset_peak_memory_stats(self.device)
            result = self.run(payload, group)
            observed = getattr(self.text_encoder, "_vidu_cpu_samples", None)
            if observed is not None:
                for name, value in observed.items():
                    digest = hashlib.sha256(value.contiguous().view(torch.uint8).numpy()).hexdigest()
                    logger.info("Vidu CPU text sample %s=%s", name, digest)
                del self.text_encoder._vidu_cpu_samples
            if self.deferred_trace:
                for name, tensor in self.first_samples.items():
                    raw = tensor.contiguous().view(torch.uint8).cpu().numpy()
                    logger.info("Vidu deferred rank=%d %s=%s", group.rank, name, hashlib.sha256(raw).hexdigest())
                self.first_samples.clear()
            if self.time_stages and (group.rank_in_group == 0 or self.variant == "pro"):
                stats = torch.accelerator.memory_stats(self.device)
                gib = stats["allocated_bytes.all.peak"] / 2**30
                print(f"Vidu S3 video allocator peak: {gib:.3f} GiB rank={group.rank}", flush=True)
        except Exception as exc:
            self.first_samples.clear()
            raise RuntimeError(f"Vidu S3 inference failed: {exc}") from exc

        if isinstance(result, DiffusionOutput):
            return result
        return DiffusionOutput(output=result, post_process_func=vidu_s3_post_process)

    # ── inference ────────────────────────────────────────────────────────────

    def run(self, payload: dict, group) -> tuple[bytes | None, int | None] | DiffusionOutput:
        task = payload["task"]
        seed = payload["seed"]
        num_frames = payload["num_frames"]
        duration = (num_frames - 1) / 24.0 if task == "avatar" else num_frames / 24.0

        # The preset names the backbone area. The refiner doubles both axes, and
        # every canvas dimension is rounded to a 16-pixel grid.
        side = float(RESOLUTION_PRESETS[payload["resolution"]])
        w, h = canvas_size(side, payload["aspect"])

        wave = None
        audio_payload = None
        audio_error = None
        audio_source = group.ranks.index(self.avatar_backbone_rank) if self.avatar_parallel_conditioning else 0
        n_audio_chunks = max(1, round(duration * 2))
        dac_workers = min(3, n_audio_chunks) if self.avatar_sharded_dac else 0
        portrait_payload = None
        portrait_error = None

        if self.avatar_parallel_portraits and group.rank_in_group in (1, 2):
            # The Refiner's other ranks can prepare the two resolutions
            # without waiting for text or audio on the leaders.
            scale = 2 if group.rank_in_group == 1 else 1
            try:
                codec = self._stage("video_vae_load", self.request_vae)
                pixels = load_image(payload["image_path"], size=(scale * w, scale * h)).to(self.device)
                name = "portrait_encode_hr" if scale == 2 else "portrait_encode_lr"
                portrait_payload = {"latent": self._stage(name, codec.encode, pixels, image=True).contiguous()}
            except Exception as exc:
                portrait_error = exc

        def prepared_portrait():
            if portrait_error is not None:
                raise portrait_error
            assert portrait_payload is not None
            return portrait_payload

        def encode_audio(waveform: torch.Tensor) -> torch.Tensor:
            return self._stage(
                "audio_conditioning", build_avatar_audio, waveform, duration, self.audio_vae, self.speech_encoder,
                device=self.device,
            )

        if self.avatar_parallel_conditioning and audio_source <= group.rank_in_group <= audio_source + dac_workers:
            # These ranks prepare their audio in parallel with text on rank 0.
            # Everyone still enters the same broadcasts in the same order.
            try:
                wave = load_avatar_waveform(payload["audio_path"], duration)
                if not self.avatar_sharded_dac:
                    audio_payload = {"audio": encode_audio(wave)}
                else:
                    head, body = prepare_avatar_audio(wave, duration)
                    if group.rank_in_group == audio_source:
                        speech = self._stage("wav2vec2", encode_avatar_speech, self.speech_encoder, head, body)
                        audio_payload = {"audio": speech.contiguous()}
                    else:
                        shard = group.rank_in_group - audio_source - 1
                        first = shard * n_audio_chunks // dac_workers
                        stop = (shard + 1) * n_audio_chunks // dac_workers
                        latent = self._stage("dac_shard", encode_avatar_dac_shard, self.audio_vae, head, body, first, stop)
                        audio_payload = {"audio": latent.contiguous()}
            except Exception as exc:
                audio_error = exc

        # ── text encode ───────────────────────────────────────────────────────
        segments = parse_prompt_timeline(payload["text"], duration=max(1.0, duration + 0.5))
        if task == "editing" and len(segments) != 1:
            raise ValueError("Editing accepts one static prompt segment")
        prompts = [s.prompt for s in segments]
        if self.text_encoder_sharded:
            # Every TP rank runs its shard and receives the full embeddings.
            prompt_embeds, prompt_masks = self._stage(
                "t5gemma", encode_prompts, self.tokenizer, self.text_encoder, prompts
            )
        elif self.avatar_fast_conditioning_transfer:

            def encode_prompt_tensors():
                embeds, masks = self._stage("t5gemma", encode_prompts, self.tokenizer, self.text_encoder, prompts)
                if self.trace_avatar_text:
                    for i, (prompt, embed) in enumerate(zip(prompts, embeds)):
                        p_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                        logger.info("Vidu Pro prompt text segment=%d sha256=%s", i, p_hash)
                        self._fingerprint(f"text_source_{i}", embed, rank=group.ranks[self.text_source_rank], text_only=True)
                return {
                    **{f"embed{i}": x for i, x in enumerate(embeds)},
                    **{f"mask{i}": x for i, x in enumerate(masks)},
                }

            tensors = self._stage("text_conditioning_transfer", run_tensor_dict_on_rank_zero, group,
                                  encode_prompt_tensors, src=self.text_source_rank)
            prompt_embeds = [tensors[f"embed{i}"] for i in range(len(prompts))]
            prompt_masks = [tensors[f"mask{i}"] for i in range(len(prompts))]
        else:
            prompt_embeds, prompt_masks = run_on_rank_zero(
                group, lambda: self._stage("t5gemma", encode_prompts, self.tokenizer, self.text_encoder, prompts)
            )
        intervals = [(s.start, s.end) for s in segments]

        # ── stage: media encode (VAE only) ────────────────────────────────────
        vae = None if self.avatar_parallel_portraits else self._stage("video_vae_load", self.request_vae)
        try:
            if task == "avatar":
                if self.avatar_parallel_portraits:
                    ref_latent = self._stage(
                        "portrait_transfer_hr", run_tensor_dict_on_rank_zero, group, prepared_portrait, src=1,
                    )["latent"]
                    cond_latent = self._stage(
                        "portrait_transfer_lr", run_tensor_dict_on_rank_zero, group, prepared_portrait, src=2,
                    )["latent"]
                else:
                    img_lr = load_image(payload["image_path"], size=(w, h)).to(self.device)
                    img_hr = load_image(payload["image_path"], size=(2 * w, 2 * h)).to(self.device)
                    cond_latent = self._stage("portrait_encode_lr", vae.encode, img_lr, image=True)
                    ref_latent = self._stage("portrait_encode_hr", vae.encode, img_hr, image=True)

                if self.avatar_parallel_conditioning:
                    def prepared_audio():
                        if audio_error is not None:
                            raise audio_error
                        assert audio_payload is not None
                        return audio_payload

                    audio_cond = self._stage(
                        "audio_conditioning_transfer", run_tensor_dict_on_rank_zero, group, prepared_audio,
                        src=audio_source,
                    )["audio"]
                    if self.avatar_sharded_dac:
                        dac_shards = [
                            self._stage(
                                "dac_conditioning_transfer", run_tensor_dict_on_rank_zero, group, prepared_audio, src=src,
                            )["audio"]
                            for src in range(audio_source + 1, audio_source + 1 + dac_workers)
                        ]
                        audio_cond = join_avatar_audio(torch.cat(dac_shards, dim=2), audio_cond, self.device)
                    if wave is None:
                        wave = load_avatar_waveform(payload["audio_path"], duration)
                else:
                    wave = load_avatar_waveform(payload["audio_path"], duration)
                    if self.avatar_fast_conditioning_transfer:
                        audio_cond = self._stage(
                            "audio_conditioning_transfer",
                            run_tensor_dict_on_rank_zero,
                            group,
                            lambda: {"audio": encode_audio(wave)},
                        )["audio"]
                    else:
                        audio_cond = run_on_rank_zero(group, lambda: encode_audio(wave).cpu()).to(self.device)
                audio_ref = audio_cond[:, :64]
                speech_cond = audio_cond[:, 64:]
                soundtrack = F.pad(wave[0], (2000, 0))  # One frame of audio before the body.
            else:
                src = load_video(
                    payload["video_path"],
                    size=(w, h),
                    limit=payload["num_frames"],
                    source_size=payload["source_size"],
                ).to(self.device)
                # The causal VAE decodes a head frame plus groups of four, so the
                # source is padded to (at least 9 frames, then 1+4N) by repeating
                # its last frame; ``num_frames`` crops the padding off the output.
                inference_frames = max(9, num_frames)
                inference_frames += (1 - inference_frames) % 4
                if padding := inference_frames - num_frames:
                    src = torch.cat((src, src[:, :, -1:].expand(-1, -1, padding, -1, -1)), dim=2)
                # Each reference covers backbone area at its own aspect ratio, like a
                # source frame. The refiner's 2x canvas belongs to Avatar's HR
                # portrait only: a reference encoded at that size quadruples its
                # token count and pushes the backbone prefill out of distribution.
                reference_pixels = [
                    load_image(path, size=canvas_size(side, aspect), resample=Image.Resampling.BILINEAR).to(self.device)
                    for path, aspect in zip(payload["reference_image_paths"], payload["reference_aspects"])
                ]
                src_latent = vae.encode(src)
                ref_latents = tuple(vae.encode(pixels, image=True) for pixels in reference_pixels)
                reference = None
        finally:
            del vae
            if not self.keep_video_models_resident:
                self.release()

        # ── stage: backbone denoise (backbone only) ───────────────────────────
        # Avatar refines against the HR portrait from the first window; Editing
        # chains the previous decoded frame, so its reference comes from decode.
        if task == "avatar":
            reference = ref_latent
        if self.avatar_stage_mode is not None:
            return self.run_avatar_stages(
                group=group,
                num_frames=num_frames,
                seed=seed,
                width=2 * w,
                height=2 * h,
                duration=duration,
                cond=cond_latent,
                reference=ref_latent,
                prompt_embeds=prompt_embeds,
                prompt_masks=prompt_masks,
                intervals=intervals,
                audio_ref=audio_ref,
                speech_cond=speech_cond,
                soundtrack=soundtrack,
            )
        if self.backbone is None:
            self.backbone = self._stage("backbone_load", self.load_backbone)
        try:
            runtime_settings = nullcontext()
            if self.experimental_910b2c_int8:
                from vllm_omni.platforms.npu.models.vidu_s3 import fast_runtime_settings

                runtime_settings = fast_runtime_settings()
            with runtime_settings:
                windows = self._stage(
                    "backbone",
                    self.run_backbone,
                    task=task,
                    seed=seed,
                    prompt_embeds=prompt_embeds,
                    prompt_masks=prompt_masks,
                    intervals=intervals,
                    duration=duration,
                    cond=cond_latent if task == "avatar" else src_latent,
                    ref_latents=() if task == "avatar" else ref_latents,
                    audio_ref=audio_ref if task == "avatar" else None,
                    speech_cond=speech_cond if task == "avatar" else None,
                )
                if self.experimental_910b2c_int8:
                    torch.accelerator.synchronize()
            if not self.keep_video_models_resident:
                windows = [window.cpu() for window in windows]
        finally:
            if not self.keep_video_models_resident:
                self.backbone = None
                self.release()

        # ── stage: refiner + causal VAE decode ────────────────────────────────
        output_rank = group.rank == 0
        if self.ascend_avatar_fast:
            waveform = soundtrack.cpu().float().numpy() if output_rank else None
            sample_rate = 48_000
            encoder = (
                ChunkedMP4Encoder(
                    width=2 * w,
                    height=2 * h,
                    fps=24,
                    crf="18",
                    audio_waveform=waveform,
                    audio_sample_rate=sample_rate,
                )
                if output_rank
                else None
            )
            try:
                self.refine_and_decode(
                    task=task,
                    windows=windows,
                    reference=reference,
                    audio_ref=audio_ref,
                    seed=seed,
                    num_frames=num_frames,
                    output_rank=output_rank,
                    encoder=encoder,
                )
                if encoder is None:
                    return None, None
                return self._stage("mp4_finish", encoder.finish), sample_rate
            finally:
                if encoder is not None:
                    encoder.abort()

        video_frames = self.refine_and_decode(
            task=task,
            windows=windows,
            reference=reference,
            audio_ref=audio_ref if task == "avatar" else None,
            seed=seed,
            num_frames=num_frames,
            output_rank=output_rank,
        )

        if not output_rank:
            return None, None

        video = torch.cat(video_frames, dim=2)
        mp4_bytes = self._stage(
            "mp4_encode",
            encode_mp4,
            video,
            fps=24,
            audio=soundtrack if task == "avatar" else None,
            audio_sample_rate=48_000 if task == "avatar" else None,
        )
        sample_rate = 48_000 if task == "avatar" else None
        return mp4_bytes, sample_rate

    def run_avatar_stages(
        self,
        *,
        group,
        num_frames: int,
        seed: int,
        width: int,
        height: int,
        duration: float,
        cond: torch.Tensor,
        reference: torch.Tensor,
        prompt_embeds,
        prompt_masks,
        intervals,
        audio_ref: torch.Tensor,
        speech_cond: torch.Tensor,
        soundtrack: torch.Tensor,
    ) -> tuple[bytes | None, int | None] | DiffusionOutput:
        """Keep one ordered latent channel between Backbone and Refiner."""
        n_windows = (num_frames - 1) // 12
        output_rank = group.rank == self.avatar_refiner_rank
        trace_clock = self.variant == "pro" and os.environ.get("VIDU_PRO_STREAM_CLOCK") == "1"
        async_refiner_noise = self.variant == "pro" and os.environ.get("VIDU_PRO_ASYNC_REFINE_NOISE") == "1"
        clock: dict[str, list[float]] = {}

        def stamp(name: str) -> None:
            clock.setdefault(name, []).append(perf_counter())

        def print_clock() -> None:
            for name, values in clock.items():
                stamps = ",".join(f"{stamp:.6f}" for stamp in values)
                print(f"Vidu Pro stream clock {name} {stamps}", flush=True)

        split = None
        if self.euler_groups is not None and n_windows > 1:
            from .avatar_euler_tail import EulerTail
            cut = 18 if os.environ.get("VIDU_PRO_EULER_CUT18") == "1" else 16
            if os.environ.get("VIDU_PRO_EULER_CUT17") == "1":
                cut = 17
            if os.environ.get("VIDU_PRO_EULER_CUT16") == "1":
                cut = 16
            if os.environ.get("VIDU_PRO_EULER_CUT15") == "1":
                cut = 15
            if os.environ.get("VIDU_PRO_EULER_CUT19") == "1":
                cut = 19
            split = EulerTail(self.euler_groups, self.euler_peer, group.rank_in_group >= 4, self.device, n_windows, cut)
            if group.rank_in_group == 0:
                logger.info("Vidu Pro Euler handoff after %d layers", split.cut)
        if group.rank_in_group >= 4:
            if self.backbone is None:
                self.backbone = self._stage("backbone_load", self.load_backbone)
            producer = group.rank == self.avatar_backbone_rank
            if split is not None:
                self.backbone.split_sender = split
                for block in self.backbone.vidu_blocks[split.cut:]:
                    block.self_attention.avatar_wait_history = lambda h: h.wait_ready() if hasattr(h, "wait_ready") else None
            previous_lr = None
            if producer and self.avatar_precompute_upscale and self.avatar_upscaler is None:
                from .dense_refiner import load_latent_upscaler

                self.avatar_upscaler = self._stage(
                    "backbone_upscaler_load", load_latent_upscaler, self.checkpoint.refiner, self.device
                )
            latent_start = 0
            if self.avatar_precompute_refiner_noise:
                from .dense_refiner import noise_refiner_frames
            if self.trace_avatar and producer:
                self._fingerprint("input_portrait", cond, rank=self.avatar_backbone_rank)
                self._fingerprint("audio_dac", audio_ref, rank=self.avatar_backbone_rank)
                self._fingerprint("audio_speech", speech_cond, rank=self.avatar_backbone_rank)
            if producer and self.trace_avatar_text:
                for i, embedding in enumerate(prompt_embeds):
                    self._fingerprint(f"text_{i}", embedding, rank=self.avatar_backbone_rank, text_only=True)
            with closing(self.iter_avatar_windows(
                seed=seed,
                prompt_embeds=prompt_embeds,
                prompt_masks=prompt_masks,
                intervals=intervals,
                duration=duration,
                cond=cond,
                audio_ref=audio_ref,
                speech_cond=speech_cond,
            )) as windows:
                for index, window in enumerate(windows):
                    if split is not None and index:
                        assert window is None
                        continue
                    if producer:
                        if trace_clock:
                            stamp("backbone_enqueue")
                        self._fingerprint(f"backbone_{index}", window, rank=self.avatar_backbone_rank)
                        transfer = window
                        if self.avatar_precompute_upscale:
                            low_resolution = window.float()
                            region = (
                                low_resolution if previous_lr is None else torch.cat((previous_lr, low_resolution), dim=2)
                            )
                            assert self.avatar_upscaler is not None
                            with torch.autocast(self.device.type, enabled=False):
                                upscaled = self._stage("backbone_upscale", self.avatar_upscaler, region)
                                if self.avatar_precompute_refiner_noise:
                                    self._stage(
                                        "backbone_refiner_noise", noise_refiner_frames,
                                        upscaled[:, :, 1:], seed, latent_start + int(previous_lr is None),
                                        async_copy=async_refiner_noise,
                                    )
                            previous_lr = low_resolution[:, :, -1:].clone()
                            latent_start += low_resolution.size(2)
                            transfer = torch.cat((low_resolution.flatten(), upscaled.flatten()))
                        self._fingerprint(f"sent_{index}", transfer, rank=self.avatar_backbone_rank)
                        if trace_clock:
                            stamp("bridge_send_start")
                        self._stage("latent_send", self._send_avatar_latent, transfer)
                        if trace_clock:
                            stamp("bridge_send_enqueued")
                if producer and trace_clock:
                    print_clock()
            self.backbone.split_sender = None
            if split is not None:
                split.finish_events()
            return None, None

        def window_shapes(i: int):
            low = (*cond.shape[:2], 4 if i == 0 else 3, *cond.shape[-2:])
            high = (*cond.shape[:2], 4, 2 * cond.shape[-2], 2 * cond.shape[-1])
            wire = (math.prod(low) + math.prod(high),) if self.avatar_precompute_upscale else low
            return low, high, wire

        receive_stream = (
            torch.npu.Stream(device=self.device) if output_rank and self.avatar_device_latent_bridge else None
        )

        def post_receive(i: int):
            with torch.npu.stream(receive_stream) if receive_stream is not None else nullcontext():
                buffer = torch.empty(
                    window_shapes(i)[2], dtype=AVATAR_LATENT_WIRE_DTYPE,
                    device=self.device if receive_stream is not None else "cpu",
                )
                return buffer, dist.irecv(buffer, src=self.avatar_backbone_rank, group=self.avatar_bridge)

        def receive_windows() -> Iterator[torch.Tensor | AvatarStageWindow]:
            ahead = output_rank and self.avatar_prefetch_latents and n_windows > 0
            pending = post_receive(0) if ahead else None
            for i in range(n_windows):
                if split is not None and i:
                    if self.euler_model is None:
                        from .moe_backbone import ViduS3MoEBackbone
                        self.euler_model = ViduS3MoEBackbone(
                            path=self.checkpoint.backbone, device=self.device, tp_group=self.euler_tp,
                            avatar_expert_matmul=True, avatar_fused_linear=True, avatar_fused_combine=True,
                            avatar_native_routes=True, avatar_reuse_history=True, tail_start=split.cut,
                        )
                    helper = self.euler_model
                    if i == 1:
                        helper.reset()
                        for block in helper.vidu_blocks:
                            block.self_attention.avatar_publish_history = split.publish
                    a = 8 + 25 * i
                    # Every tail layer already has the current window's projected
                    # audio. Compact execution only needs the true token length.
                    features = audio_ref[..., a:a+25] if helper.compact_tail else torch.cat(
                        (audio_ref[..., a:a+25], speech_cond[..., a:a+25]), dim=1
                    ).float()
                    yield split.receive(helper, i+1, features)
                    if i+1 == n_windows:
                        helper.reset()
                        for block in helper.vidu_blocks:
                            block.self_attention.avatar_publish_history = None
                    continue
                shape, upscaled_shape, wire_shape = window_shapes(i)
                if output_rank:
                    if trace_clock:
                        stamp("bridge_receive_start")
                    # The producer sends the entire latent once; the
                    # refiner leader fans it out within its four ranks.
                    if pending is None:
                        buffer = torch.empty(wire_shape, dtype=AVATAR_LATENT_WIRE_DTYPE, device="cpu")
                        dist.recv(buffer, src=self.avatar_backbone_rank, group=self.avatar_bridge)
                    else:
                        buffer, work = pending
                        self._stage("latent_receive_wait", work.wait)
                        pending = post_receive(i + 1) if i + 1 < n_windows and split is None else None
                    latent = buffer.to(self.device)
                    if receive_stream is not None:
                        latent.record_stream(torch.npu.current_stream(self.device))
                    if trace_clock:
                        stamp("bridge_receive_enqueued")
                else:
                    latent = torch.empty(wire_shape, dtype=AVATAR_LATENT_WIRE_DTYPE, device=self.device)
                dist.broadcast(latent, src=self.avatar_refiner_rank, group=self.avatar_refiner_group)
                self._fingerprint(f"received_{i}", latent, rank=self.avatar_refiner_rank)
                if self.avatar_precompute_upscale:
                    low_size = math.prod(shape)
                    yield AvatarStageWindow(latent[:low_size].view(shape), latent[low_size:].view(upscaled_shape))
                else:
                    yield latent

        emit = get_emit_chunk() if output_rank and self.od_config.streaming_output else None
        if output_rank and self.od_config.streaming_output and emit is None:
            raise RuntimeError("Vidu S3 requires a replying worker with a request streaming transport")
        sample_rate = 48_000
        samples_per_frame = sample_rate // 24
        frame_start = 0

        def emit_window(i: int, rgb: torch.Tensor) -> None:
            nonlocal frame_start
            frame_end = frame_start + rgb.size(0)
            audio = soundtrack[:, frame_start * samples_per_frame : frame_end * samples_per_frame].contiguous()
            assert emit is not None
            if trace_clock:
                stamp("rgb_enqueue")
            emit(DiffusionOutput(
                output=(rgb, audio, sample_rate),
                chunk_index=i,
                total_chunks=n_windows,
                finished=False,
                video_output_index=0,
            ))
            frame_start = frame_end

        encoder = None
        if output_rank and emit is None:
            encoder = ChunkedMP4Encoder(
                width=width,
                height=height,
                fps=24,
                crf="18",
                audio_waveform=soundtrack.float().numpy(),
                audio_sample_rate=sample_rate,
            )
        try:
            windows = receive_windows()
            self.refine_and_decode(
                task="avatar",
                windows=list(windows) if self.avatar_stage_mode == "serial" else windows,
                n_windows=n_windows,
                reference=reference,
                audio_ref=audio_ref,
                seed=seed,
                num_frames=num_frames,
                output_rank=output_rank,
                encoder=encoder,
                on_window=emit_window if emit is not None else None,
                window_mark=split.mark if split is not None and split.events is not None else None,
            )
            if emit is not None:
                return DiffusionOutput(finished=True, chunk_index=n_windows - 1, total_chunks=n_windows)
            if encoder is not None:
                return self._stage("mp4_finish", encoder.finish), sample_rate
            return None, None
        finally:
            if encoder is not None:
                encoder.abort()
            if split is not None:
                split.finish_events()
            if output_rank and trace_clock:
                print_clock()

    def _send_avatar_latent(self, window: torch.Tensor) -> None:
        device = self.device if self.avatar_device_latent_bridge else "cpu"
        buffer = window.to(device=device, dtype=AVATAR_LATENT_WIRE_DTYPE).contiguous()
        dist.send(buffer, dst=self.avatar_refiner_rank, group=self.avatar_bridge)

    def refine_and_decode(
        self,
        *,
        task: str,
        windows: Iterable[torch.Tensor | AvatarStageWindow],
        n_windows: int | None = None,
        reference: torch.Tensor | None,
        audio_ref: torch.Tensor | None,
        seed: int,
        num_frames: int,
        output_rank: bool,
        encoder: ChunkedMP4Encoder | None = None,
        on_window: Callable[[int, torch.Tensor], None] | None = None,
        window_mark=None,
    ) -> list[torch.Tensor]:
        """Refine and causally decode every backbone window.

        Returns the watermarked frames on the output rank and nothing elsewhere.
        Clear the per-video causal state even if a request fails, so a later
        request can reuse the resident weights.
        """
        video_frames: list[torch.Tensor] = []
        if n_windows is None:
            assert isinstance(windows, list)
            n_windows = len(windows)
        start = 0
        remaining = num_frames
        # The emission callback exists only on the reply rank; the other
        # Refiner ranks take the same compact decode path for feedback.
        deferred_rgb = self.avatar_deferred_rgb and self.od_config.streaming_output
        try:
            if self.refiner is None:
                self.refiner = self._stage("refiner_load", self.load_refiner)
            self.vae = self._stage("video_vae_load", self.request_vae)
            separate_media = self.avatar_media_group is not None and self.vae.decode_group is not None
            rgb_stream = torch.npu.Stream(device=self.device) if deferred_rgb and (output_rank or separate_media) else None
            feedback_stream = (torch.npu.Stream(device=self.device) if separate_media and task == "avatar"
                               and self.avatar_sharded_feedback and self.variant == "pro"
                               and os.getenv("VIDU_PRO_FEEDBACK_SIDE") == "1" else None)
            decode_stream = None
            alpha = None
            packed_grids = (
                ((86, 48), (64, 36))
                if self.variant == "pro" and os.environ.get("VIDU_PRO_384_PACKED_RGB") == "1"
                else ((86, 48),)
            )
            packed_grid = tuple(reference.shape[-2:]) if reference is not None else None
            packed_rgb = separate_media and self.avatar_packed_media_gather and packed_grid in packed_grids
            if (
                packed_rgb
                and dist.get_rank(self.avatar_media_group) == dist.get_world_size(self.avatar_media_group) - 1
            ):
                # All windows use the same immutable stamp. Prepare it on the
                # media stream before the first window, away from Refiner work.
                with torch.npu.stream(rgb_stream):
                    alpha = watermark_mask(packed_grid[1] * 16, self.device)

            def encode_feedback(frames: torch.Tensor) -> torch.Tensor:
                if self.avatar_sharded_feedback:
                    return self.vae.encode_sharded_feedback(frames[:, :, -1:])
                return self.vae.encode(frames[:, :, -1:], image=True)

            def write_frames(i: int, frames: torch.Tensor) -> None:
                nonlocal remaining
                n = min(remaining, frames.size(2))
                output = self._stage("watermark", watermark_frames, frames[:, :, :n].float())
                if encoder is None and on_window is None:
                    video_frames.append(output.cpu())
                else:
                    rgb = pack_rgb_frames(output)
                    if on_window is not None:
                        # The worker records readiness on this producing stream.
                        if not self.avatar_async_rgb:
                            rgb = rgb.cpu()
                        self._stage("emit_window", on_window, i, rgb)
                    else:
                        self._stage("mp4_push", encoder.push, rgb.cpu().numpy())
                remaining -= n

            for i, window in enumerate(windows):
                if i and feedback_stream is not None:
                    # Receiving the next window and computing its backbone tail
                    # use no pixels from the previous window. The Refiner does.
                    main = torch.npu.current_stream(self.device)
                    main.wait_stream(feedback_stream)
                    reference.record_stream(main)
                lr = window.low_resolution if isinstance(window, AvatarStageWindow) else window
                lr = lr.to(self.device)
                if task == "avatar":
                    a = 8 + 25 * i
                    req = ViduS3AvatarRefinerRequest(
                        video_latent=lr,
                        audio_ref=audio_ref[..., a : a + 25],
                        reference_latent=reference,
                        latent_start=start,
                        seed=seed,
                        upscaled_latent=window.upscaled if isinstance(window, AvatarStageWindow) else None,
                        upscaled_latent_noised=self.avatar_precompute_refiner_noise and isinstance(window, AvatarStageWindow),
                    )
                else:
                    req = ViduS3EditingRefinerRequest(
                        video_latent=lr,
                        reference_latent=reference,
                        latent_start=start,
                        seed=seed,
                    )
                z = self._stage("refiner_chunk", self.refiner.infer, req)
                if window_mark:
                    window_mark(i+1, "refined")
                self._fingerprint(f"refiner_{i}", z, rank=self.avatar_refiner_rank)
                if separate_media:
                    assert rgb_stream is not None
                    if i >= 2 and os.getenv("VIDU_PRO_DECODE_SIDE") == "1":
                        decode_stream = feedback_stream
                    if decode_stream is not None:
                        decode_stream.wait_stream(torch.npu.current_stream(self.device))
                        z.record_stream(decode_stream)
                    with torch.npu.stream(decode_stream) if decode_stream is not None else nullcontext():
                        tiles = self._stage("lightvae_decode_tiles", self.vae.decode_tiles, z)
                        if window_mark:
                            window_mark(i+1, "decoded")
                        rgb_stream.wait_stream(torch.npu.current_stream(self.device))
                    tiles.pixels.record_stream(rgb_stream)
                    if i + 1 < n_windows:
                        if feedback_stream is not None:
                            feedback_stream.wait_stream(torch.npu.current_stream(self.device))
                            tiles.pixels.record_stream(feedback_stream)
                        with torch.npu.stream(feedback_stream) if feedback_stream is not None else nullcontext():
                            if (os.getenv("VIDU_PRO_FEEDBACK_EDGES") == "1" and self.avatar_sharded_feedback
                                    and tiles.axis == -2 and list(tiles.widths) == [23,20,20,23]
                                    and tiles.pixels.shape[-1] == 768):
                                reference = self._stage("reference_reencode", self.vae.encode_feedback_stripes, tiles)
                            else:
                                tail = self.vae.gather_decode_tiles(tiles, tail_only=True)
                                reference = self._stage("reference_reencode", encode_feedback, tail)
                            if window_mark:
                                window_mark(i+1, "feedback")
                    with torch.npu.stream(rgb_stream):
                        if (
                            packed_rgb and tiles.axis == -2 and sum(tiles.widths) == packed_grid[0]
                            and tiles.pixels.shape[-1] == packed_grid[1] * 16
                        ):
                            rgb = self._stage(
                                "lightvae_rgb_gather", self.vae.gather_rgb_stripes, tiles, self.avatar_media_group,
                                alpha=alpha,
                            )
                            if output_rank and remaining > 0:
                                assert rgb is not None and on_window is not None
                                n = min(remaining, rgb.size(0))
                                self._stage("emit_window", on_window, i, rgb[:n])
                                remaining -= n
                        else:
                            frames = self._stage(
                                "lightvae_media_gather", self.vae.gather_decode_tiles, tiles,
                                group=self.avatar_media_group, assemble=output_rank,
                            )
                            if output_rank and remaining > 0:
                                assert frames is not None
                                write_frames(i, frames)
                    start += lr.size(2)
                    continue
                frames = self._stage("lightvae_decode_chunk", self.vae.decode_chunk, z, keep_dtype=deferred_rgb)
                if on_window is None and i + 1 < n_windows:
                    reference = self._stage("reference_reencode", encode_feedback, frames)
                # Streaming can emit first: watermark_frames leaves the
                # original decoded frames intact for the feedback encode.
                if output_rank and remaining > 0:
                    if rgb_stream is not None:
                        rgb_stream.wait_stream(torch.npu.current_stream(self.device))
                        frames.record_stream(rgb_stream)
                    with torch.npu.stream(rgb_stream) if rgb_stream is not None else nullcontext():
                        write_frames(i, frames)
                if on_window is not None and i + 1 < n_windows:
                    reference = self._stage("reference_reencode", encode_feedback, frames)
                start += lr.size(2)
        finally:
            if self.vae is not None and locals().get("decode_stream") is not None:
                decode_stream.synchronize()
            if self.keep_video_models_resident:
                if self.refiner is not None:
                    self.refiner.reset()
                if self.vae is not None:
                    self.vae.reset()
            else:
                self.refiner = self.vae = None
                self.release()
        return video_frames

    def run_backbone(
        self,
        *,
        task,
        seed,
        prompt_embeds,
        prompt_masks,
        intervals,
        duration,
        cond,
        ref_latents,
        audio_ref,
        speech_cond,
    ) -> list[torch.Tensor]:
        if task == "avatar":
            return list(self.iter_avatar_windows(
                seed=seed,
                prompt_embeds=prompt_embeds,
                prompt_masks=prompt_masks,
                intervals=intervals,
                duration=duration,
                cond=cond,
                audio_ref=audio_ref,
                speech_cond=speech_cond,
            ))
        self.backbone.reset()
        outputs: list[torch.Tensor] = []
        try:
            for i in range(cond.shape[2]):
                req = ViduS3EditingBackboneRequest(
                    source_latent=cond,
                    reference_latents=ref_latents,
                    seed=seed,
                    mode="prefill" if i == 0 else "decode",
                    prompt=prompt_embeds[0],
                    prompt_mask=prompt_masks[0],
                )
                outputs.append(self.backbone.infer(req))
        finally:
            self.backbone.reset()
        return outputs

    def iter_avatar_windows(
        self, *, seed, prompt_embeds, prompt_masks, intervals, duration, cond, audio_ref, speech_cond
    ) -> Iterator[torch.Tensor]:
        """Yield the head plus first body, then each subsequent body in order."""
        self.backbone.reset()
        head = None
        idx, last_idx = 0, None
        n_iterations = 1 + round(duration * 2)
        pending_caption = None
        caption_progress = None

        def prompt_index(start: int, step: int) -> int:
            time = max(0.0, (step - 1) * 0.5)
            while start + 1 < len(intervals) and intervals[start + 1][0] <= time:
                start += 1
            return start

        schedule = {}
        if self.avatar_caption_prepass == "sliced":
            active = 0
            last_switch = 0
            layer_count = len(self.backbone.vidu_blocks)
            for step in range(1, n_iterations):
                next_active = prompt_index(active, step)
                if active == next_active:
                    continue
                # Give the first body its normal launch path and spread each subsequent
                # caption over up to five earlier video windows on the same TP group.
                start = max(step - 5, last_switch, 2)
                for at in range(start, step):
                    stop = math.ceil((at - start + 1) * layer_count / (step - start))
                    schedule[at] = (next_active, stop)
                active, last_switch = next_active, step

        try:
            for i in range(n_iterations):
                idx = prompt_index(idx, i)
                supply = last_idx is None or idx != last_idx
                req = ViduS3AvatarBackboneRequest(
                    resolution=(cond.shape[-2] * 16, cond.shape[-1] * 16),
                    duration=duration,
                    seed=seed,
                    cond_video_latent=cond,
                    audio_ref=audio_ref,
                    speech_cond=speech_cond,
                    mode="prefill" if i == 0 else "decode",
                    prompt=prompt_embeds[idx] if supply else None,
                    prompt_mask=prompt_masks[idx] if supply else None,
                )
                stage = "backbone_prefill" if i == 0 else "backbone_chunk"
                prepared_caption = None
                if pending_caption is not None:
                    pending_idx, prepared_caption = pending_caption
                    assert supply and pending_idx == idx
                    pending_caption = None
                if i in schedule:
                    future_idx, stop = schedule[i]
                    if caption_progress is None:
                        caption_progress = self.backbone.begin_avatar_caption(
                            prompt_embeds[future_idx], prompt_masks[future_idx]
                        )
                    future = self.backbone.advance_avatar_caption(caption_progress, stop)
                    if future is not None:
                        pending_caption = (future_idx, future)
                        caption_progress = None
                if supply and self.avatar_caption_prepass == "verify":
                    expected = self._stage(
                        "caption_prepass", self.backbone.precompute_avatar_caption, prompt_embeds[idx], prompt_masks[idx]
                    )
                    window = self._stage(stage, self.backbone.infer, req)
                    for layer, (ahead, inline) in enumerate(zip(expected.kv, self.backbone.caption_cache, strict=True)):
                        if not all(torch.equal(a, b) for a, b in zip(ahead, inline, strict=True)):
                            raise RuntimeError(f"Avatar Pro caption prepass differs for prompt {idx}, layer {layer}")
                    logger.info("Avatar Pro prepass matches prompt %d in %d layers", idx, len(expected.kv))
                elif prepared_caption is not None:
                    window = self._stage(stage, self.backbone.infer, req, prepared_caption=prepared_caption)
                else:
                    window = self._stage(stage, self.backbone.infer, req)
                last_idx = idx
                if i == 0:
                    head = window
                else:
                    yield torch.cat((head, window), dim=2) if head is not None else window
                    head = None
        finally:
            self.backbone.reset()


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def validate_configuration(od_config: OmniDiffusionConfig) -> None:
    if od_config.dtype != torch.bfloat16:
        raise ValueError("Vidu S3 requires BF16")
    if od_config.task_type not in (None, "avatar", "editing"):
        raise ValueError("Vidu S3 task_type must be 'avatar' or 'editing'")
    unsupported = {
        "step execution": od_config.step_execution,
        "batching (max_num_seqs > 1)": od_config.max_num_seqs != 1,
        "LoRA": od_config.lora_path is not None,
        "CFG batching": od_config.enable_cfg_batching,
        "graph compilation": not od_config.enforce_eager or od_config.diffusion_use_graph,
    }
    if bad := [k for k, v in unsupported.items() if v]:
        raise ValueError(f"Vidu S3 does not support: {', '.join(bad)}")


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
    cfg = od_config.model_config or {}
    staged_pro = variant == "pro" and cfg.get("model_variant") == "avatar-pro" and cfg.get(
        "experimental_avatar_stage_mode"
    ) is not None
    if staged_pro:
        # The executor launches all ranks; the pipeline assigns a private TP4 group to the backbone.
        if not (
            parallel.world_size == parallel.ulysses_degree == 8
            and parallel.tensor_parallel_size == parallel.ring_degree == parallel.allgather_degree == 1
        ):
            raise ValueError("Staged Avatar Pro requires eight devices, Ulysses=8, and engine TP=1")
        return
    if variant == "pro":
        if parallel.tensor_parallel_size != 4 or parallel.world_size != 4:
            raise ValueError(
                "Vidu S3 Pro shards a request over its tensor-parallel group: run it with "
                f"tensor_parallel_size=4 on 4 devices, got tensor_parallel_size="
                f"{parallel.tensor_parallel_size} over {parallel.world_size} devices"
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
    experimental_fast = cfg.get("experimental_910b2c_fast")
    degrees = (1, 2, 4, 8) if experimental_fast else (1, 2, 4)
    if parallel.ulysses_degree not in degrees:
        allowed = "1, 2, 4 or 8" if experimental_fast else "1, 2 or 4"
        raise ValueError(f"Vidu S3 Mini supports ulysses_degree {allowed}, got {parallel.ulysses_degree}")


def build_payload(request: DiffusionRequestBatch, task: str) -> dict:
    if len(request.prompts) != 1:
        raise OmniClientError("Vidu S3 supports one request at a time")
    prompt_obj = request.prompts[0]
    text: str = prompt_obj if isinstance(prompt_obj, str) else (prompt_obj.get("prompt") or "")
    if not text.strip():
        raise OmniClientError("Vidu S3 requires a non-empty text prompt")
    sp = request.sampling_params
    if sp.num_outputs_per_prompt != 1:
        raise OmniClientError("Vidu S3 supports one output per request")
    if sp.fps not in (None, 24) or sp.frame_rate not in (None, 24):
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
        for key in ("image_path", "audio_path"):
            if not extra.get(key):
                raise OmniClientError(f"Avatar requires extra_args.{key}")
        image_path = Path(extra["image_path"]).resolve()
        width, height = image_size(image_path, "Avatar portrait")
        return {
            "task": "avatar",
            "text": text,
            "seed": seed,
            "num_frames": num_frames,
            "resolution": resolution,
            "aspect": width / height,
            "image_path": str(image_path),
            "audio_path": str(Path(extra["audio_path"]).resolve()),
        }
    else:
        if not extra.get("video_path"):
            raise OmniClientError("Editing requires extra_args.video_path")
        refs = extra.get("reference_image_paths", [])
        if not 1 <= len(refs) <= 2:
            raise OmniClientError("Editing requires 1 or 2 reference_image_paths")
        video_path = Path(extra["video_path"]).resolve()
        reference_paths = [Path(p).resolve() for p in refs]
        # Read the reference geometry here so an unreadable image fails the
        # request instead of the stage, and so both ranks size the same canvas.
        reference_aspects = []
        for path in reference_paths:
            ref_width, ref_height = image_size(path, "Editing reference")
            reference_aspects.append(ref_width / ref_height)
        # num_frames above 1 edits that many leading source frames; the default edits the whole source.
        width, height, num_frames = probe_editing_source(video_path, num_frames if num_frames > 1 else None)
        return {
            "task": "editing",
            "text": text,
            "seed": seed,
            "num_frames": num_frames,
            "resolution": resolution,
            "aspect": width / height,
            "video_path": str(video_path),
            "source_size": (width, height),
            "reference_image_paths": [str(path) for path in reference_paths],
            "reference_aspects": reference_aspects,
        }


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


def load_avatar_waveform(path: str, duration: float) -> torch.Tensor:
    import soundfile as sf

    audio_np, sr = sf.read(path, always_2d=True, dtype="float32")
    wave = torch.from_numpy(audio_np.T)[None]
    if sr != 48_000:
        wave = F.interpolate(wave, size=round(wave.size(-1) * 48_000 / sr), mode="linear", align_corners=False)
    samples = round(duration * 48_000)
    if wave.size(-1) < samples:
        raise ValueError("Audio shorter than requested video duration")
    return wave[..., :samples]


def run_tensor_dict_on_rank_zero(group, callback, *, src: int = 0):
    """Broadcast tensor payloads directly while keeping failure propagation."""
    if group.world_size == 1:
        return callback()
    payload = None
    if group.rank_in_group == src:
        try:
            payload = callback()
        except Exception as exc:
            group.broadcast_tensor_dict({"error": f"{type(exc).__name__}: {exc}"}, src=src)
            raise
    payload = group.broadcast_tensor_dict(payload, src=src)
    if "error" in payload:
        raise RuntimeError(payload["error"])
    return payload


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
    passive = os.environ.get("VIDU_PRO_PASSIVE_TEXT") == "1"
    if passive:
        # Tokenizer outputs and encode_prompts' final hidden state are already
        # on CPU. Retain references only; hash after generation, without hooks.
        cpu_tokens = dict(tokens)
    tokens = {k: v.to(device) for k, v in tokens.items()}
    hooks = []
    delayed = {}
    if os.getenv("VIDU_PRO_DELAYED_TEXT_LAYERS") == "1":
        def retain(label):
            def after(module, inputs, output):
                for i, t in enumerate(output if isinstance(output, tuple) else (output,)):
                    if isinstance(t, torch.Tensor):
                        delayed[f"{label}.{i}"] = t.detach()
            return after
        for name, module in text_encoder.named_modules():
            if (name == "embed_tokens" or (name.startswith("layers.") and name.count(".") == 1)
                    or name.startswith("layers.0.")):
                hooks.append(module.register_forward_hook(retain(name)))
        rope = text_encoder.layers[0].self_attn.rotary_emb
        if hasattr(rope, "cos_sin_cache"):
            delayed["rope_prefix"] = rope.cos_sin_cache[:tokens["input_ids"].size(1)]
    if os.environ.get("VIDU_PRO_ENCODER_DIAGNOSTIC") == "1":
        def digest(name, tensor):
            raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
            logger.info("Vidu encoder diagnostic %s=%s", name, hashlib.sha256(raw).hexdigest())

        def after(name):
            def record(module, inputs, output):
                for j, t in enumerate(output if isinstance(output, tuple) else (output,)):
                    if isinstance(t, torch.Tensor):
                        digest(f"{name}.{j}", t)
            return record

        for name, value in tokens.items():
            digest(name, value)
        for name, module in text_encoder.named_modules():
            if (name == "embed_tokens" or (name.startswith("layers.") and name.count(".") == 1)
                    or name.startswith("layers.0.")):
                hooks.append(module.register_forward_hook(after(name)))
        rope = text_encoder.layers[0].self_attn.rotary_emb
        if hasattr(rope, "cos_sin_cache"):
            digest("rope_prefix", rope.cos_sin_cache[:tokens["input_ids"].size(1)])
    try:
        hidden = text_encoder(
            input_ids=tokens["input_ids"],
            attention_mask=tokens["attention_mask"],
        ).cpu()
    finally:
        for hook in hooks:
            hook.remove()
    for name, tensor in delayed.items():
        raw = tensor.cpu().contiguous().view(torch.uint8).numpy()
        logger.info("Vidu delayed encoder %s=%s", name, hashlib.sha256(raw).hexdigest())
    lengths = tokens["attention_mask"].sum(1).tolist()
    embeds = [hidden[i : i + 1, :n].contiguous() for i, n in enumerate(lengths)]
    if passive:
        text_encoder._vidu_cpu_samples = {**cpu_tokens, "first_embedding": embeds[0], "hidden": hidden}
    masks = [tokens["attention_mask"][i : i + 1, :n].cpu() for i, n in enumerate(lengths)]
    return embeds, masks


def encode_mp4(
    video: torch.Tensor,
    fps: int = 24,
    audio: torch.Tensor | None = None,
    audio_sample_rate: int | None = None,
) -> bytes:
    """Encode ``[1, 3, F, H, W]`` float32 ``[-1, 1]`` video to MP4 bytes.

    Reuses :func:`vllm_omni.diffusion.utils.media_utils.mux_video_audio_bytes`,
    the shared H.264 muxer used by the OpenAI video endpoints.  When ``audio``
    is given (Avatar output) the AAC track is muxed into the same container.
    """
    from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes

    frames = video[0].permute(1, 2, 3, 0).clamp(-1.0, 1.0).mul(127.5).add(127.5).byte().cpu().numpy()
    waveform = audio.cpu().float().numpy() if audio is not None else None
    return mux_video_audio_bytes(
        frames,
        waveform,
        fps=fps,
        audio_sample_rate=audio_sample_rate or 48_000,
        crf="18",
    )

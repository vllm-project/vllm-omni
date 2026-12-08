# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# Sampling and the checkpoint contract adapted from SolarWM, Copyright 2026 SolarWM Contributors (Apache-2.0).

from __future__ import annotations

import contextlib
import hashlib
import json
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import groupby
from pathlib import Path
from typing import Any, ClassVar

import regex as re
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from vllm.logger import init_logger

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig, TransformerConfig
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.interaction.types import ChunkMediaSpec
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.interface import SupportImageInput, SupportsComponentDiscovery
from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import (
    _broadcast_rank0_exception,
    _broadcast_tensor,
    _dit_rank_world,
    _SingleRankEncoderGroup,
)
from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.diffusion.worker.utils import StepRequestState
from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVBranchSpec, ARDiffusionKVCacheSpec
from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState
from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionChunkMetadata
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific
from vllm_omni.model_executor.models.minimax_h3.preprocessing import minimax_h3_multi_image_presentation
from vllm_omni.platforms import current_omni_platform

from . import attention as fastpath
from . import cache as _cache_mod
from .attention import SparkARAttentionContext
from .cache import RawKVWindow, SparkARServingKVCache, kv_window_bytes
from .config import (
    SparkStreamerConfig,
    apply_runtime_config,
    configure_single_card,
    reject_removed_switches,
    resolve_vae_two_phase,
)
from .transformer import (
    CameraCondition,
    SparkARAVPlan,
    SparkARPackedLayout,
    SparkARTransformer,
    build_layout,
    full_length_geometry,
    patchify_video,
    prepare_camera,
    unpatchify_video,
)
from .vae import SparkARDecodeState, SparkARStreamingDecoder, SparkARVideoVAE

logger = init_logger(__name__)

_QAT_TRITON_ENABLED: bool = True

EULER_DEFAULT_STEPS = 29
EULER_MAX_STEPS = 64
SGF_STEPS = 4
SAMPLERS = ("euler", "sgf")


@dataclass(frozen=True)
class StageSpec:
    stage: str
    sampler: str
    steps: int
    final: bool
    writer: bool
    trained_history: str

    @property
    def fresh_noise(self) -> bool:
        return self.sampler == "sgf"

    def describe(self) -> str:
        return (
            f"stage {self.stage}: {self.sampler} sampler, {self.steps} steps, "
            f"{'final' if self.final else 'course'} stage" + (", SGF+ writer" if self.writer else "")
        )


STAGES = {
    "2": StageSpec("2", "euler", EULER_DEFAULT_STEPS, final=False, writer=False, trained_history="gt"),
    "3": StageSpec("3", "euler", EULER_DEFAULT_STEPS, final=False, writer=False, trained_history="gt"),
    "4": StageSpec("4", "sgf", SGF_STEPS, final=False, writer=False, trained_history="gt"),
    "5": StageSpec("5", "sgf", SGF_STEPS, final=True, writer=False, trained_history="self"),
    "6": StageSpec("6", "sgf", SGF_STEPS, final=True, writer=True, trained_history="self"),
    "1r": StageSpec("1r", "sgf", SGF_STEPS, final=True, writer=False, trained_history="self"),
}


def from_adapter(adapter: Any) -> StageSpec:
    if adapter is None:
        return STAGES["5"]
    kind = getattr(adapter, "kind", None)
    if kind == "stage4":
        return STAGES["4"]
    if kind == "stage2":
        return STAGES["6"] if getattr(adapter, "sgf_plus", None) is not None else STAGES["5"]
    if kind == "stage1r":
        return STAGES["1r"]
    raise ValueError(f"unknown SparkStreamer checkpoint kind {kind!r}")


def _check_adapter(spec: StageSpec, adapter: Any) -> None:
    if adapter is None:
        if spec.stage == "5":
            return
        raise ValueError(
            f"sparkstreamer_stage={spec.stage} needs a checkpoint manifest that names its stage; "
            "a pre-merged transformer is stage 5 only"
        )
    kind = getattr(adapter, "kind", None)
    rola = getattr(adapter, "rola_contract", None) is not None
    sgf_plus = getattr(adapter, "sgf_plus", None) is not None
    if spec.stage in ("2", "3", "1r"):
        if kind != "stage1r":
            raise ValueError(
                f"sparkstreamer_stage={spec.stage} needs a teacher-forcing segmented checkpoint, got {kind}"
            )
    elif spec.stage == "4":
        if kind != "stage4":
            raise ValueError(f"sparkstreamer_stage=4 needs a causal-consistency checkpoint, got {kind}")
    else:
        if kind != "stage2":
            raise ValueError(f"sparkstreamer_stage={spec.stage} needs an SGF checkpoint, got {kind}")
    if spec.stage == "2" and rola:
        raise ValueError("sparkstreamer_stage=2 is the dense stage; this checkpoint trained RoLA (stage 3 or Stage1-R)")
    if spec.stage in ("3", "4") and not rola:
        raise ValueError(f"sparkstreamer_stage={spec.stage} trained RoLA; this checkpoint has no RoLA tensors")
    if spec.stage == "6" and not sgf_plus:
        raise ValueError("sparkstreamer_stage=6 needs a checkpoint that carries its writer (model.sgf_plus)")
    if spec.stage == "5" and sgf_plus:
        raise ValueError("this checkpoint is SGF+ (model.sgf_plus); use sparkstreamer_stage=6")


def _steps(steps: int, spec: StageSpec) -> int:
    if isinstance(steps, bool) or not isinstance(steps, int):
        raise ValueError(f"SparkStreamer steps must be an integer, got {steps!r}")
    if spec.sampler == "sgf":
        if steps != SGF_STEPS:
            raise ValueError(
                f"stage {spec.stage} samples with the four-step SGF sampler it was trained for; steps must be 4"
            )
        return steps
    if not 2 <= steps <= EULER_MAX_STEPS:
        raise ValueError(f"an Euler stage takes 2-{EULER_MAX_STEPS} steps per chunk, got {steps}")
    return steps


def resolve(stage: str | None = None, *, steps: int | None = None, adapter: Any = None) -> StageSpec:
    stage = "" if stage is None else str(stage).strip()
    if stage in ("", "auto"):
        spec = from_adapter(adapter)
    else:
        if stage not in STAGES:
            raise ValueError(f"sparkstreamer_stage must be one of {list(STAGES)} or auto, got {stage!r}")
        spec = STAGES[stage]
        _check_adapter(spec, adapter)
    if steps is not None:
        spec = replace(spec, steps=_steps(steps, spec))
    return spec


CAMERA_SCHEMA = "sparkstreamer.camera_trajectory.v1"
RELEASED_MAX_FRAMES = 158
CONDITION_KEYS = ("prompt_embeds", "text_token_tags", "anchor_latents", "viewmats", "K")


@dataclass(frozen=True)
class PreparedCondition:
    prompt_embeds: torch.Tensor
    text_token_tags: torch.Tensor
    anchor_latents: torch.Tensor


HISTORY_MODES = ("self", "gt", "gt_video", "gt_audio")


@dataclass(frozen=True)
class PreparedHistory:
    video: torch.Tensor | None = None
    audio: torch.Tensor | None = None
    digest: str = ""


def load_history(mode: str, path: object, *, height: int, width: int) -> PreparedHistory | None:
    if mode not in HISTORY_MODES:
        raise ValueError(f"SparkStreamer history must be one of {HISTORY_MODES}, got {mode!r}")
    if mode == "self":
        return None
    if not isinstance(path, str | Path):
        raise ValueError("SparkStreamer GT history needs extra_args.sparkstreamer_history_path")
    from safetensors.torch import load_file

    tensors = load_file(str(path), device="cpu")
    if set(tensors) - {"target_latents", "audio_latents", "audio_present"}:
        raise ValueError("SparkStreamer history contains unknown tensors")
    video, audio = tensors.get("target_latents"), tensors.get("audio_latents")
    present = tensors.get("audio_present")
    if video is not None and (
        video.ndim != 4
        or video.shape[0] != 24
        or video.shape[1] < 1
        or tuple(video.shape[2:]) != (height // 16, width // 16)
        or not video.is_floating_point()
    ):
        raise ValueError("SparkStreamer target_latents must be floating [24,T,H/16,W/16]")
    if audio is not None and (
        audio.ndim != 3 or tuple(audio.shape[:2]) != (2, 32) or audio.shape[-1] < 1 or not audio.is_floating_point()
    ):
        raise ValueError("SparkStreamer audio_latents must be floating [2,32,A]")
    if present is not None and (present.ndim != 0 or present.dtype != torch.bool):
        raise ValueError("SparkStreamer audio_present must be a scalar boolean")
    if audio is not None and present is None:
        raise ValueError("SparkStreamer audio_latents needs audio_present")
    if any(not bool(torch.isfinite(value).all()) for value in (video, audio) if value is not None):
        raise ValueError("SparkStreamer history latents must be finite")
    if mode in ("gt", "gt_video") and video is None:
        raise ValueError("SparkStreamer video GT history needs target_latents")
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return PreparedHistory(
        video.unsqueeze(0) if mode in ("gt", "gt_video") else None,
        audio.unsqueeze(0) if mode in ("gt", "gt_audio") and audio is not None and bool(present) else None,
        digest,
    )


@dataclass(frozen=True)
class SparkARRequest:
    prompt: str
    image: Image.Image
    image_digest: str
    camera: CameraCondition
    height: int
    width: int
    num_frames: int
    fps: float
    seed: int
    output_type: str
    condition: PreparedCondition | None = None
    history_mode: str = "self"
    history: PreparedHistory | None = None


def _prepared_condition(value: object, *, num_frames: int, height: int, width: int):
    if not isinstance(value, (str, Path)):
        raise ValueError("SparkStreamer extra_args.sparkstreamer_condition must be a condition.safetensors path")
    from safetensors.torch import load_file

    tensors = load_file(str(value), device="cpu")
    if set(tensors) != set(CONDITION_KEYS):
        raise ValueError(f"SparkStreamer prepared condition needs exactly {CONDITION_KEYS}, got {sorted(tensors)}")
    geometry = full_length_geometry(num_frames)
    count = geometry.rollout_latents
    views, K = tensors["viewmats"].float(), tensors["K"].float()
    if (
        views.ndim != 3
        or views.shape[1:] != (4, 4)
        or K.ndim != 3
        or K.shape[1:] != (3, 3)
        or K.shape[0] != views.shape[0]
    ):
        raise ValueError("SparkStreamer prepared cameras must be [R,4,4] viewmats and [R,3,3] normalized K")
    if views.shape[0] < count:
        raise ValueError(
            f"SparkStreamer prepared condition has {views.shape[0]} cameras, {num_frames} frames need {count}"
        )
    views, K = views[:count], K[:count]
    camera = CameraCondition(
        torch.cat((views[:1], views))[None].contiguous(), torch.cat((K[:1], K))[None].contiguous(), geometry
    )
    anchor = tensors["anchor_latents"]
    if anchor.ndim == 4:
        anchor = anchor.unsqueeze(0)
    if tuple(anchor.shape) != (1, 24, 1, height // 16, width // 16):
        raise ValueError(f"SparkStreamer prepared anchor {tuple(anchor.shape)} differs from the {height}x{width} grid")
    prompt, tags = tensors["prompt_embeds"], tensors["text_token_tags"]
    if prompt.ndim == 3 and prompt.shape[0] == 1:
        prompt = prompt[0]
    if prompt.ndim != 2 or tags.shape != (prompt.shape[0],) or not set(tags.unique().tolist()) <= {0, 1}:
        raise ValueError("SparkStreamer prepared prompt embeddings and text tags differ")
    if not all(bool(torch.isfinite(t.float()).all()) for t in (prompt, anchor, views, K)):
        raise ValueError("SparkStreamer prepared condition is not finite")
    return PreparedCondition(prompt.to(torch.bfloat16), tags.long(), anchor.float()), camera


DENOISING_STEPS = 4


def parse_request(
    prompt: object,
    sampling: OmniDiffusionSamplingParams,
    *,
    height: int,
    width: int,
    max_frames: int | None = RELEASED_MAX_FRAMES,
    num_steps: int = DENOISING_STEPS,
) -> SparkARRequest:
    if not isinstance(prompt, Mapping) or not isinstance(prompt.get("prompt"), str):
        raise ValueError("SparkStreamer requires a prompt mapping with a string 'prompt'")
    text = prompt["prompt"]
    if not text.strip():
        raise ValueError("SparkStreamer prompt must be nonempty")
    if getattr(sampling, "num_outputs_per_prompt", 1) != 1:
        raise ValueError("SparkStreamer requires num_outputs_per_prompt=1")
    if getattr(sampling, "num_inference_steps", None) not in (None, num_steps):
        raise ValueError(
            f"SparkStreamer samples {num_steps} steps per chunk for this stage; "
            f"got num_inference_steps={getattr(sampling, 'num_inference_steps', None)}"
        )
    if any(getattr(sampling, field, None) is not None for field in ("timesteps", "sigmas")):
        raise ValueError("SparkStreamer Stage2 uses a fixed schedule; custom timesteps and sigmas are unsupported")
    if getattr(sampling, "guidance_scale", None) not in (None, 1, 1.0):
        raise ValueError("SparkStreamer Stage2 requires guidance_scale=1")
    if prompt.get("negative_prompt") or getattr(sampling, "negative_prompt", None):
        raise ValueError("SparkStreamer Stage2 does not use a negative prompt")
    requested_height = getattr(sampling, "height", None)
    requested_width = getattr(sampling, "width", None)
    requested_height = height if requested_height is None else requested_height
    requested_width = width if requested_width is None else requested_width
    if (requested_height, requested_width) != (height, width):
        raise ValueError(f"SparkStreamer request must match fixed cache resolution {height}x{width}")
    num_frames = getattr(sampling, "num_frames", None)
    num_frames = 158 if num_frames in (None, 1) else num_frames
    if max_frames is not None and num_frames > max_frames:
        raise ValueError(
            f"SparkStreamer supports at most {max_frames} frames for this checkpoint "
            "(longer rollouts need a chunk-causal AV checkpoint)"
        )
    fps = getattr(sampling, "fps", None)
    fps = 24.0 if fps is None else fps
    if isinstance(fps, bool) or not math.isfinite(float(fps)) or float(fps) <= 0:
        raise ValueError("SparkStreamer fps must be finite and positive")
    output_type = getattr(sampling, "output_type", None) or "pil"
    if output_type not in ("pil", "np", "pt", "latent"):
        raise ValueError("SparkStreamer output_type must be pil, np, pt or latent")
    extra = getattr(sampling, "extra_args", None) or {}
    if not isinstance(extra, Mapping):
        raise ValueError("SparkStreamer extra_args must be a mapping")
    for key, expected in (("flow_shift", 12.0), ("audio_flow_shift", 3.0)):
        if key in extra and float(extra[key]) != expected:
            raise ValueError(f"SparkStreamer Stage2 requires {key}={expected:g}")
    if "ar_diffusion_tick" in extra:
        raise ValueError("SparkStreamer uses offline or stepwise requests; deprecated ticks are unsupported")
    condition = None
    if "sparkstreamer_condition" in extra:
        if "camera" in extra:
            raise ValueError(
                "SparkStreamer prepared conditions carry their cameras; do not also pass extra_args.camera"
            )
        condition, prepared = _prepared_condition(
            extra["sparkstreamer_condition"], num_frames=num_frames, height=height, width=width
        )
    else:
        camera = extra.get("camera")
        if not isinstance(camera, Mapping) or camera.get("schema") != CAMERA_SCHEMA:
            raise ValueError(f"SparkStreamer requires extra_args.camera with schema '{CAMERA_SCHEMA}'")
        if "c2w" not in camera or "intrinsics" not in camera:
            raise ValueError("SparkStreamer camera requires absolute c2w poses and intrinsics")
        if set(camera) - {"schema", "c2w", "intrinsics", "intrinsics_normalized"}:
            raise ValueError("SparkStreamer camera contains unknown fields")
        normalized = camera.get("intrinsics_normalized", False)
        if type(normalized) is not bool:
            raise ValueError("SparkStreamer intrinsics_normalized must be a boolean")
        prepared = prepare_camera(
            camera["c2w"],
            camera["intrinsics"],
            num_frames=num_frames,
            height=height,
            width=width,
            intrinsics_normalized=normalized,
            device="cpu",
        )
    if prepared.viewmats.shape[0] != 1:
        raise ValueError("SparkStreamer supports one camera trajectory per request")
    multimodal = prompt.get("multi_modal_data")
    if not isinstance(multimodal, Mapping) or set(multimodal) != {"image"}:
        raise ValueError("SparkStreamer requires exactly one multi_modal_data.image")
    image = multimodal["image"]
    if isinstance(image, (str, Path)):
        with Image.open(image) as source:
            image = ImageOps.exif_transpose(source).convert("RGB").copy()
    elif isinstance(image, Image.Image):
        image = ImageOps.exif_transpose(image).convert("RGB").copy()
    else:
        raise ValueError("SparkStreamer image must be a PIL image or local file path")
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    image_digest = hashlib.sha256(image.tobytes()).hexdigest()
    generator = getattr(sampling, "generator", None)
    if isinstance(generator, list):
        raise ValueError("SparkStreamer accepts one generator, not a generator list")
    seed = getattr(sampling, "seed", None)
    if seed is None:
        seed = generator.initial_seed() if generator is not None else 0
    history_mode = extra.get("sparkstreamer_history", "self")
    if history_mode not in HISTORY_MODES:
        raise ValueError(f"SparkStreamer history must be one of {HISTORY_MODES}, got {history_mode!r}")
    history = load_history(history_mode, extra.get("sparkstreamer_history_path"), height=height, width=width)
    return SparkARRequest(
        text,
        image,
        image_digest,
        prepared,
        height,
        width,
        num_frames,
        float(fps),
        int(seed),
        output_type,
        condition,
        history_mode,
        history,
    )


VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
ANCHOR_TIMESTEP = 0.999
CHUNK_LATENTS = 5
HISTORY_CHUNKS = 5


def shift_sigma(sigma: torch.Tensor, shift: float) -> torch.Tensor:
    if shift <= 0:
        raise ValueError("H3 sigma shift must be positive")
    return shift * sigma / (1.0 + (shift - 1.0) * sigma)


def stage2_timesteps(device: torch.device | str | None = None) -> torch.Tensor:
    base_sigma = torch.linspace(1.0, 0.0, DENOISING_STEPS + 1, dtype=torch.float32, device=device)
    return 1.0 - shift_sigma(base_sigma, VIDEO_SHIFT)[:-1]


def stage2_audio_timesteps(device: torch.device | str | None = None) -> torch.Tensor:
    base_sigma = torch.linspace(1.0, 0.0, DENOISING_STEPS + 1, dtype=torch.float32, device=device)
    return 1.0 - shift_sigma(base_sigma, AUDIO_SHIFT)[:-1]


def scale_noise(clean: torch.Tensor, noise: torch.Tensor, timestep: float | torch.Tensor) -> torch.Tensor:
    if clean.shape != noise.shape:
        raise ValueError("clean and noise shapes must match")
    time = torch.as_tensor(timestep, device=clean.device, dtype=clean.dtype)
    while time.ndim < clean.ndim:
        time = time.unsqueeze(-1)
    return time * clean + (1.0 - time) * noise


def sample_audio_timestep(
    *,
    device: torch.device | str,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    return (
        1.0 - shift_sigma(torch.rand((1,), device=device, dtype=torch.float32, generator=generator), AUDIO_SHIFT)
    ).reshape(())


@torch.no_grad()
def sample_chunk(
    forward: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    current_noise: torch.Tensor,
    *,
    commit: Callable[[torch.Tensor, torch.Tensor], object],
    generator: torch.Generator | None = None,
    chunk_index: int = 0,
    noise_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    relay_steps: int = 0,
) -> torch.Tensor:
    if not 0 <= relay_steps < DENOISING_STEPS:
        raise ValueError("SparkStreamer relay steps must lie in [0, 4)")
    if current_noise.ndim != 5 or current_noise.shape[2] != CHUNK_LATENTS:
        raise ValueError("SparkStreamer SGF requires [B,C,5,H,W] noise chunks")
    if current_noise.dtype != torch.float32:
        raise ValueError("SparkStreamer samples its flow trajectory in float32")
    times = stage2_timesteps(current_noise.device)
    current = current_noise
    for step, time in enumerate(times):
        velocity = forward(current, time)
        if velocity.shape != current.shape:
            raise ValueError("H3 student velocity shape differs from its noisy input")
        clean = current + (1.0 - time) * velocity.float()
        if not bool(torch.isfinite(clean).all()):
            raise FloatingPointError(f"non-finite SparkStreamer chunk={chunk_index}, denoise={step}")
        if step < relay_steps:
            current = scale_noise(clean, (current - time * clean) / (1.0 - time), times[step + 1])
        elif step < DENOISING_STEPS - 1:
            noise = (
                noise_fn(clean)
                if noise_fn is not None
                else torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
            )
            current = scale_noise(clean, noise, times[step + 1])
    commit(clean, current_noise.new_tensor(1.0))
    return clean


def euler_grid(steps: int, *, device: torch.device | str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(steps, bool) or not isinstance(steps, int) or not 2 <= steps <= EULER_MAX_STEPS:
        raise ValueError(f"an H3 Euler grid takes 2-{EULER_MAX_STEPS} steps, got {steps!r}")
    base = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    video = torch.unique_consecutive(shift_sigma(base, VIDEO_SHIFT)).to(device=device)
    audio = torch.unique_consecutive(shift_sigma(base, AUDIO_SHIFT)).to(device=device)
    if video.numel() != steps + 1 or audio.numel() != steps + 1:
        raise ValueError("H3 Euler grid collapsed (repeated sigmas)")
    return video, audio


def euler_step(
    sample: torch.Tensor,
    velocity: torch.Tensor,
    timestep: float | torch.Tensor,
    sigma: torch.Tensor,
    sigma_next: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    denoised = sample + (1.0 - timestep) * velocity.float()
    compute_dtype = torch.float32 if sample.dtype in (torch.float16, torch.bfloat16) else sample.dtype
    ratio = torch.as_tensor(sigma_next, device=sample.device, dtype=compute_dtype) / torch.as_tensor(
        sigma, device=sample.device, dtype=compute_dtype
    )
    moved = ratio * sample.to(compute_dtype) + (1.0 - ratio) * denoised.to(compute_dtype)
    return moved.to(sample.dtype), denoised


@torch.no_grad()
def sample_chunk_euler(
    forward: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    current_noise: torch.Tensor,
    *,
    steps: int,
    commit: Callable[[torch.Tensor, torch.Tensor], object],
    chunk_index: int = 0,
) -> torch.Tensor:
    if current_noise.ndim != 5 or current_noise.shape[2] != CHUNK_LATENTS:
        raise ValueError("SparkStreamer chunk Euler requires [B,C,5,H,W] noise chunks")
    if current_noise.dtype != torch.float32:
        raise ValueError("SparkStreamer samples its flow trajectory in float32")
    sigmas, _ = euler_grid(steps, device=current_noise.device)
    current, clean = current_noise, current_noise
    for step in range(steps):
        time = 1.0 - sigmas[step]
        velocity = forward(current, time)
        if velocity.shape != current.shape:
            raise ValueError("H3 student velocity shape differs from its noisy input")
        current, clean = euler_step(current, velocity, time, sigmas[step], sigmas[step + 1])
        if not bool(torch.isfinite(clean).all()):
            raise FloatingPointError(f"non-finite SparkStreamer chunk={chunk_index}, denoise={step}")
    commit(clean, current_noise.new_tensor(1.0))
    return clean


@torch.no_grad()
def sample_chunk_euler_av(
    forward: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    video_noise: torch.Tensor,
    audio_noise: torch.Tensor,
    *,
    steps: int,
    commit: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], object],
    chunk_index: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if video_noise.ndim != 5 or video_noise.shape[2] != CHUNK_LATENTS:
        raise ValueError("SparkStreamer chunk Euler requires [B,C,5,H,W] video chunks")
    if video_noise.dtype != torch.float32 or audio_noise.dtype != torch.float32:
        raise ValueError("SparkStreamer samples its flow trajectory in float32")
    video_sigmas, audio_sigmas = euler_grid(steps, device=video_noise.device)
    video, audio = video_noise, audio_noise
    video_x0, audio_x0 = video, audio
    for step in range(steps):
        video_t, audio_t = 1.0 - video_sigmas[step], 1.0 - audio_sigmas[step]
        video_velocity, audio_velocity = forward(video, audio, video_t, audio_t)
        if video_velocity.shape != video.shape or audio_velocity.shape != audio.shape:
            raise ValueError("H3 student velocity shapes differ from its noisy inputs")
        video, video_x0 = euler_step(video, video_velocity, video_t, video_sigmas[step], video_sigmas[step + 1])
        audio, audio_x0 = euler_step(audio, audio_velocity, audio_t, audio_sigmas[step], audio_sigmas[step + 1])
        if not bool(torch.isfinite(video_x0).all()) or not bool(torch.isfinite(audio_x0).all()):
            raise FloatingPointError(f"non-finite SparkStreamer AV chunk={chunk_index}, denoise={step}")
    commit(video_x0, audio_x0, video_noise.new_tensor(1.0))
    return video_x0, audio_x0


LORA_SUFFIXES = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2")
WEIGHT_FORMATS = ("int8", "fp8_e4m3", "int4", "nvfp4", "mxfp8")
_INT_QMAX = {"int8": 127, "int4": 7}
_FP8_E4M3_MAX = 448.0
_E2M1_MAX = 6.0
_NVFP4_BLOCK = 16
_MX_BLOCK = 32
_MAIN_BLOCKS = 50
_ACTIVATION_PAIRS = {
    "int8": (None, "int8"),
    "fp8_e4m3": (None, "fp8_e4m3"),
    "int4": (None, "int8", "fp8_e4m3"),
    "nvfp4": (None, "nvfp4"),
    "mxfp8": (None, "mxfp8"),
}
_FORMAT_KEYS = ("weight_format", "weight_granularity", "weight_group_size", "activation_format")
_ROW_CHUNK_ELEMENTS = 1 << 24


def _default_granularity(weight_format: Any) -> str:
    return {"nvfp4": "block16", "mxfp8": "block32", "int4": "group"}.get(weight_format, "channel")


@dataclass(frozen=True)
class FakeQuantConfig:
    weight_format: str
    weight_granularity: str = "channel"
    weight_group_size: int = 128
    activation_format: str | None = None
    modules: tuple[str, ...] = LORA_SUFFIXES
    skip_blocks: tuple[int, ...] = ()
    include_refiner: bool = False
    overrides: tuple[tuple[str, tuple[tuple[str, Any], ...]], ...] = ()

    def __post_init__(self) -> None:
        if self.weight_format not in WEIGHT_FORMATS:
            raise ValueError(f"qat.weight_format must be one of {list(WEIGHT_FORMATS)}")
        if self.activation_format not in _ACTIVATION_PAIRS[self.weight_format]:
            raise ValueError(
                f"qat.activation_format for {self.weight_format} weights must be one of "
                f"{list(_ACTIVATION_PAIRS[self.weight_format])}"
            )
        granularities = {"nvfp4": ("block16",), "mxfp8": ("block32",)}.get(self.weight_format, ("channel", "group"))
        if self.weight_granularity not in granularities:
            raise ValueError(f"qat.weight_granularity for {self.weight_format} must be one of {list(granularities)}")
        size = self.weight_group_size
        if isinstance(size, bool) or not isinstance(size, int) or size < 16 or size & (size - 1):
            raise ValueError("qat.weight_group_size must be a power of two >= 16")
        if (
            not self.modules
            or not set(self.modules) <= set(LORA_SUFFIXES)
            or len(set(self.modules)) != len(self.modules)
        ):
            raise ValueError(f"qat.modules must be distinct entries of {list(LORA_SUFFIXES)}")
        skip = self.skip_blocks
        if (
            any(isinstance(index, bool) or not isinstance(index, int) for index in skip)
            or not set(skip) <= set(range(_MAIN_BLOCKS))
            or len(set(skip)) != len(skip)
        ):
            raise ValueError(f"qat.skip_blocks must be distinct block indices in [0, {_MAIN_BLOCKS})")
        if not isinstance(self.include_refiner, bool):
            raise ValueError("qat.include_refiner must be a boolean")
        for suffix, override in self.overrides:
            if suffix not in self.modules:
                raise ValueError(f"qat.overrides.{suffix} names a module outside qat.modules")
            keys = [key for key, _ in override]
            if not keys or not set(keys) <= set(_FORMAT_KEYS):
                raise ValueError(f"qat.overrides.{suffix} may set only {list(_FORMAT_KEYS)}")
            self.format_for(suffix)

    @classmethod
    def from_mapping(cls, values: Any) -> FakeQuantConfig:
        if not isinstance(values, Mapping):
            raise ValueError("a qat config must be a mapping")
        values = dict(values)
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown qat keys {sorted(unknown)}")
        if "weight_format" not in values:
            raise ValueError("qat.weight_format is required")
        if values.get("weight_format") in ("nvfp4", "mxfp8", "int4"):
            values.setdefault("weight_granularity", _default_granularity(values["weight_format"]))
        if "overrides" in values:
            overrides = values["overrides"]
            if not isinstance(overrides, Mapping) or not all(isinstance(v, Mapping) for v in overrides.values()):
                raise ValueError("qat.overrides must map module suffixes to format mappings")
            values["overrides"] = tuple(
                (str(suffix), tuple(sorted(dict(override).items()))) for suffix, override in sorted(overrides.items())
            )
        for key in ("modules", "skip_blocks"):
            if key in values:
                if isinstance(values[key], (str, bytes)) or not hasattr(values[key], "__iter__"):
                    raise ValueError(f"qat.{key} must be a list")
                values[key] = tuple(values[key])
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        values = {name: getattr(self, name) for name in self.__dataclass_fields__}
        values["modules"] = list(self.modules)
        values["skip_blocks"] = list(self.skip_blocks)
        values.pop("overrides")
        if self.overrides:
            values["overrides"] = {suffix: dict(override) for suffix, override in self.overrides}
        return values

    def format_for(self, name: str) -> FakeQuantConfig:
        match = re.fullmatch(r"(?:.*\.)?(?:transformer_blocks|token_refiner\.refiner_blocks)\.\d+\.(.+)", name)
        suffix = match.group(1) if match else name
        override = dict(dict(self.overrides).get(suffix, ()))
        fields = {key: getattr(self, key) for key in self.__dataclass_fields__ if key != "overrides"}
        if "weight_format" in override and "weight_granularity" not in override:
            fields["weight_granularity"] = _default_granularity(override["weight_format"])
        fields.update(override)
        return replace(self, overrides=(), **fields)

    def selects(self, name: str) -> bool:
        match = re.fullmatch(r"(?:.*\.)?(transformer_blocks|token_refiner\.refiner_blocks)\.(\d+)\.(.+)", name)
        if match is None:
            raise ValueError(f"not an H3 LoRA target name: {name!r}")
        stack, index, suffix = match.group(1), int(match.group(2)), match.group(3)
        if suffix not in self.modules:
            return False
        if stack == "transformer_blocks":
            return index not in self.skip_blocks
        return self.include_refiner


def resolve_quant(choice: Any, trained: Mapping[str, Any] | None) -> FakeQuantConfig | None:
    if choice is None or choice == "auto":
        return None if trained is None else FakeQuantConfig.from_mapping(trained)
    if choice in ("off", False):
        return None
    if choice == "on":
        if trained is None:
            raise ValueError("sparkstreamer_quant=on needs a QAT-trained checkpoint (contract extras.qat)")
        return FakeQuantConfig.from_mapping(trained)
    raise ValueError(f"sparkstreamer_quant must be auto, off or on (as QAT-trained), got {choice!r}")


def _absmax(values, dim: int):
    return values.abs().amax(dim=dim, keepdim=True)


def _div(values, divisor: float):
    return values / torch.full((), divisor, dtype=values.dtype, device=values.device)


def _safe_scale(amax, qmax: float):
    scale = _div(amax, qmax)
    return torch.where(scale > 0, scale, torch.ones_like(scale))


def _quantize_int(values, scale, qmax: int):
    return torch.clamp(torch.round(values / scale), -qmax, qmax) * scale


def _quantize_fp8_e4m3(values, scale):
    scaled = torch.clamp(values / scale, -_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    return scaled.to(torch.float8_e4m3fn).to(values.dtype) * scale


def round_e2m1(values):
    magnitude = values.abs().clamp(max=_E2M1_MAX)
    rounded = torch.where(
        magnitude < 2.0,
        torch.round(magnitude * 2.0) / 2.0,
        torch.where(magnitude < 4.0, torch.round(magnitude), torch.round(magnitude / 2.0) * 2.0),
    )
    return torch.copysign(rounded, values)


def _quantize_nvfp4_rows(values, row_amax):
    shape = values.shape
    if shape[-1] % _NVFP4_BLOCK:
        raise ValueError(f"NVFP4 needs the last dim to be a multiple of {_NVFP4_BLOCK}, got {shape[-1]}")
    outer = _safe_scale(row_amax, _FP8_E4M3_MAX * _E2M1_MAX)
    blocks = values.reshape(*shape[:-1], shape[-1] // _NVFP4_BLOCK, _NVFP4_BLOCK)
    outer = outer.unsqueeze(-1)
    block_scale = (_div(_absmax(blocks, -1), _E2M1_MAX) / outer).clamp(max=_FP8_E4M3_MAX)
    block_scale = block_scale.to(torch.float8_e4m3fn).to(values.dtype) * outer
    safe = torch.where(block_scale > 0, block_scale, torch.ones_like(block_scale))
    quantized = torch.where(block_scale > 0, round_e2m1(blocks / safe) * safe, torch.zeros_like(blocks))
    return quantized.reshape(shape)


def _quantize_mxfp8_rows(values):
    shape = values.shape
    if shape[-1] % _MX_BLOCK:
        raise ValueError(f"MXFP8 needs the last dim to be a multiple of {_MX_BLOCK}, got {shape[-1]}")
    blocks = values.reshape(*shape[:-1], shape[-1] // _MX_BLOCK, _MX_BLOCK)
    amax = _absmax(blocks, -1)
    exponent = torch.ceil(torch.log2(_div(torch.where(amax > 0, amax, torch.ones_like(amax)), _FP8_E4M3_MAX)))
    scale = torch.exp2(exponent.clamp(-127.0, 127.0))
    scaled = torch.clamp(blocks / scale, -_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    quantized = scaled.to(torch.float8_e4m3fn).to(values.dtype) * scale
    return torch.where(amax > 0, quantized, torch.zeros_like(blocks)).reshape(shape)


def _quantize_rows(values, fmt: str, row_amax=None):
    amax = _absmax(values, -1) if row_amax is None else row_amax
    if fmt == "fp8_e4m3":
        return _quantize_fp8_e4m3(values, _safe_scale(amax, _FP8_E4M3_MAX))
    qmax = _INT_QMAX[fmt]
    return _quantize_int(values, _safe_scale(amax, qmax), qmax)


def _by_rows(values, quantize, dtype, row_amax=None):
    shape = values.shape
    rows = values.reshape(-1, shape[-1])
    out = torch.empty(rows.shape, dtype=torch.float32 if dtype is None else dtype, device=values.device)
    step = max(1, _ROW_CHUNK_ELEMENTS // max(1, shape[-1]))
    for start in range(0, rows.shape[0], step):
        piece = None if row_amax is None else row_amax[start : start + step].unsqueeze(-1)
        out[start : start + step] = quantize(rows[start : start + step].float(), piece)
    return out.reshape(shape)


def _amax(values, dim=None):
    return torch.linalg.vector_norm(values, float("inf"), dim=dim).float()


_FUSED_CHECKED: dict[tuple[Any, str], bool] = {}


def _fused_matches_reference(device, fmt: str) -> bool:
    import warnings

    try:
        from . import quantization as qat_triton
    except Exception as exc:
        warnings.warn(f"SparkStreamer fake quant: fused {fmt} unavailable ({exc}); using the PyTorch reference")
        return False
    width = 32 if fmt == "mxfp8" else 16
    generator = torch.Generator().manual_seed(0)
    patterns = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    values = patterns[torch.isfinite(patterns.float())]
    values = values[torch.randperm(values.numel(), generator=generator)]
    body = values[: values.numel() // (width - 1) // 8 * 8 * (width - 1)].reshape(-1, width - 1)
    cases = []
    for anchor in (0.0, 1e-30, 1e-3, 1.0, 448.0, 1e30):
        head = torch.full((body.shape[0], 1), anchor, dtype=torch.bfloat16)
        cases.append(torch.cat((head, body), 1).reshape(-1, width * 8))
    ratios = (
        torch.randint(1, 256, (4096, 128), generator=generator).to(torch.bfloat16)
        * torch.logspace(-8, 8, 4096)[:, None]
    )
    ratios[0] = -0.0
    ratios[1, :width] = 0.0
    cases.append(ratios.to(torch.bfloat16))
    try:
        for case in cases:
            case = case.to(device)
            if fmt == "mxfp8":
                pairs = [
                    (qat_triton.mxfp8_rows(case), _by_rows(case, lambda r, _: _quantize_mxfp8_rows(r), torch.bfloat16))
                ]
            else:
                tensor_amax = _amax(case)
                row_amax = _amax(case, -1)
                pairs = [
                    (
                        qat_triton.nvfp4_rows(case, tensor_amax),
                        _by_rows(case, lambda r, _: _quantize_nvfp4_rows(r, tensor_amax), torch.bfloat16),
                    ),
                    (
                        qat_triton.nvfp4_rows(case, row_amax),
                        _by_rows(case, lambda r, _: _quantize_nvfp4_rows(r, _absmax(r, -1)), torch.bfloat16),
                    ),
                ]
            for fused, reference in pairs:
                if not torch.equal(fused.view(torch.int16), reference.view(torch.int16)):
                    warnings.warn(f"SparkStreamer fake quant: fused {fmt} differs from the reference on {device}")
                    return False
    except Exception as exc:
        warnings.warn(f"SparkStreamer fake quant: fused {fmt} failed on {device} ({type(exc).__name__}: {exc})")
        return False
    return True


def _fused(values, fmt: str, amax=None):
    if (
        values.dtype != torch.bfloat16
        or values.device.type != "cuda"
        or values.shape[-1] % (_MX_BLOCK if fmt == "mxfp8" else _NVFP4_BLOCK)
        or not _QAT_TRITON_ENABLED
    ):
        return None
    key = (values.device, fmt)
    if key not in _FUSED_CHECKED:
        _FUSED_CHECKED[key] = _fused_matches_reference(values.device, fmt)
    if not _FUSED_CHECKED[key]:
        return None
    from . import quantization as qat_triton

    values = values.contiguous()
    if fmt == "mxfp8":
        return qat_triton.mxfp8_rows(values)
    return qat_triton.nvfp4_rows(values, _amax(values, -1) if amax is None else amax)


def _tp_max(value: torch.Tensor, tp_size: int) -> torch.Tensor:
    if tp_size == 1:
        return value
    import torch.distributed as dist
    from vllm.distributed import get_tp_group

    value = value.contiguous()
    dist.all_reduce(value, op=dist.ReduceOp.MAX, group=get_tp_group().device_group)
    return value


def quantize_weight_shard(weight: torch.Tensor, config: FakeQuantConfig, *, tp_size: int, row_parallel: bool):
    fmt = config.weight_format
    if fmt == "nvfp4":
        amax = _tp_max(_amax(weight), tp_size)
        fused = _fused(weight, fmt, amax)
        return (
            fused
            if fused is not None
            else _by_rows(weight, lambda rows, _: _quantize_nvfp4_rows(rows, amax), torch.bfloat16)
        )
    if fmt == "mxfp8":
        fused = _fused(weight, fmt)
        return (
            fused if fused is not None else _by_rows(weight, lambda rows, _: _quantize_mxfp8_rows(rows), torch.bfloat16)
        )
    if config.weight_granularity == "group":
        in_features, size = weight.shape[-1], config.weight_group_size
        if in_features % size:
            raise ValueError(f"weight shard input dim {in_features} is not a multiple of group size {size}")
        return _by_rows(
            weight,
            lambda rows, _: _quantize_rows(rows.reshape(rows.shape[0], in_features // size, size), fmt).reshape(
                rows.shape
            ),
            torch.bfloat16,
        )
    row_amax = _tp_max(_amax(weight, -1), tp_size) if row_parallel and tp_size > 1 else None
    return _by_rows(weight, lambda rows, amax: _quantize_rows(rows, fmt, amax), torch.bfloat16, row_amax)


def quantize_activation_shard(values: torch.Tensor, config: FakeQuantConfig, *, tp_size: int, row_parallel: bool):
    fmt = config.activation_format
    dtype = values.dtype
    if fmt == "mxfp8":
        fused = _fused(values, fmt) if dtype == torch.bfloat16 else None
        return fused if fused is not None else _by_rows(values, lambda rows, _: _quantize_mxfp8_rows(rows), dtype)
    row_amax = None
    if row_parallel and tp_size > 1:
        row_amax = _tp_max(_amax(values.reshape(-1, values.shape[-1]), -1), tp_size)
    if fmt == "nvfp4":
        fused = _fused(values, fmt, row_amax) if dtype == torch.bfloat16 else None
        if fused is not None:
            return fused
        return _by_rows(
            values,
            lambda rows, amax: _quantize_nvfp4_rows(rows, _absmax(rows, -1) if amax is None else amax),
            dtype,
            row_amax,
        )
    return _by_rows(values, lambda rows, amax: _quantize_rows(rows, fmt, amax), dtype, row_amax)


def _activation_hook(config: FakeQuantConfig, tp_size: int, row_parallel: bool):
    def hook(module: nn.Module, args: tuple) -> tuple:
        return (quantize_activation_shard(args[0], config, tp_size=tp_size, row_parallel=row_parallel), *args[1:])

    return hook


@torch.no_grad()
def install_merged_fake_quant(
    module: nn.Module,
    targets: list[str],
    factors: list[tuple[torch.Tensor, torch.Tensor]],
    config: FakeQuantConfig,
    *,
    scale: float,
    row_parallel: bool,
    pack: bool = False,
) -> str:
    weight = module.weight
    if weight.dtype != torch.bfloat16:
        raise ValueError("fake quantization merges into BF16 projection weights")
    formats = [config.format_for(target) for target in targets]
    if any(fmt != formats[0] for fmt in formats):
        raise ValueError(f"fused projection targets {targets} need one quantization format")
    if pack and len(targets) > 1 and formats[0].weight_format == "nvfp4":
        raise ValueError(
            f"SPARKSTREAMER_QAT_PACK=kernels cannot pack NVFP4 on the fused projection {targets}: native QAT uses one "
            "global scale per target; keep attention MXFP8 (the trained preset) or use the fake path"
        )
    tp_size = int(getattr(module, "tp_size", 1) or 1)
    offset = 0
    merged_any = False
    for target, (A, B), fmt in zip(targets, factors, formats):
        rows = B.shape[0]
        piece = weight.data[offset : offset + rows]
        if piece.shape[1] != A.shape[1]:
            raise ValueError(f"{target}: LoRA A has {A.shape[1]} inputs, the shard has {piece.shape[1]}")
        A = A.to(device=weight.device, dtype=torch.bfloat16)
        B = B.to(device=weight.device, dtype=torch.bfloat16)
        merged = torch.addmm(piece, B, A, alpha=scale)
        piece.copy_(merged if pack else quantize_weight_shard(merged, fmt, tp_size=tp_size, row_parallel=row_parallel))
        merged_any = True
        offset += rows
    if offset != weight.shape[0]:
        raise ValueError(f"{targets}: LoRA rows cover {offset} of the {weight.shape[0]} projection rows")
    config = formats[0]
    if pack:
        if not merged_any:
            raise ValueError(f"{targets}: nothing was merged")
        from .quantization import quantize_projection

        amax = _tp_max(_amax(weight.data), tp_size) if config.weight_format == "nvfp4" else None
        quantize_projection(module, config.weight_format, keep_bf16=False, weight_amax=amax)
    elif config.activation_format is not None:
        module.register_forward_pre_hook(_activation_hook(config, tp_size, row_parallel))
    module.sparkar_fake_quant = config
    module.sparkar_fake_quant_packed = bool(pack)
    label = (
        config.weight_format
        if config.activation_format is None
        else f"{config.weight_format}/{config.activation_format}"
    )
    return label


SGF_PLUS_WRITER_SCHEMA = "sparkstreamer.sgfplus-writer.v1"

_WRITING = False


def is_writing() -> bool:
    return _WRITING


@contextlib.contextmanager
def writing(enabled: bool) -> Iterator[None]:
    global _WRITING
    previous = _WRITING
    _WRITING = bool(enabled)
    try:
        yield
    finally:
        _WRITING = previous


def build_correction(
    denoiser: Mapping[str, torch.Tensor], writer: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, A_c in writer.items():
        if not key.endswith(".lora_A.weight"):
            continue
        target = key[: -len(".lora_A.weight")]
        A_d = denoiser[key]
        B_c = writer[f"{target}.lora_B.weight"]
        B_d = denoiser[f"{target}.lora_B.weight"]
        if A_c.shape != A_d.shape or B_c.shape != B_d.shape:
            raise ValueError(
                f"SGF+ adapter shapes differ at {target}: writer {tuple(A_c.shape)} vs denoiser {tuple(A_d.shape)}"
            )
        out[f"{target}.lora_A.weight"] = torch.cat((A_c, A_d), dim=0)
        out[f"{target}.lora_B.weight"] = torch.cat((B_c, -B_d), dim=1)
    return out


def load_writer_correction(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    from safetensors.torch import load_file

    root = Path(path)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("schema") != SGF_PLUS_WRITER_SCHEMA:
        raise ValueError(f"unsupported SGF+ writer schema {manifest.get('schema')!r}")
    if not isinstance(manifest.get("rank"), int) or manifest["rank"] < 1:
        raise ValueError("SGF+ writer manifest needs a positive integer rank")
    tensors = load_file(str(root / "writer_correction.safetensors"), device="cpu")
    return tensors, manifest


class _WriterSidecar(nn.Module):
    def __init__(self, factors: list[tuple[torch.Tensor, torch.Tensor]], scale: float, *, device: torch.device):
        super().__init__()
        self.count, self.scale = len(factors), scale
        # Frozen parameters rather than buffers: Module.to() rebinds a parameter's data in place but replaces
        # buffer objects, and the vLLM-Omni loader moves each quantized projection (this sidecar included) to
        # the device and back after load_weights, so block streaming would lose track of buffers.
        for index, (A, B) in enumerate(factors):
            for key, value in ((f"A{index}", A), (f"B{index}", B)):
                tensor = value.detach().to(device=device, dtype=torch.bfloat16).contiguous()
                self.register_parameter(key, nn.Parameter(tensor, requires_grad=False))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        buffers = self._parameters
        value = value.to(buffers["A0"].dtype)
        if self.count == 1:
            return F.linear(F.linear(value, buffers["A0"]), buffers["B0"]) * self.scale
        width = sum(buffers[f"B{index}"].shape[0] for index in range(self.count))
        out = value.new_empty((*value.shape[:-1], width))
        offset = 0
        for index in range(self.count):
            A, B = buffers[f"A{index}"], buffers[f"B{index}"]
            stop = offset + B.shape[0]
            out[..., offset:stop] = F.linear(F.linear(value, A), B)
            offset = stop
        return out * self.scale


def _writer_hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
    if not _WRITING:
        return output
    base = output[0] if isinstance(output, tuple) else output
    delta = module.sparkstreamer_writer(inputs[0])
    if delta.dtype != base.dtype:
        delta = delta.to(base.dtype)
    result = base + delta
    return (result, *output[1:]) if isinstance(output, tuple) else result


def _shard(
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    weight: torch.Tensor,
    in_features: int,
    blocks: list[int],
    aggregate_out: int,
    tp_rank: int,
    tp_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    out_local, in_local = int(weight.shape[0]), int(weight.shape[1])
    if (out_local, in_local) == (aggregate_out, in_features):
        return lora_a, lora_b
    if in_local == in_features and out_local * tp_size == aggregate_out:
        parts, offset = [], 0
        for width in blocks:
            local = width // tp_size
            parts.append(lora_b[offset + tp_rank * local : offset + (tp_rank + 1) * local])
            offset += width
        return lora_a, torch.cat(parts, 0).contiguous()
    if out_local == aggregate_out and in_local * tp_size == in_features:
        return lora_a[:, tp_rank * in_local : (tp_rank + 1) * in_local].contiguous(), lora_b
    raise ValueError(
        f"SGF+ writer correction cannot shard a {tuple(weight.shape)} weight for a "
        f"{aggregate_out}x{in_features} module (blocks {blocks})"
    )


def install_writer_correction(
    transformer: nn.Module,
    tensors: Mapping[str, torch.Tensor],
    manifest: Mapping[str, Any],
    *,
    host_blocks: int = 0,
) -> int:

    rank = int(manifest["rank"])
    alpha = int(manifest.get("alpha", rank))
    scale = alpha / rank
    tp_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    tp_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    try:
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        tp_size, tp_rank = tp.world_size, tp.rank_in_group
    except (ImportError, AssertionError):
        pass

    modules = dict(transformer.named_modules())
    # install_block_offload stages the last host_blocks blocks on the host right after this; their writer factors
    # are built there so they never sit on the GPU during load (about 7.4 GiB for all 50 blocks at rank 384).
    total_blocks = len(getattr(transformer, "blocks", ()))
    host_prefixes = tuple(f"blocks.{index}." for index in range(max(0, total_blocks - host_blocks), total_blocks))
    pending: dict[str, list[tuple[str, torch.Tensor, torch.Tensor]]] = {}
    for prefix, count in BLOCK_COUNTS:
        for index in range(count):
            for suffix, (in_features, out_features) in TARGET_DIMS.items():
                target = f"{prefix}.{index}.{suffix}"
                key_a, key_b = f"{target}.lora_A.weight", f"{target}.lora_B.weight"
                if key_a not in tensors:
                    raise ValueError(f"SGF+ writer correction is missing {key_a}")
                A, B = tensors[key_a], tensors[key_b]
                if A.shape[0] != 2 * rank or B.shape[1] != 2 * rank:
                    raise ValueError(f"SGF+ writer rank differs at {target}: {tuple(A.shape)} / {tuple(B.shape)}")
                native = target.replace("token_refiner.refiner_blocks.", "token_refiner.blocks.").replace(
                    "transformer_blocks.", "blocks."
                )
                slot = "plain"
                blocks = [out_features]
                if ".attn.to_" in native and native.rsplit(".", 1)[-1] in ("to_q", "to_k", "to_v"):
                    native, slot = native.rsplit(".", 1)
                    native += ".qkv_proj"
                elif native.endswith(".attn.to_out.0"):
                    native, slot = native.removesuffix(".to_out.0") + ".out_proj", "plain"
                elif native.endswith(".ff.net.0.proj"):
                    native, slot = native.removesuffix(".ff.net.0.proj") + ".mlp.fc1", "plain"
                    up, gate = B.chunk(2, 0)
                    B = torch.cat((gate, up), 0)
                    blocks = [out_features // 2, out_features // 2]
                elif native.endswith(".ff.net.2"):
                    native, slot = native.removesuffix(".ff.net.2") + ".mlp.fc2", "plain"
                else:
                    raise ValueError(f"unsupported SparkStreamer target: {target}")
                pending.setdefault(native, []).append((slot, A, B, out_features, blocks))

    installations = []
    for name, factors in pending.items():
        module = modules.get(name)
        weight = getattr(module, "weight", None)
        codes = getattr(module, "weight_codes", None)
        if isinstance(codes, torch.Tensor) and (not isinstance(weight, torch.Tensor) or weight.numel() == 0):
            # Packed MXFP8 projections (the packed merged export) carry weight_codes [out, in] instead of a
            # BF16 weight; the writer correction only needs the output/input sizes and the device.
            weight = codes
        if module is None or not isinstance(weight, torch.Tensor) or hasattr(module, "sparkstreamer_writer"):
            raise ValueError(f"SparkStreamer native projection missing or already corrected: {name}")
        factors.sort(key=lambda item: {"to_q": 0, "to_k": 1, "to_v": 2, "plain": 0}[item[0]])
        in_features = factors[0][1].shape[1]
        aggregate_out = sum(out for _, _, _, out, _ in factors)
        sharded = [
            _shard(A, B, weight, in_features, blocks, aggregate_out, tp_rank, tp_size)
            for _, A, B, _out, blocks in factors
        ]
        width = sum(B.shape[0] for _, B in sharded)
        if width != int(weight.shape[0]):
            raise ValueError(f"SGF+ writer correction covers {width} of {int(weight.shape[0])} output rows at {name}")
        device = torch.device("cpu") if host_blocks > 0 and name.startswith(host_prefixes) else weight.device
        installations.append((module, sharded, device))
    for module, factors, device in installations:
        module.add_module("sparkstreamer_writer", _WriterSidecar(factors, scale, device=device))
        module.register_forward_hook(_writer_hook)
    return len(installations)


LORA_RANK = 384
LORA_ALPHA = 384
TARGET_DIMS = {
    "attn.to_q": (5376, 7168),
    "attn.to_k": (5376, 7168),
    "attn.to_v": (5376, 7168),
    "attn.to_out.0": (7168, 5376),
    "ff.net.0.proj": (5376, 28672),
    "ff.net.2": (14336, 5376),
}
BLOCK_COUNTS = (("transformer_blocks", 50), ("token_refiner.refiner_blocks", 2))
ROLA_LEAVES = ("proj_q.weight", "proj_k.weight", "gate_proj.weight", "gate_bias")
_COMMON_CONTRACT = {
    "family": "minimax_h3",
    "camera_translation_transform": "logd4",
    "parameterization": "peft-lora-r384-alpha384",
    "objective": "flow_matching",
    "objective_variant": "data_ward_velocity",
}
_COMMON_EXTRAS = {"chunk_latents": 5, "window_chunks": 6, "rollout_latents": 50, "student_rope_mode": "sliding_local"}
CHECKPOINT_KINDS = {
    "stage2": (
        {**_COMMON_CONTRACT, "stage": "stage2", "causal_mode": "self_gradient_forcing"},
        {**_COMMON_EXTRAS, "target_latents": 47},
    ),
    "stage1r": (
        {**_COMMON_CONTRACT, "stage": "stage1", "causal_mode": "teacher_forcing"},
        {**_COMMON_EXTRAS, "target_latents": 45, "stage1_attention": "segmented"},
    ),
    "stage4": (
        {
            **_COMMON_CONTRACT,
            "stage": "stage1",
            "causal_mode": "teacher_forcing",
            "objective": "causal_cd",
        },
        {**_COMMON_EXTRAS, "target_latents": 45, "stage1_attention": "segmented"},
    ),
}

CHECKPOINT_KIND_NAMES = {
    "stage2": "Stage2 SGF",
    "stage1r": "Stage1-R",
    "stage4": "Stage4 causal-consistency",
}


@dataclass(frozen=True)
class Stage2Adapter:
    tensors: Mapping[str, torch.Tensor]
    manifest: Mapping[str, Any]
    step: int
    rank: int = LORA_RANK
    alpha: int = LORA_ALPHA
    kind: str = "stage2"
    rola: Mapping[str, torch.Tensor] | None = None
    rola_contract: Mapping[str, Any] | None = None
    relay_steps: int = 0
    weights: str = "ema"
    audio_layout: str = "prefix"
    audio_lag_latents: int = 0
    audio_window_rule: str = "time_trim"
    writer_tensors: Mapping[str, torch.Tensor] | None = None
    writer_rola: Mapping[str, torch.Tensor] | None = None
    sgf_plus: Mapping[str, Any] | None = None
    qat: Mapping[str, Any] | None = None


WEIGHT_SOURCES = ("ema", "live")


CROSSDISTILL_SAMPLER_VERSIONS = ("h3-crossdistill.v1",)


def _relay_steps(extras: Mapping[str, Any], kind: str) -> int:
    sampler = extras.get("stage2_sampler")
    if sampler is None:
        return 0
    if (
        kind != "stage2"
        or not isinstance(sampler, Mapping)
        or sampler.get("version") not in CROSSDISTILL_SAMPLER_VERSIONS
        or sampler.get("relay") != "deterministic"
        or type(sampler.get("relay_steps")) is not int
        or not 1 <= sampler["relay_steps"] <= 3
    ):
        raise ValueError(f"unsupported SparkStreamer Stage2 sampler: {sampler!r}")
    return sampler["relay_steps"]


def canonical_lora_key(key: str) -> str:
    parts = [part for part in key.split(".") if part not in {"_fsdp_wrapped_module", "_checkpoint_wrapped_module"}]
    key = (
        ".".join(parts)
        .replace(".lora_A.default.weight", ".lora_A.weight")
        .replace(".lora_B.default.weight", ".lora_B.weight")
    )
    if key.startswith("base_model.model."):
        key = key[len("base_model.model.") :]
    return key


def _expected_targets() -> dict[str, tuple[int, int]]:
    return {
        f"{prefix}.{index}.{suffix}": dims
        for prefix, count in BLOCK_COUNTS
        for index in range(count)
        for suffix, dims in TARGET_DIMS.items()
    }


def _validate_tensors(values: Mapping[str, Any], *, rank: int) -> dict[str, torch.Tensor]:
    canonical: dict[str, torch.Tensor] = {}
    for key, value in values.items():
        if not isinstance(key, str):
            raise ValueError("SparkStreamer EMA tensor keys must be strings")
        key = canonical_lora_key(key)
        if key in canonical:
            raise ValueError(f"duplicate canonical SparkStreamer adapter tensor: {key}")
        canonical[key] = value
    expected = {
        f"{target}.lora_{side}.weight": ((rank, dims[0]) if side == "A" else (dims[1], rank))
        for target, dims in _expected_targets().items()
        for side in ("A", "B")
    }
    if canonical.keys() != expected.keys():
        missing, extra = sorted(expected.keys() - canonical.keys()), sorted(canonical.keys() - expected.keys())
        raise ValueError(f"SparkStreamer adapter tensor set differs: missing={missing[:3]}, unexpected={extra[:3]}")
    for key, shape in expected.items():
        value = canonical[key]
        if (
            not isinstance(value, torch.Tensor)
            or tuple(value.shape) != shape
            or value.dtype not in (torch.float32, torch.bfloat16)
        ):
            raise ValueError(f"SparkStreamer adapter tensor descriptor differs: {key}, expected={shape}")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"non-finite SparkStreamer adapter tensor: {key}")
    return canonical


def _validate_manifest(
    root: Path,
    manifest: Mapping[str, Any],
    complete: Mapping[str, Any],
    *,
    kinds: tuple[str, ...] = ("stage2",),
    component: str = "ema.pt",
) -> tuple[int, str]:
    if (
        manifest.get("schema") != "sparkstreamer.checkpoint.v2"
        or complete.get("schema") != "sparkstreamer.checkpoint-complete.v2"
    ):
        raise ValueError("unsupported SparkStreamer checkpoint manifest/COMPLETE schemas")
    if complete.get("manifest_digest") != hashlib.blake2s((root / "checkpoint-manifest.json").read_bytes()).hexdigest():
        raise ValueError("SparkStreamer checkpoint manifest digest differs from COMPLETE")
    step = manifest.get("step")
    if type(step) is not int or step < 0 or complete.get("step") != step:
        raise ValueError("SparkStreamer checkpoint step differs between manifest and COMPLETE")
    contract = manifest.get("contract", {})
    kind = next(
        (
            name
            for name in kinds
            if isinstance(contract, Mapping)
            and all(contract.get(key) == value for key, value in CHECKPOINT_KINDS[name][0].items())
        ),
        None,
    )
    if kind is None:
        accepted = " or ".join(CHECKPOINT_KIND_NAMES[name] for name in kinds)
        raise ValueError(f"SparkStreamer requires a {accepted} data-ward-flow LoRA-384/logd4 checkpoint")
    extras = contract.get("extras", {})
    required_extra = CHECKPOINT_KINDS[kind][1]
    if not isinstance(extras, Mapping) or any(extras.get(key) != value for key, value in required_extra.items()):
        raise ValueError("SparkStreamer checkpoint causal geometry or RoPE mode differs")
    profile = extras.get("encoder_profile", {})
    if not isinstance(profile, Mapping) or tuple(profile.get(k) for k in ("pixel_frames", "height", "width")) != (
        158,
        768,
        1344,
    ):
        raise ValueError("SparkStreamer checkpoint encoder geometry differs")
    files = manifest.get("files", [])
    records = {entry.get("path"): entry for entry in files if isinstance(entry, Mapping)}
    record = records.get(component)
    if (
        len(records) != len(files)
        or record is None
        or type(record.get("size")) is not int
        or record["size"] != (root / component).stat().st_size
    ):
        what = "EMA" if component == "ema.pt" else "live adapter"
        raise ValueError(f"SparkStreamer manifest lacks the intact {what} component ({component})")
    return step, kind


def load_stage2_adapter(root: str | Path, *, expected_step: int | None = None, weights: str = "ema") -> Stage2Adapter:
    return _load_adapter(root, expected_step=expected_step, kinds=("stage2",), weights=weights)


def load_sparkar_adapter(root: str | Path, *, expected_step: int | None = None, weights: str = "ema") -> Stage2Adapter:
    return _load_adapter(root, expected_step=expected_step, kinds=("stage2", "stage1r", "stage4"), weights=weights)


def _load_adapter(
    root: str | Path, *, expected_step: int | None, kinds: tuple[str, ...], weights: str = "ema"
) -> Stage2Adapter:
    if weights not in WEIGHT_SOURCES:
        raise ValueError(f"SparkStreamer checkpoint weights must be one of {list(WEIGHT_SOURCES)}, got {weights!r}")
    component = "ema.pt" if weights == "ema" else "adapter.pt"
    root = Path(root)
    if not root.is_dir() or any(
        not (root / name).is_file() for name in ("COMPLETE.json", "checkpoint-manifest.json", component)
    ):
        raise ValueError(f"incomplete SparkStreamer checkpoint (needs {component}): {root}")
    manifest = json.loads((root / "checkpoint-manifest.json").read_text())
    complete = json.loads((root / "COMPLETE.json").read_text())
    if not isinstance(manifest, Mapping) or not isinstance(complete, Mapping):
        raise ValueError("SparkStreamer manifest and COMPLETE must be JSON objects")
    step, kind = _validate_manifest(root, manifest, complete, kinds=kinds, component=component)
    if expected_step is not None and step != expected_step:
        raise ValueError(f"SparkStreamer checkpoint step={step}, expected={expected_step}")
    extras = manifest["contract"]["extras"]
    sgf_plus = extras.get("sgf_plus")
    if sgf_plus is not None:
        sgf_config = sgf_plus.get("config") if isinstance(sgf_plus, Mapping) else None
        if (
            not isinstance(sgf_config, Mapping)
            or sgf_plus.get("version") != "h3-sgf-plus.v1"
            or sgf_config.get("condition_role", "per_role") != "per_role"
            or not isinstance(sgf_config.get("split_rola", True), bool)
        ):
            raise ValueError(f"unsupported SGF+ checkpoint contract: {sgf_plus!r} (per_role only)")
    qat = extras.get("qat")
    if qat is not None and (not isinstance(qat, Mapping) or not isinstance(qat.get("config"), Mapping)):
        raise ValueError(f"QAT-trained checkpoint with an unreadable contract extras.qat: {qat!r}")
    payload = torch.load(root / component, map_location="cpu", weights_only=True, mmap=True)
    if weights == "ema":
        if payload is None:
            raise ValueError(
                "SparkStreamer checkpoint has no EMA yet (saved before checkpoint.ema.start_step); use weights=live"
            )
        if (
            not isinstance(payload, Mapping)
            or payload.get("schema") != "sparkstreamer.minimax-h3-ema.v1"
            or not isinstance(payload.get("shadow"), Mapping)
        ):
            raise ValueError("SparkStreamer checkpoint has no compatible EMA shadow")
        shadow = payload["shadow"]
    else:
        if not isinstance(payload, Mapping) or not isinstance(payload.get("state"), Mapping):
            raise ValueError("SparkStreamer checkpoint has no compatible live adapter state (adapter.pt)")
        shadow = payload["state"]
    profile = extras.get("training_profile") or {}
    audio_layout = profile.get("audio_layout", "prefix") if isinstance(profile, Mapping) else "prefix"
    if audio_layout not in ("prefix", "chunk_causal"):
        raise ValueError(f"unsupported SparkStreamer audio layout: {audio_layout!r}")
    audio_lag = int(profile.get("audio_lag_latents", 0) or 0) if isinstance(profile, Mapping) else 0
    window_rule = str(profile.get("audio_window_rule", "time_trim")) if isinstance(profile, Mapping) else "time_trim"
    if audio_layout == "chunk_causal":
        if audio_lag < 0 or window_rule not in ("time_trim", "none"):
            raise ValueError(f"unsupported SparkStreamer chunk-causal audio: lag={audio_lag}, window={window_rule!r}")
        if profile.get("audio_tail", "drop") != "drop":
            raise ValueError(f"unsupported SparkStreamer audio tail: {profile.get('audio_tail')!r}")
    rola_contract = manifest["contract"]["extras"].get("rola")
    if rola_contract is None:
        rola = None
    else:
        if not isinstance(rola_contract, Mapping) or not isinstance(rola_contract.get("config"), Mapping):
            raise ValueError("SparkStreamer RoLA contract must name its version and config")
        rola = _rola_state(shadow)
    writer_tensors = writer_rola = None
    if sgf_plus is not None:
        writer = {
            canonical_lora_key(key)
            .replace(".lora_A.context.weight", ".lora_A.weight")
            .replace(".lora_B.context.weight", ".lora_B.weight"): value
            for key, value in shadow.items()
            if canonical_lora_key(key).endswith((".lora_A.context.weight", ".lora_B.context.weight"))
        }
        writer_tensors = _validate_tensors(writer, rank=LORA_RANK)
        context_rola = {
            canonical_lora_key(key).replace(".attn.rola_context.", ".attn.rola."): value
            for key, value in shadow.items()
            if ".attn.rola_context." in canonical_lora_key(key)
        }
        if sgf_plus["config"].get("split_rola", True) and rola is not None:
            if not context_rola:
                raise ValueError("SGF+ split_rola checkpoint has no writer RoLA (attn.rola_context)")
            writer_rola = {
                name.replace(".attn.rola.", ".attn.rola_context."): value
                for name, value in _rola_state(context_rola).items()
            }
        elif context_rola:
            raise ValueError("SGF+ checkpoint carries a writer RoLA but no split_rola RoLA contract")
        shadow = {
            key: value
            for key, value in shadow.items()
            if not canonical_lora_key(key).endswith((".lora_A.context.weight", ".lora_B.context.weight"))
            and ".attn.rola_context." not in canonical_lora_key(key)
        }
    lora = {key: value for key, value in shadow.items() if ".attn.rola." not in canonical_lora_key(key)}
    if rola is None and len(lora) != len(shadow):
        raise ValueError("SparkStreamer checkpoint has RoLA tensors but no RoLA contract")
    return Stage2Adapter(
        _validate_tensors(lora, rank=LORA_RANK),
        manifest,
        step,
        LORA_RANK,
        LORA_ALPHA,
        kind=kind,
        rola=rola,
        rola_contract=rola_contract if rola is not None else None,
        relay_steps=_relay_steps(manifest["contract"]["extras"], kind),
        weights=weights,
        audio_layout=audio_layout,
        audio_lag_latents=audio_lag,
        audio_window_rule=window_rule,
        writer_tensors=writer_tensors,
        writer_rola=writer_rola,
        sgf_plus=sgf_plus,
        qat=None if qat is None else dict(qat["config"]),
    )


_ROLA_MODEL_CONFIG = (
    ("topk_ratio", "sparkstreamer_rola_topk_ratio"),
    ("rank", "sparkstreamer_rola_rank"),
    ("block_size", "sparkstreamer_rola_block_size"),
    ("force_current_block", "sparkstreamer_rola_force_current_block"),
    ("dense_chunks", "sparkstreamer_rola_dense_chunks"),
)


def trained_rola_model_config(config: Mapping[str, Any], adapter: Stage2Adapter) -> dict[str, Any]:
    config = dict(config)
    if adapter.rola_contract is None:
        return config
    trained = adapter.rola_contract["config"]
    config.setdefault("sparkstreamer_rola_enabled", True)
    for key, name in _ROLA_MODEL_CONFIG:
        if key in trained:
            config.setdefault(name, trained[key])
    config.setdefault("sparkstreamer_rola_fallback", "error")
    return config


def require_supported_audio(adapter: Stage2Adapter) -> None:
    if adapter.audio_layout == "chunk_causal":
        raise NotImplementedError(
            "chunk-causal AV checkpoint (training_profile.audio_layout=chunk_causal): the vLLM SparkStreamer "
            "pipeline does not generate audio per chunk yet; it would run with fixed silence"
        )


def _rola_state(values: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    blocks = dict(BLOCK_COUNTS)["transformer_blocks"]
    for key, value in values.items():
        canonical = canonical_lora_key(key)
        if ".attn.rola." not in canonical:
            continue
        prefix, _, leaf = canonical.partition(".attn.rola.")
        index = prefix.removeprefix("transformer_blocks.")
        if not prefix.startswith("transformer_blocks.") or not index.isdigit() or leaf not in ROLA_LEAVES:
            raise ValueError(f"unexpected SparkStreamer RoLA tensor: {key}")
        name = f"blocks.{int(index)}.attn.rola.{leaf}"
        if name in state:
            raise ValueError(f"duplicate canonical SparkStreamer RoLA tensor: {name}")
        if not isinstance(value, torch.Tensor) or not bool(torch.isfinite(value).all()):
            raise ValueError(f"non-finite SparkStreamer RoLA tensor: {key}")
        state[name] = value
    expected = {f"blocks.{index}.attn.rola.{leaf}" for index in range(blocks) for leaf in ROLA_LEAVES}
    if state.keys() != expected:
        missing, extra = sorted(expected - state.keys()), sorted(state.keys() - expected)
        raise ValueError(f"SparkStreamer RoLA tensor set differs: missing={missing[:3]}, unexpected={extra[:3]}")
    return state


class _StaticLoRASidecar(nn.Module):
    def __init__(
        self,
        factors: list[tuple[torch.Tensor, torch.Tensor]],
        scale: float,
        *,
        device: torch.device,
        reduce_partial: bool = False,
    ):
        super().__init__()
        self.count, self.scale, self.reduce_partial = len(factors), scale, reduce_partial
        if reduce_partial and self.count != 1:
            raise ValueError("a row-parallel LoRA sidecar has exactly one factor pair")
        for index, (A, B) in enumerate(factors):
            self.register_buffer(f"A{index}", A.detach().to(device=device, dtype=torch.bfloat16).contiguous())
            self.register_buffer(f"B{index}", B.detach().to(device=device, dtype=torch.bfloat16).contiguous())

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        buffers = self._buffers
        value = value.to(buffers["A0"].dtype)
        if self.reduce_partial:
            from vllm.distributed import tensor_model_parallel_all_reduce

            partial = tensor_model_parallel_all_reduce(F.linear(value, buffers["A0"]).float())
            return F.linear(partial.to(value.dtype), buffers["B0"]) * self.scale
        if self.count == 1:
            return F.linear(F.linear(value, buffers["A0"]), buffers["B0"]) * self.scale
        width = sum(buffers[f"B{index}"].shape[0] for index in range(self.count))
        out = value.new_empty((*value.shape[:-1], width))
        offset = 0
        for index in range(self.count):
            A, B = buffers[f"A{index}"], buffers[f"B{index}"]
            stop = offset + B.shape[0]
            out[..., offset:stop] = F.linear(F.linear(value, A), B) * self.scale
            offset = stop
        return out


def _sidecar_forward(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
    base = output[0] if isinstance(output, tuple) else output
    lora = module._modules["sparkstreamer_lora"]
    writer = module._modules.get("sparkstreamer_lora_writer")
    if writer is not None and is_writing():
        lora = writer
    delta = lora(inputs[0])
    if delta.dtype != base.dtype:
        delta = delta.to(base.dtype)
    result = base + delta
    return (result, *output[1:]) if isinstance(output, tuple) else result


def _stash_writer_input(module: nn.Module, args: tuple[Any, ...]) -> None:
    if is_writing():
        module.__dict__["_sparkar_writer_input"] = args[0]


def _writer_correction_forward(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> Any:
    source = module.__dict__.pop("_sparkar_writer_input", None)
    if source is None:
        return output
    base = output[0] if isinstance(output, tuple) else output
    delta = module._modules["sparkstreamer_lora_writer"](source)
    if delta.dtype != base.dtype:
        delta = delta.to(base.dtype)
    result = base + delta
    return (result, *output[1:]) if isinstance(output, tuple) else result


def install_static_adapter(
    transformer: nn.Module, adapter: Stage2Adapter, *, quant: Any = None, pack: bool = False
) -> dict[str, int]:
    installations = _sidecar_installations(transformer, adapter.tensors, adapter.rank, attribute="sparkstreamer_lora")
    writer = None
    if adapter.writer_tensors is not None:
        writer = _sidecar_installations(
            transformer, adapter.writer_tensors, adapter.rank, attribute="sparkstreamer_lora_writer"
        )
        if [entry[0] for entry in writer] != [entry[0] for entry in installations]:
            raise ValueError("SGF+ writer adapter targets differ from the denoiser's")
    scale = adapter.alpha / adapter.rank
    selected = []
    for entry in installations:
        targets = entry[4]
        picks = {quant.selects(target) for target in targets} if quant is not None else {False}
        if len(picks) != 1:
            raise ValueError(f"quantization must select all or none of the fused projection's targets {targets}")
        selected.append(picks.pop())
    summary: dict[str, int] = {"sidecar": 0}
    for index, ((module, factors, device, reduce_partial, targets), quantize) in enumerate(
        zip(installations, selected)
    ):
        writer_factors = writer[index][1] if writer is not None else None
        if quantize:
            if writer_factors is not None:
                correction = [
                    (torch.cat((A_w, A_d), 0), torch.cat((B_w, -B_d), 1))
                    for (A_w, B_w), (A_d, B_d) in zip(writer_factors, factors)
                ]
            label = install_merged_fake_quant(
                module, list(targets), factors, quant, scale=scale, row_parallel=reduce_partial, pack=pack
            )
            summary[label] = summary.get(label, 0) + 1
            if writer_factors is not None:
                module.add_module(
                    "sparkstreamer_lora_writer",
                    _StaticLoRASidecar(correction, scale, device=device, reduce_partial=reduce_partial),
                )
                module.register_forward_pre_hook(_stash_writer_input, prepend=True)
                module.register_forward_hook(_writer_correction_forward)
                summary["writer_correction"] = summary.get("writer_correction", 0) + 1
            continue
        module.add_module(
            "sparkstreamer_lora", _StaticLoRASidecar(factors, scale, device=device, reduce_partial=reduce_partial)
        )
        module.register_forward_hook(_sidecar_forward)
        summary["sidecar"] += 1
        if writer_factors is not None:
            module.add_module(
                "sparkstreamer_lora_writer",
                _StaticLoRASidecar(writer_factors, scale, device=device, reduce_partial=reduce_partial),
            )
    return summary


def _shard_factors(
    name: str, module: nn.Module, factors: list[tuple[torch.Tensor, torch.Tensor]]
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], bool]:
    from vllm.model_executor.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )

    tp_size = int(getattr(module, "tp_size", 1) or 1)
    if tp_size == 1:
        return factors, False
    rank = int(module.tp_rank)

    def rows(b_factor: torch.Tensor, local: int) -> torch.Tensor:
        if b_factor.shape[0] != local * tp_size:
            raise ValueError(
                f"SparkStreamer LoRA {name}: B has {b_factor.shape[0]} rows, expected {local} x tp {tp_size}"
            )
        return b_factor[rank * local : (rank + 1) * local]

    if isinstance(module, RowParallelLinear):
        if len(factors) != 1:
            raise ValueError(f"SparkStreamer LoRA {name}: a row-parallel projection has one factor pair")
        (A, B), width = factors[0], int(module.input_size_per_partition)
        if A.shape[1] != width * tp_size:
            raise ValueError(f"SparkStreamer LoRA {name}: A has {A.shape[1]} columns, expected {width} x tp {tp_size}")
        return [(A[:, rank * width : (rank + 1) * width], B)], True
    if isinstance(module, QKVParallelLinear):
        sizes = (
            module.num_heads * module.head_size,
            module.num_kv_heads * module.head_size,
            module.num_kv_heads * module.head_size,
        )
        if len(factors) != 3:
            raise ValueError(f"SparkStreamer LoRA {name}: QKV needs Q, K and V factors")
        return [(A, rows(B, local)) for (A, B), local in zip(factors, sizes)], False
    if isinstance(module, MergedColumnParallelLinear):
        if len(factors) != 1:
            raise ValueError(f"SparkStreamer LoRA {name}: a merged column projection has one factor pair")
        A, B = factors[0]
        parts, offset = [], 0
        for size in module.output_sizes:
            parts.append(rows(B[offset : offset + size], size // tp_size))
            offset += size
        if offset != B.shape[0]:
            raise ValueError(f"SparkStreamer LoRA {name}: B rows differ from the merged output sizes")
        return [(A, torch.cat(parts))], False
    if isinstance(module, ColumnParallelLinear):
        return [(A, rows(B, int(module.output_size_per_partition))) for A, B in factors], False
    raise ValueError(f"SparkStreamer LoRA {name}: tensor parallelism needs a vLLM parallel linear, got {type(module)}")


def _sidecar_installations(
    transformer: nn.Module, tensors: Mapping[str, Any], rank: int, *, attribute: str
) -> list[tuple[nn.Module, list[tuple[torch.Tensor, torch.Tensor]], torch.device, bool, tuple[str, ...]]]:
    values = _validate_tensors(tensors, rank=rank)
    modules = dict(transformer.named_modules())
    pending: dict[str, list[tuple[str, torch.Tensor, torch.Tensor, str]]] = {}
    for target in _expected_targets():
        native = target.replace("token_refiner.refiner_blocks.", "token_refiner.blocks.").replace(
            "transformer_blocks.", "blocks."
        )
        A, B = (values[f"{target}.lora_{side}.weight"] for side in ("A", "B"))
        if ".attn.to_" in native and native.rsplit(".", 1)[-1] in ("to_q", "to_k", "to_v"):
            native, slot = native.rsplit(".", 1)
            native += ".qkv_proj"
        elif native.endswith(".attn.to_out.0"):
            native, slot = native.removesuffix(".to_out.0") + ".out_proj", "plain"
        elif native.endswith(".ff.net.0.proj"):
            native, slot = native.removesuffix(".ff.net.0.proj") + ".mlp.fc1", "plain"
            up, gate = B.chunk(2, 0)
            B = torch.cat((gate, up), 0)
        elif native.endswith(".ff.net.2"):
            native, slot = native.removesuffix(".ff.net.2") + ".mlp.fc2", "plain"
        else:
            raise ValueError(f"unsupported SparkStreamer native target: {target}")
        pending.setdefault(native, []).append((slot, A, B, target))
    installations = []
    for name, factors in pending.items():
        module = modules.get(name)
        weight = getattr(module, "weight", None)
        if module is None or not isinstance(weight, torch.Tensor) or hasattr(module, attribute):
            raise ValueError(f"SparkStreamer native projection missing or already adapted: {name}")
        factors.sort(key=lambda item: {"to_q": 0, "to_k": 1, "to_v": 2, "plain": 0}[item[0]])
        if name.endswith("qkv_proj") and [item[0] for item in factors] != ["to_q", "to_k", "to_v"]:
            raise ValueError(f"incomplete SparkStreamer native QKV target: {name}")
        local, reduce_partial = _shard_factors(name, module, [(A, B) for _, A, B, _ in factors])
        input_dims = {A.shape[1] for A, _ in local}
        expected_shape = (sum(B.shape[0] for _, B in local), local[0][0].shape[1])
        if weight.dtype != torch.bfloat16 or tuple(weight.shape) != expected_shape or len(input_dims) != 1:
            raise ValueError(
                f"SparkStreamer live adapter requires BF16 native projections matching the LoRA shapes: {name} "
                f"weight {tuple(weight.shape)} {weight.dtype}, LoRA {expected_shape}"
            )
        installations.append((module, local, weight.device, reduce_partial, tuple(item[3] for item in factors)))
    return installations


def _block_tensor_ids(block_groups: list[list[nn.Module]]) -> set[int]:
    return {
        id(tensor) for blocks in block_groups for block in blocks for tensor in (*block.parameters(), *block.buffers())
    }


def install_encoder_layerwise(
    encoder: nn.Module,
    device: torch.device,
    *,
    pin_memory: bool = False,
) -> dict[str, Any]:
    text_model = getattr(encoder, "text_model", None)
    layers = list(getattr(text_model, "layers", []) or [])
    if len(layers) < 2:
        raise ValueError("encoder layerwise streaming requires a multi-layer language model")
    if any(p.device.type != "cpu" for p in layers[0].parameters()):
        raise ValueError("encoder layers must start on the host before streaming is installed")

    from vllm_omni.diffusion.offloader.component_utils import (
        move_non_block_state_to_device,
        set_encoder_layerwise_state,
    )
    from vllm_omni.diffusion.offloader.layerwise_backend import _install_layerwise_hook_group

    stream = torch.cuda.Stream(device=device)
    hooks = _install_layerwise_hook_group(layers, device, stream, pin_memory)
    move_non_block_state_to_device(encoder, [layers], device)
    set_encoder_layerwise_state(encoder, hooks, [layers])
    encoder.device_target = device
    encoder._sparkar_layerwise_hooks = hooks
    encoder._sparkar_layerwise_groups = [layers]

    resident = sum(p.numel() * p.element_size() for p in encoder.parameters() if p.device.type == "cuda")
    streamed = sum(p.numel() * p.element_size() for block in layers for p in block.parameters())
    return {
        "layers": len(layers),
        "resident_gib": resident / 2**30,
        "streamed_gib": streamed / 2**30,
        "pin_memory": pin_memory,
    }


def release_encoder_layerwise(encoder: nn.Module) -> None:
    hooks = getattr(encoder, "_sparkar_layerwise_hooks", None)
    if not hooks:
        return
    groups = getattr(encoder, "_sparkar_layerwise_groups", None) or []
    for hook in hooks:
        try:
            hook.offload_layer()
        except Exception:
            pass
    block_ids = _block_tensor_ids(groups)
    for tensor in (*encoder.parameters(), *encoder.buffers()):
        if id(tensor) in block_ids:
            continue
        if tensor.device.type == "cuda":
            tensor.data = tensor.data.to("cpu", copy=True)
    current_omni_platform.empty_cache()


configure = configure_single_card


_BASE = "SolarWM-h3-33B-base"


@dataclass
class _SparkARSession:
    inputs: SparkARRequest
    prompt: torch.Tensor
    anchor: torch.Tensor
    audio: torch.Tensor
    audio_t: torch.Tensor
    layout: SparkARPackedLayout
    generator: torch.Generator
    initial_noise: torch.Tensor
    decode: SparkARDecodeState
    cache: SparkARServingKVCache | None
    next_chunk: int = 0
    warmed: bool = False
    fast: Any = None
    av_plan: Any = None
    audio_noise: torch.Tensor | None = None
    audio_out: list = field(default_factory=list)
    av_layouts: dict = field(default_factory=dict)


class SparkStreamerH3Pipeline(nn.Module, SupportImageInput, SupportsComponentDiscovery):
    supports_step_execution: ClassVar[bool] = True
    supports_chunk_step_grouping: ClassVar[bool] = True
    dummy_run_num_frames: ClassVar[int] = 0
    _dit_modules: ClassVar[list[str]] = ["transformer"]
    _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
    _vae_modules: ClassVar[list[str]] = ["video_vae"]

    _relay_steps: int = 0
    _stage_spec: StageSpec = STAGES["5"]
    _av: bool = False
    _vae_tile_parallel: bool = False
    _av_lag: int = 0
    _av_window_rule: str = "time_trim"

    _vae_two_phase: bool = False
    _vae_device: torch.device | None = None
    _ar_state: ARDiffusionKVState | None = None

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        super().__init__()
        del prefix
        global _QAT_TRITON_ENABLED
        raw_config = dict(od_config.model_config or {})
        reject_removed_switches(raw_config)
        self.od_config = od_config
        self._cfg = SparkStreamerConfig.from_model_config(raw_config)
        self._single_card = configure_single_card(raw_config)
        apply_runtime_config(self._cfg)
        _QAT_TRITON_ENABLED = self._cfg.qat_triton
        self._kv_offload = False
        self._ar_state = None
        self.device = get_local_device()
        self.parallel_config = od_config.parallel_config
        if self.parallel_config.data_parallel_size not in (None, 1):
            raise ValueError("SparkStreamer currently requires data_parallel_size=1")
        qc = od_config.quantization_config
        if qc is not None and getattr(qc, "get_name", lambda: None)() not in (
            "sparkstreamer_qat",
            "sparkstreamer_qat_noop",
            "qat_noop",
            "qat",
        ):
            raise ValueError(f"SparkStreamer supports only QAT quantization, got {type(qc).__name__}")
        if od_config.cache_backend not in (None, "none"):
            raise ValueError("SparkStreamer does not support approximate DiT caching")
        if not od_config.enforce_eager:
            raise ValueError("SparkStreamer currently requires enforce_eager=true")
        if int(self.parallel_config.text_encoder_tp_size) != 1:
            raise ValueError("SparkStreamer currently requires text_encoder_tp_size=1")
        if resolve_offload(od_config).strategy is not OffloadStrategy.NONE:
            raise ValueError("SparkStreamer does not support configured model/layer CPU offload")
        if od_config.max_num_seqs != 1:
            raise ValueError("SparkStreamer requires max_num_seqs=1")
        if od_config.step_execution and not od_config.streaming_output:
            raise ValueError("SparkStreamer step execution requires streaming_output=true")
        if od_config.dtype != torch.bfloat16:
            raise ValueError("SparkStreamer requires dtype=bfloat16")
        if not all(od_config.model_loaded.get(name, True) for name in ("text_encoder", "vae_encoder", "vae_decoder")):
            raise ValueError("SparkStreamer currently requires local text and VAE components")
        config = {**raw_config, **self._cfg.to_model_config_overrides()}
        od_config.model_config = config
        if self._cfg.rola_enabled:
            provider = self._cfg.rola_provider
            if provider != "triton":
                logger.info(
                    "[sparkstreamer] RoLA is ON but provider=%r: "
                    "dispatch_sparse_attention only reaches the block-sparse Triton kernel for "
                    "provider='triton', so this run does dense-shaped attention",
                    provider,
                )
            else:
                logger.info(
                    "[sparkstreamer] RoLA on: provider=triton, block-sparse Triton kernel, "
                    "topk=%s block=%s dense_chunks=%s",
                    self._cfg.rola_topk_ratio,
                    self._cfg.rola_block_size,
                    self._cfg.rola_dense_chunks,
                )
        self.height = int(config.get("ar_diffusion_height", 768))
        self.width = int(config.get("ar_diffusion_width", 1344))
        if min(self.height, self.width) <= 0 or self.height % 32 or self.width % 32:
            raise ValueError("SparkStreamer output dimensions must be positive multiples of 32")
        self.max_text_tokens = int(config.get("sparkstreamer_max_text_tokens", 4096))
        self.session_capacity = int(config.get("ar_diffusion_session_capacity", 1))
        if self.max_text_tokens <= 0 or self.session_capacity <= 0:
            raise ValueError("SparkStreamer text/session limits must be positive")
        model_root = Path(od_config.model)
        if not model_root.is_dir():
            model_root = Path(
                download_weights_from_hf_specific(
                    model_name_or_path=str(od_config.model),
                    cache_dir=None,
                    require_all=True,
                    revision=od_config.revision,
                    allow_patterns=[
                        f"{_BASE}/**",
                        "transformer/*",
                        "text_encoder/*",
                        "tokenizer/*",
                        "processor/*",
                        "vae/*",
                        "audio_vae/*",
                    ],
                )
            )
        base = model_root / _BASE if (model_root / _BASE).is_dir() else model_root
        self._base_dir = base
        merged_transformer = self._cfg.merged_transformer
        self._quant = None
        self.quant_summary: dict[str, Any] = {"mode": "off"}
        if merged_transformer:
            self._adapter = None
        else:
            checkpoint = self._cfg.checkpoint_path
            if not checkpoint:
                raise ValueError(
                    "SparkStreamer serving needs weights: set model_config.sparkstreamer_checkpoint_path "
                    "to a stage 5, 6 or 7 checkpoint_model_<step> directory, or "
                    "model_config.sparkstreamer_merged_transformer to a packed merged export"
                )
            weights = self._cfg.checkpoint_weights
            self._adapter = load_sparkar_adapter(checkpoint, weights=weights)
            self._av = self._adapter.audio_layout == "chunk_causal"
            self._av_lag = self._adapter.audio_lag_latents
            self._av_window_rule = self._adapter.audio_window_rule
            if self._adapter.rola_contract is not None:
                config = trained_rola_model_config(config, self._adapter)
                od_config.model_config = config
            self._adapter_has_writer = self._adapter.writer_tensors is not None
            if self._adapter.writer_rola is not None:
                config = {**config, "sparkstreamer_sgf_plus_split_rola": True}
                od_config.model_config = config
            self._relay_steps = self._adapter.relay_steps
            quant_choice = config.get("sparkstreamer_quant", self._cfg.quant)
            self._quant = resolve_quant(quant_choice, self._adapter.qat)
            if self._quant is not None and od_config.quantization_config is not None:
                raise ValueError(
                    "sparkstreamer_quant (fake quantization) and quantization=sparkstreamer_qat "
                    "(packed kernels) exclude each other"
                )
            self.quant_summary = {
                "mode": quant_choice if isinstance(quant_choice, str) else "mapping",
                "qat_trained": self._adapter.qat,
                "config": None if self._quant is None else self._quant.as_dict(),
            }
        if self._cfg.audio_layout == "chunk_causal":
            self._av = True
            self._av_lag = self._cfg.audio_lag
            self._av_window_rule = self._cfg.audio_window
        self._stage_spec: StageSpec = resolve(
            stage=self._cfg.stage,
            steps=self._cfg.stage_steps,
            adapter=self._adapter,
        )
        if self._stage_spec.stage in ("2", "3", "4") and not self._av:
            raise ValueError(
                f"course stage {self._stage_spec.stage} is a chunk-causal AV stage; the checkpoint declares "
                f"audio_layout={getattr(self._adapter, 'audio_layout', 'prefix')!r}"
            )
        logger.info("[sparkstreamer] %s", self._stage_spec.describe())
        if self._stage_spec.stage == "1r":
            logger.info(
                "[sparkstreamer] this checkpoint has the Stage1-R contract; if it is a course stage 2/3 "
                "checkpoint, set model_config.sparkstreamer_stage='2' or '3' "
                "(it will then sample with the 29-step Euler path)"
            )
        od_config.tf_model_config = TransformerConfig.from_dict(
            json.loads((base / "transformer" / "config.json").read_text())
        )
        adaln_offload = bool(self._cfg.adaln_offload)
        if adaln_offload and not merged_transformer:
            raise ValueError(
                "SparkStreamer AdaLN weight offload requires pre-merged transformer weights "
                "(model_config.sparkstreamer_merged_transformer)"
            )
        od_config.cache_config.minimax_h3_adaln_offload = adaln_offload
        self._adaln_offload = adaln_offload
        self.transformer = SparkARTransformer(od_config, od_config.quantization_config, diffusers_weights=True)
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=str(Path(merged_transformer)) if merged_transformer else str(base),
                subfolder="transformer",
                revision=od_config.revision,
                prefix="transformer.",
                fall_back_to_pt=False,
            )
        ]
        self._offload_blocks = self._cfg.offload_blocks
        _, self._rank, _ = _dit_rank_world()
        self._encoder_layerwise = self._cfg.encoder_layerwise
        encoder_device_raw = self._cfg.text_encoder_device
        encoder_device = torch.device(encoder_device_raw) if encoder_device_raw else self.device
        self._encoder_device = encoder_device
        with torch.device(encoder_device):
            self.text_encoder = MiniMaxH3Qwen3VLEncoder(
                str(base / "text_encoder"),
                device=encoder_device,
                load_model=self._rank == 0,
                encoder_group=_SingleRankEncoderGroup(self._rank),
            )
        resident_override = config.get("sparkstreamer_text_encoder_resident")
        if resident_override is None:
            resident_override = self._cfg.encoder_resident
        if resident_override is None:
            self._encoder_resident = encoder_device != self.device
        else:
            self._encoder_resident = str(resident_override).lower() not in ("0", "false", "no", "")
        self.video_vae = None
        self.decoder = None
        self._vae_two_phase = resolve_vae_two_phase(
            config,
            step_execution=bool(od_config.step_execution or self._ar_state is not None),
            vae_layerwise=self._cfg.vae_layerwise,
        )
        self._vae_device: torch.device | None = None
        self._decode_async = False
        self.tokenizer = self.processor = None
        self.register_buffer("silence", torch.empty(0, dtype=torch.bfloat16), persistent=False)
        error = None
        silence = None
        if self._rank == 0:
            try:
                from diffusers import AutoencoderKLMiniMaxH3
                from transformers import Qwen2TokenizerFast, Qwen3VLProcessor

                self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(base / "tokenizer"))
                self.processor = Qwen3VLProcessor.from_pretrained(str(base / "processor"))
                _vae_dtype_name = self._cfg.video_vae_dtype
                _vae_dtype = getattr(torch, _vae_dtype_name, None)
                if _vae_dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    raise ValueError(f"unsupported sparkstreamer_video_vae_dtype={_vae_dtype_name}")
                vae = AutoencoderKLMiniMaxH3.from_pretrained(str(base / "vae"), torch_dtype=_vae_dtype)
                vae = vae.to(_vae_dtype)
                vae.set_attention_backend("native")
                vae_device_raw = self._cfg.video_vae_device
                vae_device = torch.device(vae_device_raw) if vae_device_raw else self.device
                self._vae_device = vae_device
                if self._vae_two_phase:
                    vae = vae.to("cpu").eval()
                    self.video_vae = SparkARVideoVAE(vae)
                    self.video_vae._device_override = vae_device
                    logger.info(
                        "[sparkstreamer] VAE two-phase offload: resident on CPU during DiT, "
                        "staged to %s for Phase 2 decode (dtype=%s)",
                        vae_device,
                        _vae_dtype_name,
                    )
                elif self._cfg.vae_layerwise:
                    from .vae import install_vae_layerwise

                    self.video_vae = SparkARVideoVAE(vae.eval())
                    _vae_lw = install_vae_layerwise(self.video_vae.model, vae_device)
                    self.video_vae._device_override = vae_device
                    logger.info(
                        "[sparkstreamer] VAE layerwise: %d blocks streamed, resident %.2f GiB (streamed %.2f)",
                        _vae_lw["blocks"],
                        _vae_lw["resident_gib"],
                        _vae_lw["streamed_gib"],
                    )
                else:
                    self.video_vae = SparkARVideoVAE(vae.to(vae_device).eval())
                self.decoder = SparkARStreamingDecoder(self.video_vae, device=vae_device)
                self._decode_async = not self._vae_two_phase and self._cfg.decode_async and vae_device.type == "cuda"
                silence = self._load_silence(base, config.get("sparkstreamer_silence_path"))
                self.weights_sources.append(
                    DiffusersPipelineLoader.ComponentSource(
                        model_or_path=str(base),
                        subfolder="text_encoder",
                        revision=od_config.revision,
                        prefix="text_encoder.",
                        fall_back_to_pt=False,
                    )
                )
            except Exception as exc:
                error = exc
        elif self._cfg.vae_tiles:
            try:
                from diffusers import AutoencoderKLMiniMaxH3

                _vae_dtype_name = self._cfg.video_vae_dtype
                _vae_dtype = getattr(torch, _vae_dtype_name, None)
                if _vae_dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    raise ValueError(f"unsupported sparkstreamer_video_vae_dtype={_vae_dtype_name}")
                vae = AutoencoderKLMiniMaxH3.from_pretrained(str(base / "vae"), torch_dtype=_vae_dtype)
                vae = vae.to(_vae_dtype)
                vae.set_attention_backend("native")
                vae_device_raw = self._cfg.video_vae_device
                vae_device = torch.device(vae_device_raw) if vae_device_raw else self.device
                self._vae_device = vae_device
                if self._vae_two_phase:
                    vae = vae.to("cpu").eval()
                else:
                    vae = vae.to(vae_device).eval()
                if _vae_dtype is torch.float32 and self._cfg.vae_narrow_half:
                    from .vae import narrow_vae_weights

                    narrow_vae_weights(vae)
                self.video_vae = SparkARVideoVAE(vae)
                if self._vae_two_phase:
                    self.video_vae._device_override = vae_device
                self.decoder = SparkARStreamingDecoder(self.video_vae, device=vae_device)
            except Exception as exc:
                error = exc
        _broadcast_rank0_exception(error)
        if self._cfg.vae_tiling and self.video_vae is not None:
            self.video_vae.model.use_tiling = True
        self._vae_tile_parallel = False
        self._vae_tiles_pipeline = not self._vae_two_phase and self._cfg.vae_tiles_pipeline
        if self._cfg.vae_tiles:
            from .vae import decode_group, install_tile_parallel

            if self.video_vae is None or self.decoder is None:
                raise ValueError("sparkstreamer_vae_tiles requires the VAE on every DiT rank")
            group, tile_rank, tile_world = _dit_rank_world()
            fanin = None
            if self._vae_tiles_pipeline and tile_world > 1:
                fanin = decode_group(list(range(tile_world)))
                if fanin is None:
                    logger.info(
                        "[sparkstreamer] could not create a separate decode communicator; "
                        "the fan-in stays on the DiT communicator"
                    )
                    self._vae_tiles_pipeline = False
            info = install_tile_parallel(
                self.video_vae.model, group=group, rank=tile_rank, world=tile_world, fanin_group=fanin
            )
            if info is None:
                raise ValueError(
                    "sparkstreamer_vae_tiles=True was requested but tile-parallel decode was not installed "
                    f"(world={tile_world}, use_tiling={getattr(self.video_vae.model, 'use_tiling', None)!r}). "
                    "Set sparkstreamer_vae_tiling=True as well: install_tile_parallel only splits clip decode "
                    "when the VAE is tiling, and without it every rank decodes the whole clip "
                    "without overlap."
                )
            self._vae_tile_parallel = True
            if not self._vae_tiles_pipeline:
                if self._decode_async and not self._cfg.vae_tiles_async:
                    self._decode_async = False
                    logger.info("[sparkstreamer] tile decode stays synchronous (sparkstreamer_vae_tiles_async=False)")
            else:
                self._decode_async = True
                logger.info(
                    "[sparkstreamer] tile decode on its own communicator: chunk i decodes while chunk i+1 generates"
                )
            self.decoder._native_decode = self.video_vae.model._decode_clip
            logger.info("[sparkstreamer] VAE tiles split over %d ranks (rank %d)", info["world"], info["rank"])
        self.silence = _broadcast_tensor(silence, dtype=torch.bfloat16, device=self.device)
        self._sessions: dict[str, _SparkARSession] = {}
        self._decode_executor = None
        self._decode_stream: Any = None
        self._decode_pending_limit = self._cfg.vae_tiles_pending
        if self._decode_pending_limit < 1:
            raise ValueError("sparkstreamer_vae_tiles_pending must be >= 1")

    def _load_silence(self, base: Path, artifact: str | None) -> torch.Tensor:
        if artifact:
            from safetensors.torch import load_file

            tensor = load_file(str(artifact), device="cpu").get("silence_158f")
        else:
            from diffusers import AutoencoderKLMiniMaxH3Audio

            audio_vae = (
                AutoencoderKLMiniMaxH3Audio.from_pretrained(
                    str(base / "audio_vae"),
                    torch_dtype=torch.float32,
                )
                .eval()
                .to(self.device)
            )
            audio_vae.set_attention_backend("native")
            with torch.inference_mode():
                waveform = torch.zeros((2, 1, 263 * 800), device=self.device, dtype=torch.float32)
                tensor = audio_vae.encode(waveform, return_dict=False)[0].mode().float().cpu()
            mean = torch.tensor(audio_vae.config.latents_mean, dtype=torch.float32, device="cpu").view(1, 32, 1)
            std = torch.tensor(audio_vae.config.latents_std, dtype=torch.float32, device="cpu").view(1, 32, 1)
            tensor = ((tensor - mean) / std).to(torch.bfloat16)
            del audio_vae
        if (
            tensor is None
            or tensor.shape != (2, 32, 263)
            or tensor.dtype != torch.bfloat16
            or not bool(torch.isfinite(tensor).all())
        ):
            raise ValueError("SparkStreamer silence must be finite BF16 silence_158f [2,32,263]")
        return tensor.contiguous()

    def _report_memory(self) -> None:

        def mib(t: torch.Tensor) -> float:
            return t.numel() * t.element_size() / 2**20

        def group(module) -> float:
            if module is None:
                return 0.0
            seen, total = set(), 0.0
            for p in module.parameters():
                if p.device.type == "cuda" and id(p) not in seen:
                    seen.add(id(p))
                    total += mib(p)
            for b in module.buffers():
                if b.device.type == "cuda":
                    total += mib(b)
            return total

        tr = self.transformer
        blocks = list(getattr(tr, "blocks", []) or [])
        adaln = sum(group(getattr(b, "adaln_proj", None)) for b in blocks)
        rows = [
            ("transformer blocks (incl. adaln)", group(tr) - adaln),
            ("  of which adaln on device", adaln),
            ("token_refiner", group(getattr(tr, "token_refiner", None))),
            ("final_layer", group(getattr(tr, "final_layer", None))),
            ("video_vae", group(getattr(self, "video_vae", None))),
            ("text_encoder (resident part)", group(getattr(self, "text_encoder", None))),
        ]
        total = sum(v for _, v in rows)
        free, _ = current_omni_platform.get_device_memory()
        logger.info("[mem] live=%.1f MiB  free=%.1f GiB", total, free / 2**30)
        for name, value in rows:
            logger.info(f"[mem]   {name:36s} {value:8.1f} MiB")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        seen: set[str] = set()
        for prefix, stream in groupby(weights, key=lambda item: item[0].partition(".")[0]):
            if prefix not in ("transformer", "text_encoder") or prefix in seen:
                raise ValueError(f"unexpected or noncontiguous SparkStreamer source {prefix!r}")
            seen.add(prefix)
            component = getattr(self, prefix)
            expected = set(dict(component.named_parameters()))
            if prefix == "transformer" and hasattr(component, "optional_rola_parameter_names"):
                expected -= component.optional_rola_parameter_names()
            names = component.load_weights((name[len(prefix) + 1 :], value) for name, value in stream)
            if missing := expected - names:
                raise ValueError(f"SparkStreamer {prefix} parameters were not loaded: {sorted(missing)[:8]}")
            loaded.update(f"{prefix}.{name}" for name in names)
        required = {"transformer", "text_encoder"} if self._rank == 0 else {"transformer"}
        if seen != required:
            raise ValueError(f"SparkStreamer weight sources differ: expected {required}, got {seen}")
        if hasattr(self.transformer, "load_rola_weights"):
            adapter = self._adapter
            if adapter is not None and adapter.rola is not None:
                names = self.transformer.load_rola_weights(
                    {**adapter.rola, **(adapter.writer_rola or {})}, adapter.rola_contract
                )
            else:
                names = self.transformer.load_rola_weights()
            loaded.update(f"transformer.{name}" for name in names)
        if hasattr(self.transformer, "optional_rola_parameter_names"):
            loaded.update(f"transformer.{name}" for name in self.transformer.optional_rola_parameter_names())
        self.transformer.post_load_weights()
        cfg = getattr(self, "_cfg", None) or SparkStreamerConfig()
        if getattr(self, "_encoder_layerwise", False) and self._rank == 0:
            _enc_target = getattr(self, "_encoder_device", None) or self.device
            if getattr(_enc_target, "type", "cpu") != "cuda":
                _enc_target = self.device
            info = install_encoder_layerwise(
                self.text_encoder,
                _enc_target,
                pin_memory=cfg.encoder_layerwise_pin,
            )
            logger.info(
                "[sparkstreamer] encoder layerwise: layers=%d resident=%.2f GiB streamed=%.2f GiB pin=%s",
                info["layers"],
                info["resident_gib"],
                info["streamed_gib"],
                info["pin_memory"],
            )
            self._encoder_resident = True
            original_encode = self.text_encoder.encode_ids

            def _encode_then_release(*args: Any, **kwargs: Any) -> Any:
                try:
                    return original_encode(*args, **kwargs)
                finally:
                    release_encoder_layerwise(self.text_encoder)

            self.text_encoder.encode_ids = _encode_then_release
        if cfg.anchor_on_gpu and self._rank == 0:
            original_anchor = self.video_vae.encode_image

            def _anchor_on_gpu(image: Any, *, height: int, width: int) -> Any:
                model = self.video_vae.model
                moved = next(model.parameters()).device.type != "cuda"
                if moved:
                    model.to(self.device)
                try:
                    return original_anchor(image, height=height, width=width)
                finally:
                    if moved:
                        model.to("cpu")
                        current_omni_platform.empty_cache()

            self.video_vae.encode_image = _anchor_on_gpu
        _pack = cfg.qat_pack == "kernels"
        if _pack and (self._adapter is None or self._quant is None):
            raise ValueError(
                "sparkstreamer_qat_pack='kernels' packs the QAT adapter path; it needs a QAT-trained adapter "
                "checkpoint (sparkstreamer_quant='auto'/'on'), not a merged transformer"
            )
        if self._adapter is not None:
            installed = install_static_adapter(self.transformer, self._adapter, quant=self._quant, pack=_pack)
            self.quant_summary["projections"] = installed
            if self._quant is not None:
                logger.info("[sparkstreamer] fake quantization %s: %s", self.quant_summary["config"], installed)
        self._adapter = None
        self._sgf_plus = False
        _writer_root = cfg.sgf_plus_writer
        if _writer_root and getattr(self, "_adapter_has_writer", False):
            raise ValueError(
                "sparkstreamer_sgf_plus_writer adds a writer correction to a checkpoint that carries its writer"
            )
        if _writer_root and self._quant is not None:
            raise ValueError(
                "sparkstreamer_quant with sparkstreamer_sgf_plus_writer is not supported; quantize an "
                "AV-curriculum SGF+ checkpoint (it carries its writer)"
            )
        if _writer_root:
            tensors, manifest = load_writer_correction(_writer_root)
            patched = install_writer_correction(
                self.transformer, tensors, manifest, host_blocks=getattr(self, "_offload_blocks", 0)
            )
            self._sgf_plus = True
            logger.info(
                "[sparkstreamer] SGF+ writer correction on %d projections (rank %s, alpha %s)",
                patched,
                manifest["rank"],
                manifest.get("alpha", manifest["rank"]),
            )
        if getattr(self, "_offload_blocks", 0):
            staged = self.transformer.install_block_offload(self._offload_blocks)
            logger.info("[sparkstreamer] staged %d transformer blocks on the host", staged)
        from .attention import install_prefix_mlp_cache

        _prefix_info = install_prefix_mlp_cache(self.transformer)
        if _prefix_info["enabled"]:
            logger.info(
                "[sparkstreamer] prefix MLP cache on %d blocks (text+anchor rows are request-invariant)",
                _prefix_info["blocks"],
            )
        current_omni_platform.empty_cache()
        if cfg.mem_report:
            self._report_memory()
        resident_adaln = getattr(self, "_quant", None) is None and self.od_config.quantization_config is None
        if cfg.adaln_precompute and (getattr(self, "_adaln_offload", False) or resident_adaln):
            from .transformer import install_adaln_precompute

            try:
                info = install_adaln_precompute(self.transformer)
            except ValueError as exc:
                logger.info("[sparkstreamer] adaln cache not installed: %s", exc)
            else:
                skipped = f" (skipped {info['skipped']})" if info["skipped"] else ""
                logger.info("[sparkstreamer] adaln precompute patched %d projections%s", info["patched"], skipped)
        if self._rank == 0 and not self._encoder_resident:
            self.text_encoder.offload_to_cpu()
        if self.video_vae is not None:
            loaded.update(f"video_vae.{name}" for name, _ in self.video_vae.named_parameters())
        return loaded

    def ar_diffusion_kv_cache_spec(self) -> ARDiffusionKVCacheSpec:
        heads = self.transformer.arch.num_attention_heads // (
            int(self.parallel_config.tensor_parallel_size or 1) * int(self.parallel_config.ulysses_degree or 1)
        )
        history_chunks = (getattr(self, "_cfg", None) or SparkStreamerConfig()).history_chunks
        area = (self.height // 32) * (self.width // 32)
        owned = 2 * (self.max_text_tokens * 5120 + area * 96 + 526 * 32)
        owned += 4 * 24 * 5 * (self.height // 16) * (self.width // 16)
        owned += 4 * (6 * 24 * (self.height // 16) * (self.width // 16) + 5 * 3 * self.height * self.width)
        owned += 8 * 1024**2
        owned += self.transformer.adaln_cache.max_bytes if self.transformer.adaln_cache is not None else 0
        return ARDiffusionKVCacheSpec(
            num_layers=self.transformer.arch.num_layers,
            num_kv_heads=heads,
            head_size=128,
            tokens_per_frame=area,
            frames_per_block=5,
            window_frames=5 * history_chunks,
            kv_branches=(ARDiffusionKVBranchSpec("main", 0),),
            session_capacity=self.session_capacity,
            model_owned_state_bytes_per_session=owned,
        )

    @contextmanager
    def bind_ar_diffusion_state(self, session_id: str, state: ARDiffusionKVState) -> Iterator[None]:
        if self._ar_state is not None or state.session_id != session_id:
            raise ValueError("SparkStreamer AR state is already bound or has a different session_id")
        self._ar_state = state
        try:
            yield
        finally:
            self._ar_state = None

    def close_ar_diffusion_session(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session is not None:
            session.decode.close()
            if session.cache is not None:
                session.cache.clear()
            if session.fast is not None:
                session.fast.prefix_kv.clear()
                session.fast.windows.clear()
                session.fast.av_windows.clear()
                session.fast.plans.clear()

    def reset_ar_diffusion_session(self, session_id: str) -> None:
        self.close_ar_diffusion_session(session_id)

    def _kv_cache_plan(self) -> tuple[bool, int]:
        cfg = getattr(self, "_cfg", None) or SparkStreamerConfig()
        choice = cfg.kv_offload
        gpu_chunks = 1 if cfg.kv_gpu_chunks is None else int(cfg.kv_gpu_chunks)
        if choice in ("0", "", "false", "no"):
            return False, 0
        if choice not in ("1", "true", "yes", "auto"):
            raise ValueError(f"sparkstreamer_kv_offload must be 0, 1 or auto, got {choice!r}")
        if int(self.parallel_config.tensor_parallel_size or 1) * int(self.parallel_config.ulysses_degree or 1) != 1:
            if not (getattr(self, "_av", False) and choice != "auto"):
                if choice == "auto":
                    return False, 0
                raise ValueError("sparkstreamer_kv_offload is a one-card plan; it needs TP x SP = 1 or the AV path")
        if choice != "auto":
            return True, gpu_chunks
        if not torch.cuda.is_available():
            return False, 0
        rows = 5 * (self.height // 32) * (self.width // 32)
        layers = self.transformer.arch.num_layers
        one = kv_window_bytes(layers, rows, chunks=1)
        window = kv_window_bytes(layers, rows, chunks=_cache_mod.HISTORY_CHUNKS + 1)
        free, _ = current_omni_platform.get_device_memory(self.device)
        if window + one + int(3.5 * 2**30) <= max(0, free - 2**30):
            return False, 0
        fixed = int(6.0 * 2**30) + one + int(3.0 * 2**30)
        while gpu_chunks > 0 and fixed + gpu_chunks * one > max(0, free - 2**30):
            gpu_chunks -= 1
        return True, gpu_chunks

    def _sync_packed_parameters(self) -> None:
        device = self.device
        staged = getattr(self.transformer, "_staged_module_names", ())
        for name, module in self.transformer.named_modules():
            if getattr(module, "weight_codes", None) is None:
                continue
            if staged and any(name == prefix or name.startswith(prefix + ".") for prefix in staged):
                continue
            if all(t.device == device for t in (*module.parameters(), *module.buffers()) if t.numel()):
                continue
            module.to(device)
            if hasattr(module, "_qat_weight_cache"):
                del module._qat_weight_cache
            module._qat_backend = None

    def _new_session(self, session_id: str, inputs: SparkARRequest) -> _SparkARSession:
        prompt = anchor = tags = None
        error = None
        condition = inputs.condition
        if condition is not None:
            prompt = condition.prompt_embeds.to(self.device)
            tags = condition.text_token_tags.to(self.device)
        elif self._rank == 0:
            try:
                processed = self.processor.image_processor(images=[inputs.image], return_tensors="pt")
                grid = processed["image_grid_thw"]
                count = int(grid[0].prod()) // int(self.processor.image_processor.merge_size) ** 2
                ids, tags = minimax_h3_multi_image_presentation(
                    self.tokenizer,
                    prompt=inputs.prompt,
                    image_token_counts=[count],
                )
                if len(ids) > self.max_text_tokens:
                    raise ValueError(f"SparkStreamer joint image/text prefix exceeds {self.max_text_tokens} tokens")
                if not self._encoder_resident:
                    self.text_encoder.load_to_device()
                try:
                    prompt = self.text_encoder.encode_ids(
                        ids,
                        pixel_values=processed["pixel_values"],
                        image_grid_thw=grid,
                    )
                finally:
                    if not self._encoder_resident:
                        self.text_encoder.offload_to_cpu()
                anchor = self._encode_anchor(inputs.image)
            except Exception as exc:
                error = exc
        if condition is None:
            _broadcast_rank0_exception(error)
            prompt = _broadcast_tensor(prompt, dtype=torch.bfloat16, device=self.device)
            anchor = _broadcast_tensor(anchor, dtype=torch.bfloat16, device=self.device).reshape(1, -1, 96)
            tags = _broadcast_tensor(tags, dtype=torch.long, device=self.device)
        layout = build_layout(tags, latent_height=self.height // 16, latent_width=self.width // 16, device=self.device)
        generator = torch.Generator(device=self.device).manual_seed(inputs.seed)
        if condition is not None:
            anchor = condition.anchor_latents.to(self.device, torch.float32)
        else:
            anchor = unpatchify_video(anchor, 1, self.height // 16, self.width // 16).float()
        anchor_noise = torch.randn(anchor.shape, device=self.device, dtype=torch.float32, generator=generator)
        anchor = patchify_video(scale_noise(anchor, anchor_noise, 0.999))
        av_plan = audio_noise_av = None
        if self._av:
            if self._ar_state is not None:
                raise NotImplementedError(
                    "chunk-causal AV checkpoints run through the full rollout, not step execution"
                )
            av_plan = SparkARAVPlan.build(
                inputs.camera.geometry.rollout_latents // 5,
                lag_latents=self._av_lag,
                window_rule=self._av_window_rule,
            )
            audio_noise_av = torch.randn(
                (1, 2, 32, av_plan.num_latents), device=self.device, dtype=torch.float32, generator=generator
            )
            audio_t = torch.zeros((), device=self.device)
            audio = torch.zeros((1, 0, 32), device=self.device)
        else:
            audio_t = sample_audio_timestep(device=self.device, generator=generator)
            silence = self.silence.permute(0, 2, 1).reshape(1, 526, 32).float()
            audio_noise = torch.randn(silence.shape, device=self.device, dtype=torch.float32, generator=generator)
            audio = scale_noise(silence, audio_noise, audio_t)
        initial_noise = torch.randn(
            (1, 24, inputs.camera.geometry.rollout_latents, self.height // 16, self.width // 16),
            device=self.device,
            dtype=torch.float32,
            generator=generator,
        ).cpu()
        self._sync_packed_parameters()
        kv_offload, kv_gpu_chunks = (False, 0) if self._ar_state is not None else self._kv_cache_plan()
        if kv_offload and (getattr(self, "_cfg", None) or SparkStreamerConfig()).visible_buffer:
            raise ValueError(
                "sparkstreamer_visible_buffer keeps every layer's window resident and defeats sparkstreamer_kv_offload"
            )
        self._kv_offload = kv_offload
        if kv_offload:
            rows = 5 * (self.height // 32) * (self.width // 32)
            logger.info(
                "[sparkstreamer] raw KV on the host: %d chunks x %d rows x %d layers (~%.1f GiB), gpu_chunks=%d",
                _cache_mod.HISTORY_CHUNKS,
                rows,
                self.transformer.arch.num_layers,
                kv_window_bytes(self.transformer.arch.num_layers, rows) / 2**30,
                kv_gpu_chunks,
            )
        return _SparkARSession(
            inputs,
            prompt,
            anchor,
            audio,
            audio_t,
            layout,
            generator,
            initial_noise,
            SparkARDecodeState(session_id, max_frames=inputs.num_frames),
            None
            if self._ar_state is not None
            else SparkARServingKVCache(self.transformer.arch.num_layers, offload=kv_offload, gpu_chunks=kv_gpu_chunks),
            av_plan=av_plan,
            audio_noise=audio_noise_av,
        )

    def _session(self, session_id: str, inputs: SparkARRequest) -> _SparkARSession:
        session = self._sessions.get(session_id)
        if session is None:
            session = self._new_session(session_id, inputs)
            self._sessions[session_id] = session
        else:
            previous = session.inputs
            if (inputs.prompt, inputs.image_digest, inputs.num_frames, inputs.seed, inputs.output_type, inputs.fps) != (
                previous.prompt,
                previous.image_digest,
                previous.num_frames,
                previous.seed,
                previous.output_type,
                previous.fps,
            ):
                raise ValueError("SparkStreamer session prompt, anchor, horizon, seed and output settings are fixed")
            if inputs.history_mode != previous.history_mode or (
                inputs.history.digest if inputs.history is not None else None
            ) != (previous.history.digest if previous.history is not None else None):
                raise ValueError("SparkStreamer session history mode and real latents are fixed")
            committed = 1 + session.next_chunk * 5
            if not torch.equal(inputs.camera.viewmats[:, :committed], previous.camera.viewmats[:, :committed]):
                raise ValueError("SparkStreamer camera controls cannot change already committed poses")
            if not torch.equal(inputs.camera.intrinsics[:, :committed], previous.camera.intrinsics[:, :committed]):
                raise ValueError("SparkStreamer camera controls cannot change already committed intrinsics")
            session.inputs = inputs
        return session

    def _decode_pool(self):
        if self._decode_executor is None:
            from concurrent.futures import ThreadPoolExecutor

            self._decode_stream = torch.cuda.Stream(device=self.device)
            self._decode_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sparkstreamer-decode")
        return self._decode_executor

    def _on_decode_stream(self, fn, *args, **kwargs):
        stream = getattr(self, "_decode_stream", None)
        if stream is None:
            return fn(*args, **kwargs)
        current_omni_platform.set_device(self.device)
        with torch.cuda.stream(stream):
            return fn(*args, **kwargs)

    def _cache(self, session: _SparkARSession) -> SparkARServingKVCache | RawKVWindow:
        if self._ar_state is not None:
            history_chunks = (getattr(self, "_cfg", None) or SparkStreamerConfig()).history_chunks
            return RawKVWindow(self._ar_state, "main", frames_per_chunk=5, history_chunks=history_chunks)
        if session.cache is None:
            raise RuntimeError("SparkStreamer runner session must be bound for every invocation")
        return session.cache

    def _predict(
        self,
        session: _SparkARSession,
        latent: torch.Tensor,
        time: torch.Tensor,
        *,
        cache: SparkARServingKVCache | RawKVWindow,
        commit: bool = False,
        writes: bool | None = None,
    ) -> torch.Tensor:
        context = SparkARAttentionContext(
            session.layout,
            session.inputs.camera.viewmats,
            session.inputs.camera.intrinsics,
            session.next_chunk,
            cache,
            commit_cache=commit,
        )
        with writing(
            (commit if writes is None else writes)
            and (getattr(self, "_sgf_plus", False) or getattr(self, "_adapter_has_writer", False))
        ):
            return self.transformer.predict_video(
                session.prompt,
                session.anchor,
                latent,
                session.audio,
                session.layout,
                time,
                session.audio_t,
                context,
            )

    def _noise(self, session: _SparkARSession) -> torch.Tensor:
        return torch.randn(
            (1, 24, 5, self.height // 16, self.width // 16),
            device=self.device,
            dtype=torch.float32,
            generator=session.generator,
        )

    def _commit(self, session: _SparkARSession, latent: torch.Tensor) -> None:
        if session.inputs.history_mode in ("gt", "gt_video") and session.inputs.history is not None:
            history = session.inputs.history.video
            start = session.next_chunk * 5
            if history is not None and history.shape[2] >= start + 5:
                latent = history[:, :, start : start + 5].to(device=latent.device, dtype=latent.dtype)
        cache = self._cache(session)
        try:
            self._predict(session, latent, latent.new_tensor(1.0), cache=cache, commit=True)
            cache.commit_chunk(session.next_chunk)
        except BaseException:
            cache.abort()
            raise

    def _av_layout(self, session: _SparkARSession, count: int) -> SparkARPackedLayout:
        layout = session.av_layouts.get(count)
        if layout is None:
            tags = session.layout.token_tags[: int(session.layout.text_indices.numel())]
            layout = session.av_layouts[count] = build_layout(
                tags,
                latent_height=self.height // 16,
                latent_width=self.width // 16,
                num_audio_latents=count,
                device=self.device,
            )
        return layout

    def _predict_av(self, session, video, audio, video_t, audio_t, *, cache, commit=False):
        count = int(audio.shape[-1])
        layout = self._av_layout(session, count)
        context = SparkARAttentionContext(
            layout,
            session.inputs.camera.viewmats,
            session.inputs.camera.intrinsics,
            session.next_chunk,
            cache,
            commit_cache=commit,
            av_plan=session.av_plan,
        )
        rows = audio.permute(0, 1, 3, 2).reshape(1, 2 * count, 32)
        with writing(commit and (getattr(self, "_sgf_plus", False) or getattr(self, "_adapter_has_writer", False))):
            fast = session.fast
            if fast is not None:
                if fastpath.condition_ready(fast):
                    return fastpath.predict_av_fast(
                        self.transformer, fast, layout, context, video, rows, video_t, audio_t
                    )
                with fastpath.capture_prefix(fast):
                    return self.transformer.predict_video(
                        session.prompt,
                        session.anchor,
                        video,
                        rows,
                        layout,
                        video_t,
                        audio_t,
                        context,
                        return_audio=True,
                    )
            return self.transformer.predict_video(
                session.prompt, session.anchor, video, rows, layout, video_t, audio_t, context, return_audio=True
            )

    def _generate_av(self, session: _SparkARSession) -> torch.Tensor:
        cache = self._cache(session)
        if not isinstance(cache, SparkARServingKVCache):
            raise NotImplementedError("chunk-causal AV needs the request-owned raw KV cache")
        chunk = session.next_chunk
        latents = session.av_plan.latents(chunk).to(self.device)
        video = self._initial_noise(session)
        audio = session.audio_noise.index_select(3, latents)

        def commit(video_x0: torch.Tensor, audio_x0: torch.Tensor, one: torch.Tensor) -> None:
            commit_video, commit_audio = video_x0, audio_x0
            history = session.inputs.history
            if history is not None:
                start = chunk * 5
                if history.video is not None and history.video.shape[2] >= start + 5:
                    commit_video = history.video[:, :, start : start + 5].to(video_x0.device, video_x0.dtype)
                if history.audio is not None and int(latents.max()) < history.audio.shape[-1]:
                    commit_audio = history.audio.index_select(3, latents.cpu()).to(audio_x0.device, audio_x0.dtype)
            try:
                self._predict_av(session, commit_video, commit_audio, one, one, cache=cache, commit=True)
                cache.commit_chunk(chunk)
            except BaseException:
                cache.abort()
                raise
            session.audio_out.append(audio_x0)

        if self._stage_spec.sampler == "euler":
            video_x0, _audio_x0 = sample_chunk_euler_av(
                lambda v, a, video_t, audio_t: self._predict_av(session, v, a, video_t, audio_t, cache=cache),
                video,
                audio,
                steps=self._stage_spec.steps,
                commit=commit,
                chunk_index=chunk,
            )
            return video_x0
        video_ts, audio_ts = stage2_timesteps(self.device), stage2_audio_timesteps(self.device)
        for step in range(len(video_ts)):
            video_velocity, audio_velocity = self._predict_av(
                session, video, audio, video_ts[step], audio_ts[step], cache=cache
            )
            video_x0 = video + (1.0 - video_ts[step]) * video_velocity.float()
            audio_x0 = audio + (1.0 - audio_ts[step]) * audio_velocity.float()
            if not bool(torch.isfinite(video_x0).all()) or not bool(torch.isfinite(audio_x0).all()):
                raise FloatingPointError(f"non-finite SparkStreamer AV chunk={chunk}, denoise={step}")
            if step < len(video_ts) - 1:
                fresh = torch.randn(
                    video_x0.shape, device=self.device, dtype=video_x0.dtype, generator=session.generator
                )
                video = scale_noise(video_x0, fresh, video_ts[step + 1])
                fresh = torch.randn(
                    audio_x0.shape, device=self.device, dtype=audio_x0.dtype, generator=session.generator
                )
                audio = scale_noise(audio_x0, fresh, audio_ts[step + 1])
        commit(video_x0, audio_x0, video_ts.new_ones(()))
        return video_x0

    def _decode_audio(self, latents: torch.Tensor) -> tuple[torch.Tensor, int]:
        from diffusers import AutoencoderKLMiniMaxH3Audio

        base = getattr(self, "_base_dir", None)
        if base is None:
            raise RuntimeError("SparkStreamer AV decode needs the bundle's audio_vae")
        device = self.device
        audio_vae = (
            AutoencoderKLMiniMaxH3Audio.from_pretrained(str(Path(base) / "audio_vae"), torch_dtype=torch.float32)
            .eval()
            .to(device)
        )
        audio_vae.set_attention_backend("native")
        try:
            mean = torch.tensor(audio_vae.config.latents_mean, device=device).view(1, -1, 1)
            std = torch.tensor(audio_vae.config.latents_std, device=device).view(1, -1, 1)
            with torch.inference_mode():
                decoded = audio_vae.decode(
                    latents.to(device=device, dtype=torch.float32) * std + mean, return_dict=False
                )[0]
            waveform = decoded.float().permute(1, 0, 2).reshape(2, -1)
            rate = int(getattr(audio_vae.config, "sampling_rate", 32000))
        finally:
            del audio_vae
        if not bool(torch.isfinite(waveform).all()):
            raise FloatingPointError("SparkStreamer AudioVAE decoded NaN or Inf")
        return waveform.cpu(), rate

    def _generate(self, session: _SparkARSession) -> torch.Tensor:
        if session.av_plan is not None:
            return self._generate_av(session)
        if session.fast is not None:
            return self._generate_fast(session)
        cache = self._cache(session)
        self._warm_up(session, cache)

        def forward(latent: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
            return self._predict(session, latent, time, cache=cache)

        def commit(latent: torch.Tensor, time: torch.Tensor) -> None:
            self._commit(session, latent)

        if self._stage_spec.sampler == "euler":
            return sample_chunk_euler(
                forward,
                self._initial_noise(session),
                steps=self._stage_spec.steps,
                commit=commit,
                chunk_index=session.next_chunk,
            )
        return sample_chunk(
            forward,
            self._initial_noise(session),
            commit=commit,
            generator=session.generator,
            chunk_index=session.next_chunk,
            relay_steps=self._relay_steps,
        )

    def _warm_up(self, session: _SparkARSession, cache: SparkARServingKVCache) -> None:
        if session.warmed or not (getattr(self, "_cfg", None) or SparkStreamerConfig()).warmup:
            return
        session.warmed = True
        self._predict(session, self._initial_noise(session), session.audio_t.new_tensor(0.5), cache=cache)
        from .attention import reset_segment_cache

        reset_segment_cache()

    def _initial_noise(self, session: _SparkARSession) -> torch.Tensor:
        start = session.next_chunk * 5
        return session.initial_noise[:, :, start : start + 5].to(self.device).contiguous()

    def _predict_fast(
        self, session: _SparkARSession, latent: torch.Tensor, time: torch.Tensor, *, cache, key, commit=False
    ):
        return fastpath.predict_video_fast(
            self.transformer, session.fast, session, latent, time, cache=cache, key=key, commit=commit
        )

    def _prime_adaln(self, fast, session) -> None:
        from . import transformer as adaln_precompute

        if session.layout is None:
            return
        if not getattr(self.transformer, "_adaln_precompute_caches", None):
            return
        keys = [(("nfe", i), fast.times[i]) for i in range(len(fast.times))]
        keys.append((("commit",), fast.one))
        t_embs = []
        for key, time in keys:
            plan = fast.plans.get(key)
            if plan is None:
                plan = fast.plans[key] = fastpath.build_plan(
                    self.transformer, fast, session.layout, time, session.audio_t
                )
            t_embs.append(plan.t_emb)
        warm = fastpath.build_plan(
            self.transformer, fast, session.layout, session.audio_t.new_tensor(0.5), session.audio_t
        )
        t_embs.append(warm.t_emb)
        info = adaln_precompute.prime(self.transformer, t_embs)
        if info["primed"]:
            logger.info(f"[sparkstreamer] adaln primed {info['primed']} projections for {info['plans']} plans")

    def _generate_fast(self, session: _SparkARSession) -> torch.Tensor:
        fast = session.fast
        cache = self._cache(session)
        start = session.next_chunk * 5
        noise = fast.noise[:, :, start : start + 5].contiguous()
        if not getattr(fast, "plans_primed", False):
            fast.plans_primed = True
            self._prime_adaln(fast, session)
        if not fast.warmed:
            fast.warmed = True
            if fastpath.CAPTURE == "warmup":
                want_writer = (
                    getattr(self, "_sgf_plus", False)
                    and (getattr(self, "_cfg", None) or SparkStreamerConfig()).sgf_plus_warmup
                )
                roles = (False, True) if want_writer else (False,)
                for role in roles:
                    scratch = cache if not role else SparkARServingKVCache(len(self.transformer.blocks), offload=False)
                    with fastpath.writing(role), fastpath.capture_prefix(fast):
                        self._predict(session, noise, session.audio_t.new_tensor(0.5), cache=scratch, writes=role)
                from .attention import reset_segment_cache

                reset_segment_cache()
        times, current, finite = fast.times, noise, []
        for step in range(len(times)):
            time = times[step]
            if fast.ready:
                velocity = self._predict_fast(session, current, time, cache=cache, key=("nfe", step))
            else:
                with fastpath.plan_key(("nfe", step)), fastpath.capture_prefix(fast):
                    velocity = self._predict(session, current, time, cache=cache)
            if velocity.shape != current.shape:
                raise ValueError("H3 student velocity shape differs from its noisy input")
            clean = current + (1.0 - time) * velocity.float()
            finite.append(torch.isfinite(clean).all())
            if step < len(times) - 1:
                draw = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=session.generator)
                current = scale_noise(clean, draw, times[step + 1])
        bad = torch.stack(finite).logical_not()
        if bool(bad.any()):
            step = int(bad.nonzero()[0, 0])
            raise FloatingPointError(f"non-finite SparkStreamer chunk={session.next_chunk}, denoise={step}")
        try:
            self._predict_fast(session, clean, fast.one, cache=cache, key=("commit",), commit=True)
            cache.commit_chunk(session.next_chunk)
        except BaseException:
            cache.abort()
            raise
        return clean

    def _decode_fast(self, session: _SparkARSession, latent: torch.Tensor, ready, *, final: bool, index: int):
        ready.synchronize()
        tiles = getattr(self.decoder, "_sparkar_graph_tiles", None)
        if tiles is not None:
            tiles.spread = final
        pixels = self._decode(session, latent, final=final, index=index)
        if pixels is None:
            return None
        if session.inputs.output_type != "np":
            return pixels.cpu()
        frames = pixels[0].permute(1, 2, 3, 0)
        return frames.clamp(0, 1).mul(255).round().to(torch.uint8).contiguous().cpu()

    def _encode_anchor(self, image) -> torch.Tensor:
        if not getattr(self, "_vae_two_phase", False) or self.video_vae is None:
            return self.video_vae.encode_image(image, height=self.height, width=self.width)
        target = getattr(self, "_vae_device", None) or self.device
        model = self.video_vae.model
        try:
            model.to(target)
            return self.video_vae.encode_image(image, height=self.height, width=self.width)
        finally:
            model.to("cpu")
            if target.type == "cuda" and torch.cuda.is_available():
                torch.accelerator.synchronize(target)
                current_omni_platform.empty_cache()

    def _release_dit_state_for_vae(self, session: _SparkARSession) -> None:
        if session.cache is not None:
            session.cache.clear()
        if session.fast is not None:
            session.fast.prefix_kv.clear()
            session.fast.windows.clear()
            session.fast.av_windows.clear()
            session.fast.plans.clear()
            session.fast.noise = None
        if getattr(self, "transformer", None) is not None:
            from .attention import (
                reset_prefix_mlp_cache,
                reset_segment_cache,
                reset_visible_window,
            )

            reset_prefix_mlp_cache(self.transformer)
            reset_segment_cache()
            reset_visible_window()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.accelerator.synchronize(self.device)
            current_omni_platform.empty_cache()

    def _decode_two_phase(
        self,
        session: _SparkARSession,
        chunks: list[torch.Tensor],
        output_type: str,
    ) -> list:
        videos: list = []
        if not chunks or output_type == "latent":
            return videos
        ranks_decode = self._rank == 0 or self._vae_tile_parallel
        if not ranks_decode or self.video_vae is None or self.decoder is None:
            return videos
        target = getattr(self, "_vae_device", None) or self.device
        model = self.video_vae.model
        total = len(chunks)
        try:
            model.to(target)
            for idx, chunk in enumerate(chunks):
                pixels = self._decode(session, chunk, final=(idx + 1 == total), index=idx)
                if pixels is not None:
                    videos.append(self._frames(pixels, output_type))
        finally:
            model.to("cpu")
            if target.type == "cuda" and torch.cuda.is_available():
                torch.accelerator.synchronize(target)
                current_omni_platform.empty_cache()
        return videos

    def _decode(
        self,
        session: _SparkARSession,
        latent: torch.Tensor,
        *,
        final: bool,
        index: int | None = None,
    ) -> torch.Tensor | None:
        if session.inputs.output_type == "latent":
            return None
        if self._rank != 0 and not self._vae_tile_parallel:
            return None
        chunk_index = session.next_chunk if index is None else index
        remaining = session.inputs.camera.geometry.decode_latents - chunk_index * 5
        visible = latent[:, :, : min(5, remaining)]
        first = self.decoder.push(session.decode, visible)
        last = self.decoder.flush(session.decode) if final else None
        if self._rank != 0:
            return None
        values = [value for value in (first, last) if value is not None]
        return torch.cat(values, dim=2) if values else None

    def _chunk_output(
        self,
        session_id: str,
        session: _SparkARSession,
        latent: torch.Tensor,
        *,
        request_id: str,
        event_ids: tuple[int, ...] = (),
    ) -> DiffusionOutput:
        index = session.next_chunk
        total = session.inputs.camera.geometry.rollout_latents // 5
        final = index + 1 == total
        pixels = self._decode(session, latent, final=final)
        payload: dict[str, Any] = {}
        if session.inputs.output_type == "latent":
            remaining = session.inputs.camera.geometry.decode_latents - index * 5
            payload["latents"] = latent[:, :, : min(5, remaining)]
        elif pixels is not None:
            payload["video"] = [self._pixels(pixels, session.inputs.output_type)]
        session.next_chunk += 1
        return DiffusionOutput(
            output={
                "payload": payload,
                "metadata": {
                    "video": {"fps": session.inputs.fps},
                    "ar_diffusion": ARDiffusionChunkMetadata(
                        session_id=session_id,
                        request_id=request_id,
                        chunk_index=index,
                        applied_event_ids=event_ids,
                    ).to_dict(),
                },
            },
            chunk_index=index,
            total_chunks=total,
            finished=final,
        )

    @classmethod
    def _frames(cls, pixels: torch.Tensor, output_type: str) -> Any:
        return pixels.cpu() if output_type == "pt" else cls._pixels(pixels.cpu(), output_type)

    @classmethod
    def _join_frames(cls, segments: list, output_type: str) -> Any:
        if output_type == "pt":
            return cls._pixels(torch.cat(segments, dim=2), output_type)
        import numpy as np

        return np.concatenate(segments, axis=0)

    @staticmethod
    def _pixels(pixels: torch.Tensor, output_type: str) -> Any:
        video = pixels[0].permute(1, 2, 3, 0).contiguous().cpu()
        if output_type == "pt":
            return video
        return (video.clamp(0, 1).mul(255).round().to(torch.uint8)).numpy()

    @torch.inference_mode()
    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        if request.num_reqs != 1:
            raise ValueError("SparkStreamer supports one request at a time")
        inputs = parse_request(
            request.prompts[0],
            request.sampling_params,
            height=self.height,
            width=self.width,
            max_frames=None if self._av else RELEASED_MAX_FRAMES,
            num_steps=self._stage_spec.steps,
        )
        if self._ar_state is not None:
            raise ValueError("SparkStreamer full rollouts require AR step execution or the standard diffusion engine")
        session_id = request.request_id
        from .attention import (
            reset_prefix_mlp_cache,
            reset_segment_cache,
            reset_visible_window,
        )

        reset_prefix_mlp_cache(self.transformer)
        reset_segment_cache()
        reset_visible_window()
        session = self._session(session_id, inputs)
        if fastpath.ENABLED and session.fast is None:
            reason = (
                "GT history uses full commit forwards"
                if inputs.history_mode != "self"
                else fastpath.supported(self)
                if self._stage_spec.final
                else f"stage {self._stage_spec.stage} samples without the fast path"
            )
            if reason is None:
                fastpath.install_plan_cache(self.transformer)
                fastpath.reset_plan_cache(self.transformer)
                session.fast = fastpath.create(self, session)
            elif not getattr(self, "_fast_warned", False):
                self._fast_warned = True
                logger.info("[sparkstreamer] sparkstreamer_fast=True ignored: %s", reason)
        videos, latents = [], []
        try:
            total = inputs.camera.geometry.rollout_latents // 5
            _decode_pool = None
            _pending: list = []
            _ranks_decode = self._rank == 0 or self._vae_tile_parallel
            if inputs.output_type != "latent" and _ranks_decode and getattr(self, "_decode_async", False):
                _decode_pool = self._decode_pool()
            _prewarm = None
            if _decode_pool is not None and session.fast is not None and fastpath.VAE_GRAPH:
                from . import vae as vae_graph

                tiles = vae_graph.capture_with_resident_blocks(
                    self.decoder, session.layout.latent_height, session.layout.latent_width
                )
                if tiles is not None:
                    replicas = []
                    if fastpath.VAE_SPREAD and not tiles.replicas and torch.distributed.is_initialized():
                        heads = self.transformer.blocks[0].attn.num_heads // session.fast.world
                        replicas = vae_graph.replica_devices(
                            self.decoder.device,
                            torch.distributed.get_world_size(),
                            fastpath.kv_growth_bytes(session.fast, session.layout, heads),
                            tiles.weight_bytes() + (4 << 30),
                        )
                    extra = (
                        []
                        if tiles.replicas
                        else [
                            torch.device(d)
                            for d in (getattr(self, "_cfg", None) or SparkStreamerConfig()).fast_vae_devices
                        ]
                    )
                    if not getattr(tiles, "captured_while_resident", False):
                        _prewarm = _decode_pool.submit(
                            tiles.prewarm,
                            self.decoder,
                            session.layout.latent_height,
                            session.layout.latent_width,
                            replicas,
                            always=extra,
                        )
            _fast_np = session.fast is not None and _decode_pool is not None and inputs.output_type == "np"
            _two_phase = getattr(self, "_vae_two_phase", False) and inputs.output_type != "latent"
            _staged_chunks: list[torch.Tensor] = []
            while session.next_chunk < total:
                chunk = self._generate(session)
                final = session.next_chunk + 1 == total
                index = session.next_chunk
                if inputs.output_type == "latent":
                    latents.append(chunk.cpu())
                elif _two_phase:
                    _staged_chunks.append(chunk.detach().cpu())
                elif _decode_pool is not None and session.fast is not None:
                    host = torch.empty(chunk.shape, dtype=chunk.dtype, pin_memory=True)
                    host.copy_(chunk, non_blocking=True)
                    ready = torch.cuda.Event()
                    ready.record()
                    _pending.append(
                        _decode_pool.submit(
                            self._on_decode_stream,
                            self._decode_fast,
                            session,
                            host,
                            ready,
                            final=final,
                            index=index,
                        )
                    )
                elif _decode_pool is not None:
                    _pending.append(
                        _decode_pool.submit(
                            self._on_decode_stream,
                            self._decode,
                            session,
                            chunk.detach().to("cpu", non_blocking=False),
                            final=final,
                            index=index,
                        )
                    )
                else:
                    pixels = self._decode(session, chunk, final=final)
                    if pixels is not None:
                        videos.append(self._frames(pixels, inputs.output_type))
                if self._vae_tile_parallel and _pending:

                    def _take(pixels):
                        if pixels is None:
                            return
                        videos.append(pixels if _fast_np else self._frames(pixels, inputs.output_type))

                    if self._vae_tiles_pipeline:
                        while len(_pending) > self._decode_pending_limit:
                            _take(_pending.pop(0).result())
                    else:
                        _take(_pending.pop(0).result())
                session.next_chunk += 1
            if _two_phase:
                self._release_dit_state_for_vae(session)
                videos = self._decode_two_phase(session, _staged_chunks, inputs.output_type)
                _staged_chunks.clear()
            if _decode_pool is not None:
                try:
                    if _prewarm is not None:
                        _prewarm.result()
                    for future in _pending:
                        pixels = future.result()
                        if pixels is not None:
                            videos.append(pixels if _fast_np else self._frames(pixels, inputs.output_type))
                finally:
                    pass
            payload = (
                {"latents": torch.cat(latents, dim=2)[:, :, : inputs.camera.geometry.decode_latents]}
                if inputs.output_type == "latent"
                else {"video": [torch.cat(videos, dim=0).numpy()]}
                if videos and _fast_np
                else {"video": [self._join_frames(videos, inputs.output_type)]}
                if videos
                else {}
            )
            metadata = {
                "video": {"fps": inputs.fps},
                "sparkstreamer_history": inputs.history_mode,
                "sparkstreamer_history_sha256": inputs.history.digest if inputs.history is not None else None,
            }
            if session.av_plan is not None and session.audio_out:
                count = 5 * inputs.camera.geometry.decoded_frames // 3
                audio_latents = torch.cat(session.audio_out, dim=3)[0, :, :, :count]
                if inputs.output_type == "latent":
                    payload["audio_latents"] = audio_latents.cpu()
                else:
                    waveform, rate = self._decode_audio(audio_latents)
                    payload["audio"] = [waveform.numpy()]
                    metadata["audio"] = {"sample_rate": rate}
            return DiffusionOutput(output={"payload": payload, "metadata": metadata})
        finally:
            self.close_ar_diffusion_session(session_id)

    @torch.inference_mode()
    def prepare_encode(self, state: StepRequestState, **kwargs: Any) -> StepRequestState:
        del kwargs
        if self._ar_state is None:
            raise RuntimeError("SparkStreamer step execution requires ARDiffusionEngine")
        if self._stage_spec.sampler != "sgf":
            raise NotImplementedError(
                f"stage {self._stage_spec.stage} samples with the multi-step Euler path, "
                "which runs as a full rollout, not as step execution"
            )
        inputs = parse_request(
            state.prompt, state.sampling, height=self.height, width=self.width, num_steps=self._stage_spec.steps
        )
        session_id = self._ar_state.session_id
        session = self._session(session_id, inputs)
        if session.next_chunk != 0:
            raise ValueError("SparkStreamer stepwise rollout requires a new or reset session")
        state.extra["solar_session_id"] = session_id
        state.total_chunks = inputs.camera.geometry.rollout_latents // 5
        state.chunk_index = state.step_index = 0
        state.chunk_num_steps = 4
        state.timesteps = stage2_timesteps(self.device).repeat(state.total_chunks)
        self.prepare_next_chunk(state)
        return state

    @torch.inference_mode()
    def denoise_step(self, input_batch: Any, *, states: Sequence[StepRequestState], **kwargs: Any) -> torch.Tensor:
        del input_batch, kwargs
        if len(states) != 1:
            raise ValueError("SparkStreamer step execution requires one active request")
        state = states[0]
        session = self._sessions[state.extra["solar_session_id"]]
        return self._predict(session, state.latents, state.current_timestep, cache=self._cache(session))

    def step_scheduler(self, state: StepRequestState, noise_pred: torch.Tensor, **kwargs: Any) -> None:
        del kwargs
        session = self._sessions[state.extra["solar_session_id"]]
        clean = state.latents + (1.0 - state.current_timestep) * noise_pred.float()
        if not bool(torch.isfinite(clean).all()):
            raise FloatingPointError("non-finite SparkStreamer stepwise clean sample")
        state.step_index += 1
        state.step_in_chunk += 1
        if state.step_in_chunk < 4:
            state.latents = scale_noise(clean, self._noise(session), state.current_timestep)
        else:
            state.latents = clean

    @torch.inference_mode()
    def post_decode(self, state: StepRequestState, **kwargs: Any) -> DiffusionOutput:
        del kwargs
        session_id = state.extra["solar_session_id"]
        session = self._sessions[session_id]
        self._commit(session, state.latents)
        output = self._chunk_output(session_id, session, state.latents, request_id=state.request_id)
        state.chunk_index += 1
        return output

    def prepare_next_chunk(self, state: StepRequestState) -> None:
        if not state.request_denoise_completed:
            session = self._sessions[state.extra["solar_session_id"]]
            state.latents = self._initial_noise(session)
            state.step_in_chunk = 0

    def peek_chunk_media(self, state: StepRequestState) -> ChunkMediaSpec:
        session = self._sessions[state.extra["solar_session_id"]]
        return ChunkMediaSpec(num_media_frames=17, fps=session.inputs.fps, num_latent_frames=5)

    def apply_interaction_at_chunk_boundary(self, state: StepRequestState) -> None:
        if state.interaction_sessions:
            raise ValueError("SparkStreamer does not support mid-generation camera interaction")


SparkARPipeline = SparkStreamerH3Pipeline

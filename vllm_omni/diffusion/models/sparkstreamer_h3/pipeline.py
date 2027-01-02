# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.
# Sampling and the checkpoint contract adapted from SolarWM, Copyright 2026 SolarWM Contributors (Apache-2.0).

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import Any, ClassVar

import torch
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
    _broadcast_rank0_result,
    _broadcast_tensor,
    _dit_rank_world,
    _publish_any_rank_exception,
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
from . import runtime as _cache_mod
from .attention import SparkARAttentionContext
from .cache import RawKVWindow
from .checkpoint import (
    EULER_MAX_STEPS,
    STAGES,
    StageSpec,
    install_static_adapter,
    install_writer_correction,
    load_sparkar_adapter,
    load_writer_correction,
    resolve,
    trained_rola_model_config,
    writing,
)
from .config import (
    SparkStreamerConfig,
    apply_runtime_config,
    reject_removed_switches,
    resolve_vae_two_phase,
)
from .quantization import resolve_quant
from .runtime import SparkARServingKVCache, kv_window_bytes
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
        raise ValueError("SparkStreamer GT history needs an offline history path")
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
        raise ValueError("SparkStreamer offline condition must be a condition.safetensors path")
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
    offline_condition: Path | None = None,
    offline_history: tuple[str, Path] | None = None,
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
    if (
        "sparkstreamer_condition" in extra
        or "sparkstreamer_history_path" in extra
        or extra.get("sparkstreamer_history", "self") != "self"
    ):
        raise ValueError("SparkStreamer file diagnostics are offline only")
    for key, expected in (("flow_shift", 12.0), ("audio_flow_shift", 3.0)):
        if key in extra and float(extra[key]) != expected:
            raise ValueError(f"SparkStreamer Stage2 requires {key}={expected:g}")
    if "ar_diffusion_tick" in extra:
        raise ValueError("SparkStreamer uses offline or stepwise requests; deprecated ticks are unsupported")
    condition = None
    if offline_condition is not None:
        if "camera" in extra:
            raise ValueError(
                "SparkStreamer prepared conditions carry their cameras; do not also pass extra_args.camera"
            )
        condition, prepared = _prepared_condition(offline_condition, num_frames=num_frames, height=height, width=width)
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
    if not isinstance(image, Image.Image):
        raise ValueError("SparkStreamer image must be a decoded PIL image")
    image = ImageOps.exif_transpose(image).convert("RGB").copy()
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    image_digest = hashlib.sha256(image.tobytes()).hexdigest()
    generator = getattr(sampling, "generator", None)
    if isinstance(generator, list):
        raise ValueError("SparkStreamer accepts one generator, not a generator list")
    seed = getattr(sampling, "seed", None)
    if seed is None:
        seed = generator.initial_seed() if generator is not None else 0
    history_mode, history_path = offline_history if offline_history is not None else ("self", None)
    history = load_history(history_mode, history_path, height=height, width=width)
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
    visible_windows: dict[int, dict[str, Any]] = field(default_factory=dict)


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
        raw_config = dict(od_config.model_config or {})
        reject_removed_switches(raw_config)
        self.od_config = od_config
        self._cfg = SparkStreamerConfig.from_model_config(raw_config)
        apply_runtime_config(self._cfg)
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
                        "transformer/*",
                        "text_encoder/*",
                        "tokenizer/*",
                        "processor/*",
                        "vae/*",
                        "audio_vae/*",
                    ],
                )
            )
        base = model_root
        self._base_dir = base
        merged_transformer = self._cfg.merged_transformer
        checkpoint = self._cfg.checkpoint_path
        if merged_transformer and checkpoint:
            raise ValueError(
                "model_config.sparkstreamer_checkpoint_path and "
                "model_config.sparkstreamer_merged_transformer are mutually exclusive"
            )
        self._quant = None
        self.quant_summary: dict[str, Any] = {"mode": "off"}
        if merged_transformer:
            self._adapter = None
        else:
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
            has_writer=bool(self._cfg.sgf_plus_writer),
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
        init_encoder_device = torch.device("cpu") if self._encoder_layerwise else encoder_device
        with torch.device(init_encoder_device):
            self.text_encoder = MiniMaxH3Qwen3VLEncoder(
                str(base / "text_encoder"),
                device=init_encoder_device,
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
                    vae = vae.to(vae_device).eval()
                    if (
                        self._cfg.vae_tiles
                        and _vae_dtype is torch.float32
                        and self._cfg.vae_narrow_half
                        and vae_device.type == "cuda"
                    ):
                        from .vae import narrow_vae_weights

                        narrow_vae_weights(vae)
                    self.video_vae = SparkARVideoVAE(vae)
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
                if _vae_dtype is torch.float32 and self._cfg.vae_narrow_half and vae_device.type == "cuda":
                    from .vae import narrow_vae_weights

                    narrow_vae_weights(vae)
                self.video_vae = SparkARVideoVAE(vae)
                if self._vae_two_phase:
                    self.video_vae._device_override = vae_device
                self.decoder = SparkARStreamingDecoder(self.video_vae, device=vae_device)
                self._decode_async = not self._vae_two_phase and self._cfg.decode_async and vae_device.type == "cuda"
            except Exception as exc:
                error = exc
        _publish_any_rank_exception(error)
        if self._cfg.vae_tiling and self.video_vae is not None:
            self.video_vae.model.use_tiling = True
        self._vae_tile_parallel = False
        self._vae_tiles_pipeline = not self._vae_two_phase and self._cfg.vae_tiles_pipeline
        if self._cfg.vae_tiles:
            import torch.distributed as dist

            from .vae import decode_group, install_tile_parallel

            if self.video_vae is None or self.decoder is None:
                raise ValueError("sparkstreamer_vae_tiles requires the VAE on every DiT rank")
            group, tile_rank, tile_world = _dit_rank_world()
            fanin = None
            if self._vae_tiles_pipeline and tile_world > 1:
                ranks = (
                    dist.get_process_group_ranks(group)
                    if dist.is_initialized() and group is not None
                    else list(range(tile_world))
                )
                fanin = decode_group(ranks)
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
                if self._decode_async:
                    self._decode_async = False
                    logger.info("[sparkstreamer] tile decode stays synchronous without a dedicated decode communicator")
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
                from vllm_omni.diffusion.offloader.component_utils import move_non_block_state_to_device

                groups = getattr(self.text_encoder, "_sparkar_layerwise_groups", None) or []
                if groups:
                    move_non_block_state_to_device(self.text_encoder, groups, _enc_target)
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
            for module in self.transformer.modules():
                quant_method = getattr(module, "quant_method", None)
                if (
                    quant_method is not None
                    and hasattr(quant_method, "process_weights_after_loading")
                    and not getattr(module, "_already_called_process_weights_after_loading", False)
                ):
                    quant_method.process_weights_after_loading(module)
                    module._already_called_process_weights_after_loading = True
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

    def _reset_request_caches(self) -> None:
        from .attention import (
            reset_prefix_mlp_cache,
            reset_segment_cache,
            reset_window_rotary_cache,
        )

        if getattr(self, "transformer", None) is not None:
            reset_prefix_mlp_cache(self.transformer)
            adaln_cache = getattr(self.transformer, "adaln_cache", None)
            if getattr(self, "_adaln_offload", False) and adaln_cache is not None:
                adaln_cache.clear()
        reset_segment_cache()
        reset_window_rotary_cache()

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
        self._reset_request_caches()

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
            _broadcast_rank0_result(None, error)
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

            vae_device = getattr(self, "_vae_device", None) or self.device
            self._decode_stream = torch.cuda.Stream(device=vae_device)
            self._decode_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sparkstreamer-decode")
        return self._decode_executor

    def _on_decode_stream(self, fn, *args, **kwargs):
        stream = getattr(self, "_decode_stream", None)
        if stream is None:
            return fn(*args, **kwargs)
        vae_device = getattr(self, "_vae_device", None) or self.device
        current_omni_platform.set_device(vae_device)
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
            visible_windows=session.visible_windows,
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
            visible_windows=session.visible_windows,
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
        if session.layout is None:
            return
        if not (getattr(self, "_cfg", None) or SparkStreamerConfig()).adaln_precompute:
            return
        adaln_cache = getattr(self.transformer, "adaln_cache", None)
        if adaln_cache is None or not adaln_cache.max_bytes or not adaln_cache.offload_weights:
            return
        keys = [(("nfe", i), fast.times[i]) for i in range(len(fast.times))]
        keys.append((("commit",), fast.one))
        plans = []
        for key, time in keys:
            plan = fast.plans.get(key)
            if plan is None:
                plan = fast.plans[key] = fastpath.build_plan(
                    self.transformer, fast, session.layout, time, session.audio_t
                )
            plans.append(plan)
        warm = fastpath.build_plan(
            self.transformer, fast, session.layout, session.audio_t.new_tensor(0.5), session.audio_t
        )
        plans.append(warm)
        steps = self.transformer.prefill_adaln_projections([plan.times for plan in plans])
        for plan, step in zip(plans, steps, strict=False):
            plan.t_emb = step.embedding
            plan.digest = step.digest
        if steps:
            logger.info("[sparkstreamer] adaln prefilled %d plans", len(steps))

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
                    bool(fast.sgf_plus) and (getattr(self, "_cfg", None) or SparkStreamerConfig()).sgf_plus_warmup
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
                with fastpath.capture_prefix(fast):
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
            with fastpath.writing(fast.sgf_plus):
                writer_ready = fastpath.condition_ready(fast)
            if writer_ready:
                self._predict_fast(session, clean, fast.one, cache=cache, key=("commit",), commit=True)
            else:
                with fastpath.writing(fast.sgf_plus), fastpath.capture_prefix(fast):
                    self._predict(session, clean, fast.one, cache=cache, commit=True, writes=fast.sgf_plus)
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
        session.visible_windows.clear()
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
            )

            reset_prefix_mlp_cache(self.transformer)
            reset_segment_cache()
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
        self._reset_request_caches()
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
                session.fast = fastpath.create(self, session)
            elif not getattr(self, "_fast_warned", False):
                self._fast_warned = True
                logger.info("[sparkstreamer] sparkstreamer_fast=True ignored: %s", reason)
        videos, latents = [], []
        _pending: list = []
        _prewarm = None
        try:
            total = inputs.camera.geometry.rollout_latents // 5
            _decode_pool = None
            _ranks_decode = self._rank == 0 or self._vae_tile_parallel
            if inputs.output_type != "latent" and _ranks_decode and getattr(self, "_decode_async", False):
                _decode_pool = self._decode_pool()
            if (
                _decode_pool is not None
                and session.fast is not None
                and fastpath.VAE_GRAPH
                and not self._vae_tile_parallel
            ):
                from . import vae as vae_graph

                tiles = vae_graph.capture_with_resident_blocks(
                    self.decoder, session.layout.latent_height, session.layout.latent_width
                )
                if tiles is not None:
                    extra = (
                        []
                        if tiles.replicas
                        else [
                            torch.device(d)
                            for d in (getattr(self, "_cfg", None) or SparkStreamerConfig()).fast_vae_devices
                        ]
                    )
                    tiles.prewarm(
                        self.decoder,
                        session.layout.latent_height,
                        session.layout.latent_width,
                        (),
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
                if _prewarm is not None:
                    prewarm, _prewarm = _prewarm, None
                    prewarm.result()
                while _pending:
                    future = _pending.pop(0)
                    pixels = future.result()
                    if pixels is not None:
                        videos.append(pixels if _fast_np else self._frames(pixels, inputs.output_type))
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
            if self._rank == 0 and session.av_plan is not None and session.audio_out:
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
            if _prewarm is not None:
                prewarm, _prewarm = _prewarm, None
                if not prewarm.cancel():
                    try:
                        prewarm.result()
                    except Exception:
                        logger.warning("[sparkstreamer] decode prewarm failed during cleanup", exc_info=True)
            while _pending:
                future = _pending.pop(0)
                if not future.cancel():
                    try:
                        future.result()
                    except Exception:
                        logger.warning("[sparkstreamer] async decode failed during cleanup", exc_info=True)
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
        if getattr(state.sampling, "streaming_buffer_seconds", None) is not None:
            raise ValueError(
                "SparkStreamer AR does not support streaming_pacing or streaming_buffer_seconds. "
                "The VAE can delay output until the final flush. Omit both options to stream without pacing."
            )
        inputs = parse_request(
            state.prompt, state.sampling, height=self.height, width=self.width, num_steps=self._stage_spec.steps
        )
        session_id = self._ar_state.session_id
        self._reset_request_caches()
        session = self._session(session_id, inputs)
        if session.next_chunk != 0:
            raise ValueError("SparkStreamer stepwise rollout requires a new or reset session")
        state.extra["sparkstreamer_session_id"] = session_id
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
        session = self._sessions[state.extra["sparkstreamer_session_id"]]
        return self._predict(session, state.latents, state.current_timestep, cache=self._cache(session))

    def step_scheduler(self, state: StepRequestState, noise_pred: torch.Tensor, **kwargs: Any) -> None:
        del kwargs
        session = self._sessions[state.extra["sparkstreamer_session_id"]]
        prev_time = state.current_timestep
        prev_step = state.step_in_chunk
        clean = state.latents + (1.0 - prev_time) * noise_pred.float()
        if not bool(torch.isfinite(clean).all()):
            raise FloatingPointError("non-finite SparkStreamer stepwise clean sample")
        state.step_index += 1
        state.step_in_chunk += 1
        if state.step_in_chunk < 4:
            if prev_step < getattr(self, "_relay_steps", 0):
                noise = (state.latents - prev_time * clean) / (1.0 - prev_time)
            else:
                noise = self._noise(session)
            state.latents = scale_noise(clean, noise, state.current_timestep)
        else:
            state.latents = clean

    @torch.inference_mode()
    def post_decode(self, state: StepRequestState, **kwargs: Any) -> DiffusionOutput:
        del kwargs
        session_id = state.extra["sparkstreamer_session_id"]
        session = self._sessions[session_id]
        self._commit(session, state.latents)
        output = self._chunk_output(session_id, session, state.latents, request_id=state.request_id)
        state.chunk_index += 1
        return output

    def prepare_next_chunk(self, state: StepRequestState) -> None:
        if not state.request_denoise_completed:
            session = self._sessions[state.extra["sparkstreamer_session_id"]]
            state.latents = self._initial_noise(session)
            state.step_in_chunk = 0

    def peek_chunk_media(self, state: StepRequestState) -> ChunkMediaSpec:
        session = self._sessions[state.extra["sparkstreamer_session_id"]]
        return ChunkMediaSpec(num_media_frames=17, fps=session.inputs.fps, num_latent_frames=5)

    def apply_interaction_at_chunk_boundary(self, state: StepRequestState) -> None:
        if state.interaction_sessions:
            raise ValueError("SparkStreamer does not support mid-generation camera interaction")


SparkARPipeline = SparkStreamerH3Pipeline

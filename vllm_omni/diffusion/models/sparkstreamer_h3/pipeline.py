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

from .attention import SparkARAttentionContext, reset_window_rotary_cache
from .cache import RawKVWindow
from .checkpoint import (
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
)
from .runtime import SparkARServingKVCache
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
DENOISING_STEPS = 4
VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
ANCHOR_TIMESTEP = 0.999
CHUNK_LATENTS = 5


def _resolve_transformer_source(model_root: Path, merged_transformer: str | None) -> tuple[str, str]:
    if not merged_transformer:
        return str(model_root), "transformer"
    merged_root = Path(merged_transformer)
    subfolder = "transformer" if (merged_root / "transformer").is_dir() else ""
    return str(merged_root), subfolder


@dataclass(frozen=True)
class PreparedCondition:
    prompt_embeds: torch.Tensor
    text_token_tags: torch.Tensor
    anchor_latents: torch.Tensor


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


def parse_request(
    prompt: object,
    sampling: OmniDiffusionSamplingParams,
    *,
    height: int,
    width: int,
    max_frames: int | None = RELEASED_MAX_FRAMES,
    num_steps: int = DENOISING_STEPS,
    offline_condition: Path | None = None,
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
    raw_frames = getattr(sampling, "num_frames", None)
    num_frames = 158 if raw_frames is None or raw_frames == 1 else int(raw_frames)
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
    )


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
    clean = current_noise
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
    av_plan: SparkARAVPlan | None = None
    audio_noise: torch.Tensor | None = None
    audio_out: list[torch.Tensor] = field(default_factory=list)
    av_layouts: dict[int, SparkARPackedLayout] = field(default_factory=dict)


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
    _av_lag: int = 0
    _av_window_rule: str = "time_trim"
    _ar_state: ARDiffusionKVState | None = None

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        super().__init__()
        del prefix
        raw_config = dict(od_config.model_config or {})
        reject_removed_switches(raw_config)
        self.od_config = od_config
        self._cfg = SparkStreamerConfig.from_model_config(raw_config)
        apply_runtime_config(self._cfg)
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
        self._base_dir = model_root
        merged_transformer = self._cfg.merged_transformer
        checkpoint = self._cfg.checkpoint_path
        if merged_transformer and checkpoint:
            raise ValueError(
                "model_config.sparkstreamer_checkpoint_path and "
                "model_config.sparkstreamer_merged_transformer are mutually exclusive"
            )
        if checkpoint and qc is not None and getattr(qc, "get_name", lambda: None)() == "sparkstreamer_qat":
            raise ValueError(
                "model_config.sparkstreamer_checkpoint_path runs live BF16 LoRA sidecars and cannot be combined "
                "with --quantization sparkstreamer_qat; use model_config.sparkstreamer_merged_transformer"
            )
        self._adapter_has_writer = False
        if merged_transformer:
            self._adapter = None
        else:
            if not checkpoint:
                raise ValueError(
                    "SparkStreamer serving needs weights: set model_config.sparkstreamer_checkpoint_path "
                    "to an SGF/SGF+ checkpoint directory, or "
                    "model_config.sparkstreamer_merged_transformer to a packed merged export"
                )
            self._adapter = load_sparkar_adapter(checkpoint, weights=self._cfg.checkpoint_weights)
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
        if self._cfg.audio_layout == "chunk_causal":
            self._av = True
            self._av_lag = self._cfg.audio_lag
            self._av_window_rule = self._cfg.audio_window
        self._stage_spec = resolve(
            stage=self._cfg.stage,
            adapter=self._adapter,
            has_writer=bool(self._cfg.sgf_plus_writer),
        )
        logger.info("[sparkstreamer] %s", self._stage_spec.describe())

        od_config.tf_model_config = TransformerConfig.from_dict(
            json.loads((model_root / "transformer" / "config.json").read_text())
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
        transformer_source, transformer_subfolder = _resolve_transformer_source(model_root, merged_transformer)
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=transformer_source,
                subfolder=transformer_subfolder,
                revision=od_config.revision,
                prefix="transformer.",
                fall_back_to_pt=False,
            )
        ]

        _, self._rank, _ = _dit_rank_world()
        encoder_device = torch.device(self._cfg.text_encoder_device) if self._cfg.text_encoder_device else self.device
        with torch.device(encoder_device):
            self.text_encoder = MiniMaxH3Qwen3VLEncoder(
                str(model_root / "text_encoder"),
                device=encoder_device,
                load_model=self._rank == 0,
                encoder_group=_SingleRankEncoderGroup(self._rank),
            )
        resident_override = config.get("sparkstreamer_text_encoder_resident", self._cfg.encoder_resident)
        if resident_override is None:
            self._encoder_resident = encoder_device != self.device
        else:
            self._encoder_resident = str(resident_override).lower() not in ("0", "false", "no", "")

        self.video_vae: SparkARVideoVAE | None = None
        self.decoder: SparkARStreamingDecoder | None = None
        self.tokenizer: Any = None
        self.processor: Any = None
        self.register_buffer("silence", torch.empty(0, dtype=torch.bfloat16), persistent=False)
        error: Exception | None = None
        silence: torch.Tensor | None = None
        if self._rank == 0:
            try:
                from diffusers import AutoencoderKLMiniMaxH3
                from transformers import Qwen2TokenizerFast, Qwen3VLProcessor

                self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(model_root / "tokenizer"))
                self.processor = Qwen3VLProcessor.from_pretrained(str(model_root / "processor"))
                vae_dtype_name = self._cfg.video_vae_dtype
                vae_dtype = getattr(torch, vae_dtype_name, None)
                if vae_dtype not in (torch.float32, torch.float16, torch.bfloat16):
                    raise ValueError(f"unsupported sparkstreamer_video_vae_dtype={vae_dtype_name}")
                vae_device = torch.device(self._cfg.video_vae_device) if self._cfg.video_vae_device else self.device
                vae = AutoencoderKLMiniMaxH3.from_pretrained(str(model_root / "vae"), torch_dtype=vae_dtype)
                vae = vae.to(device=vae_device, dtype=vae_dtype).eval()
                vae.set_attention_backend("native")
                if self._cfg.vae_tiling:
                    vae.use_tiling = True
                self.video_vae = SparkARVideoVAE(vae)
                self.decoder = SparkARStreamingDecoder(self.video_vae, device=vae_device)
                silence = self._load_silence(model_root, config.get("sparkstreamer_silence_path"))
                self.weights_sources.append(
                    DiffusersPipelineLoader.ComponentSource(
                        model_or_path=str(model_root),
                        subfolder="text_encoder",
                        revision=od_config.revision,
                        prefix="text_encoder.",
                        fall_back_to_pt=False,
                    )
                )
            except Exception as exc:
                error = exc
        _publish_any_rank_exception(error)
        self.silence = _broadcast_tensor(silence, dtype=torch.bfloat16, device=self.device)
        self._sessions: dict[str, _SparkARSession] = {}

    def _load_silence(self, base: Path, artifact: str | None) -> torch.Tensor:
        if artifact:
            from safetensors.torch import load_file

            tensor = load_file(str(artifact), device="cpu").get("silence_158f")
        else:
            from diffusers import AutoencoderKLMiniMaxH3Audio

            audio_vae = (
                AutoencoderKLMiniMaxH3Audio.from_pretrained(str(base / "audio_vae"), torch_dtype=torch.float32)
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
        if self._adapter is not None:
            install_static_adapter(self.transformer, self._adapter)
        self._adapter = None
        self._sgf_plus = False
        cfg = getattr(self, "_cfg", None) or SparkStreamerConfig()
        writer_root = cfg.sgf_plus_writer
        if writer_root and getattr(self, "_adapter_has_writer", False):
            raise ValueError(
                "sparkstreamer_sgf_plus_writer adds a writer correction to a checkpoint that carries its writer"
            )
        if writer_root:
            tensors, manifest = load_writer_correction(writer_root)
            patched = install_writer_correction(self.transformer, tensors, manifest)
            self._sgf_plus = True
            logger.info(
                "[sparkstreamer] SGF+ writer correction on %d projections (rank %s, alpha %s)",
                patched,
                manifest["rank"],
                manifest.get("alpha", manifest["rank"]),
            )
        current_omni_platform.empty_cache()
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
        if getattr(self, "transformer", None) is not None:
            adaln_cache = getattr(self.transformer, "adaln_cache", None)
            if getattr(self, "_adaln_offload", False) and adaln_cache is not None:
                adaln_cache.clear()
        reset_window_rotary_cache()

    def close_ar_diffusion_session(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session is not None:
            session.decode.close()
            if session.cache is not None:
                session.cache.clear()
        self._reset_request_caches()

    def reset_ar_diffusion_session(self, session_id: str) -> None:
        self.close_ar_diffusion_session(session_id)

    def _sync_packed_parameters(self) -> None:
        device = self.device
        for module in self.transformer.modules():
            if getattr(module, "weight_codes", None) is None:
                continue
            if all(t.device == device for t in (*module.parameters(), *module.buffers()) if t.numel()):
                continue
            module.to(device)
            if hasattr(module, "_qat_weight_cache"):
                del module._qat_weight_cache
            module._qat_backend = None

    def _new_session(self, session_id: str, inputs: SparkARRequest) -> _SparkARSession:
        prompt: torch.Tensor | None = None
        anchor: torch.Tensor | None = None
        tags: torch.Tensor | None = None
        error: Exception | None = None
        condition = inputs.condition
        if condition is not None:
            prompt = condition.prompt_embeds.to(self.device)
            tags = condition.text_token_tags.to(self.device)
        elif self._rank == 0:
            try:
                assert self.video_vae is not None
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
                anchor = self.video_vae.encode_image(inputs.image, height=self.height, width=self.width)
            except Exception as exc:
                error = exc
        if condition is None:
            _broadcast_rank0_result(None, error)
            prompt = _broadcast_tensor(prompt, dtype=torch.bfloat16, device=self.device)
            anchor = _broadcast_tensor(anchor, dtype=torch.bfloat16, device=self.device).reshape(1, -1, 96)
            tags = _broadcast_tensor(tags, dtype=torch.long, device=self.device)
        assert prompt is not None and tags is not None
        layout = build_layout(tags, latent_height=self.height // 16, latent_width=self.width // 16, device=self.device)
        generator = torch.Generator(device=self.device).manual_seed(inputs.seed)
        if condition is not None:
            anchor_latents = condition.anchor_latents.to(self.device, torch.float32)
        else:
            assert anchor is not None
            anchor_latents = unpatchify_video(anchor, 1, self.height // 16, self.width // 16).float()
        anchor_noise = torch.randn(anchor_latents.shape, device=self.device, dtype=torch.float32, generator=generator)
        anchor_tokens = patchify_video(scale_noise(anchor_latents, anchor_noise, ANCHOR_TIMESTEP))

        av_plan: SparkARAVPlan | None = None
        audio_noise_av: torch.Tensor | None = None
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
        return _SparkARSession(
            inputs,
            prompt,
            anchor_tokens,
            audio,
            audio_t,
            layout,
            generator,
            initial_noise,
            SparkARDecodeState(session_id, max_frames=inputs.num_frames),
            None if self._ar_state is not None else SparkARServingKVCache(self.transformer.arch.num_layers),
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
            committed = 1 + session.next_chunk * 5
            if not torch.equal(inputs.camera.viewmats[:, :committed], previous.camera.viewmats[:, :committed]):
                raise ValueError("SparkStreamer camera controls cannot change already committed poses")
            if not torch.equal(inputs.camera.intrinsics[:, :committed], previous.camera.intrinsics[:, :committed]):
                raise ValueError("SparkStreamer camera controls cannot change already committed intrinsics")
            session.inputs = inputs
        return session

    def _cache(self, session: _SparkARSession) -> SparkARServingKVCache | RawKVWindow:
        if self._ar_state is not None:
            history_chunks = (getattr(self, "_cfg", None) or SparkStreamerConfig()).history_chunks
            return RawKVWindow(self._ar_state, "main", frames_per_chunk=5, history_chunks=history_chunks)
        if session.cache is None:
            raise RuntimeError("SparkStreamer runner session must be bound for every invocation")
        return session.cache

    def _has_writer(self) -> bool:
        return bool(getattr(self, "_sgf_plus", False) or getattr(self, "_adapter_has_writer", False))

    def _predict(
        self,
        session: _SparkARSession,
        latent: torch.Tensor,
        time: torch.Tensor,
        *,
        cache: SparkARServingKVCache | RawKVWindow,
        commit: bool = False,
    ) -> torch.Tensor:
        context = SparkARAttentionContext(
            session.layout,
            session.inputs.camera.viewmats,
            session.inputs.camera.intrinsics,
            session.next_chunk,
            cache,
            commit_cache=commit,
        )
        with writing(commit and self._has_writer()):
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

    def _predict_av(
        self,
        session: _SparkARSession,
        video: torch.Tensor,
        audio: torch.Tensor,
        video_t: torch.Tensor,
        audio_t: torch.Tensor,
        *,
        cache: SparkARServingKVCache,
        commit: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        with writing(commit and self._has_writer()):
            return self.transformer.predict_video(
                session.prompt, session.anchor, video, rows, layout, video_t, audio_t, context, return_audio=True
            )

    def _generate_av(self, session: _SparkARSession) -> torch.Tensor:
        cache = self._cache(session)
        if not isinstance(cache, SparkARServingKVCache):
            raise NotImplementedError("chunk-causal AV needs the request-owned raw KV cache")
        assert session.av_plan is not None and session.audio_noise is not None
        chunk = session.next_chunk
        latents = session.av_plan.latents(chunk).to(self.device)
        video = self._initial_noise(session)
        audio = session.audio_noise.index_select(3, latents)
        video_ts, audio_ts = stage2_timesteps(self.device), stage2_audio_timesteps(self.device)
        video_x0, audio_x0 = video, audio
        for step in range(len(video_ts)):
            video_velocity, audio_velocity = self._predict_av(
                session, video, audio, video_ts[step], audio_ts[step], cache=cache
            )
            video_x0 = video + (1.0 - video_ts[step]) * video_velocity.float()
            audio_x0 = audio + (1.0 - audio_ts[step]) * audio_velocity.float()
            if not bool(torch.isfinite(video_x0).all()) or not bool(torch.isfinite(audio_x0).all()):
                raise FloatingPointError(f"non-finite SparkStreamer AV chunk={chunk}, denoise={step}")
            if step < self._relay_steps:
                video_noise = (video - video_ts[step] * video_x0) / (1.0 - video_ts[step])
                audio_noise = (audio - audio_ts[step] * audio_x0) / (1.0 - audio_ts[step])
                video = scale_noise(video_x0, video_noise, video_ts[step + 1])
                audio = scale_noise(audio_x0, audio_noise, audio_ts[step + 1])
            elif step < len(video_ts) - 1:
                fresh = torch.randn(
                    video_x0.shape, device=self.device, dtype=video_x0.dtype, generator=session.generator
                )
                video = scale_noise(video_x0, fresh, video_ts[step + 1])
                fresh = torch.randn(
                    audio_x0.shape, device=self.device, dtype=audio_x0.dtype, generator=session.generator
                )
                audio = scale_noise(audio_x0, fresh, audio_ts[step + 1])
        one = video_ts.new_ones(())
        try:
            self._predict_av(session, video_x0, audio_x0, one, one, cache=cache, commit=True)
            cache.commit_chunk(chunk)
        except BaseException:
            cache.abort()
            raise
        session.audio_out.append(audio_x0)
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
        cache = self._cache(session)
        return sample_chunk(
            lambda latent, time: self._predict(session, latent, time, cache=cache),
            self._initial_noise(session),
            commit=lambda latent, _time: self._commit(session, latent),
            generator=session.generator,
            chunk_index=session.next_chunk,
            relay_steps=self._relay_steps,
        )

    def _initial_noise(self, session: _SparkARSession) -> torch.Tensor:
        start = session.next_chunk * 5
        return session.initial_noise[:, :, start : start + 5].to(self.device).contiguous()

    def _decode(
        self,
        session: _SparkARSession,
        latent: torch.Tensor,
        *,
        final: bool,
        index: int | None = None,
    ) -> torch.Tensor | None:
        if session.inputs.output_type == "latent" or self._rank != 0 or self.decoder is None:
            return None
        chunk_index = session.next_chunk if index is None else index
        remaining = session.inputs.camera.geometry.decode_latents - chunk_index * 5
        visible = latent[:, :, : min(5, remaining)]
        first = self.decoder.push(session.decode, visible)
        last = self.decoder.flush(session.decode) if final else None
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
    def _join_frames(cls, segments: list[Any], output_type: str) -> Any:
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
        videos: list[Any] = []
        latents: list[torch.Tensor] = []
        try:
            total = inputs.camera.geometry.rollout_latents // 5
            while session.next_chunk < total:
                chunk = self._generate(session)
                final = session.next_chunk + 1 == total
                if inputs.output_type == "latent":
                    latents.append(chunk.cpu())
                else:
                    pixels = self._decode(session, chunk, final=final)
                    if pixels is not None:
                        videos.append(self._frames(pixels, inputs.output_type))
                session.next_chunk += 1
            payload: dict[str, Any] = (
                {"latents": torch.cat(latents, dim=2)[:, :, : inputs.camera.geometry.decode_latents]}
                if inputs.output_type == "latent"
                else {"video": [self._join_frames(videos, inputs.output_type)]}
                if videos
                else {}
            )
            metadata: dict[str, Any] = {"video": {"fps": inputs.fps}}
            if self._rank == 0 and session.av_plan is not None and session.audio_out:
                count = 5 * inputs.num_frames // 3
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

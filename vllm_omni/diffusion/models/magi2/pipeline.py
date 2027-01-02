# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Native vLLM-Omni pipeline for the released MAGI-2 model (``sand-ai/MAGI-2``).

MAGI-2 generates a video and its audio together from a prompt, optionally
starting from a first frame and optionally following reference images, videos
and audios that the prompt calls ``ref_1``, ``ref_2``, ... The released model
is a different network from MAGI-2 Preview (``Magi2Pipeline``): a 40-layer
MoE transformer with hyper-connections, distilled to sixteen steps without
classifier-free guidance, generating 540p or 720p clips of variable length at
12.5 or 25 fps with 44.1 kHz stereo audio.

Each rank participates in the transformer for every denoising step. By
default the output rank owns the text encoder and codecs, broadcasts the
conditions and decodes the result. Text encoder TP and Turbo temporal tiles
allow additional ranks to share this work. The native runtime does not
import SandAI's reference implementation.

Eligible workers overlap seeded CPU noise and bounded file reads with
prompt encoding. Text-only requests use the existing
device tensor exchange. Parallel reference and
text encoders keep their own schedules.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.diffusion.cancellation import check_request_cancellation
from vllm_omni.diffusion.component_staging import (
    BackingKind,
    OffloadPlan,
    PinnedModuleStager,
    execution_offload_facts,
    stage_for_component,
)
from vllm_omni.diffusion.data import AttentionSpec, DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.interface import (
    SupportAudioOutput,
    SupportImageInput,
    SupportsComponentDiscovery,
)
from vllm_omni.diffusion.models.progress_bar import ProgressBarMixin
from vllm_omni.diffusion.profiler.diffusion_pipeline_profiler import (
    DiffusionPipelineProfilerMixin,
)
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.platforms import current_omni_platform

from . import editing
from .configuration import (
    MAGI2_CONFIG,
    MAGI2_GENERATION_CONFIG,
    Magi2Config,
    Magi2GenerationConfig,
    resolve_base_fps,
    resolve_base_size,
)
from .configuration import MAGI2_DEFAULT_ASPECT_RATIO as MAGI2_DEFAULT_ASPECT_RATIO
from .data_proxy import Magi2References, Magi2Sequence
from .parallel import get_magi2_replica_group
from .pipeline_magi2 import (
    _env_flag,
    _Magi2StagedComponent,
    _PeakReservedMonitor,
    _resolve_request_seed,
)
from .prompt import prepare_prompt
from .reference_parallel import ReferenceTask, exchange_conditions, plan_references
from .references import (
    build_reference_groups,
    load_reference_audio,
    media_seconds,
    prepare_first_frame,
    prepare_reference_image,
    prepare_reference_video,
    split_groups,
)
from .sampler import Magi2EulerSchedule, denoise, latent_lengths, sample_noise
from .weight_loading import Magi2WeightsMixin, build_base_transformer, resident_offload_plan, validate_base_weights
from .weight_loading import pipeline_arg as _pipeline_arg

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.rainfusion_attn import RainFusionConfig
    from vllm_omni.diffusion.distributed.group_coordinator import GroupCoordinator
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.diffusion.worker.input_batch import InputBatch
    from vllm_omni.diffusion.worker.utils import StepRequestState
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams, OmniPromptType

    from .streamed_encoder import StreamedTextEncoder

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


def _try_prefetch(pool: ThreadPoolExecutor, task: Callable[[], _T]) -> Future[_T] | None:
    """Fall back on submission failure. Errors from submitted work surface at result()."""
    try:
        return pool.submit(task)
    except (OSError, RuntimeError) as exc:
        logger.warning("MAGI-2 input prefetch unavailable, using serial preparation: %s", exc)
        return None


MAGI2_MODEL_ID = "sand-ai/MAGI-2"
MAGI2_AUDIO_SAMPLE_RATE = MAGI2_GENERATION_CONFIG.audio_sample_rate
MAGI2_FPS = MAGI2_GENERATION_CONFIG.fps
# The reference qualifies clips of up to 30 s on eight accelerators.
MAGI2_MAX_SECONDS = 30.0

MAGI2_TRANSFORMER_SUBFOLDER = "base"
_TRANSFORMER_DOWNLOAD = f"hf download {MAGI2_MODEL_ID} --local-dir <root>/{MAGI2_TRANSFORMER_SUBFOLDER}"
_TURBO_VAE_DOWNLOAD = "hf download sand-ai/MAGI-2-TurboVAED --local-dir <root>/turbo_vae"
_REQUIRED_CHECKPOINT_PATHS: dict[str, str] = {
    "base/model.safetensors.index.json": _TRANSFORMER_DOWNLOAD,
    "base/audio_latent_stats.safetensors": _TRANSFORMER_DOWNLOAD,
    "turbo_vae/config.json": _TURBO_VAE_DOWNLOAD,
    "turbo_vae/model.safetensors": _TURBO_VAE_DOWNLOAD,
    "text_encoder/config.json": "hf download Qwen/Qwen3.5-27B --local-dir <root>/text_encoder",
    "vae/Wan2.2_VAE.pth": "hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir <root>/vae",
    "ear_vae/pretrained_weight/ear_vae_44k.pyt": (
        "hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir <root>/ear_vae"
    ),
}
# Tensors of the transformer checkpoint every rank holds whole. The expert
# banks (``W_gate_up`` / ``W_down``, most of the checkpoint) match none of
# these: each rank reads only the rows of its own MoE heads from disk.
_DENSE_WEIGHT_PATTERNS = ("*.weight", "*.weight_scale_inv", "*.bias", "*.sinks", "*.expert_bias")
_VIDEO_DECODERS = ("turbo", "wan")
# Frames of the uint8 conversion per accelerator chunk after the decode.
_DECODE_CHUNK = 16
_NOISE_STREAMS = ("base_video", "base_audio")
_ENCODER_HEADROOM_BYTES = 4 << 30


def _video_to_host(video: torch.Tensor, *, pin_memory: bool, tail: int = 1) -> np.ndarray:
    """Pack RGB on device and enqueue the chunk copies before a single host wait."""
    if video.ndim != 4 or video.size(0) != 3 or not video.size(1):
        raise RuntimeError(f"the MAGI-2 video decoder returned unexpected shape {tuple(video.shape)}")
    _, frames, height, width = video.shape
    pinned = pin_memory and video.is_cuda
    host = torch.empty((frames + tail, height, width, 3), dtype=torch.uint8, device="cpu", pin_memory=pinned)
    for start in range(0, frames, _DECODE_CHUNK):
        chunk = video[:, start : start + _DECODE_CHUNK].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
        rgb = chunk.permute(1, 2, 3, 0).to(torch.uint8).contiguous()
        host[start : start + rgb.size(0)].copy_(rgb, non_blocking=pinned)
    if pinned:
        torch.accelerator.current_stream(video.device).synchronize()
    if tail:
        host[frames:].copy_(host[frames - 1])
    return host.numpy()


def _resolve_checkpoint_root(model: str, *, packed_dense: Path | None = None) -> str:
    path = Path(model).expanduser()
    if not path.is_dir():
        raise ValueError(
            "MAGI-2 expects a local checkpoint directory that holds the transformer together with its text "
            f"encoder and codecs, which come from their own repositories; got {model!r}. Assemble it with:\n  "
            + "\n  ".join(dict.fromkeys(_REQUIRED_CHECKPOINT_PATHS.values()))
        )
    root = path.resolve()
    missing = {
        relative: source
        for relative, source in _REQUIRED_CHECKPOINT_PATHS.items()
        if not (packed_dense is not None and relative.startswith("base/")) and not (root / relative).is_file()
    }
    if packed_dense is not None:
        for name in ("model.safetensors.index.json", "audio_latent_stats.safetensors"):
            if not (packed_dense / name).is_file():
                raise ValueError(f"Incomplete MAGI-2 NVFP4 checkpoint: missing {packed_dense / name}")
    if missing:
        raise ValueError(
            f"Incomplete MAGI-2 checkpoint at {root}: missing "
            + ", ".join(missing)
            + ". Fetch with:\n  "
            + "\n  ".join(source.replace("<root>", str(root)) for source in dict.fromkeys(missing.values()))
        )
    return str(root)


def _reference_degrees(config: OmniDiffusionConfig) -> tuple[int, int]:
    rp = _pipeline_arg(config, "magi2_reference_parallel_size", 1)
    ve = _pipeline_arg(config, "magi2_vae_encoder_parallel_size", 1)
    if any(type(size) is not int or size < 1 for size in (rp, ve)):
        raise ValueError("MAGI-2 reference and VAE encoder parallel sizes must be positive integers")
    return rp, ve


def _npu_sparse_attention_config(od_config: OmniDiffusionConfig) -> RainFusionConfig | None:
    """Resolve only the MAGI-2 self-attention role. Other backends keep the model kernel."""
    spec, source = od_config.diffusion_attention_config.resolve_with_source()
    if spec is None or spec.backend.upper() != "RAINFUSION_ATTN":
        return None
    if not isinstance(spec, AttentionSpec):
        raise ValueError(f"{source}: MAGI-2 RainFusion requires a backend spec with block_sparse options")
    if od_config.diffusion_kv_cache_dtype not in (None, "auto", "float"):
        raise ValueError(f"{source}: MAGI-2 RainFusion conflicts with diffusion_kv_cache_dtype")
    from vllm_omni.diffusion.attention.backends.rainfusion_attn import RainFusionConfig

    try:
        config = RainFusionConfig.from_gqa_spec(spec)
    except ValueError as exc:
        raise ValueError(f"{source}: MAGI-2 RainFusion: {exc}") from exc
    if config.sparsity == 0 and config.image_sparsity:
        raise ValueError(f"{source}: MAGI-2 full-block attention requires image_sparsity=0")
    if config.start_step or config.end_step or od_config.diffusion_attention_schedule is not None:
        raise ValueError(f"{source}: MAGI-2 RainFusion does not support step scheduling")
    return config


def _validate_base_topology(od_config: OmniDiffusionConfig) -> tuple[int, RainFusionConfig | None]:
    """Validate launch options and resolve the sequence-parallel degree and MAGI-2 attention once."""

    from .attention_parallel import validate_parallel

    parallel = od_config.parallel_config
    for name in ("pipeline_parallel_size", "cfg_parallel_size"):
        if getattr(parallel, name, 1) not in (None, 1):
            raise ValueError(f"MAGI-2 does not support {name}={getattr(parallel, name)}")
    if getattr(parallel, "enable_expert_parallel", False):
        raise ValueError("MAGI-2 shards experts by head; disable enable_expert_parallel")
    hsdp_dp = getattr(parallel, "hsdp_data_parallel", False)
    if not hsdp_dp and (parallel.data_parallel_size or 1) != 1:
        raise ValueError(f"MAGI-2 does not support data_parallel_size={parallel.data_parallel_size}")
    validate_base_weights(od_config)
    sp = validate_parallel(parallel, MAGI2_CONFIG)
    ranks = sp * (parallel.tensor_parallel_size or 1)
    rp, ve = _reference_degrees(od_config)
    if rp * ve > ranks or ranks % ve or (hsdp_dp and rp * ve > 1):
        raise ValueError(
            "MAGI-2 requires reference groups × VAE encoder size <= TP × SP, "
            "VAE encoder size dividing TP × SP, and one request replica"
        )
    te = parallel.text_encoder_tp_size or 1
    if te not in (1, 2, 4, 8) or ranks % te:
        raise ValueError(f"text_encoder_tp_size={te} must divide {ranks} ranks and be one of 1, 2, 4, 8")
    vpp = parallel.vae_patch_parallel_size or 1
    decoder = str(_pipeline_arg(od_config, "magi2_video_decoder", "turbo")).lower()
    if vpp > 1 and (vpp > ranks or decoder != "turbo" or getattr(parallel, "vae_parallel_mode", "tile") != "tile"):
        raise ValueError("MAGI-2 VAE parallelism requires turbo, tile mode and a degree no larger than TP x SP")
    window = _pipeline_arg(od_config, "magi2_sparse_window", 0)
    if not isinstance(window, int) or isinstance(window, bool) or window < 0:
        raise ValueError("magi2_sparse_window must be a non-negative integer token radius")
    if window and (parallel.ring_degree > 1 or parallel.allgather_degree > 1):
        raise ValueError("MAGI-2 block-local video attention requires all video rows on each attention rank")
    spec, _ = od_config.diffusion_attention_config.resolve_with_source("self")
    if isinstance(spec, AttentionSpec) and spec.backend.upper() == "SOL_ATTN2":
        if parallel.ring_degree > 1 or parallel.allgather_degree > 1:
            raise ValueError("MAGI-2 SOL_ATTN2 requires pure Ulysses without Ring or AllGather-KV")
        if od_config.diffusion_kv_cache_dtype not in (None, "auto", "float"):
            raise ValueError("MAGI-2 SOL_ATTN2 conflicts with diffusion_kv_cache_dtype")
        if od_config.diffusion_attention_schedule is not None:
            raise ValueError("MAGI-2 SOL_ATTN2 does not support step scheduling")
    rainfusion = _npu_sparse_attention_config(od_config)
    if rainfusion is not None:
        if window or parallel.ring_degree > 1 or parallel.allgather_degree > 1:
            raise ValueError("MAGI-2 RainFusion requires pure Ulysses without magi2_sparse_window")
        from vllm_omni.platforms.npu import is_a5

        if not current_omni_platform.is_npu() or not od_config.enforce_eager:
            raise ValueError("MAGI-2 RainFusion requires eager execution on Ascend NPUs")
        if (rainfusion.precision == "mix") != is_a5():
            raise ValueError("MAGI-2 RainFusion requires mix on Ascend 950 or bf16 on A2/A3")
    if hsdp_dp and getattr(od_config, "cache_backend", None) not in (None, "none"):
        raise ValueError("MAGI-2 HSDP-DP does not share request cache decisions")
    return sp, rainfusion


def _base_transformer_config(od_config: OmniDiffusionConfig) -> Magi2Config:
    """Apply per-pipeline settings without changing the shared checkpoint defaults."""
    moe = MAGI2_CONFIG.moe
    rows = _pipeline_arg(od_config, "magi2_moe_chunk_rows", moe.chunk_rows)
    return replace(MAGI2_CONFIG, moe=replace(moe, chunk_rows=rows))


def _resolve_size(sampling: object, extra: Mapping[str, object]) -> tuple[str, int, int]:
    """Resolve user dimensions, ignoring dimensions filled in by the serving layer."""
    try:
        return resolve_base_size(
            resolution=extra.get("resolution"),
            aspect_ratio=extra.get("aspect_ratio"),
            width=None if getattr(sampling, "width_not_provided", False) else getattr(sampling, "width", None),
            height=None if getattr(sampling, "height_not_provided", False) else getattr(sampling, "height", None),
        )
    except ValueError as exc:
        raise OmniClientError(str(exc)) from exc


def _resolve_fps(sampling: object, extra: Mapping[str, object]) -> float:
    try:
        provided = (
            getattr(sampling, "resolved_frame_rate", None),
            getattr(sampling, "frame_rate", None),
            getattr(sampling, "fps", None),
            extra.get("fps"),
        )
        rates = {resolve_base_fps(value) for value in provided if value is not None}
    except (TypeError, ValueError, OverflowError) as exc:
        raise OmniClientError(f"Invalid MAGI-2 fps: {exc}") from exc
    if len(rates) > 1:
        raise OmniClientError("MAGI-2 fps and frame_rate must agree.")
    return next(iter(rates), MAGI2_FPS)


def _resolve_seconds(
    sampling: object, extra: Mapping[str, object], max_seconds: float, *, fps: float | None = None
) -> float:
    value = extra.get("seconds")
    if value is None:
        value = extra.get("duration")
    if value is None:
        frames = getattr(sampling, "num_frames", None)
        # ``1`` is the shared image-model engine default and therefore means unset here.
        if frames in (None, 1):
            return MAGI2_GENERATION_CONFIG.default_seconds
        fps = _resolve_fps(sampling, extra) if fps is None else fps
        value = int(frames) / fps
        if value > max_seconds:
            cfg = replace(MAGI2_GENERATION_CONFIG, fps=fps)
            if int(frames) <= cfg.output_frames(cfg.latent_lengths(max_seconds)[0]):
                return max_seconds
    try:
        seconds = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise OmniClientError("The MAGI-2 duration must be a number of seconds") from exc
    if not math.isfinite(seconds) or seconds <= 0:
        raise OmniClientError("The MAGI-2 duration must be positive and finite")
    if seconds > max_seconds:
        raise OmniClientError(f"MAGI-2 generates clips of at most {max_seconds:g} s here; got {seconds:g} s.")
    return seconds


def _media_list(value: object) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


@dataclass
class _RequestMedia:
    """Media of one request. ``first_frame`` indexes ``images``; ``spec`` is the request's ``reference_groups``."""

    images: list[Any] = field(default_factory=list)
    videos: list[Any] = field(default_factory=list)
    audios: list[Any] = field(default_factory=list)
    first_frame: int | None = None
    spec: Any = None
    text_features: torch.Tensor | None = None
    edit: editing.EditInputs | None = None


@dataclass(frozen=True)
class _GenerationRequest:
    prompt: str
    media: _RequestMedia
    width: int
    height: int
    seconds: float
    seed: int
    steps: int
    fps: float = MAGI2_FPS


@dataclass
class _Magi2Step:
    sequence: Magi2Sequence
    audio: torch.Tensor
    first_frame: torch.Tensor | None
    schedule: Magi2EulerSchedule
    edit: editing.LatentEdit | None = None
    restore: editing.RestoreSource | None = None
    resident: ExitStack = field(default_factory=ExitStack)


def _resolve_media(
    multimodal: Mapping[str, object], extra: Mapping[str, object], *, region: editing.EditRegion | None = None
) -> _RequestMedia:
    unexpected = set(multimodal) - {"image", "video", "audio"} - editing.EDIT_KEYS
    if unexpected:
        raise OmniClientError("MAGI-2 accepts image, video and audio inputs; got " + ", ".join(sorted(unexpected)))
    media = _RequestMedia(
        images=_media_list(multimodal.get("image")),
        videos=_media_list(multimodal.get("video")),
        audios=_media_list(multimodal.get("audio")),
        spec=extra.get("reference_groups"),
        edit=editing.EditInputs.parse(multimodal, extra.get("edit_feather_px", 0), region=region),
    )
    first = extra.get("first_frame")
    if first is None:
        # A lone image is the first frame (image-to-video) unless the request lays out reference groups.
        if media.spec is None and len(media.images) == 1 and not media.videos and not media.audios:
            media.first_frame = 0
    elif first is True:
        media.first_frame = 0
    elif first is not False:
        media.first_frame = first  # type: ignore[assignment]
    if media.first_frame is not None and (
        isinstance(media.first_frame, bool)
        or not isinstance(media.first_frame, int)
        or not 0 <= media.first_frame < len(media.images)
    ):
        raise OmniClientError(
            f"MAGI-2 first_frame names image {first!r}, but the request carries {len(media.images)} image(s)"
        )
    return media


def get_magi2_video_pre_process_func(od_config: OmniDiffusionConfig):
    """Give the scheduler and Cache-DiT the same joint schedule as the sampler."""

    def prepare(request: OmniDiffusionRequest) -> OmniDiffusionRequest:
        sampling = request.sampling_params
        if sampling.timesteps is not None or sampling.sigmas is not None:
            raise OmniClientError("MAGI-2 uses num_inference_steps and fixed video/audio shifts.")
        if sampling.step_index not in (None, 0):
            raise OmniClientError("MAGI-2 step execution must start at step zero.")
        if sampling.num_inference_steps is None:
            sampling.num_inference_steps = MAGI2_GENERATION_CONFIG.num_inference_steps
        if sampling.num_inference_steps <= 0:
            raise OmniClientError("MAGI-2 inference steps must be positive")
        return request

    return prepare


def _magi2_video_post_process(output: object) -> object:
    return dict(output) if isinstance(output, Mapping) else output


def get_magi2_video_post_process_func(_od_config: OmniDiffusionConfig):
    return _magi2_video_post_process


def _use_reference_latent_scale(vae: nn.Module) -> None:
    """Give the Wan2.2 VAE the latent scale of the MAGI-2 reference, bit for bit.

    The reference takes the reciprocal of the FP32 standard deviations;
    ``LanceWanVAE`` rounds a float64 reciprocal, which is one ULP away on some
    channels. That is enough to move every encoded first-frame and reference
    latent, and the transformer amplifies it.
    """

    from vllm_omni.diffusion.models.lance.wan_vae import _WAN22_LATENT_STD

    inv_std = 1.0 / torch.tensor(_WAN22_LATENT_STD, dtype=torch.float32, device="cpu")
    with torch.no_grad():
        vae._latent_inv_std.copy_(inv_std.to(vae._latent_inv_std))


class Magi2VideoPipeline(
    Magi2WeightsMixin,
    nn.Module,
    ProgressBarMixin,
    SupportsComponentDiscovery,
    DiffusionPipelineProfilerMixin,
    SupportImageInput,
    SupportAudioOutput,
):
    """Native MAGI-2 text / image / reference to video-and-audio pipeline.

    One pipeline instance is supported per worker process: initialization sets
    process-wide deterministic state.
    """

    supports_step_execution: ClassVar[bool] = True
    denoise_step_updates_state: ClassVar[bool] = True
    supports_request_cancellation: ClassVar[bool] = True
    supports_step_cancellation: ClassVar[bool] = True
    supports_step_cache_dit: ClassVar[bool] = True
    default_num_inference_steps: ClassVar[int] = MAGI2_GENERATION_CONFIG.num_inference_steps
    support_image_input: ClassVar[bool] = True
    support_audio_output: ClassVar[bool] = True
    audio_sample_rate: ClassVar[int] = MAGI2_AUDIO_SAMPLE_RATE
    # The startup warm-up would need the full eight-rank forward; skip it.
    dummy_run_num_frames: ClassVar[int] = 0
    _dit_modules: ClassVar[list[str]] = ["transformer"]
    _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
    _vae_modules: ClassVar[list[str]] = ["image_vae", "video_decoder", "audio_vae"]
    _moe_precision: str | None = None
    text_encoder: _Magi2StagedComponent | StreamedTextEncoder
    _flashinfer_packed: bool = False
    _npu_mx_packed: bool = False
    _sol2_warmup: bool = False
    _offload_plan: OffloadPlan = OffloadPlan(
        on_demand_component_paths=frozenset({"text_encoder", "image_vae", "video_decoder", "audio_vae"}),
        block_attrs={"transformer": ("block",)},
        resident_dit_paths=frozenset({"transformer"}),
    )

    def __init__(self, od_config: OmniDiffusionConfig, **kwargs: object) -> None:
        if kwargs:
            names = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected MAGI-2 pipeline initialization argument(s): {names}")
        super().__init__()
        if not od_config.model:
            raise ValueError("MAGI-2 requires od_config.model")
        self._sequence_parallel_size, rainfusion = _validate_base_topology(od_config)
        cache_gib = _pipeline_arg(od_config, "magi2_dlo_cache_gib", 0)
        if type(cache_gib) is not int or cache_gib < 0:
            raise ValueError("magi2_dlo_cache_gib must be a non-negative integer per worker")
        if cache_gib:
            platform = current_omni_platform
            if not (platform.is_cuda() or platform.is_npu() or platform.is_xpu() or platform.is_musa()):
                raise ValueError("magi2_dlo_cache_gib requires CUDA, NPU, XPU or MUSA")
            self._offload_plan = replace(self._offload_plan, mmap_cache_bytes=cache_gib * 1024**3)
        if od_config.step_execution or od_config.streaming_output:
            if (od_config.max_num_seqs or 1) != 1:
                raise ValueError("MAGI-2 step execution supports a single request. Set max_num_seqs=1.")
            if od_config.cache_backend not in (None, "none", "cache_dit"):
                raise ValueError("MAGI-2 step execution supports only cache_dit or no cache.")
        if current_omni_platform.device_type == "cpu" or not current_omni_platform.is_available():
            raise RuntimeError("MAGI-2 requires an accelerator")

        self.od_config = od_config
        self._offload_plan = resident_offload_plan(
            od_config,
            self._offload_plan,
            _pipeline_arg(od_config, "magi2_dlo_retain_resident", False),
            striped=_pipeline_arg(od_config, "magi2_dlo_striped", False),
        )
        self._hsdp_dp = od_config.parallel_config.hsdp_data_parallel
        self.device_str = f"{current_omni_platform.device_type}:{torch.accelerator.current_device_index()}"
        from .weight_loading import flashinfer_precision, nvfp4_stream_config

        stream = nvfp4_stream_config(od_config)
        packed_dense = stream.root / "dense" if stream is not None else None
        self.checkpoint_root = _resolve_checkpoint_root(str(od_config.model), packed_dense=packed_dense)
        dense_dir = packed_dense or Path(self.checkpoint_root) / MAGI2_TRANSFORMER_SUBFOLDER
        self.video_decoder_name = str(_pipeline_arg(od_config, "magi2_video_decoder", "turbo")).lower()
        if self.video_decoder_name not in _VIDEO_DECODERS:
            raise ValueError(f"magi2_video_decoder must be one of {_VIDEO_DECODERS}, got {self.video_decoder_name!r}")
        self.max_seconds = float(_pipeline_arg(od_config, "magi2_max_seconds", MAGI2_MAX_SECONDS))

        self.deterministic = torch.are_deterministic_algorithms_enabled() or _env_flag(
            _pipeline_arg(od_config, "magi2_deterministic"),
            default=bool(getattr(od_config, "fa_deterministic", False)),
        )
        self._moe_precision = flashinfer_precision(od_config) if stream is None else None
        if stream is not None or self._moe_precision is not None:
            if self.deterministic:
                raise ValueError("FlashInfer routing cannot be used with deterministic MAGI-2 inference")
            if self._moe_precision is not None:
                from .weight_loading import validate_flashinfer_moe

                validate_flashinfer_moe(od_config, self._moe_precision)
            if self._offload_plan.mmap_cache_bytes:
                raise ValueError("FlashInfer packed weights cannot use the BF16 checkpoint mmap cache")
            self._offload_plan = replace(self._offload_plan, component_backing={"transformer": BackingKind.PINNED})
        if self.deterministic and not torch.are_deterministic_algorithms_enabled():
            torch.use_deterministic_algorithms(True, warn_only=True)

        from .modeling import Magi2AttentionKernel, _npu_kernels_enabled

        parallel = od_config.parallel_config
        self._parallel_group = get_magi2_replica_group(int(parallel.data_parallel_size or 1))
        self._is_output_rank = self._parallel_group.rank == 0
        self._reference_degree, self._encoder_degree = _reference_degrees(od_config)
        self._encoder_group = None
        if self._encoder_degree > 1:
            from vllm_omni.diffusion.distributed.parallel_state import get_vae_encoder_group

            self._encoder_group = get_vae_encoder_group(self._encoder_degree)
        self._distributed_video_decode = parallel.vae_patch_parallel_size > 1
        self._vae_patch_parallel_size = int(parallel.vae_patch_parallel_size)
        self._vae_parallel_mode = str(getattr(parallel, "vae_parallel_mode", "tile"))
        self._text_encoder_tp = parallel.text_encoder_tp_size or 1
        self._encode_here = self._parallel_group.rank < self._text_encoder_tp
        large_device_memory = current_omni_platform.is_cuda() and current_omni_platform.get_device_total_memory(
            torch.accelerator.current_device_index()
        ) >= (200 << 30)
        keep_encoder_arg = _pipeline_arg(od_config, "magi2_keep_encoder", None)
        keep_codecs_arg = _pipeline_arg(od_config, "magi2_keep_codecs", None)
        self._keep_encoder = (
            (large_device_memory and stream is None) if keep_encoder_arg is None else _env_flag(keep_encoder_arg)
        )
        if stream is not None and self._keep_encoder:
            raise ValueError("Streamed MAGI-2 NVFP4 requires magi2_keep_encoder=false")
        self._keep_codecs = large_device_memory if keep_codecs_arg is None else _env_flag(keep_codecs_arg)
        from .attention_parallel import agree_enabled

        self._tile_turbo_decode = (
            self._distributed_video_decode
            and current_omni_platform.is_cuda()
            and not agree_enabled(self._parallel_group, large_device_memory)
        )
        self._overlap_inputs = current_omni_platform.is_cuda() and agree_enabled(
            self._parallel_group,
            not self.deterministic
            and not self._hsdp_dp
            and not od_config.step_execution
            and not od_config.streaming_output
            and self._reference_degree == self._encoder_degree == self._text_encoder_tp == 1,
        )
        window = _pipeline_arg(od_config, "magi2_sparse_window", 0)
        if rainfusion is not None:
            if self.deterministic or not _npu_kernels_enabled():
                raise ValueError("MAGI-2 RainFusion requires fused kernels with deterministic mode disabled")
            from .layers.npu.attention_ops import check_rainfusion_runtime

            check_rainfusion_runtime(rainfusion)
        if window and self.deterministic:
            raise ValueError("Disable magi2_sparse_window to use deterministic reference attention")
        from .layers.cuda.approx_attention import resolve_attention

        approximate = resolve_attention(
            getattr(od_config, "diffusion_attention_config", None), deterministic=self.deterministic, window=window
        )
        config = _base_transformer_config(od_config)
        config.validate()
        self.transformer = build_base_transformer(config, od_config)
        dense_patterns = _DENSE_WEIGHT_PATTERNS
        if self.transformer.int4_checkpoint is not None:
            self._offload_plan = self.transformer.int4_checkpoint.offload_plan(self._offload_plan)
            dense_patterns += self.transformer.int4_checkpoint.dense_keys
        if current_omni_platform.is_npu():
            from .layers.npu.mh_moe import enable_mhmoe_if_available

            enable_mhmoe_if_available(self.transformer)
            if self.transformer.config.moe.npu_precision_mode:
                backing = {**self._offload_plan.component_backing, "transformer": BackingKind.PINNED}
                self._offload_plan = replace(self._offload_plan, component_backing=backing)
        self.transformer.eval().requires_grad_(False)
        if approximate is not None:
            logger.warning("MAGI-2 approximate DiT self-attention enabled (%s)", approximate.__name__)
        if window:
            logger.warning("MAGI-2 approximate block-local video attention, radius %d tokens", window)
        if rainfusion is not None:
            logger.info(
                "MAGI-2 RainFusion %s with sink, precision=%s, inner_precise=%d, sparsity=%g",
                rainfusion.sparse_type,
                rainfusion.precision,
                rainfusion.inner_precise,
                rainfusion.sparsity,
            )
        if window or approximate is not None or rainfusion is not None:
            spec, _ = od_config.diffusion_attention_config.resolve_with_source("self")
            self._sol2_warmup = (
                isinstance(spec, AttentionSpec)
                and spec.backend.upper() == "SOL_ATTN2"
                and spec.sol_attn2_warmup is not False
            )
            if self._sol2_warmup:
                logger.info("MAGI-2 Sol-Attn2 keeps the first quarter of steps and first two layers dense")
            kernels = (m for m in self.transformer.modules() if isinstance(m, Magi2AttentionKernel))
            for index, module in enumerate(kernels):
                module.sparse_window = window
                module.approximate = None if self._sol2_warmup and index < 2 else approximate
                module.rainfusion_config = rainfusion

        root = Path(self.checkpoint_root)
        text_group = None
        if self._text_encoder_tp > 1:
            from vllm_omni.diffusion.distributed.parallel_state import get_text_encoder_tp_group

            text_group = get_text_encoder_tp_group(self._text_encoder_tp)
        text_encoder: nn.Module = nn.Identity()
        image_vae: nn.Module = nn.Identity()
        video_decoder: nn.Module = nn.Identity()
        audio_vae: nn.Module = nn.Identity()
        with torch.device("cpu"), set_default_torch_dtype(torch.float32):
            if self._encode_here:
                from .text_encoder import Magi2TextEncoder

                text_encoder = Magi2TextEncoder(str(root / "text_encoder"), dtype=torch.bfloat16)
                if text_group is not None:
                    from vllm_omni.diffusion.distributed.text_encoder_tp import shard_text_encoder

                    shard_text_encoder(text_encoder.model.language_model, text_group, gather_weights=True)
            local_rank = self._parallel_group.rank
            if local_rank < self._reference_degree * self._encoder_degree:
                from vllm_omni.diffusion.models.lance.wan_vae import LanceWanVAE

                image_vae = LanceWanVAE(str(root / "vae" / "Wan2.2_VAE.pth"), dtype=torch.float32, device="cpu")
                _use_reference_latent_scale(image_vae)
                if not self._is_output_rank:
                    image_vae.retain_encoder_only()
            if local_rank % self._encoder_degree == 0 and local_rank // self._encoder_degree < self._reference_degree:
                from .ear_vae import Magi2EarVAE

                audio_vae = Magi2EarVAE(
                    root / "ear_vae",
                    dense_dir / "audio_latent_stats.safetensors",
                    device="cpu",
                )
                if not self._is_output_rank:
                    audio_vae.retain_encoder_only()
            if self.video_decoder_name == "turbo" and (self._is_output_rank or self._distributed_video_decode):
                from .turbo_vae import Magi2TurboVAEDecoder

                video_decoder = Magi2TurboVAEDecoder(
                    root / "turbo_vae" / "config.json",
                    root / "turbo_vae" / "model.safetensors",
                    device="cpu",
                    dtype=torch.bfloat16,
                    fused_rms_norm=not self.deterministic and current_omni_platform.is_cuda(),
                    reference_scale=self.deterministic,
                )
        placement = execution_offload_facts(od_config)
        pin_memory = placement.pin_memory
        if stream is not None:
            from .streamed_encoder import StreamedTextEncoder

            self.text_encoder = StreamedTextEncoder(
                text_encoder, self.device_str, pin_memory=pin_memory, keep_checkpoint_views=placement.layerwise
            )
        else:
            self.text_encoder = _Magi2StagedComponent(text_encoder, self.device_str, pin_memory=pin_memory)
        self.image_vae = _Magi2StagedComponent(image_vae, self.device_str, pin_memory=pin_memory)
        self.video_decoder = _Magi2StagedComponent(video_decoder, self.device_str, pin_memory=pin_memory)
        self.audio_vae = _Magi2StagedComponent(audio_vae, self.device_str, pin_memory=pin_memory)

        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=str(dense_dir.parent),
                subfolder=dense_dir.name,
                revision=None,
                prefix="transformer.",
                fall_back_to_pt=False,
                weight_name_patterns=dense_patterns,
            )
        ]
        self.setup_diffusion_pipeline_profiler(
            profiler_targets=[
                "_shared_conditions"
                if self._reference_degree * self._encoder_degree > 1
                or (self._overlap_inputs and self._parallel_group.world_size > 1)
                else "_encode_conditions",
                "_denoise",
                "_decode_video",
                "_decode_audio",
            ],
            enable_diffusion_pipeline_profiler=bool(getattr(od_config, "enable_diffusion_pipeline_profiler", False)),
        )

    @property
    def vae(self) -> nn.Module:
        return self.video_decoder.module if self._distributed_video_decode else self.image_vae.module

    def setup_compile(self) -> None:
        """Keep the transformer eager.

        Its layers are dominated by the FlashAttention and MoE kernels and by
        the collectives between ranks; the generic whole-module compile of the
        model runner does not apply to them.
        """

        logger.info("MAGI-2 runs its transformer eagerly; torch.compile is not applied.")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the dense tensors from ``weights`` and this rank's expert rows from the checkpoint directory."""

        plan = self._offload_plan
        controller = getattr(self, "_dlo_residency_controller", None)
        if controller is not None and (plan.retain_resident_storage or plan.mmap_cache_bytes):
            raise RuntimeError("Disable DLO before changing retained or cached MAGI-2 weights")
        if self._flashinfer_packed:
            raise RuntimeError("Restart the worker before changing FlashInfer MAGI-2 weights")
        if self._npu_mx_packed:
            raise RuntimeError("Restart the worker before changing NPU MX MAGI-2 weights")
        prefix = "transformer."

        def stripped_weights():
            for name, tensor in weights:
                if not name.startswith(prefix):
                    raise ValueError(f"Unexpected MAGI-2 checkpoint key {name!r}")
                yield name[len(prefix) :], tensor

        started = time.perf_counter()
        streaming = self.transformer.nvfp4_stream is not None
        loaded = self.transformer.load_weights(
            stripped_weights(),
            expert_checkpoint_dir=None if streaming else str(Path(self.checkpoint_root) / MAGI2_TRANSFORMER_SUBFOLDER),
        )
        if streaming:
            self._flashinfer_packed = True
        elif self._moe_precision is not None:
            from .weight_loading import prepare_flashinfer_moe

            self._flashinfer_packed = True
            prepare_flashinfer_moe(self.transformer, self._moe_precision, device=torch.device(self.device_str))
        elif self.transformer.config.moe.npu_precision_mode:
            from .layers.npu import linear_quant as npu_linear_quant
            from .layers.npu import mh_moe_quant as npu_moe_quant

            npu_moe_quant.finalize_mhmoe_weights(self.transformer)
            npu_linear_quant.finalize_mx_projections(self.transformer)
            self._npu_mx_packed = True
        logger.info(
            "MAGI-2 rank %d loaded %d transformer tensors in %.1f s",
            self._parallel_group.rank,
            len(loaded),
            time.perf_counter() - started,
        )
        return {prefix + name for name in loaded}

    # -- staging and rank communication -------------------------------------

    @contextmanager
    def _component_on_device(self, component: _Magi2StagedComponent | StreamedTextEncoder):
        swapped = self._make_room_for_encoder() if component is self.text_encoder else None
        try:
            component.load_to_device()
            try:
                yield component.module
            finally:
                keep = self._keep_encoder if component is self.text_encoder else self._keep_codecs
                if not keep:
                    component.offload_to_cpu()
        finally:
            if swapped is not None:
                swapped.load()

    _encoder_swap: PinnedModuleStager | None = None

    def _make_room_for_encoder(self) -> PinnedModuleStager | None:
        """Move just enough trailing DiT layers to the host when the encoder does not fit beside them."""
        if not current_omni_platform.is_xpu() or self._keep_encoder or self._hsdp_dp:
            return None
        placement = execution_offload_facts(self.od_config)
        if placement.enabled:
            return None
        if self._encoder_swap is not None:
            self._encoder_swap.offload()
            return self._encoder_swap

        def prepare(module: nn.Module) -> None:
            if getattr(module, "online_mxfp8", False):
                module.pack_mxfp8_experts()

        self._encoder_swap = stage_for_component(
            self.transformer.block.layers,
            self.text_encoder.module,
            torch.device(self.device_str),
            _ENCODER_HEADROOM_BYTES,
            pin_memory=placement.pin_memory,
            prepare=prepare,
        )
        return self._encoder_swap

    def _broadcast_object(self, value: Any) -> Any:
        """Rank 0's ``value`` on every rank."""

        group = self._parallel_group
        if group.world_size == 1:
            return value
        holder = [value if group.rank == 0 else None]
        dist.broadcast_object_list(
            holder,
            src=dist.get_global_rank(group.group, 0),
            group=group.group,
            device=torch.device(self.device_str),
        )
        return holder[0]

    def _first_frame_pixels(self, image: Any, width: int, height: int) -> torch.Tensor:
        """Match the reference first-frame rounding before the deterministic encode."""

        return self._first_frame_tensor(prepare_first_frame(image, width, height))

    def _first_frame_tensor(self, frame: np.ndarray) -> torch.Tensor:
        pixels = torch.from_numpy(frame.astype(np.float32) / 255.0)
        # The reference rounds the pixels to bf16 before the fp32 encode.
        pixels = (2.0 * pixels.permute(2, 0, 1) - 1.0).to(self.device_str, torch.bfloat16)
        return pixels[None, :, None].float()

    def _reference_pixels(self, frames: np.ndarray) -> torch.Tensor:
        """Prepare reference input for the visual encoder."""

        pixels = torch.as_tensor(frames).to(self.device_str).permute(3, 0, 1, 2).unsqueeze(0)
        pixels = pixels.to(torch.float32).div_(127.5).sub_(1)
        return pixels

    def _encode_conditions(self, prompt: str, media: _RequestMedia, width: int, height: int) -> dict[str, Any]:
        """Everything the denoising needs from the request, on the host."""

        groups = build_reference_groups(
            media.images,
            media.videos,
            media.audios,
            media.spec,
            first_frame=media.first_frame,
        )
        images, videos, audios, parents, own_track = split_groups(groups)

        text = media.text_features
        overlap = (
            getattr(self, "_overlap_inputs", False)
            and text is None
            and bool(media.images or videos or audios)
            and all(isinstance(x, (str, os.PathLike)) for x in media.images)
            and len(media.images) <= 3
            and len(videos) <= 1
            and len(audios) <= 4
        )
        with ThreadPoolExecutor(max_workers=3) if overlap else nullcontext() as pool:

            def load(fn: Callable[..., np.ndarray], *args: Any, **kwargs: Any) -> Callable[[], np.ndarray]:
                """Preserve submission order even when independent file reads finish out of order."""
                task = partial(fn, *args, **kwargs)
                future = _try_prefetch(pool, task) if pool is not None else None
                return future.result if future is not None else task

            first = (
                load(prepare_first_frame, media.images[media.first_frame], width, height)
                if media.first_frame is not None
                else None
            )
            pictures = [load(prepare_reference_image, x) for x in images]
            clips = [load(prepare_reference_video, x) for x in videos]
            tracks = [load(load_reference_audio, path, own_track=own) for path, own in zip(audios, own_track)]
            if text is None:
                with self._component_on_device(self.text_encoder) as text_encoder:
                    text = text_encoder.encode(prompt, groups)
        conditions: dict[str, Any] = {
            "text": text.cpu(),
            "audio_parents": parents,
            "first_frame": None,
            "ref_audios": [],
            "ref_images": [],
            "ref_videos": [],
        }
        if media.first_frame is not None or images or videos:
            with self._component_on_device(self.image_vae) as vae:

                def encode(pixels: torch.Tensor) -> torch.Tensor:
                    return vae.encode_video(pixels, use_sample=False)[0].float().cpu()

                if first is not None:
                    conditions["first_frame"] = encode(self._first_frame_tensor(first()))
                conditions["ref_images"] = [encode(self._reference_pixels(read())) for read in pictures]
                conditions["ref_videos"] = [encode(self._reference_pixels(read())) for read in clips]
        if audios:
            with self._component_on_device(self.audio_vae) as audio_vae:
                conditions["ref_audios"] = [audio_vae.encode(torch.from_numpy(read())).float().cpu() for read in tracks]
        return conditions

    @contextmanager
    def _agree_stage(self, stage: str, group: GroupCoordinator | None = None):
        """Propagate local failures before a peer can start its next collective."""
        if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
            yield
            return
        from vllm_omni.diffusion.distributed.parallel_state import get_world_group

        coordinator = group if group is not None else get_world_group()
        error = None
        try:
            yield
        except Exception as exc:
            error = exc
        errors: list[tuple[str, bool] | None] = [None] * coordinator.world_size
        local = None if error is None else (str(error), isinstance(error, OmniClientError))
        with torch.inference_mode(False):
            dist.all_gather_object(errors, local, group=coordinator.cpu_group)
        for rank, info in enumerate(errors):
            if info is not None:
                if rank == coordinator.rank_in_group and error is not None:
                    raise error
                message, client_error = info
                error_cls = OmniClientError if client_error else RuntimeError
                raise error_cls(f"MAGI-2 {stage} failed on rank {rank}: {message}")

    def _parallel_text(self, prompt: str, media: _RequestMedia) -> torch.Tensor | None:
        from vllm_omni.diffusion.distributed.parallel_state import get_text_encoder_tp_group

        tp_group = get_text_encoder_tp_group(self._text_encoder_tp)
        features, text = None, None
        with ExitStack() as stack:
            with self._agree_stage("prepare text"):
                if self._encode_here:
                    encoder = stack.enter_context(self._component_on_device(self.text_encoder))
                if self._is_output_rank:
                    groups = build_reference_groups(
                        media.images, media.videos, media.audios, media.spec, first_frame=media.first_frame
                    )
                    features = encoder.prepare_features(prompt, groups)
            with self._agree_stage("encode text"):
                if self._encode_here:
                    shared = tp_group.broadcast_tensor_dict(features, src=0)
                    assert shared is not None
                    text = encoder.encode_prepared(shared)
        return text

    def _encode_visual_group(self, vae: nn.Module, pixels: torch.Tensor | None) -> torch.Tensor | None:
        """Distribute one visual input from its owner. Only the owner receives the final latent."""
        group = self._encoder_group
        if group is None:
            assert pixels is not None
            return vae.encode_video(pixels, use_sample=False)

        from .vae_parallel import encode_parallel

        with torch.inference_mode(False):
            shape = group.broadcast_object(tuple(pixels.shape) if pixels is not None else None)
        with self._agree_stage("allocate visual input", group):
            if pixels is None:
                pixels = torch.empty(shape, device=self.device_str, dtype=torch.float32)
            else:
                pixels = pixels.contiguous()
        dist.broadcast(pixels, src=group.ranks[0], group=group.device_group)
        return encode_parallel(vae, pixels, group)

    def _distributed_conditions(self, prompt: str, media: _RequestMedia, width: int, height: int) -> dict[str, Any]:
        """Plan once on rank zero. Broadcast only indices, paths and track ownership."""
        from vllm_omni.diffusion.distributed.parallel_state import get_world_group

        world = get_world_group()
        group = self._encoder_group
        plan = None
        groups = []
        with self._agree_stage("reference plan"):
            if self._is_output_rank:
                groups = build_reference_groups(
                    list(range(len(media.images))),
                    media.videos,
                    media.audios,
                    media.spec,
                    first_frame=media.first_frame,
                )
                indices, videos, audios, parents, own_track = split_groups(groups)
                tasks = plan_references(
                    degree=self._reference_degree,
                    images=len(indices),
                    videos=len(videos),
                    audios=len(audios),
                    first_frame=media.first_frame is not None,
                    video_seconds=[media_seconds(path) for path in videos],
                )
                plan = (tasks, indices, videos, audios, parents, own_track)
                for entry in groups:
                    if "image" in entry:
                        entry["image"] = media.images[entry["image"]]
        with torch.inference_mode(False):
            tasks, indices, videos, audios, parents, own_track = world.broadcast_object(plan)
        rank = self._parallel_group.rank
        owner, lane = divmod(rank, self._encoder_degree)
        jobs = [task for task in tasks if task.owner == owner]
        local: dict[ReferenceTask, torch.Tensor] = {}
        text = media.text_features if self._is_output_rank else None
        with self._agree_stage("reference encode"):
            with ExitStack() as stack:
                with self._agree_stage("stage visual encoder", group) if group is not None else nullcontext():
                    if self._is_output_rank and text is None:
                        with self._component_on_device(self.text_encoder) as encoder:
                            text = encoder.encode(prompt, groups)
                    if any(task.kind != "audio" for task in jobs):
                        vae = stack.enter_context(self._component_on_device(self.image_vae))
                for task in jobs:
                    if task.kind == "audio":
                        continue
                    with self._agree_stage("prepare reference pixels", group) if group is not None else nullcontext():
                        pixels = None
                        if lane == 0:
                            if task.kind == "first_frame":
                                assert media.first_frame is not None
                                pixels = self._first_frame_pixels(media.images[media.first_frame], width, height)
                            elif task.kind == "image":
                                pixels = self._reference_pixels(
                                    prepare_reference_image(media.images[indices[task.index]])
                                )
                            else:
                                pixels = self._reference_pixels(prepare_reference_video(videos[task.index]))
                    latent = self._encode_visual_group(vae, pixels)
                    if lane == 0:
                        assert latent is not None
                        local[task] = latent[0].float()
                    del pixels, latent
            if lane == 0 and any(task.kind == "audio" for task in jobs):
                with self._component_on_device(self.audio_vae) as audio_vae:
                    for task in jobs:
                        if task.kind == "audio":
                            i = task.index
                            samples = load_reference_audio(audios[i], own_track=own_track[i])
                            local[task] = audio_vae.encode(torch.from_numpy(samples)).float()
        return exchange_conditions(
            tasks,
            local,
            text=text,
            audio_parents=parents,
            group=self._parallel_group,
            cpu_group=world.cpu_group,
            group_size=self._encoder_degree,
            device=self.device_str,
        )

    def _shared_conditions(self, prompt: str, media: _RequestMedia, width: int, height: int) -> dict[str, Any]:
        """Share conditions across the denoising ranks, with serial encoding by default.

        A request rank 0 cannot encode (an unreadable reference, a prompt that
        is too long) must fail on every rank: the others would otherwise wait
        for the conditions forever.
        """

        if getattr(self, "_text_encoder_tp", 1) > 1:
            media.text_features = self._parallel_text(prompt, media)
        if getattr(self, "_reference_degree", 1) > 1 or getattr(self, "_encoder_degree", 1) > 1:
            return self._distributed_conditions(prompt, media, width, height)
        if getattr(self, "_overlap_inputs", False) and self._parallel_group.world_size > 1:
            from vllm_omni.diffusion.distributed.parallel_state import get_world_group

            text_only = not (media.images or media.videos or media.audios)
            with torch.inference_mode(False):
                text_only = get_world_group().broadcast_object(text_only if self._is_output_rank else None)
            if text_only:
                return self._distributed_conditions(prompt, media, width, height)
        payload: dict[str, Any] | None = None
        failure: BaseException | None = None
        if self._is_output_rank:
            try:
                payload = self._encode_conditions(prompt, media, width, height)
            except Exception as exc:  # noqa: BLE001 - re-raised on every rank below
                failure = exc
                payload = {"error": str(exc), "client_error": isinstance(exc, OmniClientError)}
        payload = self._broadcast_object(payload)
        if payload is None:
            raise RuntimeError("the MAGI-2 output rank did not broadcast its conditions")
        if "error" in payload:
            if failure is not None:
                raise failure
            error_type = OmniClientError if payload["client_error"] else RuntimeError
            raise error_type(payload["error"])
        return payload

    # -- every rank: denoising ------------------------------------------------

    def _prepare_edit(
        self,
        media: _RequestMedia,
        grid: tuple[int, int, int],
        audio_len: int,
        cfg: Magi2GenerationConfig = MAGI2_GENERATION_CONFIG,
    ) -> tuple[editing.LatentEdit | None, editing.RestoreSource | None]:
        if media.edit is None:
            return None, None

        def encode_video(frames: np.ndarray) -> torch.Tensor:
            with self._component_on_device(self.image_vae) as vae:
                return vae.encode_video(self._reference_pixels(frames), use_sample=False)[0]

        def encode_audio(pcm: torch.Tensor) -> torch.Tensor:
            with self._component_on_device(self.audio_vae) as vae:
                return vae.encode(pcm)

        video = audio = restore = None
        with self._agree_stage("encode edit sources"):
            if self._is_output_rank:
                video, audio, restore = media.edit.encode(
                    grid,
                    audio_len,
                    first_frame=media.first_frame is not None,
                    encode_video=encode_video,
                    encode_audio=encode_audio,
                    cfg=cfg,
                )
        video, audio = self._broadcast_object((video, audio))
        with self._agree_stage("stage edit latents"):
            return editing.LatentEdit.stage(video, audio, self.device_str), restore

    def _prepare_denoise(
        self,
        conditions: Mapping[str, Any],
        *,
        grid: tuple[int, int, int],
        audio_len: int,
        seed: int,
        initial_noise: Future[torch.Tensor] | None = None,
        cfg: Magi2GenerationConfig = MAGI2_GENERATION_CONFIG,
    ) -> tuple[Magi2Sequence, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        device = self.device_str

        def on_device(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
            return [tensor.to(device) for tensor in tensors]

        references = Magi2References(
            audios=on_device(conditions["ref_audios"]),
            images=on_device(conditions["ref_images"]),
            videos=on_device(conditions["ref_videos"]),
            audio_parents=list(conditions["audio_parents"]),
        )
        sequence = Magi2Sequence(
            cfg,
            grid=grid,
            audio_len=audio_len,
            text=conditions["text"].to(device),
            refs=references,
            device=device,
            world_size=self._sequence_parallel_size,
        )
        if self._is_output_rank:
            logger.info("MAGI-2 sequence: %d tokens (%d rows with padding)", sequence.valid, sequence.total)
        first_frame = conditions["first_frame"]
        # Draw order is parity-critical: each stream has its own generator.
        video = (
            initial_noise.result()
            if initial_noise is not None
            else sample_noise((1, cfg.video_latent_channels, *grid), seed=seed, stream=_NOISE_STREAMS[0])
        )[0]
        audio = sample_noise((1, audio_len, cfg.audio_latent_channels), seed=seed, stream=_NOISE_STREAMS[1])[0]
        return (
            sequence,
            video.to(device),
            audio.to(device),
            None if first_frame is None else first_frame.to(device),
        )

    @contextmanager
    def _resident_layers(self):
        """Unbind resident blocks before decode. Opt-in immutable backing survives until shutdown."""
        controller = getattr(self, "_dlo_residency_controller", None)
        if controller is None or getattr(controller, "has_resident_layers", True) is False:
            yield
            return
        try:
            with self._agree_stage("load resident layers"):
                controller.load_resident_layers()
        except BaseException:
            controller.offload_resident_layers(release_storage=True)
            raise
        try:
            yield
        finally:
            controller.offload_resident_layers()

    def _denoise(
        self,
        conditions: Mapping[str, Any],
        *,
        grid: tuple[int, int, int],
        audio_len: int,
        seed: int,
        steps: int,
        initial_noise: Future[torch.Tensor] | None = None,
        edit: editing.LatentEdit | None = None,
        cfg: Magi2GenerationConfig = MAGI2_GENERATION_CONFIG,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        with self._agree_stage("prepare denoising"):
            sequence, video, audio, first_frame = self._prepare_denoise(
                conditions, grid=grid, audio_len=audio_len, seed=seed, initial_noise=initial_noise, cfg=cfg
            )
        with self._resident_layers(), self.progress_bar(total=steps) as progress:
            sequence.dense_attention = self._sol2_warmup

            def on_step(index: int) -> None:
                sequence.dense_attention = self._sol2_warmup and 4 * (index + 1) < steps
                progress.update()

            return denoise(
                lambda *args: sequence.forward(self.transformer, *args),
                video=video,
                audio=audio,
                first_frame=first_frame,
                steps=steps,
                video_shift=cfg.shift,
                audio_shift=cfg.audio_shift,
                on_step=on_step,
                edit=edit,
            )

    # -- rank 0: decoders -----------------------------------------------------

    def _decode_outputs(
        self,
        video: torch.Tensor,
        audio: torch.Tensor,
        restore: editing.RestoreSource | None = None,
        *,
        tail: int = 1,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        with self._agree_stage("video decode"):
            frames = self._decode_video(video, tail=tail)
        check_request_cancellation(synchronize=True)
        with self._agree_stage("audio decode"):
            waveform = self._decode_audio(audio)
            if restore is not None:
                assert frames is not None and waveform is not None
                frames = restore.restore(frames, waveform)
        check_request_cancellation(synchronize=True)
        return frames, waveform

    def _configure_turbo_video_decoder(self, decoder: torch.nn.Module) -> None:
        """Use one Turbo VAE tile policy for the entire decode group."""
        if not hasattr(decoder, "distributed_executor"):
            decoder.init_distributed()
        if self._tile_turbo_decode:
            decoder.use_tiling = True
            decoder.set_parallel_size(self._vae_patch_parallel_size, mode=self._vae_parallel_mode)
        else:
            decoder.use_tiling = False
            decoder.distributed_executor.release_cache_before_gather = False
            decoder.distributed_executor.parallel_size = 1

    def _decode_video(self, latent: torch.Tensor, *, tail: int = 1) -> np.ndarray | None:
        """``[C, T, H, W]`` latent -> ``[T' + tail, H', W', 3]`` uint8."""

        if not self._is_output_rank and not self._distributed_video_decode:
            return None
        if self.video_decoder_name == "turbo":
            with ExitStack() as stack:
                with self._agree_stage("stage Turbo decoder") if self._distributed_video_decode else nullcontext():
                    decoder = stack.enter_context(self._component_on_device(self.video_decoder))
                    inputs = latent[None].to(self.device_str, torch.bfloat16)
                    if self._distributed_video_decode and inputs.is_cuda and current_omni_platform.is_cuda():
                        self._configure_turbo_video_decoder(decoder)
                decoded = decoder.decode(inputs)
                if not self._is_output_rank:
                    return None
                video = decoded[0]
        else:
            with self._component_on_device(self.image_vae) as vae:
                video = vae.decode_video(latent[None].to(self.device_str, torch.float32))[0]
        return _video_to_host(video, pin_memory=execution_offload_facts(self.od_config).pin_memory, tail=tail)

    def _decode_audio(self, latent: torch.Tensor) -> np.ndarray | None:
        """``[A, 64]`` latent -> ``[S, 2]`` float32 waveform at 44.1 kHz."""

        if not self._is_output_rank:
            return None
        with self._component_on_device(self.audio_vae) as audio_vae:
            return audio_vae.decode(latent.to(self.device_str)).T.float().cpu().numpy()

    # -- request --------------------------------------------------------------

    @torch.no_grad()
    def _generate(
        self,
        *,
        prompt: str,
        media: _RequestMedia,
        width: int,
        height: int,
        seconds: float,
        seed: int,
        steps: int,
        fps: float = MAGI2_FPS,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        cfg = replace(MAGI2_GENERATION_CONFIG, fps=fps)
        video_len, audio_len = latent_lengths(seconds, cfg)
        grid = (video_len, height // cfg.video_vae_stride[1], width // cfg.video_vae_stride[2])
        if self._is_output_rank:
            logger.info(
                "MAGI-2 request: %dx%d at %g fps, %d video / %d audio latents, %d steps, seed %d",
                width,
                height,
                cfg.fps,
                video_len,
                audio_len,
                steps,
                seed,
            )
        initial_noise = None
        if getattr(self, "_hsdp_dp", False):
            with self._agree_stage("HSDP-DP encode"):
                conditions = self._shared_conditions(prompt, media, width, height)
        elif getattr(self, "_overlap_inputs", False):
            with ThreadPoolExecutor(max_workers=1) as pool:
                with self._agree_stage("schedule request noise"):
                    initial_noise = _try_prefetch(
                        pool,
                        partial(
                            sample_noise, (1, cfg.video_latent_channels, *grid), seed=seed, stream=_NOISE_STREAMS[0]
                        ),
                    )
                conditions = self._shared_conditions(prompt, media, width, height)
        else:
            conditions = self._shared_conditions(prompt, media, width, height)
        edit, restore = self._prepare_edit(media, grid, audio_len, cfg)
        check_request_cancellation()
        video, audio = self._denoise(
            conditions,
            grid=grid,
            audio_len=audio_len,
            seed=seed,
            steps=steps,
            initial_noise=initial_noise,
            edit=edit,
            cfg=cfg,
        )
        del conditions, edit
        check_request_cancellation(synchronize=True)
        return self._decode_outputs(video, audio, restore, tail=cfg.tail_frames)

    def _resolve_request(
        self, raw_prompt: OmniPromptType | None, sampling: OmniDiffusionSamplingParams
    ) -> _GenerationRequest:
        if isinstance(raw_prompt, str):
            prompt = raw_prompt
            multimodal: Mapping[str, object] = {}
        elif isinstance(raw_prompt, Mapping):
            prompt = str(raw_prompt.get("prompt") or "")
            multimodal = raw_prompt.get("multi_modal_data") or {}
        else:
            raise OmniClientError(f"Unsupported MAGI-2 prompt type: {type(raw_prompt).__name__}")
        if not prompt.strip():
            raise OmniClientError("MAGI-2 requires a non-empty prompt")
        if not isinstance(multimodal, Mapping):
            raise OmniClientError("MAGI-2 multi_modal_data must be a mapping")

        num_outputs = int(getattr(sampling, "num_outputs_per_prompt", 1) or 1)
        if num_outputs != 1:
            raise OmniClientError(f"MAGI-2 supports exactly one output per prompt; got {num_outputs}")
        extra = sampling.extra_args or {}
        _, width, height = _resolve_size(sampling, extra)
        region = None
        if "edit_region" in extra:
            region = editing.EditRegion.parse(extra["edit_region"], (width, height))
            width, height = region.model_size
        media = _resolve_media(multimodal, extra, region=region)
        if media.edit is not None and getattr(self, "_hsdp_dp", False):
            raise OmniClientError("MAGI-2 latent-mask editing requires a single HSDP data replica")
        fps = _resolve_fps(sampling, extra)
        seconds = _resolve_seconds(sampling, extra, self.max_seconds, fps=fps)
        requested_steps = sampling.num_inference_steps
        steps = MAGI2_GENERATION_CONFIG.num_inference_steps if requested_steps is None else int(requested_steps)
        if steps <= 0:
            raise OmniClientError("MAGI-2 inference steps must be positive")
        requested_deterministic = extra.get("deterministic")
        if requested_deterministic is not None and _env_flag(requested_deterministic) != self.deterministic:
            raise OmniClientError(
                "MAGI-2 deterministic mode is fixed at worker startup; restart "
                "with magi2_deterministic set to the requested value."
            )
        seed = _resolve_request_seed(sampling)

        return _GenerationRequest(prepare_prompt(prompt), media, width, height, seconds, seed, steps, fps)

    @staticmethod
    def _output(
        video: np.ndarray | None,
        audio: np.ndarray | None,
        *,
        stage_durations: dict[str, float] | None = None,
        peak_memory_mb: float = 0.0,
        fps: float = MAGI2_FPS,
    ) -> DiffusionOutput:
        video_metadata: dict[str, float | list[int]] = {"fps": fps}
        if video is not None:
            video_metadata["frame_counts"] = [int(video.shape[0])]
        audio_metadata = {"sample_rate": MAGI2_AUDIO_SAMPLE_RATE}
        if audio is not None:
            audio_metadata["num_frames"] = audio.shape[0]
        return DiffusionOutput(
            output={
                "payload": {"video": video, "audio": audio},
                "metadata": {
                    "video": video_metadata,
                    "audio": audio_metadata,
                },
            },
            stage_durations=stage_durations or {},
            peak_memory_mb=peak_memory_mb,
        )

    def prepare_encode(self, state: StepRequestState) -> StepRequestState:
        """Prepare one jointly denoised clip without retaining request state on the pipeline."""
        with self._agree_stage("step request"):
            if state.sampling.step_index not in (None, 0):
                raise OmniClientError("MAGI-2 step execution must start at step zero.")
            request = self._resolve_request(state.prompt, state.sampling)
            cfg = replace(MAGI2_GENERATION_CONFIG, fps=request.fps)
            frames, audio_len = latent_lengths(request.seconds, cfg)
            grid = (frames, request.height // cfg.video_vae_stride[1], request.width // cfg.video_vae_stride[2])
        conditions = self._shared_conditions(request.prompt, request.media, request.width, request.height)
        edit, restore = self._prepare_edit(request.media, grid, audio_len, cfg)
        with self._agree_stage("prepare denoising step"):
            sequence, video, audio, first_frame = self._prepare_denoise(
                conditions, grid=grid, audio_len=audio_len, seed=request.seed, cfg=cfg
            )
            schedule = Magi2EulerSchedule.create(request.steps, cfg.shift, cfg.audio_shift, video.device)
            state.timesteps = schedule.video_ts[:-1]
            state.latents = video.unsqueeze(0)
            state.do_true_cfg = False
            state.step_index = 0
            state.extra["magi2"] = _Magi2Step(sequence, audio, first_frame, schedule, edit, restore)
        return state

    def denoise_step(
        self, input_batch: InputBatch, *, states: Sequence[StepRequestState] | None = None
    ) -> dict[str, Exception | None]:
        """Commit both streams together using the runner's sampling-step protocol."""
        active = input_batch.states if states is None else states
        if len(active) != 1:
            raise OmniClientError("MAGI-2 supports one active step request; set max_num_seqs=1.")
        state = active[0]
        if state.latents is None or state.denoise_completed:
            raise RuntimeError("MAGI-2 cannot advance an unprepared or completed step request")
        step: _Magi2Step = state.extra["magi2"]
        check_request_cancellation()
        if state.step_index == 0:
            step.resident.enter_context(self._resident_layers())
        step.sequence.dense_attention = self._sol2_warmup and 4 * state.step_index < len(step.schedule.video_delta)
        video, audio = step.schedule.advance(
            lambda *args: step.sequence.forward(self.transformer, *args),
            state.step_index,
            state.latents[0],
            step.audio,
            step.first_frame,
            step.edit,
        )
        state.latents = video.unsqueeze(0)
        step.audio = audio
        state.step_index += 1
        return {state.request_id: None}

    def post_decode(self, state: StepRequestState) -> DiffusionOutput:
        if state.latents is None or not state.denoise_completed:
            raise RuntimeError("MAGI-2 cannot decode an unfinished step request")
        check_request_cancellation(synchronize=True)
        step = state.extra.pop("magi2")
        step.resident.close()
        audio, restore, cfg = step.audio, step.restore, step.sequence.cfg
        del step
        return self._output(*self._decode_outputs(state.latents[0], audio, restore, tail=cfg.tail_frames), fps=cfg.fps)

    def _clear_dit_residuals(self) -> None:
        """Release Cache-DiT buffers while retaining the installed block hooks."""
        if getattr(self, "_cache_dit_targets", None):
            import cache_dit

            cache_dit.refresh_context(self.transformer.block)

    def release_step_request(self, state: StepRequestState) -> None:
        """Idempotent cleanup on completion, abort, or a failed model call."""
        step = state.extra.pop("magi2", None)
        if step is not None:
            step.resident.close()
        if state.timesteps is not None:
            self._clear_dit_residuals()
        state.latents = None
        state.timesteps = None

    def forward(self, req: DiffusionRequestBatch) -> DiffusionOutput:
        if req.num_reqs != 1:
            raise OmniClientError("MAGI-2 currently supports one request at a time")
        with self._agree_stage("request"):
            request = self._resolve_request(req.prompts[0], req.sampling_params)
        if getattr(self, "_hsdp_dp", False):
            from vllm_omni.diffusion.distributed.parallel_state import get_world_group

            world = get_world_group()
            with torch.inference_mode(False):
                counts = [None] * world.world_size
                dist.all_gather_object(counts, request.steps, group=world.cpu_group)
            if len(set(counts)) > 1:
                raise OmniClientError("MAGI-2 HSDP-DP requests must use the same number of denoising steps")

        device_index = torch.accelerator.current_device_index()
        # Sampling reserved memory is qualification instrumentation, not part
        # of ordinary serving: it starts only with the pipeline profiler.
        profiling = bool(getattr(self, "enable_diffusion_pipeline_profiler", False))
        monitor = _PeakReservedMonitor(device_index) if profiling else None
        monitor_started = False
        started = time.perf_counter()
        try:
            if monitor is not None:
                monitor.start()
                monitor_started = True
            video, audio = self._generate(
                prompt=request.prompt,
                media=request.media,
                width=request.width,
                height=request.height,
                seconds=request.seconds,
                seed=request.seed,
                steps=request.steps,
                fps=request.fps,
            )
            torch.accelerator.synchronize()
        except Exception:
            self._clear_dit_residuals()
            raise
        finally:
            if monitor_started:
                monitor.stop()
        elapsed = time.perf_counter() - started

        peak_memory_mb = monitor.peak_bytes / 1024**2 if monitor is not None else 0.0
        if monitor is not None and self._parallel_group.world_size > 1:
            peak = torch.tensor(peak_memory_mb, device=self.device_str)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX, group=self._parallel_group.group)
            peak_memory_mb = float(peak.item())

        stage_durations = {"magi2_e2e": elapsed}
        if profiling:
            stage_durations.update(self.stage_durations)

        return self._output(
            video, audio, stage_durations=stage_durations, peak_memory_mb=peak_memory_mb, fps=request.fps
        )


__all__ = [
    "MAGI2_MODEL_ID",
    "Magi2VideoPipeline",
    "get_magi2_video_pre_process_func",
    "get_magi2_video_post_process_func",
]

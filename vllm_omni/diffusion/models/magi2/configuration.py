# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright (c) 2026 SandAI. All Rights Reserved.

"""Native configuration for the released MAGI-2 checkpoint (``sand-ai/MAGI-2``).

The defaults mirror ``configs/magi2.json`` of SandAI's MAGI-2 inference code.
MAGI-2 is a different network from MAGI-2 Preview (see
``configuration_magi2.py``): twice the width, grouped-query attention, a
projected multi-head MoE, one fused mHC projection per branch and a distilled
16-step sampler without classifier-free guidance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Magi2MoEConfig:
    """Multi-head MoE: the hidden is split into heads, each routed to ``top_k`` of its own experts."""

    num_heads: int = 16
    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    layers: tuple[int, ...] = tuple(range(2, 38))
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    # Width the hidden is projected to before the routed experts; None keeps hidden_size.
    split_merge_intermediate_size: int | None = 8192
    online_fp8: bool = False
    online_mxfp8: bool = False
    stage_experts_on_cpu: bool = False
    # Maximum rows per NPU expert call after head exchange. Zero disables chunking.
    chunk_rows: int = 250_000
    offline_fp8_block128: bool = False
    npu_precision_mode: str | None = None
    offline_fp8_rowwise: bool = False

    def __post_init__(self) -> None:
        if self.offline_fp8_rowwise and (
            self.online_fp8
            or self.online_mxfp8
            or self.offline_fp8_block128
            or self.stage_experts_on_cpu
            or self.npu_precision_mode is not None
        ):
            raise ValueError("MAGI-2 serialized row-wise FP8 requires a single expert format")
        if self.npu_precision_mode is not None:
            if self.npu_precision_mode not in ("mxfp8", "mxfp4_mxfp8"):
                raise ValueError(f"Unknown MAGI-2 NPU MX mode {self.npu_precision_mode!r}")
            if self.online_fp8 or self.online_mxfp8 or self.offline_fp8_block128 or self.stage_experts_on_cpu:
                raise ValueError("MAGI-2 NPU MX cannot be combined with another expert weight layout")
        if type(self.chunk_rows) is not int or self.chunk_rows < 0:
            raise ValueError("magi2_moe_chunk_rows must be a non-negative integer")
        if self.num_heads <= 0 or self.num_experts <= 0:
            raise ValueError("MAGI-2 MoE head and expert counts must be positive")
        if not 0 < self.top_k <= self.num_experts:
            raise ValueError("MAGI-2 MoE top_k must be in [1, num_experts]")


@dataclass(frozen=True)
class Magi2Config:
    num_layers: int = 40
    hidden_size: int = 6144
    head_dim: int = 128
    num_heads_q: int = 64
    num_heads_kv: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    # Width of the dense SwiGLU MLPs (the layers outside ``moe.layers``).
    intermediate_size: int = 16384
    # Layers whose norms and projections keep one weight per modality (video, audio, text).
    multimodal_layers: tuple[int, ...] = (0, 1, 38, 39)
    # Positions carry a fourth, text-order axis next to (t, h, w).
    use_multimodal_rope: bool = True
    num_streams: int = 4
    sinkhorn_iterations: int = 20
    sinkhorn_epsilon: float = 1e-12
    moe: Magi2MoEConfig = field(default_factory=Magi2MoEConfig)

    @property
    def virtual_width(self) -> int:
        return self.hidden_size * self.num_streams

    @property
    def rope_dim(self) -> int:
        """Rotated features per head: ``rope_dim // 8`` bands on each of the four (or three) axes."""

        return self.hidden_size // self.num_heads_q

    @property
    def moe_width(self) -> int:
        return self.moe.split_merge_intermediate_size or self.hidden_size

    def validate(self) -> None:
        if self.num_heads_q % self.num_heads_kv:
            raise ValueError(
                f"num_heads_q ({self.num_heads_q}) must be a multiple of num_heads_kv ({self.num_heads_kv})"
            )
        if self.moe_width % self.moe.num_heads:
            raise ValueError(f"MoE width {self.moe_width} does not split into {self.moe.num_heads} heads")
        axes = 4 if self.use_multimodal_rope else 3
        if 2 * axes * (self.rope_dim // 8) > self.head_dim:
            raise ValueError("RoPE features exceed the attention head dimension")
        layer_ids = set(range(self.num_layers))
        if not set(self.multimodal_layers).issubset(layer_ids):
            raise ValueError("multimodal layer index is outside the transformer")
        if not set(self.moe.layers).issubset(layer_ids):
            raise ValueError("MoE layer index is outside the transformer")


@dataclass(frozen=True)
class Magi2GenerationConfig:
    fps: float = 25.0
    default_seconds: float = 10.0
    # Euler on the shifted schedule, no classifier-free guidance.
    num_inference_steps: int = 16
    shift: float = 7.0
    audio_shift: float = 3.0
    video_vae_stride: tuple[int, int, int] = (4, 16, 16)
    video_latent_channels: int = 48
    audio_latent_channels: int = 64
    audio_sample_rate: int = 44_100
    audio_hop_length: int = 1024
    # Width of the sinusoidal diffusion-time features written over the first channels of every token.
    time_channel_dim: int = 64
    # The released ``configs/magi2.json`` rounds 44100 / 1024 to three decimals.
    audio_latent_fps: float = 43.066
    # RoPE time units per second of the shared video / audio time axis.
    time_pos_fps: float = 5.0
    default_seed: int = 42

    @property
    def tail_frames(self) -> int:
        """Only 25 fps clips end with a copy of the final decoded frame."""
        return 1 if self.fps == 25.0 else 0

    def decoded_frames(self, video_latents: int) -> int:
        return 1 + self.video_vae_stride[0] * (video_latents - 1)

    def output_frames(self, video_latents: int) -> int:
        return self.decoded_frames(video_latents) + self.tail_frames

    def latent_lengths(self, seconds: float) -> tuple[int, int]:
        """Smallest causal video grid covering the request and enough audio for the entire returned clip."""
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("the MAGI-2 duration must be positive and finite")
        frames = seconds * self.fps
        if math.isclose(frames, round(frames), rel_tol=0.0, abs_tol=1e-6):
            frames = round(frames)
        video = max(1, math.ceil((frames - 1 - self.tail_frames) / self.video_vae_stride[0]) + 1)
        clip = self.output_frames(video) / self.fps
        return video, max(1, math.ceil(clip * self.audio_sample_rate / self.audio_hop_length))


MAGI2_SIZES: dict[str, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "4:3": (1120, 832),
    "3:4": (832, 1120),
    "1:1": (960, 960),
    "21:9": (1472, 640),
}
MAGI2_SIZES_BY_RESOLUTION = {
    "540p": {
        "16:9": (896, 512),
        "9:16": (512, 896),
        "4:3": (832, 624),
        "3:4": (624, 832),
        "1:1": (720, 720),
        "21:9": (1120, 480),
    },
    "720p": MAGI2_SIZES,
}
MAGI2_ASPECT_BY_SIZE = {size: name for sizes in MAGI2_SIZES_BY_RESOLUTION.values() for name, size in sizes.items()}
MAGI2_RESOLUTION_BY_SIZE = {
    size: resolution for resolution, sizes in MAGI2_SIZES_BY_RESOLUTION.items() for size in sizes.values()
}
MAGI2_FRAME_RATES = (25.0, 12.5)
MAGI2_DEFAULT_ASPECT_RATIO = "16:9"
MAGI2_DEFAULT_RESOLUTION = "720p"

MAGI2_CONFIG = Magi2Config()
MAGI2_GENERATION_CONFIG = Magi2GenerationConfig()


def resolve_base_fps(fps: object = None) -> float:
    if fps is None:
        return MAGI2_GENERATION_CONFIG.fps
    error = f"MAGI-2 fps must be 25 or 12.5, got {fps!r}."
    try:
        value = float(fps)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(error) from exc
    if value not in MAGI2_FRAME_RATES:
        raise ValueError(error)
    return value


def resolve_base_size(
    *,
    resolution: object = None,
    aspect_ratio: object = None,
    width: int | str | None = None,
    height: int | str | None = None,
) -> tuple[str, int, int]:
    """Resolve (aspect ratio, width, height), inferring omitted fields from an exact size."""
    if (width is None) != (height is None):
        raise ValueError("MAGI-2 width and height must be supplied together")
    size = None
    if width is not None and height is not None:
        try:
            size = (int(str(width)), int(str(height)))
        except (TypeError, ValueError) as exc:
            raise ValueError("MAGI-2 dimensions must be positive integers") from exc
        if size not in MAGI2_ASPECT_BY_SIZE:
            choices = ", ".join(f"{w}x{h}" for w, h in MAGI2_ASPECT_BY_SIZE)
            raise ValueError(f"Unsupported MAGI-2 size {width}x{height}, choose from {choices}.")
    if resolution is None:
        resolution = MAGI2_RESOLUTION_BY_SIZE[size] if size else MAGI2_DEFAULT_RESOLUTION
    bucket = str(resolution).strip().lower()
    if bucket not in MAGI2_SIZES_BY_RESOLUTION:
        raise ValueError(f"Unsupported MAGI-2 resolution {bucket!r}, choose from 540p or 720p.")
    sizes = MAGI2_SIZES_BY_RESOLUTION[bucket]
    if aspect_ratio is None:
        aspect_ratio = MAGI2_ASPECT_BY_SIZE[size] if size else MAGI2_DEFAULT_ASPECT_RATIO
    aspect = str(aspect_ratio).strip().lower().replace("x", ":").replace("/", ":")
    if aspect not in sizes:
        raise ValueError(f"Unsupported MAGI-2 aspect ratio {aspect!r}, choose aspect_ratio from {', '.join(sizes)}.")
    w, h = sizes[aspect]
    if size is not None and size != (w, h):
        raise ValueError(f"MAGI-2 {bucket} aspect ratio {aspect} generates {w}x{h}, got {width}x{height}.")
    return aspect, w, h

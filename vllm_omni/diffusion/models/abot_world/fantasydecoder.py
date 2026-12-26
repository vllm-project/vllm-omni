# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright 2026 AMAP CV LAB
"""Native streaming FantasyDecoder (FlashDecoder) for ABot-World.

Adapted from https://github.com/amap-cvlab/ABot-World (Apache-2.0), revision d4a4f2d7ed1a67f914f35558d0f98ed2de39e21c,
abot_world/iris/fantasydecoder. This product includes software developed by AMAP CV LAB.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from vllm_omni.diffusion.distributed.autoencoders.streaming_decode import StreamingDecodeState


@dataclass
class FlashDecoderConfig:
    latent_channels: int = 48
    out_channels: int = 3
    dim: int = 1536
    depth: int = 20
    refinement_depth: int = 2
    num_heads: int = 24
    num_kv_heads: int = 3
    mlp_ratio: float = 4.0
    temporal_factor: int = 4
    temporal_layout: str = "wan"
    temporal_chunk_size: int = 5
    temporal_chunk_trim: int = 0
    spatial_factor: int = 16
    window_frames: int = 2
    rope_theta: float = 10_000.0
    qk_norm: bool = True
    kv_norm: bool = True

    def __post_init__(self) -> None:
        if min(self.dim, self.num_heads, self.num_kv_heads) < 1:
            raise ValueError("dim, num_heads and num_kv_heads must be positive")
        if min(self.depth, self.refinement_depth) < 0:
            raise ValueError("Transformer depth must be nonnegative")
        if self.dim % self.num_heads:
            raise ValueError("dim must be divisible by num_heads")
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        if self.head_dim % 8:
            raise ValueError("head_dim must be divisible by 8 for 3D RoPE")
        if self.temporal_factor < 1 or self.spatial_factor < 1:
            raise ValueError("upsampling factors must be positive")
        if self.temporal_layout not in {"wan", "h3"}:
            raise ValueError("Expected wan or h3 temporal layout")
        if self.temporal_chunk_size < 1 or not 0 <= self.temporal_chunk_trim < self.temporal_factor:
            raise ValueError("Invalid temporal chunk size or trim")
        if self.window_frames < 1:
            raise ValueError("window_frames must be positive")
        if self.mlp_ratio <= 0 or int(self.dim * self.mlp_ratio) < 1:
            raise ValueError("mlp_ratio must yield a positive hidden dimension")
        if self.rope_theta <= 0:
            raise ValueError("rope_theta must be positive")

    @property
    def head_dim(self) -> int:
        return self.dim // self.num_heads

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> FlashDecoderConfig:
        """Read inference settings from checkpoint model configuration."""
        return cls(**{field.name: values[field.name] for field in fields(cls) if field.name in values})


def _grouped_query_attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """Grouped-query attention using PyTorch SDPA.

    Tensors use the model-native [batch, heads, sequence, head_dim] layout.
    """
    repeats = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(repeats, dim=1)
    v = v.repeat_interleave(repeats, dim=1)
    return F.scaled_dot_product_attention(q, k, v, is_causal=False)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        dtype = x.dtype
        x_float = x.float()
        x_float = x_float * torch.rsqrt(x_float.square().mean(-1, keepdim=True) + self.eps)
        return (x_float * self.weight.float()).to(dtype)


def _rotate_half(x: Tensor) -> Tensor:
    x = x.reshape(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _axis_rope(x: Tensor, positions: Tensor, theta: float) -> Tensor:
    """Apply RoPE to x [..., sequence, axis_dim]."""
    dim = x.shape[-1]
    if dim == 0:
        return x
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=x.device).float() / dim))
    angles = positions.float().unsqueeze(-1) * inv_freq
    cos = torch.repeat_interleave(angles.cos(), 2, dim=-1).to(x.dtype)
    sin = torch.repeat_interleave(angles.sin(), 2, dim=-1).to(x.dtype)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    return x * cos + _rotate_half(x) * sin


def apply_3d_rope(x: Tensor, positions: Tensor, theta: float) -> Tensor:
    """Apply factorized temporal/height/width RoPE.

    x is [B, heads, L, head_dim], positions is [L, 3].  The head
    dimension is split 1/4 temporal and 3/8 for each spatial axis.
    """
    head_dim = x.shape[-1]
    t_dim = head_dim // 4
    remaining = head_dim - t_dim
    h_dim = (remaining // 4) * 2
    w_dim = head_dim - t_dim - h_dim
    xt, xh, xw = x.split((t_dim, h_dim, w_dim), dim=-1)
    return torch.cat(
        (
            _axis_rope(xt, positions[:, 0], theta),
            _axis_rope(xh, positions[:, 1], theta),
            _axis_rope(xw, positions[:, 2], theta),
        ),
        dim=-1,
    )


@dataclass
class LayerCache:
    key: Tensor
    value: Tensor
    positions: Tensor
    groups: Tensor | None = None


@dataclass
class StreamingState:
    backbone: list[LayerCache | None]
    refinement: list[LayerCache | None]
    latent_frames_seen: int = 0


class GQAAttention(nn.Module):
    def __init__(self, config: FlashDecoderConfig) -> None:
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.theta = config.rope_theta
        self.q_proj = nn.Linear(config.dim, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.dim, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.dim, self.num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(config.dim, config.dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim) if config.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if config.qk_norm else nn.Identity()
        self.v_norm = RMSNorm(self.head_dim) if config.kv_norm else nn.Identity()

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        cache: LayerCache | None,
        cache_tokens: int,
        groups: Tensor | None = None,
        causal_window: int | None = None,
    ) -> tuple[Tensor, LayerCache]:
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k, v = self.q_norm(q), self.k_norm(k), self.v_norm(v)
        q = apply_3d_rope(q, positions, self.theta)

        if cache is not None:
            past_positions = cache.positions.clone()
            past_positions[:, 0] -= past_positions[:, 0].max() + 1
            k_all = torch.cat((cache.key, k), dim=2)
            v_all = torch.cat((cache.value, v), dim=2)
            pos_all = torch.cat((past_positions, positions), dim=0)
            if groups is not None:
                if cache.groups is None:
                    raise ValueError("causal chunk attention requires cached group ids")
                past_groups = cache.groups.clone()
                past_groups -= past_groups.max() + 1
                groups_all = torch.cat((past_groups, groups), dim=0)
            else:
                groups_all = None
        else:
            k_all, v_all, pos_all = k, v, positions
            groups_all = groups

        k_attn = apply_3d_rope(k_all, pos_all, self.theta)
        if causal_window is None:
            attended = _grouped_query_attention(q, k_attn, v_all)
        else:
            if groups is None or groups_all is None:
                raise ValueError("causal chunk attention requires group ids")
            attended_groups = []
            for group in groups.unique_consecutive():
                query_mask = groups.eq(group)
                key_distance = group - groups_all
                key_mask = key_distance.ge(0) & key_distance.le(causal_window)
                attended_groups.append(
                    _grouped_query_attention(
                        q[:, :, query_mask],
                        k_attn[:, :, key_mask],
                        v_all[:, :, key_mask],
                    )
                )
            attended = torch.cat(attended_groups, dim=2)
        attended = attended.transpose(1, 2).reshape(batch, length, -1)

        if k_all.shape[2] > cache_tokens:
            k_all = k_all[:, :, -cache_tokens:].clone(memory_format=torch.contiguous_format)
            v_all = v_all[:, :, -cache_tokens:].clone(memory_format=torch.contiguous_format)
            pos_all = pos_all[-cache_tokens:].clone()
            if groups_all is not None:
                groups_all = groups_all[-cache_tokens:].clone()
        new_cache = LayerCache(k_all.contiguous(), v_all.contiguous(), pos_all, groups_all)
        return self.out_proj(attended), new_cache


class SwiGLU(nn.Module):
    def __init__(self, dim: int, ratio: float) -> None:
        super().__init__()
        hidden = int(dim * ratio)
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class TransformerBlock(nn.Module):
    def __init__(self, config: FlashDecoderConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.dim)
        self.attn = GQAAttention(config)
        self.mlp_norm = RMSNorm(config.dim)
        self.mlp = SwiGLU(config.dim, config.mlp_ratio)

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        cache: LayerCache | None,
        cache_tokens: int,
        groups: Tensor | None = None,
        causal_window: int | None = None,
    ) -> tuple[Tensor, LayerCache]:
        update, cache = self.attn(
            self.attn_norm(x),
            positions,
            cache,
            cache_tokens,
            groups,
            causal_window,
        )
        x = x + update
        return x + self.mlp(self.mlp_norm(x)), cache


class StreamingTransformer(nn.Module):
    def __init__(self, config: FlashDecoderConfig, depth: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(TransformerBlock(config) for _ in range(depth))
        self.norm = RMSNorm(config.dim)

    def forward(
        self,
        x: Tensor,
        positions: Tensor,
        caches: list[LayerCache | None],
        cache_tokens: int,
        groups: Tensor | None = None,
        causal_window: int | None = None,
    ) -> tuple[Tensor, list[LayerCache]]:
        next_caches: list[LayerCache] = []
        for block, layer_cache in zip(self.blocks, caches, strict=True):
            x, layer_cache = block(x, positions, layer_cache, cache_tokens, groups, causal_window)
            next_caches.append(layer_cache)
        return self.norm(x), next_caches


class SpatialHead(nn.Module):
    def __init__(self, config: FlashDecoderConfig) -> None:
        super().__init__()
        hidden = int(config.dim * config.mlp_ratio)
        self.fc1 = nn.Linear(config.dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, config.out_channels * config.spatial_factor**2, bias=True)
        self.factor = config.spatial_factor
        self.out_channels = config.out_channels

    def forward(self, x: Tensor, height: int, width: int) -> Tensor:
        batch, frames, tokens, _ = x.shape
        x = self.fc2(F.silu(self.fc1(x)))
        x = x.view(batch * frames, height, width, -1).permute(0, 3, 1, 2)
        x = F.pixel_shuffle(x, self.factor)
        return x.view(batch, frames, self.out_channels, height * self.factor, width * self.factor)


class FlashDecoder(nn.Module):
    """Iris backbone and temporal refinement with request-local KV state."""

    def __init__(self, config: FlashDecoderConfig) -> None:
        super().__init__()
        self.config = config
        self.latent_proj = nn.Linear(config.latent_channels, config.dim)
        self.backbone = StreamingTransformer(config, config.depth)
        self.temporal_up = nn.Linear(config.dim, config.dim * config.temporal_factor)
        self.refinement = StreamingTransformer(config, config.refinement_depth)
        self.spatial_head = SpatialHead(config)

    def empty_state(self) -> StreamingState:
        """Start a stream with one empty cache per transformer block."""
        return StreamingState(
            backbone=[None] * len(self.backbone.blocks),
            refinement=[None] * len(self.refinement.blocks),
            latent_frames_seen=0,
        )

    @staticmethod
    def _positions(frames: int, height: int, width: int, device: torch.device) -> Tensor:
        t = torch.arange(frames, device=device)
        h = torch.arange(height, device=device)
        w = torch.arange(width, device=device)
        grid = torch.meshgrid(t, h, w, indexing="ij")
        return torch.stack(grid, dim=-1).reshape(-1, 3)

    def stream_chunk(
        self,
        latent_chunk: Tensor,
        state: StreamingState,
        causal_within_chunk: bool = False,
    ) -> tuple[Tensor, StreamingState]:
        """Decode one or more latent frames and update the rolling caches.

        Wan's causal temporal convention is asymmetric: the first latent
        represents one startup pixel frame and every later latent represents
        ``rt`` frames.  The startup frame uses the final expanded temporal
        slot. Later chunks attend to a bounded rolling window of tokens.
        """
        if latent_chunk.ndim != 5:
            raise ValueError("latent_chunk must have shape [B, C, T, H, W]")
        batch, channels, frames, height, width = latent_chunk.shape
        if channels != self.config.latent_channels:
            raise ValueError(f"expected {self.config.latent_channels} latent channels, got {channels}")
        if frames < 1:
            raise ValueError("latent_chunk must contain at least one frame")
        tokens_per_frame = height * width
        x = latent_chunk.permute(0, 2, 3, 4, 1).reshape(batch, frames * tokens_per_frame, channels)
        x = self.latent_proj(x)
        positions = self._positions(frames, height, width, x.device)
        backbone_groups = torch.arange(frames, device=x.device).repeat_interleave(tokens_per_frame)
        x, backbone_cache = self.backbone(
            x,
            positions,
            state.backbone,
            self.config.window_frames * tokens_per_frame,
            backbone_groups,
            self.config.window_frames if causal_within_chunk else None,
        )

        rt = self.config.temporal_factor
        x = self.temporal_up(x).view(batch, frames, tokens_per_frame, rt, self.config.dim)
        expanded = []
        expanded_groups = []
        for index in range(frames):
            frame = x[:, index].permute(0, 2, 1, 3)
            latent_index = state.latent_frames_seen + index
            if self.config.temporal_layout == "h3" and latent_index % self.config.temporal_chunk_size == 0:
                trim = self.config.temporal_chunk_trim
                frame = frame[:, trim:]
            elif self.config.temporal_layout == "wan" and latent_index == 0:
                frame = frame[:, -1:]
            expanded.append(frame)
            expanded_groups.extend([index] * frame.shape[1])
        x = torch.cat(expanded, dim=1)
        expanded_frames = x.shape[1]
        refine_positions = self._positions(expanded_frames, height, width, x.device)
        refinement_groups = torch.tensor(expanded_groups, device=x.device).repeat_interleave(tokens_per_frame)
        x = x.reshape(batch, expanded_frames * tokens_per_frame, self.config.dim)
        x, refinement_cache = self.refinement(
            x,
            refine_positions,
            state.refinement,
            self.config.window_frames * rt * tokens_per_frame,
            refinement_groups,
            self.config.window_frames if causal_within_chunk else None,
        )
        x = x.view(batch, expanded_frames, tokens_per_frame, self.config.dim)
        pixels = self.spatial_head(x, height, width)
        return pixels, StreamingState(
            backbone_cache,
            refinement_cache,
            latent_frames_seen=state.latent_frames_seen + frames,
        )

    def forward(
        self,
        latents: Tensor,
        output_frames: int | None = None,
        latent_chunk_size: int = 1,
        latent_chunk_causal: bool = False,
    ) -> Tensor:
        """Decode latent frames using the configured VAE temporal layout."""
        if latents.ndim != 5:
            raise ValueError("latents must have shape [B, C, T, H, W]")
        if latent_chunk_size < 1:
            raise ValueError("latent_chunk_size must be positive")
        state = self.empty_state()
        chunks = []
        for start in range(0, latents.shape[2], latent_chunk_size):
            pixels, state = self.stream_chunk(
                latents[:, :, start : start + latent_chunk_size],
                state,
                causal_within_chunk=latent_chunk_causal,
            )
            chunks.append(pixels)
        output = torch.cat(chunks, dim=1).permute(0, 2, 1, 3, 4).contiguous()
        if output_frames is not None:
            output = output[:, :, :output_frames]
        return output


@dataclass
class _FantasyState(StreamingDecodeState):
    feat_map: list[Tensor | None] = field(default_factory=list)
    resolution: tuple[int, int] | None = None

    def _cached_tensors(self) -> Iterable[Tensor]:
        return (entry for entry in self.feat_map if isinstance(entry, Tensor))

    def release(self) -> None:
        """Release layer caches and allow the next stream to change resolution."""
        self.feat_map = []
        self.resolution = None
        super().release()


class FantasyStreamingDecoder(nn.Module):
    """Decode Wan-normalized latent groups with one layer cache per session."""

    def __init__(self, checkpoint_path: str, dtype: torch.dtype) -> None:
        super().__init__()
        payload = torch.load(Path(checkpoint_path).expanduser(), map_location="cpu", mmap=True, weights_only=True)
        if not isinstance(payload, Mapping) or not isinstance(payload.get("model"), Mapping):
            raise ValueError("Expected a FantasyDecoder checkpoint with model weights")
        config = payload.get("config")
        if not isinstance(config, Mapping) or not isinstance(config.get("model"), Mapping):
            raise ValueError("Expected a FantasyDecoder checkpoint with config.model")
        cfg = FlashDecoderConfig.from_dict(config["model"])
        if cfg.temporal_layout != "wan" or cfg.latent_channels != 48:
            raise ValueError("FantasyDecoder requires a 48-channel Wan2.2 checkpoint")
        if (cfg.temporal_factor, cfg.spatial_factor, cfg.out_channels) != (4, 16, 3):
            raise ValueError("Expected a Wan2.2 FantasyDecoder with 4x temporal and 16x spatial RGB output.")
        training = config.get("training", {})
        if not isinstance(training, Mapping):
            raise ValueError("Expected a mapping for config.training")
        raw_chunk_size = training.get("latent_chunk_size", 1)
        if isinstance(raw_chunk_size, bool) or not isinstance(raw_chunk_size, int) or raw_chunk_size < 1:
            raise ValueError("latent_chunk_size must be a positive integer")
        self.group_size = raw_chunk_size
        self.causal = bool(training.get("latent_chunk_causal", False))
        self.decoder = FlashDecoder(cfg)
        self.decoder.load_state_dict(payload["model"], strict=True)
        self.decoder.eval().requires_grad_(False).to(dtype=dtype)
        self.config = SimpleNamespace(z_dim=48, scale_factor_temporal=4, scale_factor_spatial=16)

    @property
    def dtype(self) -> torch.dtype:
        """Weight dtype used for decoding."""
        return next(self.decoder.parameters()).dtype

    def persistent_state_bytes(self, height: int, width: int, dtype: torch.dtype) -> int:
        """Upper bound on session cache bytes at latent resolution."""
        cfg = self.decoder.config
        per_token = 2 * cfg.num_kv_heads * cfg.head_dim * dtype.itemsize + 4 * torch.int64.itemsize
        layers = cfg.depth + cfg.temporal_factor * cfg.refinement_depth
        return height * width * cfg.window_frames * layers * per_token

    def new_decode_state(self, session_id: str) -> _FantasyState:
        """Start an empty cache for a named session."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("Expected a nonempty session_id.")
        return _FantasyState(session_id=session_id, feat_map=[])

    def declared_state_bytes(self, *, height: int, width: int, dtype: torch.dtype) -> int:
        """Upper bound on session cache bytes at output resolution."""
        return self.persistent_state_bytes(height // 16, width // 16, dtype)

    def release(self, state: StreamingDecodeState) -> None:
        """Drop the session cache."""
        state.release()

    @torch.inference_mode()
    def decode_chunk(self, latent: torch.Tensor, state: StreamingDecodeState) -> torch.Tensor:
        """Decode new [1,48,T,H,W] latents to float RGB [1,3,T_out,16H,16W] in [-1,1].

        A trailing partial group is emitted immediately. Callers must align non-final
        chunks to group_size to reproduce upstream buffered streaming. Invalid input
        geometry, device, or session state raises ValueError.
        """
        if not isinstance(state, _FantasyState):
            raise ValueError("Expected a FantasyDecoder session state.")
        if latent.ndim != 5 or latent.shape[:2] != (1, 48) or min(latent.shape[2:]) < 1:
            raise ValueError("FantasyDecoder requires nonempty normalized [1,48,T,H,W] latents.")
        parameter = next(self.decoder.parameters())
        if latent.device != parameter.device:
            raise ValueError("Move FantasyDecoder to the same device as the input latents.")
        cache = self.decoder.empty_state()
        if state.started:
            if state.resolution != latent.shape[-2:]:
                raise ValueError("FantasyDecoder stream resolution changed.")
            cfg = self.decoder.config
            if len(state.feat_map) != 4 * (cfg.depth + cfg.refinement_depth):
                raise ValueError("Invalid FantasyDecoder layer cache count.")
            layers = [LayerCache(*state.feat_map[idx : idx + 4]) for idx in range(0, len(state.feat_map), 4)]
            for layer in layers:
                required = (layer.key, layer.value, layer.positions, layer.groups)
                if any(not torch.is_tensor(tensor) or not tensor.numel() for tensor in required):
                    raise ValueError("Incomplete FantasyDecoder layer cache.")
                if any(tensor.device != parameter.device for tensor in required):
                    raise ValueError("FantasyDecoder layer cache device mismatch.")
                if layer.key.dtype != parameter.dtype or layer.value.dtype != parameter.dtype:
                    raise ValueError("FantasyDecoder layer cache dtype mismatch.")
                if (
                    layer.key.ndim != 4
                    or layer.value.shape != layer.key.shape
                    or layer.key.shape[0] != 1
                    or layer.key.shape[1] != cfg.num_kv_heads
                    or layer.key.shape[3] != cfg.head_dim
                    or layer.positions.shape != (layer.key.shape[2], 3)
                    or layer.groups is None
                    or layer.groups.shape != (layer.key.shape[2],)
                ):
                    raise ValueError("Invalid FantasyDecoder layer cache shape.")
            cache.backbone = layers[: cfg.depth]
            cache.refinement = layers[cfg.depth :]
            cache.latent_frames_seen = state.frames_decoded
        outputs = []
        context = (
            torch.autocast(latent.device.type, dtype=parameter.dtype)
            if latent.device.type != "cpu"
            and torch.amp.is_autocast_available(latent.device.type)
            and parameter.dtype in (torch.float16, torch.bfloat16)
            else nullcontext()
        )
        with context:
            for group in latent.to(dtype=parameter.dtype).split(self.group_size, dim=2):
                pixels, cache = self.decoder.stream_chunk(group, cache, causal_within_chunk=self.causal)
                outputs.append(pixels)
        frames = torch.cat(outputs, dim=1).float().clamp_(-1, 1).transpose(1, 2).contiguous()
        state.feat_map = [
            tensor
            for layer in (*cache.backbone, *cache.refinement)
            for tensor in (layer.key, layer.value, layer.positions, layer.groups)
        ]
        state.resolution = (latent.shape[-2], latent.shape[-1])
        state.frames_decoded = cache.latent_frames_seen
        state.chunks_decoded += 1
        return frames

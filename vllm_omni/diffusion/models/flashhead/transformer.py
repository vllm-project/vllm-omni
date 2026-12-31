# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Soul-AILab/SoulX-FlashHead (8ca0f753, Apache-2.0) and
# sgl-project/sglang-omni (a4c04b84, Apache-2.0) for batched inference.
# Copyright 2024-2025 The Alibaba Wan Team Authors and Soul AI Lab.
"""FlashHead audio-conditioned video transformer."""

from collections.abc import Iterable, Mapping
from typing import Any

import torch
import torch.nn as nn
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.cache.cachedit import CacheDiTAdapterConfig, ForwardPattern
from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelInput, SequenceParallelOutput

_AUDIO_WINDOW = 5
_AUDIO_LAYERS = 12
_AUDIO_CHANNELS = 768
_AUDIO_HIDDEN = 512
_AUDIO_TOKENS = 32
_AudioKV = tuple[tuple[torch.Tensor, torch.Tensor], ...]

_UNUSED_WEIGHTS = {
    f"{layer}.{suffix}"
    for layer in (
        "audio_emb.proj.0",
        "audio_emb.proj.1",
        "audio_emb.proj.3",
        "audio_emb.proj.4",
        "text_embedding.0",
        "text_embedding.2",
    )
    for suffix in ("weight", "bias")
}


def _time_embedding(timestep: torch.Tensor, dim: int) -> torch.Tensor:
    frequencies = torch.arange(dim // 2, dtype=torch.float64, device=timestep.device)
    angles = torch.outer(timestep.double(), torch.pow(10000, -frequencies / (dim // 2)))
    return torch.cat((angles.cos(), angles.sin()), dim=-1).to(timestep.dtype)


def _grid_rope(grid: tuple[int, int, int], head_dim: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    axis_dims = (half - 2 * (half // 3), half // 3, half // 3)
    angles = []
    for axis, (length, dim) in enumerate(zip(grid, axis_dims, strict=True)):
        frequencies = 1.0 / (10000.0 ** (torch.arange(dim, device=device, dtype=torch.float64) / dim))
        phase = torch.outer(torch.arange(length, device=device, dtype=torch.float64), frequencies)
        shape = [1, 1, 1, dim]
        shape[axis] = length
        angles.append(phase.view(shape).expand(*grid, dim))
    phase = torch.cat(angles, dim=-1).reshape(-1, 1, half)
    return phase.cos(), phase.sin()


def _rotate(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = rope
    real, imag = x.double().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(-2).to(x.dtype)


class _QKNorm(nn.Module):
    """Lite rounds to the input dtype *before* multiplying by the learned RMS gain."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight


class _FlashHeadAttention(nn.Module):
    def __init__(self, dim: int, heads: int, eps: float, prefix: str, *, cross: bool) -> None:
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = _QKNorm(dim, eps)
        self.norm_k = _QKNorm(dim, eps)
        head_dim = dim // heads
        role = "cross" if cross else "self"
        self.attn = Attention(
            num_heads=heads,
            num_kv_heads=heads,
            head_size=head_dim,
            softmax_scale=head_dim**-0.5,
            causal=False,
            role=role,
            computation=role,
            qkv_layout="BSND",
            skip_sequence_parallel=cross,
            cross_parallel_layout="local_q_replicated_kv" if cross else None,
            prefix=prefix,
        )

    def project_kv(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k = self.norm_k(self.k(context)).unflatten(-1, (self.heads, -1))
        v = self.v(context).unflatten(-1, (self.heads, -1))
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        q = self.norm_q(self.q(x)).unflatten(-1, (self.heads, -1))
        k, v = self.project_kv(x) if kv is None else kv
        if rope is not None:
            q, k = _rotate(q, rope), _rotate(k, rope)
        return self.o(self.attn(q, k, v).flatten(2))


class _FlashHeadBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ffn_dim: int, eps: float, index: int) -> None:
        super().__init__()
        self.index = index
        prefix = f"blocks.{index}"
        self.self_attn = _FlashHeadAttention(dim, heads, eps, f"{prefix}.self_attn", cross=False)
        self.cross_attn = _FlashHeadAttention(dim, heads, eps, f"{prefix}.cross_attn", cross=True)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.zeros(1, 6, dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        audio_kv: _AudioKV,
        modulation: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        shift, scale, gate, ff_shift, ff_scale, ff_gate = (self.modulation + modulation).chunk(6, dim=1)
        hidden = self.norm1(hidden_states) * (1 + scale) + shift
        x = hidden_states + self.self_attn(hidden, rope=rope) * gate
        kv = audio_kv[self.index]
        queries = self.norm3(x).reshape(kv[0].shape[0], -1, x.shape[-1])
        x = x + self.cross_attn(queries, kv).reshape_as(x)
        return x + self.ffn(self.norm2(x) * (1 + ff_scale) + ff_shift) * ff_gate


class _SpatialTokens(nn.Module):
    """Split the spatial grid inside each frame, retaining all frame-local audio groups on every rank."""

    def __init__(self, head_dim: int):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, patches: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        frames, height, width = patches.shape[2:]
        cos, sin = _grid_rope((frames, height, width), self.head_dim, patches.device)
        hidden = patches.flatten(3).movedim(1, -1).contiguous()
        return hidden, cos.unflatten(0, (frames, -1)), sin.unflatten(0, (frames, -1))


class _Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, eps: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim)
        self.modulation = nn.Parameter(torch.zeros(1, 2, dim))

    def forward(self, x: torch.Tensor, t: torch.Tensor, frames: int) -> torch.Tensor:
        shift, scale = (self.modulation + t[:, None]).chunk(2, dim=1)
        return self.head(self.norm(x) * (1 + scale) + shift).unflatten(1, (frames, -1))


class _AudioProjection(nn.Module):
    def __init__(self, dim: int, temporal_stride: int) -> None:
        super().__init__()
        self.temporal_stride = temporal_stride
        width = _AUDIO_LAYERS * _AUDIO_CHANNELS
        self.proj1 = nn.Linear(_AUDIO_WINDOW * width, _AUDIO_HIDDEN)
        self.proj1_vf = nn.Linear((_AUDIO_WINDOW + temporal_stride - 1) * width, _AUDIO_HIDDEN)
        self.proj2 = nn.Linear(_AUDIO_HIDDEN, _AUDIO_HIDDEN)
        self.proj3 = nn.Linear(_AUDIO_HIDDEN, _AUDIO_TOKENS * dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        first = self.proj1(audio[:, :1].flatten(2))
        groups = audio[:, 1:].unflatten(1, (-1, self.temporal_stride))
        mid = _AUDIO_WINDOW // 2
        windows = torch.cat((groups[:, :, 0, : mid + 1], groups[:, :, 1:-1, mid], groups[:, :, -1, mid:]), dim=2)
        rest = self.proj1_vf(windows.flatten(2))
        hidden = torch.relu(torch.cat((first, rest), dim=1))
        tokens = self.proj3(torch.relu(self.proj2(hidden)))
        return self.norm(tokens.unflatten(-1, (_AUDIO_TOKENS, -1)))


class FlashHeadTransformer(nn.Module):
    """FlashHead denoiser. The caller owns each request's motion history."""

    _cache_dit_adapter_config = CacheDiTAdapterConfig(block_forward_patterns={"blocks": ForwardPattern.Pattern_3})
    _sp_plan = {
        "spatial_tokens": {
            0: SequenceParallelInput(split_dim=2, expected_dims=4, split_output=True),
            1: SequenceParallelInput(split_dim=1, expected_dims=4, split_output=True),
            2: SequenceParallelInput(split_dim=1, expected_dims=4, split_output=True),
        },
        "head": SequenceParallelOutput(gather_dim=2, expected_dims=4),
    }

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        if (
            config.get("_class_name") != "WanModelAudioProject"
            or config.get("has_image_input") is not False
            or (tuple(config["patch_size"]), tuple(config["vae_stride"]))
            not in (((1, 1, 1), (8, 32, 32)), ((1, 2, 2), (4, 8, 8)))
            or config["in_dim"] != 2 * config["out_dim"]
        ):
            raise ValueError("Expected a FlashHead Model_Lite or Model_Pro configuration")
        dim, heads, eps = config["dim"], config["num_heads"], config["eps"]
        self.freq_dim = config["freq_dim"]
        if heads < 1 or dim % (heads * 2) or dim // heads < 6 or self.freq_dim < 2 or self.freq_dim % 2:
            raise ValueError("FlashHead requires even head and time embedding dimensions")
        self.spatial_tokens = _SpatialTokens(dim // heads)
        patch = tuple(config["patch_size"])
        self.patch_size = patch[1]
        self.out_dim = config["out_dim"]
        self.patch_embedding = nn.Conv3d(config["in_dim"], dim, kernel_size=patch, stride=patch)
        self.time_embedding = nn.Sequential(nn.Linear(self.freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(
            _FlashHeadBlock(dim, heads, config["ffn_dim"], eps, i) for i in range(config["num_layers"])
        )
        self.head = _Head(dim, self.out_dim * self.patch_size**2, eps)
        self.audio_proj = _AudioProjection(dim, config["vae_stride"][0])

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        seen: set[str] = set()
        for name, tensor in weights:
            if name in seen:
                raise ValueError(f"Duplicate FlashHead weight {name!r}")
            seen.add(name)
            if name in _UNUSED_WEIGHTS:
                continue
            if name not in params:
                raise ValueError(f"Unexpected FlashHead weight {name!r}")
            param = params[name]
            if not tensor.is_floating_point():
                raise ValueError(f"FlashHead {name!r} must be floating point, got {tensor.dtype}")
            if param.shape != tensor.shape:
                raise ValueError(f"FlashHead {name!r} has shape {tensor.shape}, expected {param.shape}")
            default_weight_loader(param, tensor)
        missing = params.keys() - seen
        if missing:
            raise ValueError(f"Missing FlashHead weights: {sorted(missing)[:5]}")
        return set(params)

    def prepare_audio(self, audio: torch.Tensor, reference: torch.Tensor) -> _AudioKV:
        """The audio keys and values are invariant across the four denoising steps of one chunk."""
        batch, _, frames, _, _ = reference.shape
        audio_frames = 1 + (frames - 1) * self.audio_proj.temporal_stride
        if audio.shape != (batch, audio_frames, _AUDIO_WINDOW, _AUDIO_LAYERS, _AUDIO_CHANNELS):
            raise ValueError(f"Expected {audio_frames} five-frame Wav2Vec2 windows per request, got {audio.shape}")
        context = self.audio_proj(audio.to(reference)).flatten(0, 1)
        return tuple(block.cross_attn.project_kv(context) for block in self.blocks)

    def forward(
        self, x: torch.Tensor, timestep: torch.Tensor, audio_kv: _AudioKV, reference: torch.Tensor
    ) -> torch.Tensor:
        """Predict flow for [B, C, T, H, W] latents and one or B timestep values."""
        if x.ndim != 5 or x.shape != reference.shape or x.shape[1] != self.out_dim:
            raise ValueError("FlashHead expects matching video and reference latents [B, C, T, H, W]")
        batch, _, frames, height, width = x.shape
        p = self.patch_size
        if height % p or width % p:
            raise ValueError("FlashHead latent dimensions must be divisible by the patch size")
        if timestep.ndim != 1 or timestep.shape[0] not in (1, batch):
            raise ValueError("FlashHead expects one shared timestep or one per request")

        hidden, cos, sin = self.spatial_tokens(self.patch_embedding(torch.cat((x, reference), dim=1)))
        hidden = hidden.flatten(1, 2)
        rope = (cos.flatten(0, 1), sin.flatten(0, 1))
        t = self.time_embedding(_time_embedding(timestep.to(hidden), self.freq_dim))
        modulation = self.time_projection(t).unflatten(1, (6, -1))
        for block in self.blocks:
            hidden = block(hidden, audio_kv=audio_kv, modulation=modulation, rope=rope)
        flow = self.head(hidden, t, frames)
        if p == 1:
            return flow.movedim(-1, 1).unflatten(3, (height, width))
        # Pro predicts the two spatial patch axes before the channels.
        flow = flow.reshape(batch, frames, height // p, width // p, p, p, self.out_dim)
        return flow.permute(0, 6, 1, 2, 4, 3, 5).reshape_as(x)

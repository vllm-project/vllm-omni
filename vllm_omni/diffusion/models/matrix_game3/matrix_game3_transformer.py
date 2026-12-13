# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Matrix-Game 3.0 DiT: Wan2.2-TI2V-5B with camera, keyboard/mouse and memory conditioning.

Ported from ``wan/modules/model.py`` and ``wan/modules/action_module.py`` of
https://github.com/SkyworkAI/Matrix-Game (``Matrix-Game-3``). Parameter names
match the released native checkpoint, so weights load without remapping.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from vllm.model_executor.model_loader.weight_utils import default_weight_loader

from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.layers.norm import LayerNorm


def _sinusoidal_embedding(dim: int, position: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    position = position.to(torch.float64)
    phase = torch.outer(position, torch.pow(10000, -torch.arange(half, device=position.device).to(position) / half))
    return torch.cat([phase.cos(), phase.sin()], dim=1)


def _rotate_pairs(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate adjacent (real, imag) channel pairs, as ``torch.view_as_complex`` does in the reference."""
    x = x.float().unflatten(-1, (-1, 2))
    real, imag = x.unbind(-1)
    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1).flatten(-2)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class _UnscaledRMSNorm(nn.Module):
    """The action module's RMSNorm: its checkpoint weight exists but is never applied."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


class MatrixGame3ActionModule(nn.Module):
    """Mouse self-attention and keyboard cross-attention over each spatial position's frame sequence."""

    def __init__(
        self,
        mouse_dim_in: int,
        keyboard_dim_in: int,
        hidden_size: int,
        img_hidden_size: int,
        keyboard_hidden_dim: int,
        mouse_hidden_dim: int,
        vae_time_compression_ratio: int,
        windows_size: int,
        heads_num: int,
        rope_dim_list: Sequence[int],
        rope_theta: float,
        **_: Any,
    ) -> None:
        super().__init__()
        self.heads_num = heads_num
        self.ratio = vae_time_compression_ratio
        self.windows_size = windows_size
        self.keyboard_embed = nn.Sequential(
            nn.Linear(keyboard_dim_in, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )
        self.mouse_mlp = nn.Sequential(
            nn.Linear(mouse_dim_in * vae_time_compression_ratio * windows_size + img_hidden_size, mouse_hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(mouse_hidden_dim, mouse_hidden_dim),
            nn.LayerNorm(mouse_hidden_dim),
        )
        self.t_qkv = nn.Linear(mouse_hidden_dim, mouse_hidden_dim * 3, bias=False)
        self.img_attn_q_norm = _UnscaledRMSNorm(mouse_hidden_dim // heads_num)
        self.img_attn_k_norm = _UnscaledRMSNorm(mouse_hidden_dim // heads_num)
        self.proj_mouse = nn.Linear(mouse_hidden_dim, img_hidden_size, bias=False)
        self.key_attn_q_norm = _UnscaledRMSNorm(keyboard_hidden_dim // heads_num)
        self.key_attn_k_norm = _UnscaledRMSNorm(keyboard_hidden_dim // heads_num)
        self.mouse_attn_q = nn.Linear(img_hidden_size, keyboard_hidden_dim, bias=False)
        self.keyboard_attn_kv = nn.Linear(
            hidden_size * windows_size * vae_time_compression_ratio, keyboard_hidden_dim * 2, bias=False
        )
        self.proj_keyboard = nn.Linear(keyboard_hidden_dim, img_hidden_size, bias=False)
        # Only the temporal RoPE axis varies: the spatial axes sit at position 0.
        self.rope_temporal_dim = rope_dim_list[0]
        self.rope_theta = rope_theta

    def _rope(self, q: torch.Tensor, k: torch.Tensor, memory_frames: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Memory and predicted frames are numbered from zero independently. ``q``/``k``: [B, T, H, D]."""
        frames = q.shape[1]
        positions = torch.cat([torch.arange(memory_frames), torch.arange(frames - memory_frames)]).float()
        exponent = torch.arange(0, self.rope_temporal_dim, 2).float() / self.rope_temporal_dim
        phase = torch.outer(positions, 1.0 / self.rope_theta**exponent).to(q.device)
        cos = torch.ones(frames, q.shape[-1] // 2, device=q.device)
        sin = torch.zeros_like(cos)
        cos[:, : phase.shape[1]] = phase.cos()
        sin[:, : phase.shape[1]] = phase.sin()
        cos, sin = cos[None, :, None], sin[None, :, None]
        return _rotate_pairs(q, cos, sin).type_as(q), _rotate_pairs(k, cos, sin).type_as(k)

    def _window(self, condition: torch.Tensor, latent_frames: int) -> torch.Tensor:
        """Group ``windows_size`` latent frames of per-pixel-frame actions for each latent frame."""
        pad = self.ratio * self.windows_size
        if (condition.shape[1] - 1) % self.ratio == 0:
            num_feats = (condition.shape[1] - 1) // self.ratio + 1
        else:
            num_feats, pad = condition.shape[1] // self.ratio, pad - self.ratio
        condition = torch.cat([condition[:, :1].repeat(1, pad, 1), condition], dim=1)
        groups = [condition[:, self.ratio * i : self.ratio * (i + self.windows_size)] for i in range(num_feats)]
        if num_feats != latent_frames:
            raise ValueError(f"Actions cover {num_feats} latent frames, expected {latent_frames}.")
        return torch.stack(groups, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        grid: tuple[int, int, int],
        mouse: torch.Tensor,
        keyboard: torch.Tensor,
        mouse_memory: torch.Tensor | None,
        keyboard_memory: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, (frames, height, width) = x.shape[0], grid
        spatial = height * width
        memory_frames = 0 if mouse_memory is None else mouse_memory.shape[1]
        window = self.ratio * self.windows_size

        # Mouse: self-attention along time at each spatial position, conditioned on the action window.
        group_mouse = self._window(mouse, frames - memory_frames)
        if mouse_memory is not None:
            group_mouse = torch.cat([mouse_memory.unsqueeze(2).repeat(1, 1, window, 1), group_mouse], dim=1)
        group_mouse = group_mouse.flatten(2).unsqueeze(1).expand(-1, spatial, -1, -1).flatten(0, 1)
        hidden = x.unflatten(1, (frames, spatial)).transpose(1, 2).flatten(0, 1)
        qkv = self.t_qkv(self.mouse_mlp(torch.cat([hidden, group_mouse], dim=-1)))
        q, k, v = qkv.unflatten(-1, (3, self.heads_num, -1)).unbind(2)
        q, k = self._rope(self.img_attn_q_norm(q).to(v), self.img_attn_k_norm(k).to(v), memory_frames)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        attn = attn.transpose(1, 2).flatten(2).unflatten(0, (batch, spatial)).transpose(1, 2).flatten(1, 2)
        x = x + self.proj_mouse(attn)

        # Keyboard: every spatial position attends the per-frame keyboard window embeddings.
        keyboard = keyboard.to(self.keyboard_embed[0].weight.dtype)
        group_keyboard = self._window(self.keyboard_embed(keyboard), frames - memory_frames)
        if keyboard_memory is not None:
            memory = self.keyboard_embed(keyboard_memory.to(keyboard.dtype)).unsqueeze(2).repeat(1, 1, window, 1)
            group_keyboard = torch.cat([memory, group_keyboard], dim=1)
        q = self.key_attn_q_norm(self.mouse_attn_q(x).unflatten(-1, (self.heads_num, -1)))
        k, v = self.keyboard_attn_kv(group_keyboard.flatten(2)).unflatten(-1, (2, self.heads_num, -1)).unbind(2)
        k = self.key_attn_k_norm(k).to(v)
        q = q.to(v).unflatten(1, (frames, spatial)).transpose(1, 2).flatten(0, 1)
        q, k = self._rope(q, k, memory_frames)
        k = k.unsqueeze(1).expand(-1, spatial, -1, -1, -1).flatten(0, 1)
        v = v.unsqueeze(1).expand(-1, spatial, -1, -1, -1).flatten(0, 1)
        attn = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        attn = attn.transpose(1, 2).flatten(2).unflatten(0, (batch, spatial)).transpose(1, 2).flatten(1, 2)
        return x + self.proj_keyboard(attn)


class MatrixGame3Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float, *, role: str, prefix: str) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = _RMSNorm(dim, eps)
        self.norm_k = _RMSNorm(dim, eps)
        cross_kwargs: dict[str, Any] = (
            {
                "computation": "cross",
                "cross_parallel_layout": "local_q_replicated_kv",
                "skip_sequence_parallel": True,
                "disable_kv_quant": True,
            }
            if role == "cross"
            else {}
        )
        self.attn = Attention(
            num_heads=num_heads,
            head_size=self.head_dim,
            num_kv_heads=num_heads,
            softmax_scale=self.head_dim**-0.5,
            causal=False,
            role=role,
            qkv_layout="BSND",
            prefix=prefix,
            **cross_kwargs,
        )

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        source = x if context is None else context
        q = self.norm_q(self.q(x)).unflatten(-1, (self.num_heads, -1))
        k = self.norm_k(self.k(source)).unflatten(-1, (self.num_heads, -1))
        v = self.v(source).unflatten(-1, (self.num_heads, -1))
        if rope is not None:
            q, k = _rotate_pairs(q, *rope).to(v.dtype), _rotate_pairs(k, *rope).to(v.dtype)
        return self.o(self.attn(q, k, v).flatten(2))


class MatrixGame3Block(nn.Module):
    def __init__(
        self, dim: int, ffn_dim: int, num_heads: int, eps: float, action_config: dict | None, prefix: str
    ) -> None:
        super().__init__()
        self.norm1 = LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.self_attn = MatrixGame3Attention(dim, num_heads, eps, role="self", prefix=f"{prefix}.self_attn")
        self.action_model = MatrixGame3ActionModule(**action_config) if action_config is not None else None
        self.norm3 = LayerNorm(dim, eps=eps, elementwise_affine=True)
        self.cross_attn = MatrixGame3Attention(dim, num_heads, eps, role="cross", prefix=f"{prefix}.cross_attn")
        self.norm2 = LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.cam_injector_layer1 = nn.Linear(dim, dim)
        self.cam_injector_layer2 = nn.Linear(dim, dim)
        self.cam_scale_layer = nn.Linear(dim, dim)
        self.cam_shift_layer = nn.Linear(dim, dim)

    def forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        context: torch.Tensor,
        camera: torch.Tensor,
        rope: tuple[torch.Tensor, torch.Tensor],
        grid: tuple[int, int, int],
        actions: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    ) -> torch.Tensor:
        """``x``: float32 residual stream [B, L, C]; ``e``: per-frame modulation [B, F, 1, 6, C]."""
        dtype = self.ffn[0].weight.dtype
        shift_msa, scale_msa, gate_msa, shift_ffn, scale_ffn, gate_ffn = (self.modulation + e.float()).unbind(3)

        def modulate(normed: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
            return (normed.float().unflatten(1, (grid[0], -1)) * (1 + scale) + shift).flatten(1, 2)

        y = self.self_attn(modulate(self.norm1(x), scale_msa, shift_msa).to(dtype), rope=rope)
        x = (x.unflatten(1, (grid[0], -1)) + y.unflatten(1, (grid[0], -1)) * gate_msa).flatten(1, 2)

        camera_hidden = self.cam_injector_layer2(F.silu(self.cam_injector_layer1(camera))) + camera
        x = (1.0 + self.cam_scale_layer(camera_hidden)) * x + self.cam_shift_layer(camera_hidden)

        # The reference adds cross-attention to the normalized stream, not to its input.
        x = self.norm3(x)
        x = x + self.cross_attn(x.to(dtype), context=context)
        if self.action_model is not None:
            x = self.action_model(x.to(dtype), grid, *actions)

        y = self.ffn(modulate(self.norm2(x), scale_ffn, shift_ffn).to(dtype))
        return (x.unflatten(1, (grid[0], -1)) + y.unflatten(1, (grid[0], -1)) * gate_ffn).flatten(1, 2)


class MatrixGame3Transformer3DModel(nn.Module):
    """Bidirectional DiT over [memory latents, segment latents] with per-frame timesteps."""

    _repeated_blocks = ["MatrixGame3Block"]
    _layerwise_offload_blocks_attrs = ["blocks"]

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        dim, self.num_heads = config["dim"], config["num_heads"]
        self.patch_size = (1, 2, 2)
        self.freq_dim = config["freq_dim"]
        self.out_dim = config["out_dim"]
        self.text_len = config["text_len"]
        eps = config["eps"]
        action_config = config["action_config"]
        action_blocks = set(action_config["blocks"])

        self.patch_embedding = nn.Conv3d(config["in_dim"], dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.patch_embedding_wancamctrl = nn.Linear(6 * 256 * math.prod(self.patch_size), dim)
        self.c2ws_hidden_states_layer1 = nn.Linear(dim, dim)
        self.c2ws_hidden_states_layer2 = nn.Linear(dim, dim)
        self.text_embedding = nn.Sequential(nn.Linear(4096, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim))
        self.time_embedding = nn.Sequential(nn.Linear(self.freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(
            MatrixGame3Block(
                dim,
                config["ffn_dim"],
                self.num_heads,
                eps,
                action_config if index in action_blocks else None,
                prefix=f"blocks.{index}",
            )
            for index in range(config["num_layers"])
        )
        self.head = nn.Module()
        self.head.norm = LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head.head = nn.Linear(dim, self.out_dim * math.prod(self.patch_size))
        self.head.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

        half = dim // self.num_heads // 2
        self.rope_split = (half - 2 * (half // 3), half // 3, half // 3)

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embedding.weight.dtype

    def _rope(self, frame_indices: torch.Tensor, height: int, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token, per-head (cos, sin) [L, heads, head_dim / 2] for (time, height, width) positions."""
        device = self.patch_embedding.weight.device
        # Per-head RoPE base: theta * (1 + sigma_theta * eps_h), eps_h spaced over [-1, 1].
        theta = 10000.0 * (1 + self.config["sigma_theta"] * torch.linspace(-1, 1, self.num_heads, dtype=torch.float64))
        omega_t, omega_h, omega_w = (
            (1.0 / theta[:, None] ** (torch.arange(c, dtype=torch.float64) / c)).to(device) for c in self.rope_split
        )
        frames = len(frame_indices)

        def axis(positions: torch.Tensor, omega: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
            return (positions.to(device, torch.float64)[:, None, None] * omega[None]).view(*shape, *omega.shape)

        phase = torch.cat(
            [
                axis(frame_indices, omega_t, (frames, 1, 1)).expand(frames, height, width, -1, -1),
                axis(torch.arange(height), omega_h, (1, height, 1)).expand(frames, height, width, -1, -1),
                axis(torch.arange(width), omega_w, (1, 1, width)).expand(frames, height, width, -1, -1),
            ],
            dim=-1,
        ).flatten(0, 2)
        return phase.cos().float(), phase.sin().float()

    @staticmethod
    def _linear_fp32(layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.float(), layer.weight.float(), layer.bias.float())

    def forward(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        camera: torch.Tensor,
        frame_indices: torch.Tensor,
        mouse: torch.Tensor,
        keyboard: torch.Tensor,
        mouse_memory: torch.Tensor | None = None,
        keyboard_memory: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict flow for ``latents`` [B, C, F, H, W] whose first frames may be memory latents.

        ``timestep`` is per latent frame [B, F]; ``camera`` holds the folded Plücker rays
        [B, 1536, F, H, W]; ``frame_indices`` are the absolute latent indices used by RoPE.
        """
        x = self.patch_embedding(latents.to(self.dtype))
        grid = tuple(x.shape[2:])
        frames, height, width = grid
        x = x.flatten(2).transpose(1, 2)

        # Zero rows are padded before the embedding MLP, which maps them to non-zero keys.
        context = self.text_embedding(F.pad(context.to(self.dtype), (0, 0, 0, self.text_len - context.shape[1])))

        b, c = camera.shape[:2]
        camera = camera.to(self.dtype).view(b, c, frames, 1, height, 2, width, 2)
        camera = camera.permute(0, 2, 4, 6, 1, 3, 5, 7).flatten(4).flatten(1, 3)
        camera = self.patch_embedding_wancamctrl(camera)
        camera = camera + self.c2ws_hidden_states_layer2(F.silu(self.c2ws_hidden_states_layer1(camera)))

        # Timestep conditioning is shared by every token of a frame, so it is computed per frame (in fp32).
        sinusoid = _sinusoidal_embedding(self.freq_dim, timestep.flatten()).float()
        e = self._linear_fp32(self.time_embedding[2], F.silu(self._linear_fp32(self.time_embedding[0], sinusoid)))
        e0 = self._linear_fp32(self.time_projection[1], F.silu(e)).unflatten(-1, (6, -1))
        e = e.view(b, frames, 1, -1)
        e0 = e0.view(b, frames, 1, 6, -1)

        cos, sin = self._rope(frame_indices, height, width)
        rope = (cos[None], sin[None])
        actions = (mouse, keyboard, mouse_memory, keyboard_memory)
        for block in self.blocks:
            x = block(x, e0, context, camera, rope, grid, actions)

        shift, scale = (self.head.modulation.float() + e).chunk(2, dim=2)
        x = (self.head.norm(x).float().unflatten(1, (frames, -1)) * (1 + scale) + shift).flatten(1, 2)
        x = self._linear_fp32(self.head.head, x)

        x = x.view(b, frames, height, width, *self.patch_size, self.out_dim)
        return torch.einsum("bfhwpqrc->bcfphqwr", x).reshape(b, self.out_dim, frames, height * 2, width * 2)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name not in params:
                raise KeyError(f"Unexpected Matrix-Game 3.0 weight: {name}")
            default_weight_loader(params[name], tensor)
            loaded.add(name)
        return loaded

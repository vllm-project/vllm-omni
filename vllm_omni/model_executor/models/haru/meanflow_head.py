# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/models/meanflow_head.py @ d3612b0.
"""MeanFlow head: one audio latent from one LM hidden state.

The head predicts the mean velocity ``u(z, t, h | c, w)`` of the flow from
noise (``t = 0``) to data (``t = 1``) over an interval ``h``; sampling is
``z += h * u``. The guidance scale ``w`` is an input of the network, so a
single forward pass of a small MLP produces a guided latent.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from vllm_omni.model_executor.models.haru.codec_triton.stream import DEFAULT_GRAPH_BUCKETS
from vllm_omni.model_executor.models.haru.configuration_haru import HaruHeadConfig

_FREQUENCY_DIM = 256


def _rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps).to(x.dtype)


class ScalarEmbed(nn.Module):
    """Sinusoidal features of a scalar, then a two-layer MLP."""

    def __init__(self, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(_FREQUENCY_DIM, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, hidden, bias=False)
        half = _FREQUENCY_DIM // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """``value [B]`` in the head dtype -> ``[B, hidden]``."""
        args = value.float()[:, None] * self.freqs.float()
        features = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(value.dtype)
        return self.fc2(F.silu(self.fc1(features)))


class FeedForward(nn.Module):
    def __init__(self, hidden: int, ffn: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, ffn, bias=False)
        self.up_proj = nn.Linear(hidden, ffn, bias=False)
        self.down_proj = nn.Linear(ffn, hidden, bias=False)
        self._gate_up_weight: torch.Tensor | None = None

    def prepare_fused_weights(self) -> None:
        """Pack ``gate_proj`` and ``up_proj`` into one contiguous GEMM weight after loading."""
        self._gate_up_weight = torch.cat(
            [self.gate_proj.weight.detach(), self.up_proj.weight.detach()], dim=0
        ).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._gate_up_weight is not None:
            gate, up = F.linear(x, self._gate_up_weight).chunk(2, dim=-1)
            return self.down_proj(F.silu(gate) * up)
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class HeadLayer(nn.Module):
    def __init__(self, hidden: int, ffn: int, eps: float):
        super().__init__()
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.ones(hidden))
        self.ada = nn.Linear(hidden, 3 * hidden, bias=False)
        self.ffn = FeedForward(hidden, ffn)
        self.eps = eps

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(c).chunk(3, dim=-1)
        h = _rms_norm(x, self.eps) * self.norm.weight
        return x + gate * self.ffn(h * (1 + scale) + shift)


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, out: int, eps: float):
        super().__init__()
        self.ada = nn.Linear(hidden, 2 * hidden, bias=False)
        self.proj = nn.Linear(hidden, out, bias=False)
        self.eps = eps

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.ada(c).chunk(2, dim=-1)
        return self.proj(_rms_norm(x, self.eps) * (1 + scale) + shift)


class MeanFlowHead(nn.Module):
    def __init__(self, config: HaruHeadConfig):
        super().__init__()
        self.config = config
        hidden = config.hidden_size
        self.latent_proj = nn.Linear(config.latent_dim, hidden, bias=False)
        self.cond_proj = nn.Linear(hidden, hidden, bias=False)
        self.t_embed = ScalarEmbed(hidden)
        self.dt_embed = ScalarEmbed(hidden)
        self.h_embed = ScalarEmbed(hidden)
        self.omega_embed = ScalarEmbed(hidden)
        ffn = int(hidden * config.ffn_ratio)
        self.layers = nn.ModuleList(HeadLayer(hidden, ffn, config.norm_eps) for _ in range(config.num_layers))
        self.final = FinalLayer(hidden, config.latent_dim, config.norm_eps)
        self._static_step0_embed: torch.Tensor | None = None
        self._sample_graphs: dict[
            int, tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = {}
        self._graph_buckets: list[int] = []

    @torch.no_grad()
    def optimize_for_inference(
        self,
        max_batch_size: int = 64,
        buckets: tuple[int, ...] = DEFAULT_GRAPH_BUCKETS,
    ) -> None:
        """Fuse FFN weights, precompute constant 1-step time/interval embeddings, and capture CUDA graphs."""
        for layer in self.layers:
            layer.ffn.prepare_fused_weights()
        device = self.cond_proj.weight.device
        dtype = self.cond_proj.weight.dtype
        if self.config.num_steps == 1:
            s0 = torch.zeros((1,), device=device, dtype=dtype)
            sdt = torch.full((1,), self.config.interval_embed, device=device, dtype=dtype)
            sh = torch.ones((1,), device=device, dtype=dtype)
            self._static_step0_embed = (self.t_embed(s0) + self.dt_embed(sdt) + self.h_embed(sh)).detach()
        if device.type == "cuda" and self.config.num_steps == 1:
            self._graph_buckets = sorted({b for b in buckets if b <= max_batch_size} | {max(1, max_batch_size)})
            pool = torch.cuda.graph_pool_handle()
            for b in self._graph_buckets:
                sh = torch.zeros((b, self.config.hidden_size), device=device, dtype=dtype)
                sz = torch.zeros((b, self.config.latent_dim), device=device, dtype=dtype)
                sg = torch.full((b,), self.config.guidance_scale, device=device, dtype=torch.float32)
                # Eager warmup
                self._sample_eager(sh, sz, sg, steps=1)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool, capture_error_mode="thread_local"):
                    so = self._sample_eager(sh, sz, sg, steps=1)
                self._sample_graphs[b] = (g, sh, sz, sg, so)

    def velocity(self, z: torch.Tensor, cond: torch.Tensor, t: float, h: float, guidance: torch.Tensor) -> torch.Tensor:
        """``z [B, D]``, projected condition ``cond [B, H]``, ``guidance [B]`` float32."""
        batch, dtype = z.shape[0], z.dtype

        if self._static_step0_embed is not None and t == 0.0 and h == 1.0:
            c = cond + self._static_step0_embed
        else:

            def scalar(value: float) -> torch.Tensor:
                return torch.full((batch,), value, device=z.device, dtype=dtype)

            c = cond + self.t_embed(scalar(t))
            c = c + self.dt_embed(scalar(self.config.interval_embed))
            c = c + self.h_embed(scalar(h))
        c = c + self.omega_embed((1.0 - 1.0 / guidance.float()).to(dtype))
        c = F.silu(c)
        x = self.latent_proj(z)
        for layer in self.layers:
            x = layer(x, c)
        return self.final(x, c)

    def _sample_eager(
        self, hidden: torch.Tensor, noise: torch.Tensor, guidance: torch.Tensor, steps: int
    ) -> torch.Tensor:
        cond = self.cond_proj(hidden.to(noise.dtype))
        z, h = noise, 1.0 / steps
        for i in range(steps):
            z = z + h * self.velocity(z, cond, i * h, h, guidance)
        return z

    @torch.no_grad()
    def sample(
        self,
        hidden: torch.Tensor,
        noise: torch.Tensor,
        guidance: torch.Tensor | float | None = None,
        steps: int | None = None,
    ) -> torch.Tensor:
        """LM hidden states ``[B, H]`` and noise ``[B, D]`` -> normalized latents ``[B, D]``."""
        batch = int(noise.shape[0])
        if batch == 0:
            return torch.empty((0, self.config.latent_dim), device=noise.device, dtype=noise.dtype)
        steps = steps or self.config.num_steps
        if guidance is None:
            guidance = self.config.guidance_scale
        if not torch.is_tensor(guidance):
            guidance = torch.full((batch,), float(guidance), device=noise.device, dtype=torch.float32)
        if steps == 1 and self._sample_graphs and hidden.is_cuda and not torch.cuda.is_current_stream_capturing():
            for b in self._graph_buckets:
                if b >= batch:
                    g, sh, sz, sg, so = self._sample_graphs[b]
                    sh[:batch].copy_(hidden)
                    sz[:batch].copy_(noise)
                    sg[:batch].copy_(guidance)
                    g.replay()
                    # Clone static CUDA graph output buffer so the next replay cannot overwrite caller state.
                    return so[:batch].clone()
        return self._sample_eager(hidden, noise, guidance, steps)

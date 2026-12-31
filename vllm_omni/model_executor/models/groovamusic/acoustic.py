# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fixed-length, bidirectional transformers for GroovaMusic audio patches."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class Weights:
    """Consume the Producer tensors once, packing adjacent projections at load time."""

    def __init__(self, tensors, device, dtype):
        self.tensors = tensors
        self.device = device
        self.dtype = dtype

    def take(self, key):
        return self.tensors.pop(key).to(device=self.device, dtype=self.dtype)

    def linear(self, *names, bias=True):
        weights = [self.take(name + ".weight") for name in names]
        weight = torch.cat(weights) if len(names) > 1 else weights[0]
        layer = nn.Linear(weight.size(1), weight.size(0), bias=bias, device="meta")
        layer.weight = nn.Parameter(weight, requires_grad=False)
        if bias:
            layer.bias = nn.Parameter(torch.cat([self.take(name + ".bias") for name in names]), requires_grad=False)
        return layer


class PatchNorm(nn.Module):
    def __init__(self, weights, name):
        super().__init__()
        self.weight = nn.Parameter(weights.take(name + ".weight"), requires_grad=False)

    def forward(self, x):
        return F.rms_norm(x.float(), (x.size(-1),), eps=1e-6).to(x.dtype) * self.weight


def _rotate(x, cos, sin):
    first, second = x.chunk(2, -1)
    return (x * cos + torch.cat((-second, first), -1) * sin).to(x.dtype)


class PatchBlock(nn.Module):
    def __init__(self, weights, prefix, dim, encoder):
        super().__init__()
        self.dim = dim
        attn = prefix + ".self_attn."
        mlp = prefix + ".mlp."
        self.qkv = weights.linear(*(attn + p + "_proj" for p in "qkv"), bias=encoder)
        self.out = weights.linear(attn + "o_proj", bias=False)
        self.gate_up = weights.linear(mlp + "gate_proj", mlp + "up_proj", bias=False)
        self.down = weights.linear(mlp + "down_proj", bias=False)
        self.pre = PatchNorm(weights, prefix + ".input_layernorm")
        self.post = PatchNorm(weights, prefix + ".post_attention_layernorm")

    def forward(self, x, cos, sin, mask):
        b, length, _ = x.shape
        q, k, v = (p.view(b, length, -1, self.dim).transpose(1, 2) for p in self.qkv(self.pre(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(
            _rotate(q, cos, sin), _rotate(k, cos, sin), v, attn_mask=mask, enable_gqa=True
        )
        x = x + self.out(y.transpose(1, 2).flatten(2))
        gate, up = self.gate_up(self.post(x)).chunk(2, -1)
        return x + self.down(F.silu(gate) * up)


class PatchTransformer(nn.Module):
    def __init__(self, weights, prefix, cfg, length, mask=None):
        super().__init__()
        encoder = mask is None
        dim = cfg.hidden_dim // cfg.num_heads
        if not encoder:
            dim = getattr(cfg, "kv_channels", None) or dim
        self.layers = nn.ModuleList(
            PatchBlock(weights, f"{prefix}.layers.{i}", dim, encoder) for i in range(cfg.num_layers)
        )
        self.norm = PatchNorm(weights, prefix + ".norm")
        self.mask_layers = getattr(cfg, "cond_free_layers", 0)
        if not 0 <= self.mask_layers <= len(self.layers):
            raise ValueError("Invalid number of history-free DiT layers")
        # DiT stores its RoPE table at checkpoint precision but rotates in FP32.
        freq = (10000 ** (torch.arange(0, dim, 2, device="cpu").float() / dim)).reciprocal()
        phase = torch.outer(torch.arange(length, device="cpu").float(), freq).repeat(1, 2)
        for name, table in (("cos", phase.cos()), ("sin", phase.sin())):
            table = table.to(device=weights.device, dtype=weights.dtype)
            self.register_buffer(name, table if encoder else table.float(), persistent=False)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x, self.cos, self.sin, self.mask if i < self.mask_layers else None)
        return self.norm(x)


class AudioEncoder(nn.Module):
    """Pool a complete patch into the feedback token for the next AR step."""

    def __init__(self, weights, cfg):
        super().__init__()
        self.token = nn.Parameter(weights.take("feat_encoder.special_token"), requires_grad=False)
        self.project = weights.linear("feat_encoder.in_proj")
        self.encoder = PatchTransformer(weights, "feat_encoder.encoder", cfg.encoder_config, cfg.patch_size + 1)

    def forward(self, patch):
        cls = self.token[:, 0].expand(len(patch), -1, -1)
        return self.encoder(torch.cat((cls, self.project(patch)), 1))[:, 0]


class PatchFlow(nn.Module):
    """Producer's 40-step schedule with CFG-Zero* followed by projected guidance."""

    @torch.no_grad()
    def __init__(self, weights, cfg):
        super().__init__()
        dit = cfg.dit_config
        history_length = cfg.patch_size * dit.cond_history_patches
        prefix = "feat_decoder.estimator."
        self.inputs = weights.linear(prefix + "in_proj")
        self.history = weights.linear(prefix + "cond_proj")
        self.output = weights.linear(prefix + "out_proj")
        device, dtype = weights.device, weights.dtype
        length = 3 + history_length + cfg.patch_size
        idx = torch.arange(length, device=device)
        history = (idx >= 3) & (idx < 3 + history_length)
        mask = history[:, None] | ~history[None, :]
        self.dit = PatchTransformer(weights, prefix + "decoder", dit, length, mask)

        grid = torch.linspace(1, 0, 41, device=device, dtype=dtype)
        grid = grid + (torch.cos(grid * (torch.pi / 2)) - 1 + grid)
        # Preserve the rounded Euler recurrence. Step one has zero velocity.
        times, deltas = [], []
        t = grid[0]
        for target in grid[1:].unbind():
            dt = t - target
            times.append(t)
            deltas.append(dt)
            t = t - dt
        times = torch.stack(times[1:])
        dt = torch.stack(deltas[1:])
        self.register_buffer("dt", dt, persistent=False)

        def embed(values, name):
            half = dit.hidden_dim // 2
            freq = torch.arange(half, device=device, dtype=dtype) * (-math.log(10000) / (half - 1))
            angle = (1000 * values[:, None]) * freq.exp()
            inputs = torch.cat((angle.sin(), angle.cos()), dim=-1)
            first = weights.linear(prefix + name + ".linear_1")
            second = weights.linear(prefix + name + ".linear_2")
            return second(F.silu(first(inputs)))

        embedding = embed(times, "time_mlp") + embed(
            dt if getattr(dit, "dit_mean_mode", False) else torch.zeros_like(dt), "delta_time_mlp"
        )
        self.register_buffer("time_tokens", embedding, persistent=False)
        cfm = dit.cfm_config
        self.noisy = getattr(cfm, "history_noise_enabled", False)
        if self.noisy:
            alpha = times.float().clamp(0, 1) * getattr(cfm, "history_noise_amax", 0.3)

            def statistic(name, default):
                values = torch.tensor(getattr(cfm, name, [default]), device=device, dtype=dtype)
                if values.numel() not in (1, cfg.feat_dim):
                    raise ValueError(f"Invalid {name} channel count")
                return values.float().view(1, -1, 1)

            self.register_buffer("shift", (1 - alpha.square()).sqrt() - 1, persistent=False)
            self.register_buffer("scale", alpha[:, None, None] * statistic("history_noise_std", 1), persistent=False)
            self.register_buffer("mean", statistic("history_noise_mean", 0), persistent=False)

    def forward(self, noise, mu, history, valid, jitter):
        b = len(noise)
        x = noise
        # One workspace per invocation. No mutable scratch shared across graph sizes.
        tokens = mu.new_empty(2, b, 3 + history.size(1) + x.size(2), mu.size(1) // 2)
        tokens[0, :, :2] = mu.view(b, 2, -1)
        tokens[1, :, :2].zero_()
        context = tokens[:, :, 3 : 3 + history.size(1)]
        if self.noisy:
            frames = history.transpose(1, 2).contiguous()
            jitter = jitter.float()
            frames = frames.float()
            centered = frames - self.mean
        else:
            context.copy_(self.history(history))
        momentum = None
        # Both CFG branches share the same projected history and current patch.
        for i, (time, dt) in enumerate(zip(self.time_tokens.unbind(), self.dt.unbind(), strict=True)):
            if self.noisy:
                noisy = frames + self.shift[i] * centered + self.scale[i] * jitter
                context.copy_(self.history(torch.where(valid[..., None], noisy.transpose(1, 2), 0).to(x.dtype)))
            tokens[:, :, 2].copy_(time)
            tokens[:, :, -x.size(2) :].copy_(self.inputs(x.transpose(1, 2)))
            hidden = self.dit(tokens.flatten(0, 1))
            y = self.output(hidden[:, -x.size(2) :]).transpose(1, 2).contiguous()
            pos, neg = y.chunk(2)
            if i < 19:  # Euler steps 2 through 20
                dot = (pos * neg).flatten(1).sum(1)
                norm = neg.square().flatten(1).sum(1)
                baseline = neg * (dot / (norm + 1e-8))[:, None, None]
                velocity = baseline + 1.5 * (pos - baseline)
            else:
                diff = pos - neg
                momentum = diff if momentum is None else diff - 0.5 * momentum
                direction = pos.float()
                direction = direction / (direction.norm(dim=(1, 2), keepdim=True) + 1e-8)
                parallel = (momentum.float() * direction).sum((1, 2), keepdim=True)
                velocity = pos + 0.5 * (momentum.float() - parallel * direction).to(pos.dtype)
            x = x - dt * velocity
        return x.transpose(1, 2)

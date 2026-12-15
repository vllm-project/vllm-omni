# SPDX-License-Identifier: MIT
"""LBH-123-AI MiniMax-H3 2D conv v1, tier 1 (see LBH-3D-LICENSE)."""

import torch
from einops import rearrange
from torch import nn
from torch.nn import functional as F


class ScaleEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Sequential(nn.Linear(96, 128), nn.SiLU(), nn.Linear(128, 128))

    def forward(self, height_scale, width_scale):
        weight = self.linear[0].weight
        freqs = 2.0 ** torch.arange(16, device=weight.device).float()
        # Tier 1 is the zero phase. The checkpoint uses raw frequencies without pi.
        features = []
        for ratio in (height_scale, width_scale, 0.0):
            phase = torch.tensor([ratio], device=weight.device, dtype=torch.float32)[:, None] * freqs[None]
            features.extend((phase.sin(), phase.cos()))
        return self.linear(torch.cat(features, dim=1).to(weight.dtype))


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.in_layers = nn.Sequential(
            nn.GroupNorm(32, channels), nn.SiLU(), nn.Conv2d(channels, channels, 3, padding=1)
        )
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(128, 2 * channels))
        self.out_norm = nn.GroupNorm(32, channels)
        self.out_layers = nn.Sequential(nn.SiLU(), nn.Identity(), nn.Conv2d(channels, channels, 3, padding=1))

    def forward(self, x, emb):
        h = self.in_layers(x)
        scale, shift = self.emb_layers(emb).to(h.dtype)[..., None, None].chunk(2, dim=1)
        return x + self.out_layers(self.out_norm(h) * (1 + scale) + shift)


class TemporalConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.dwconv = nn.Conv3d(channels, channels, (5, 1, 1), padding=(2, 0, 0), groups=channels)
        self.pwconv = nn.Conv3d(channels, channels, 1)

    def forward(self, x, batch):
        # GroupNorm is per frame, unlike the 3D model.
        h = rearrange(self.norm(x), "(b t) c h w -> b c t h w", b=batch)
        delta = self.pwconv(self.dwconv(F.silu(h)))
        return x + rearrange(delta, "b c t h w -> (b t) c h w")


class LatentResizer2D(nn.Module):
    """Match the serving upscaler's resizer interface for the pinned 2D checkpoint."""

    temporal_kernel = 0

    def __init__(self, channels=640):
        super().__init__()
        self.resizer = nn.Module()
        self.resizer.embed = ScaleEmbedding()
        self.resizer.conv_in = nn.Conv2d(24, channels, 3, padding=1)
        self.resizer.in_blocks = nn.ModuleList(ResidualBlock(channels) for _ in range(12))
        self.resizer.out_blocks = nn.ModuleList(ResidualBlock(channels) for _ in range(12))
        self.resizer.norm_out = nn.GroupNorm(32, channels)
        self.resizer.conv_out = nn.Conv2d(channels, 24, 3, padding=1)
        self.temporal_blocks = nn.ModuleList(TemporalConv(channels) for _ in range(2))

    def forward(self, latent, *, scale, target_size):
        batch, _, frames, h, w = latent.shape
        _, height, width = target_size
        net = self.resizer
        emb = net.embed(height / h, width / w).expand(batch * frames, -1)
        x = net.conv_in(rearrange(latent, "b c t h w -> (b t) c h w"))
        for stage, blocks in enumerate((net.in_blocks, net.out_blocks)):
            if stage == 1:
                x = F.interpolate(x, size=(height, width), mode="bilinear")
            for index, block in enumerate(blocks):
                x = block(x, emb)
                if index % 2 == 0:
                    x = self.temporal_blocks[stage](x, batch)
        out = net.conv_out(F.silu(net.norm_out(x)))
        return rearrange(out, "(b t) c h w -> b c t h w", b=batch)

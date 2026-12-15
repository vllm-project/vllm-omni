# SPDX-License-Identifier: MIT
"""MiniMax-H3 2D latent upscaler adapted from LBH-123-AI (MIT, see LBH-3D-LICENSE)."""

import gc
import math
import re

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def _extract_upscaler_sd(sd):
    if any(k.startswith("upscaler.") for k in sd):
        return {k[len("upscaler.") :]: v for k, v in sd.items() if k.startswith("upscaler.")}
    return sd


# Only legacy checkpoints use local ensembling.
USE_LOCAL_ENSEMBLE = False

CHUNK_FRAMES = 32


def local_ensemble_upsample(feat, target_size):
    """Average the central sample and four half-cell offsets."""
    N, C, H, W = feat.shape
    H_new, W_new = target_size

    grid_y = torch.linspace(-1, 1, H_new, device=feat.device, dtype=feat.dtype)
    grid_x = torch.linspace(-1, 1, W_new, device=feat.device, dtype=feat.dtype)
    grid_y, grid_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
    grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(N, -1, -1, -1)

    cell_W = 1.0 / W_new if W_new > 1 else 0.0
    cell_H = 1.0 / H_new if H_new > 1 else 0.0

    preds = [F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=False)]

    for dy in [-cell_H, cell_H]:
        for dx in [-cell_W, cell_W]:
            grid_shift = grid.clone()
            grid_shift[..., 0] += dx
            grid_shift[..., 1] += dy
            preds.append(F.grid_sample(feat, grid_shift, mode="bilinear", padding_mode="border", align_corners=False))

    return torch.stack(preds, dim=0).mean(dim=0)


def normalization(channels):
    return nn.GroupNorm(32 if channels >= 32 else channels, channels)


def zero_module(module):
    for p in module.parameters():
        p.detach().zero_()
    return module


class FourierScaleEmbedding2D(nn.Module):
    """Encode per-axis scales and the optional sharpness tier."""

    def __init__(self, embed_dim, num_frequencies=16, tier_dim=0):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.tier_dim = int(tier_dim)
        in_dim = 4 * num_frequencies + self.tier_dim
        self.linear = nn.Sequential(nn.Linear(in_dim, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))
        if self.tier_dim > 0:
            with torch.no_grad():
                self.linear[0].weight[:, 4 * num_frequencies :].zero_()

    def forward(self, scale_h, scale_w, tier=None):
        # The checkpoint uses raw frequencies without a pi multiplier.
        dev = self.linear[0].weight.device
        if isinstance(scale_h, (float, int)):
            scale_h = torch.tensor([float(scale_h)], device=dev)
        if isinstance(scale_w, (float, int)):
            scale_w = torch.tensor([float(scale_w)], device=dev)
        scale_h = scale_h.to(device=dev, dtype=torch.float32)
        scale_w = scale_w.to(device=dev, dtype=torch.float32)
        if scale_h.dim() == 0:
            scale_h = scale_h.unsqueeze(0)
        if scale_w.dim() == 0:
            scale_w = scale_w.unsqueeze(0)

        freqs = 2.0 ** torch.arange(self.num_frequencies, device=dev).float()
        emb_h = torch.cat(
            [
                torch.sin(scale_h.unsqueeze(1) * freqs.unsqueeze(0)),
                torch.cos(scale_h.unsqueeze(1) * freqs.unsqueeze(0)),
            ],
            dim=1,
        )
        emb_w = torch.cat(
            [
                torch.sin(scale_w.unsqueeze(1) * freqs.unsqueeze(0)),
                torch.cos(scale_w.unsqueeze(1) * freqs.unsqueeze(0)),
            ],
            dim=1,
        )

        emb = torch.cat([emb_h, emb_w], dim=1)

        if self.tier_dim > 0:
            # Tier 1 is the zero phase used during training.
            if tier is None:
                t = torch.ones(1, device=dev)
            elif isinstance(tier, (float, int)):
                t = torch.tensor([float(tier)], device=dev)
            else:
                t = tier.to(device=dev, dtype=torch.float32)
                if t.dim() == 0:
                    t = t.unsqueeze(0)
            t = t - 1.0
            emb = torch.cat(
                [emb, torch.sin(t.unsqueeze(1) * freqs.unsqueeze(0)), torch.cos(t.unsqueeze(1) * freqs.unsqueeze(0))],
                dim=1,
            )

        return self.linear(emb.to(self.linear[0].weight.dtype))


class CoordConv2D(nn.Module):
    def forward(self, x):
        B, C, H, W = x.shape
        yc = torch.linspace(-1, 1, H, device=x.device, dtype=x.dtype).view(1, 1, H, 1).expand(B, 1, H, W)
        xc = torch.linspace(-1, 1, W, device=x.device, dtype=x.dtype).view(1, 1, 1, W).expand(B, 1, H, W)
        return torch.cat([x, yc, xc], dim=1)


class SEBlock(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()
        mid = max(ch // reduction, 16)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(ch, mid), nn.SiLU(True), nn.Linear(mid, ch), nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(x).unsqueeze(-1).unsqueeze(-1)


class LargeKernelBlock(nn.Module):
    def __init__(self, ch, ks=7):
        super().__init__()
        self.norm = normalization(ch)
        self.dw = nn.Conv2d(ch, ch, ks, padding=ks // 2, groups=ch)
        self.pw = nn.Conv2d(ch, ch, 1)
        nn.init.zeros_(self.pw.weight)
        nn.init.zeros_(self.pw.bias)

    def forward(self, x):
        return x + self.pw(self.dw(F.silu(self.norm(x))))


class PostUpsampleRefine(nn.Module):
    def __init__(self, ch, n=2):
        super().__init__()
        layers = []
        for i in range(n):
            layers.append(nn.Conv2d(ch, ch, 3, padding=1))
            if i < n - 1:
                layers.append(nn.SiLU(True))
        self.refine = nn.Sequential(*layers)
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, x):
        return x + self.refine(x)


class MultiScaleTemporalConv(nn.Module):
    def __init__(self, ch, kernel_sizes=(3, 5, 9)):
        super().__init__()
        self.norm = normalization(ch)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(nn.Conv3d(ch, ch, (ks, 1, 1), padding=(ks // 2, 0, 0), groups=ch), nn.Conv3d(ch, ch, 1))
                for ks in kernel_sizes
            ]
        )
        self.fusion = nn.Conv3d(ch * len(kernel_sizes), ch, 1)
        nn.init.zeros_(self.fusion.weight)
        nn.init.zeros_(self.fusion.bias)

    def forward(self, x):
        B, C, T, H, W = x.shape
        h = rearrange(x, "b c t h w -> (b t) c h w")
        h = self.norm(h)
        h = rearrange(h, "(b t) c h w -> b c t h w", b=B, t=T)
        return x + self.fusion(torch.cat([br(F.silu(h)) for br in self.branches], dim=1))


class TemporalConv(nn.Module):
    def __init__(self, ch, ks=5):
        super().__init__()
        self.norm = normalization(ch)
        self.dwconv = nn.Conv3d(ch, ch, (ks, 1, 1), padding=(ks // 2, 0, 0), groups=ch)
        self.pwconv = nn.Conv3d(ch, ch, 1)
        nn.init.zeros_(self.pwconv.weight)
        nn.init.zeros_(self.pwconv.bias)

    def forward(self, x):
        B, C, T, H, W = x.shape
        h = rearrange(x, "b c t h w -> (b t) c h w")
        h = self.norm(h)
        h = rearrange(h, "(b t) c h w -> b c t h w", b=B, t=T)
        return x + self.pwconv(self.dwconv(F.silu(h)))


class ResBlockEmb(nn.Module):
    def __init__(self, channels, emb_channels, dropout=0, out_channels=None, use_se=True, se_reduction=8):
        super().__init__()
        self.out_channels = out_channels or channels
        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            nn.Conv2d(channels, self.out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * self.out_channels),
        )
        self.out_norm = normalization(self.out_channels)
        self.out_layers = nn.Sequential(
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(nn.Conv2d(self.out_channels, self.out_channels, 3, padding=1)),
        )
        self.skip = nn.Conv2d(channels, self.out_channels, 1) if self.out_channels != channels else nn.Identity()
        self.se = SEBlock(self.out_channels, se_reduction) if use_se else None

    def forward(self, x, emb):
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        h = self.out_norm(h) * (1 + scale) + shift
        h = self.out_layers(h)
        if self.se is not None:
            h = self.se(h)
        return self.skip(x) + h


def _bilinear_taps(k):
    """Three-tap bilinear weights for each subpixel with align_corners=False."""
    taps = []
    for a in range(k):
        t = (a + 0.5) / k - 0.5
        lo = math.floor(t)
        frac = t - lo
        v = torch.zeros(3)
        v[lo + 1] = 1.0 - frac
        v[lo + 2] = frac
        taps.append(v)
    return taps


class PSUpsample(nn.Module):
    def __init__(self, channels, k=2):
        super().__init__()
        self.k = int(k)
        assert self.k >= 2, f"PS 倍数必须 >= 2，收到 {k}"
        # Replicate padding matches bilinear edge clamping.
        self.conv = nn.Conv2d(channels, self.k * self.k * channels, 3, padding=1, padding_mode="replicate")
        self.ps = nn.PixelShuffle(self.k)
        self._init_bilinear_kernel()

    def _init_bilinear_kernel(self):
        k, C = self.k, self.conv.in_channels
        taps = _bilinear_taps(k)
        with torch.no_grad():
            w = torch.zeros_like(self.conv.weight)
            for a in range(k):
                for b in range(k):
                    ker = torch.outer(taps[a], taps[b])
                    idx = a * k + b
                    for c in range(C):
                        w[c * k * k + idx, c] = ker
            self.conv.weight.copy_(w)
            if self.conv.bias is not None:
                nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return self.ps(self.conv(x))


class PSUpsampleBank(nn.Module):
    def __init__(self, channels, ks):
        super().__init__()
        self.ks = sorted({int(k) for k in ks})
        assert self.ks and all(k >= 2 for k in self.ks), f"learned_upsample_ks 非法: {ks}"
        self.branches = nn.ModuleDict({str(k): PSUpsample(channels, k) for k in self.ks})

    def select_k(self, scale):
        for k in self.ks:
            if abs(k - scale) <= 1e-3:
                return k
        for k in self.ks:
            if k > scale:
                return k
        return self.ks[-1]

    def forward(self, x, scale):
        return self.branches[str(self.select_k(scale))](x)


class LatentResizer(nn.Module):
    def __init__(
        self,
        in_channels=24,
        in_blocks=8,
        out_blocks=8,
        channels=768,
        dropout=0.1,
        attn=False,
        use_dual_scale=True,
        use_coord=True,
        use_se=True,
        se_reduction=8,
        use_large_kernel=True,
        large_kernel_size=7,
        large_kernel_every=3,
        use_post_refine=True,
        post_refine_layers=2,
        dual_embed_freq=16,
        embed_dim=128,
        learned_upsample_ks=None,
        tier_dim=0,
    ):
        super().__init__()
        self.use_dual_scale = use_dual_scale
        self.use_coord = use_coord
        self.tier_dim = int(tier_dim)

        if use_dual_scale:
            self.embed = FourierScaleEmbedding2D(embed_dim, dual_embed_freq, tier_dim=self.tier_dim)
        else:
            self.embed = nn.Sequential(nn.Linear(1, embed_dim), nn.SiLU(), nn.Linear(embed_dim, embed_dim))

        conv_in_ch = in_channels + 2 if use_coord else in_channels
        self.coord_conv = CoordConv2D() if use_coord else None
        self.conv_in = nn.Conv2d(conv_in_ch, channels, 3, padding=1)

        self.learned_up = PSUpsampleBank(channels, learned_upsample_ks) if learned_upsample_ks else None

        self.in_blocks = nn.ModuleList()
        for b in range(in_blocks):
            self.in_blocks.append(ResBlockEmb(channels, embed_dim, dropout, use_se=use_se, se_reduction=se_reduction))
            if use_large_kernel and b % large_kernel_every == (large_kernel_every - 1):
                self.in_blocks.append(LargeKernelBlock(channels, large_kernel_size))

        self.out_blocks = nn.ModuleList()
        for b in range(out_blocks):
            self.out_blocks.append(ResBlockEmb(channels, embed_dim, dropout, use_se=use_se, se_reduction=se_reduction))
            if use_large_kernel and b % large_kernel_every == (large_kernel_every - 1):
                self.out_blocks.append(LargeKernelBlock(channels, large_kernel_size))

        self.post_up = PostUpsampleRefine(channels, post_refine_layers) if use_post_refine else None
        self.norm_out = normalization(channels)
        self.conv_out = nn.Conv2d(channels, in_channels, 3, padding=1)

    def _upsample_mid(self, x, size):
        """Only use PixelShuffle for a matching integer scale."""
        if self.learned_up is not None:
            s = min(size[0] / x.shape[-2], size[1] / x.shape[-1])
            k = self.learned_up.select_k(s)
            if abs(k - s) <= 1e-3 and x.shape[-2] * k >= size[0] and x.shape[-1] * k >= size[1]:
                y = self.learned_up(x, s)
                if y.shape[-2] != size[0] or y.shape[-1] != size[1]:
                    y = y[..., : size[0], : size[1]]
                return y
        return local_ensemble_upsample(x, size) if USE_LOCAL_ENSEMBLE else F.interpolate(x, size=size, mode="bilinear")

    def forward(self, x, scale_h=None, scale_w=None, target_hw=None, tier=None):
        if target_hw is not None:
            size = target_hw
        elif scale_h is not None and scale_w is not None:
            size = (int(round(x.shape[-2] * scale_h)), int(round(x.shape[-1] * scale_w)))
        else:
            return x

        if size == x.shape[-2:]:
            return x

        if scale_h is None:
            scale_h = size[0] / x.shape[-2]
        if scale_w is None:
            scale_w = size[1] / x.shape[-1]

        if self.use_dual_scale:
            emb = self.embed(scale_h, scale_w, tier=tier)
        else:
            emb = self.embed((scale_h + scale_w) / 2.0, (scale_h + scale_w) / 2.0)

        if self.use_coord:
            x = self.coord_conv(x)
        x = self.conv_in(x)

        for b in self.in_blocks:
            if isinstance(b, ResBlockEmb):
                x = b(x, emb.expand(x.shape[0], -1))
            else:
                x = b(x)

        x = self._upsample_mid(x, size)
        if self.post_up:
            x = self.post_up(x)

        for b in self.out_blocks:
            if isinstance(b, ResBlockEmb):
                x = b(x, emb.expand(x.shape[0], -1))
            else:
                x = b(x)

        return self.conv_out(F.silu(self.norm_out(x)))


class VideoLatentResizer(nn.Module):
    def __init__(
        self,
        in_channels=24,
        in_blocks=8,
        out_blocks=8,
        channels=768,
        dropout=0.1,
        attn=False,
        temporal_every=2,
        use_multiscale_temporal=True,
        temporal_kernel_sizes=(3, 5, 9),
        temporal_kernel=5,
        **resizer_kwargs,
    ):
        super().__init__()
        self.resizer = LatentResizer(
            in_channels=in_channels,
            in_blocks=in_blocks,
            out_blocks=out_blocks,
            channels=channels,
            dropout=dropout,
            attn=attn,
            **resizer_kwargs,
        )
        self.temporal_every = temporal_every
        self.temporal_blocks = nn.ModuleList()

        if temporal_every > 0:
            if use_multiscale_temporal:
                self.temporal_blocks.append(MultiScaleTemporalConv(channels, temporal_kernel_sizes))
                self.temporal_blocks.append(MultiScaleTemporalConv(channels, temporal_kernel_sizes))
            else:
                self.temporal_blocks.append(TemporalConv(channels, temporal_kernel))
                self.temporal_blocks.append(TemporalConv(channels, temporal_kernel))

    def forward(self, x, scale=None, target_hw=None, enable_chunking=True, chunk_frames=None, tier=None):
        B, C, T, H, W = x.shape

        if target_hw is not None:
            size = target_hw
        elif scale is not None:
            size = (int(round(H * scale)), int(round(W * scale)))
        else:
            size = (H, W)

        # Each temporal layer extends the overlap needed to avoid seams between chunks.
        tk = 0
        for b in self.temporal_blocks:
            if isinstance(b, TemporalConv):
                tk = b.dwconv.weight.shape[2]
                break
            elif isinstance(b, MultiScaleTemporalConv):
                tk = max(br[0].weight.shape[2] for br in b.branches)
                break

        radius = max(tk // 2, 1)
        n_temporal = sum(1 for i in range(len(self.resizer.in_blocks)) if i % self.temporal_every == 0)
        n_temporal += sum(1 for i in range(len(self.resizer.out_blocks)) if i % self.temporal_every == 0)
        overlap = radius * max(n_temporal, 1)
        chunk = max(1, int(chunk_frames)) if chunk_frames else CHUNK_FRAMES

        if not enable_chunking or T <= chunk or len(self.temporal_blocks) == 0:
            return self._forward_full(x, size, tier=tier)

        # Use real context frames and leave boundary padding to the convolutions.
        out_full = torch.zeros(B, C, T, size[0], size[1], device=x.device, dtype=x.dtype)

        start = 0
        while start < T:
            seg_start = start
            seg_end = min(T, start + chunk)
            lo = max(0, seg_start - overlap)
            hi = min(T, seg_end + overlap)

            seg = x[:, :, lo:hi].contiguous()
            seg_out = self._forward_full(seg, size, tier=tier)

            s0 = seg_start - lo
            out_full[:, :, seg_start:seg_end] = seg_out[:, :, s0 : s0 + (seg_end - seg_start)]

            start += chunk
            del seg, seg_out
            if start % (chunk * 4) == 0:
                gc.collect()

        return out_full

    def _forward_full(self, x, size, tier=None):
        B, C, T, H, W = x.shape
        x_flat = rearrange(x, "b c t h w -> (b t) c h w")

        scale_h = size[0] / H
        scale_w = size[1] / W

        if len(self.temporal_blocks) == 0:
            out = self.resizer(x_flat, scale_h=scale_h, scale_w=scale_w, target_hw=size, tier=tier)
            return rearrange(out, "(b t) c h w -> b c t h w", b=B, t=T)

        if self.resizer.use_dual_scale:
            emb = self.resizer.embed(scale_h, scale_w, tier=tier)
        else:
            emb = self.resizer.embed((scale_h + scale_w) / 2.0, (scale_h + scale_w) / 2.0)

        feat = self.resizer.coord_conv(x_flat) if self.resizer.use_coord else x_flat
        out = self.resizer.conv_in(feat)

        for i, block in enumerate(self.resizer.in_blocks):
            if isinstance(block, ResBlockEmb):
                out = block(out, emb.expand(B * T, -1))
            else:
                out = block(out)
            if i % self.temporal_every == 0 and len(self.temporal_blocks) > 0:
                out_3d = rearrange(out, "(b t) c h w -> b c t h w", b=B, t=T)
                out_3d = self.temporal_blocks[0](out_3d)
                out = rearrange(out_3d, "b c t h w -> (b t) c h w")

        out = self.resizer._upsample_mid(out, size)
        if self.resizer.post_up:
            out = self.resizer.post_up(out)

        for i, block in enumerate(self.resizer.out_blocks):
            if isinstance(block, ResBlockEmb):
                out = block(out, emb.expand(B * T, -1))
            else:
                out = block(out)
            if i % self.temporal_every == 0 and len(self.temporal_blocks) > 1:
                out_3d = rearrange(out, "(b t) c h w -> b c t h w", b=B, t=T)
                out_3d = self.temporal_blocks[1](out_3d)
                out = rearrange(out_3d, "b c t h w -> (b t) c h w")

        out = self.resizer.norm_out(out)
        out = F.silu(out)
        out = self.resizer.conv_out(out)
        return rearrange(out, "(b t) c h w -> b c t h w", b=B, t=T)


def _detect_arch(sd):
    cfg = {
        "in_channels": 24,
        "in_blocks": 8,
        "out_blocks": 8,
        "channels": 768,
        "dropout": 0.1,
        "attn": False,
        "temporal_every": 2,
        "use_dual_scale": True,
        "use_coord": True,
        "use_se": True,
        "se_reduction": 8,
        "use_large_kernel": True,
        "large_kernel_size": 7,
        "large_kernel_every": 3,
        "use_post_refine": True,
        "post_refine_layers": 2,
        "embed_dim": 128,
        "dual_embed_freq": 16,
        "tier_dim": 0,
        "use_multiscale_temporal": True,
        "temporal_kernel_sizes": (3, 5, 9),
        "temporal_kernel": 5,
        "learned_upsample_ks": [],
    }

    conv_key = "resizer.conv_in.weight"
    if conv_key in sd:
        w = sd[conv_key]
        cfg["channels"] = w.shape[0]
        conv_in_ch = w.shape[1]

        # CoordConv has no weights. Infer its extra channels from the input and output convolutions.
        conv_out_key = "resizer.conv_out.weight"
        if conv_out_key in sd:
            real_in_channels = sd[conv_out_key].shape[0]
        else:
            real_in_channels = 24

        if conv_in_ch == real_in_channels + 2:
            cfg["use_coord"] = True
            cfg["in_channels"] = real_in_channels
        else:
            cfg["use_coord"] = False
            cfg["in_channels"] = conv_in_ch

    in_ids, out_ids = set(), set()
    for k in sd.keys():
        m = re.match(r"resizer\.in_blocks\.(\d+)\.", k)
        if m:
            in_ids.add(int(m.group(1)))
        m = re.match(r"resizer\.out_blocks\.(\d+)\.", k)
        if m:
            out_ids.add(int(m.group(1)))
    if in_ids:
        cfg["in_blocks"] = max(in_ids) + 1
    if out_ids:
        cfg["out_blocks"] = max(out_ids) + 1

    cfg["use_se"] = any(".se.fc." in k for k in sd)

    cfg["use_large_kernel"] = any(".dw.weight" in k and "resizer.in_blocks" in k and "temporal" not in k for k in sd)
    if cfg["use_large_kernel"]:
        for k in sd.keys():
            if ".dw.weight" in k and "resizer.in_blocks" in k and "temporal" not in k:
                cfg["large_kernel_size"] = sd[k].shape[2]
                break

    cfg["use_post_refine"] = any("resizer.post_up.refine." in k for k in sd)

    _lu_ks = set()
    for k in sd.keys():
        m = re.match(r"resizer\.learned_up\.branches\.(\d+)\.", k)
        if m:
            _lu_ks.add(int(m.group(1)))
    cfg["learned_upsample_ks"] = sorted(_lu_ks)

    cfg["use_dual_scale"] = any("resizer.embed.linear." in k for k in sd)
    emb_k = sd.get("resizer.embed.linear.0.weight")
    if emb_k is not None:
        cfg["embed_dim"] = int(emb_k.shape[0])
        _in_dim = int(emb_k.shape[1])
        # Two axes use 64 Fourier features. Tier-aware checkpoints add another 32.
        if _in_dim == 96:
            cfg["dual_embed_freq"], cfg["tier_dim"] = 16, 32
        else:
            cfg["dual_embed_freq"], cfg["tier_dim"] = _in_dim // 4, 0

    cfg["use_multiscale_temporal"] = any("temporal_blocks.0.branches." in k for k in sd)
    if cfg["use_multiscale_temporal"]:
        ks = set()
        for k in sd.keys():
            m = re.match(r"temporal_blocks\.0\.branches\.(\d+)\.0\.weight", k)
            if m:
                ks.add(sd[k].shape[2])
        if ks:
            cfg["temporal_kernel_sizes"] = tuple(sorted(ks))
    else:
        for k in sd.keys():
            if "temporal_blocks.0.dwconv.weight" in k or "temporal_blocks.0.dw.weight" in k:
                cfg["temporal_kernel"] = sd[k].shape[2]
                break

    cfg["attn"] = False
    return cfg


def load_model(path, device):
    from safetensors.torch import load_file

    weights = _extract_upscaler_sd(load_file(path, device="cpu"))
    cfg = _detect_arch(weights)

    resizer_kwargs = {
        "use_dual_scale": cfg["use_dual_scale"],
        "use_coord": cfg["use_coord"],
        "use_se": cfg["use_se"],
        "se_reduction": cfg["se_reduction"],
        "use_large_kernel": cfg["use_large_kernel"],
        "large_kernel_size": cfg["large_kernel_size"],
        "large_kernel_every": cfg["large_kernel_every"],
        "use_post_refine": cfg["use_post_refine"],
        "post_refine_layers": cfg["post_refine_layers"],
        "dual_embed_freq": cfg["dual_embed_freq"],
        "embed_dim": cfg["embed_dim"],
        "tier_dim": cfg.get("tier_dim", 0),
        "learned_upsample_ks": cfg["learned_upsample_ks"],
    }

    model = VideoLatentResizer(
        in_channels=cfg["in_channels"],
        in_blocks=cfg["in_blocks"],
        out_blocks=cfg["out_blocks"],
        channels=cfg["channels"],
        dropout=cfg["dropout"],
        attn=cfg["attn"],
        temporal_every=cfg["temporal_every"],
        use_multiscale_temporal=cfg["use_multiscale_temporal"],
        temporal_kernel_sizes=cfg["temporal_kernel_sizes"],
        temporal_kernel=cfg["temporal_kernel"],
        **resizer_kwargs,
    )

    model.load_state_dict(weights, strict=True)
    return model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
